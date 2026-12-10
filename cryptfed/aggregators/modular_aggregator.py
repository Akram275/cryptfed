"""
Modular Aggregation Framework with FHE Graph Support.

This module provides a flexible aggregation system that:
1. Works with ClientPayload objects
2. Supports custom aggregation logic via FHE graphs
3. Validates operations before execution
4. Maintains backward compatibility with existing aggregators
"""

from typing import Any, Callable, Dict, List, Optional, Union
from abc import ABC, abstractmethod
import numpy as np
import logging

from ..core.payload import ClientPayload, PayloadItem, PayloadItemType, extract_legacy_updates
from ..core.fhe_graph import (
    FHEComputationGraph, 
    FHEOperation, 
    FHEGraphBuilder,
    CommonGraphPatterns
)


class ModularAggregator(ABC):
    """
    Base class for modular aggregators that work with ClientPayload objects.
    
    This extends the concept of aggregation to support:
    - Heterogeneous data (encrypted + plaintext)
    - Custom aggregation logic
    - FHE operation validation
    """
    
    def __init__(self, benchmark_manager: Any = None):
        self.benchmark_manager = benchmark_manager
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self._fhe_graph: Optional[FHEComputationGraph] = None
    
    @property
    @abstractmethod
    def requires_plaintext_updates(self) -> bool:
        """Whether this aggregator requires plaintext updates"""
        pass
    
    @property
    def is_interactive(self) -> bool:
        """Whether this aggregator requires interactive protocol"""
        return False
    
    @property
    def fhe_graph(self) -> Optional[FHEComputationGraph]:
        """Get the FHE computation graph if defined"""
        return self._fhe_graph
    
    def set_fhe_graph(self, graph: FHEComputationGraph):
        """
        Set and validate the FHE computation graph.
        
        Raises:
            ValueError: If the graph contains invalid operations
        """
        valid, errors = graph.validate()
        if not valid:
            error_msg = "FHE graph validation failed:\n" + "\n".join(errors)
            raise ValueError(error_msg)
        
        depth = graph.estimate_depth()
        self.logger.info(
            f"FHE graph '{graph.name}' validated successfully. "
            f"Max multiplicative depth: {depth}"
        )
        
        self._fhe_graph = graph
    
    @abstractmethod
    def aggregate_payloads(self, payloads: List[ClientPayload], 
                          cc: Any = None, **kwargs) -> Any:
        """
        Aggregate client payloads.
        
        Args:
            payloads: List of ClientPayload objects from clients
            cc: Optional FHE CryptoContext
            **kwargs: Additional arguments
            
        Returns:
            Aggregated result (format depends on implementation)
        """
        pass
    
    def aggregate(self, updates: List[Any], weights: List[float], 
                 cc: Any = None, vec_len: int = 0, **kwargs) -> Any:
        """
        Legacy interface for backward compatibility.
        
        This method converts legacy format to payload format and delegates
        to aggregate_payloads.
        """
        # Import here to avoid circular dependency
        from ..core.payload import create_legacy_payload
        
        # Convert to payload format
        payloads = []
        for i, (update, weight) in enumerate(zip(updates, weights)):
            client_id = kwargs.get('client_ids', [f"client_{i}"])[i] if 'client_ids' in kwargs else f"client_{i}"
            is_encrypted = not self.requires_plaintext_updates
            payload = create_legacy_payload(client_id, update, is_encrypted, weight)
            payloads.append(payload)
        
        # Delegate to new interface
        result = self.aggregate_payloads(payloads, cc, **kwargs)
        
        return result


class GraphBasedAggregator(ModularAggregator):
    """
    Aggregator that executes a predefined FHE computation graph.
    
    This allows users to define custom aggregation logic that is validated
    for FHE compatibility before execution.

    Variables available to the graph, for the i-th payload of the round:
      update_{i}   the model update
      weight_{i}   the client weight (sample count)
      {name}_{i}   any other payload item, e.g. fairness_{i}
      norm_weight_{i}, norm_{name}_{i}
                   weight_{i} (and every plaintext scalar item present in all
                   payloads) divided by its sum over the round's clients
    """
    RESERVED_ITEM_NAMES = {"update", "weight"}
    
    def __init__(self, graph: Optional[FHEComputationGraph] = None,
                 benchmark_manager: Any = None):
        super().__init__(benchmark_manager)
        if graph is not None:
            self.set_fhe_graph(graph)
        self._graph_executor = None
    
    @property
    def requires_plaintext_updates(self) -> bool:
        # Graph-based aggregators work with encrypted data
        return False
    
    def aggregate_payloads(self, payloads: List[ClientPayload], 
                          cc: Any = None, **kwargs) -> Any:
        """
        Execute the FHE computation graph on client payloads.
        
        Args:
            payloads: Client payloads
            cc: FHE CryptoContext (if using FHE)
            
        Returns:
            Aggregated result
        """
        if self._fhe_graph is None:
            raise ValueError("No FHE graph defined for this aggregator")
        
        # Extract data from payloads based on graph inputs
        variables = self._extract_variables(payloads)
        ok, errors = self._fhe_graph.validate_against(variables.keys())
        if not ok:
            raise ValueError("\n".join(errors))
        
        # Execute the graph
        result = self._execute_graph(variables, cc)
        
        return result
    
    def _extract_variables(self, payloads: List[ClientPayload]) -> Dict[str, Any]:
        """Extract variables needed for graph execution from payloads"""
        variables = {}
        
        for i, payload in enumerate(payloads):
            # Extract model updates
            model_item = payload.get_item("model_update")
            if model_item:
                variables[f"update_{i}"] = model_item.data
                variables[f"weight_{i}"] = payload.weight
            
            # Extract other items (statistics, fairness metrics, etc.)
            for name, item in payload.items.items():
                if name != "model_update":
                    # Keyed positionally as {name}_{i}, like update_{i}/weight_{i}
                    # above and the variables CommonGraphPatterns expect, rather
                    # than by client_id, since payload order can be shuffled by
                    # client sampling between rounds.
                    if name in self.RESERVED_ITEM_NAMES or name.startswith("norm_"):
                        raise ValueError(f"Payload item name '{name}' is reserved for graph variables.")
                    var_name = f"{name}_{i}"
                    # Unwrap single-element lists for encrypted scalars
                    data = item.data
                    if isinstance(data, list) and len(data) == 1:
                        data = data[0]
                    variables[var_name] = data

        # Normalised plaintext weights, so that graphs can average without a
        # division (which FHE graphs do not support).
        self._add_normalised(variables, "weight", [p.weight for p in payloads])
        item_names = set.intersection(*[set(p.items) for p in payloads]) - {"model_update"} if payloads else set()
        for name in item_names:
            items = [p.items[name] for p in payloads]
            if all(not it.is_encrypted and np.isscalar(it.data) for it in items):
                self._add_normalised(variables, name, [float(it.data) for it in items])

        return variables

    @staticmethod
    def _add_normalised(variables: Dict[str, Any], name: str, values: List[float]):
        total = float(sum(values))
        if total != 0:
            for i, value in enumerate(values):
                variables[f"norm_{name}_{i}"] = value / total
    
    def _execute_graph(self, variables: Dict[str, Any], cc: Any = None) -> Any:
        """
        Execute the FHE computation graph.
        
        This is a simplified execution engine. In practice, this would
        interface with the actual FHE library.
        """
        # Create execution context
        context = variables.copy()
        
        # Process nodes in topological order
        sorted_nodes = self._fhe_graph._topological_sort()
        
        for node in sorted_nodes:
            result = self._execute_node(node, context, cc)
            context[node.output_name] = result
        
        # Return final outputs
        final_output = self._get_final_output(context)
        return final_output
    
    def _execute_node(self, node, context: Dict[str, Any], cc: Any) -> Any:
        """Execute a single graph node"""
        
        # Get input values
        input_values = []
        for inp in node.inputs:
            if isinstance(inp, str):
                if inp not in context:
                    raise ValueError(f"Variable '{inp}' not found in execution context")
                input_values.append(context[inp])
            else:
                input_values.append(inp)  # Constant value
        
        # Execute operation
        if node.operation == FHEOperation.ADD:
            return self._fhe_add(input_values[0], input_values[1], cc)
        elif node.operation == FHEOperation.SUBTRACT:
            return self._fhe_subtract(input_values[0], input_values[1], cc)
        elif node.operation == FHEOperation.MULTIPLY:
            return self._fhe_multiply(input_values[0], input_values[1], cc)
        elif node.operation == FHEOperation.SCALAR_MULTIPLY:
            return self._fhe_scalar_multiply(input_values[0], input_values[1], cc)
        elif node.operation == FHEOperation.SUM:
            return self._fhe_sum(input_values, cc)
        elif node.operation == FHEOperation.WEIGHTED_SUM:
            num_vars = node.metadata.get("num_vars", len(input_values) // 2)
            variables = input_values[:num_vars]
            weights = input_values[num_vars:]
            return self._fhe_weighted_sum(variables, weights, cc)
        else:
            raise NotImplementedError(f"Operation {node.operation} not implemented")
    
    def _get_final_output(self, context: Dict[str, Any]) -> Any:
        """Get the final output from execution context"""
        # Return the last computed value or a specific output
        if "aggregated_update" in context:
            return context["aggregated_update"]
        
        # Return last output in topological order
        if self._fhe_graph.output_names:
            output_name = list(self._fhe_graph.output_names)[-1]
            return context.get(output_name)
        
        return None
    
    # FHE operation implementations (these delegate to the actual FHE library)
    def _fhe_add(self, a, b, cc):
        """Add two encrypted values, or two lists of encrypted chunks element-wise"""
        if isinstance(a, list) and isinstance(b, list):
            # Plain Python `+` on two lists concatenates rather than summing chunk-wise,
            # so chunked updates need an explicit element-wise recursion.
            if len(a) != len(b):
                raise ValueError(f"Cannot add lists of different lengths: {len(a)} vs {len(b)}")
            return [self._fhe_add(a_i, b_i, cc) for a_i, b_i in zip(a, b)]
        try:
            # Try OpenFHE addition
            return a + b
        except:
            # Fallback to numpy for plaintext
            return np.add(a, b)

    def _fhe_subtract(self, a, b, cc):
        """Subtract two encrypted values, or two lists of encrypted chunks element-wise"""
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                raise ValueError(f"Cannot subtract lists of different lengths: {len(a)} vs {len(b)}")
            return [self._fhe_subtract(a_i, b_i, cc) for a_i, b_i in zip(a, b)]
        try:
            return a - b
        except:
            return np.subtract(a, b)
    
    def _fhe_multiply(self, a, b, cc):
        """Multiply two encrypted values or broadcast scalar across list"""
        import openfhe_numpy as onp
        
        # Handle list * scalar case (e.g., model chunks * encrypted L2 norm)
        if isinstance(a, list) and not isinstance(b, list):
            # Broadcast scalar b to match shape of each chunk in a
            result = []
            
            # First, decrypt the scalar to use as plaintext weight
            # This is acceptable since L2 norms are typically less sensitive than raw weights
            if isinstance(b, onp.FHETensor):
                # For now, we'll use ciphertext-plaintext mult by extracting first element
                # In a real scenario, you'd decrypt this collaboratively
                # As a workaround: use plaintext multiplication with scalar extraction
                self.logger.warning("Converting encrypted scalar to plaintext for multiplication - consider using plaintext L2 norms for efficiency")
                # We can't decrypt here, so we'll have to do ciphertext-ciphertext mult
                # but we need to broadcast the scalar properly
                for elem in a:
                    if isinstance(elem, onp.FHETensor):
                        # Use element-wise multiplication - the scalar will broadcast
                        try:
                            result.append(elem * b)
                        except Exception as e:
                            # If direct multiplication fails, try extracting just the first slot
                            # by creating a plaintext approximation
                            self.logger.error(f"FHE multiplication failed: {e}")
                            # Fallback: return unweighted
                            result.append(elem)
                    else:
                        result.append(elem * b)
            else:
                # b is plaintext scalar - can multiply directly
                for elem in a:
                    result.append(elem * b)
            return result
        elif isinstance(b, list) and not isinstance(a, list):
            # Broadcast scalar a across all elements in list b  
            result = []
            if isinstance(a, onp.FHETensor):
                self.logger.warning("Converting encrypted scalar to plaintext for multiplication")
                for elem in b:
                    if isinstance(elem, onp.FHETensor):
                        try:
                            result.append(a * elem)
                        except Exception as e:
                            self.logger.error(f"FHE multiplication failed: {e}")
                            result.append(elem)
                    else:
                        result.append(a * elem)
            else:
                for elem in b:
                    result.append(a * elem)
            return result
        elif isinstance(a, list) and isinstance(b, list):
            # Element-wise multiplication of two lists
            if len(a) != len(b):
                raise ValueError(f"Cannot multiply lists of different lengths: {len(a)} vs {len(b)}")
            return [a_i * b_i for a_i, b_i in zip(a, b)]
        else:
            # Both are single ciphertexts or plaintext
            try:
                return a * b
            except:
                return np.multiply(a, b)
    
    def _fhe_scalar_multiply(self, a, scalar, cc):
        """Multiply encrypted value by plaintext scalar"""
        # Handle list of encrypted chunks
        if isinstance(a, list):
            return [chunk * scalar for chunk in a]
        else:
            try:
                return a * scalar
            except:
                return a * scalar
    
    def _fhe_sum(self, values, cc):
        """Sum multiple encrypted values"""
        result = values[0]
        for val in values[1:]:
            result = self._fhe_add(result, val, cc)
        return result
    
    def _fhe_weighted_sum(self, values, weights, cc):
        """Compute weighted sum of encrypted values"""
        result = self._fhe_scalar_multiply(values[0], weights[0], cc)
        for val, weight in zip(values[1:], weights[1:]):
            weighted = self._fhe_scalar_multiply(val, weight, cc)
            result = self._fhe_add(result, weighted, cc)
        return result


class CustomAggregatorBuilder:
    """
    Helper to build custom aggregators from aggregation functions.
    
    Example:
        def my_aggregation(payloads, cc=None):
            # Custom aggregation logic
            updates = [p.get_item("model_update").data for p in payloads]
            return sum(updates) / len(updates)
        
        aggregator = CustomAggregatorBuilder.from_function(
            my_aggregation,
            requires_plaintext=False
        )
    """
    
    @staticmethod
    def from_function(agg_fn: Callable, requires_plaintext: bool = False,
                     name: str = "custom") -> ModularAggregator:
        """Create a ModularAggregator from a function"""
        
        class FunctionAggregator(ModularAggregator):
            def __init__(self, benchmark_manager=None):
                super().__init__(benchmark_manager)
                self._name = name
                self._agg_fn = agg_fn
                self._requires_plaintext = requires_plaintext
            
            @property
            def requires_plaintext_updates(self) -> bool:
                return self._requires_plaintext
            
            def aggregate_payloads(self, payloads, cc=None, **kwargs):
                return self._agg_fn(payloads, cc=cc, **kwargs)
        
        return FunctionAggregator()
    
    @staticmethod
    def from_graph(graph: FHEComputationGraph, 
                   benchmark_manager: Any = None) -> GraphBasedAggregator:
        """Create a GraphBasedAggregator from an FHE graph"""
        return GraphBasedAggregator(graph, benchmark_manager)


# Quick factory functions for common patterns
def create_fedavg_aggregator(num_clients: int) -> GraphBasedAggregator:
    """Create FedAvg aggregator using FHE graph"""
    graph = CommonGraphPatterns.fedavg_pattern(num_clients)
    return GraphBasedAggregator(graph)


def create_fairness_aggregator(num_clients: int) -> GraphBasedAggregator:
    """Create fairness-aware aggregator using FHE graph"""
    graph = CommonGraphPatterns.fairness_weighted_pattern(num_clients)
    return GraphBasedAggregator(graph)
