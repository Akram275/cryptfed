"""
FHE Operation Graph: Validates and analyzes FHE computations.

This module provides tools to:
1. Define aggregation logic as computation graphs
2. Validate FHE operations (reject unsupported ops like max, min, division)
3. Estimate multiplicative depth for parameter selection
"""

from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Union
from dataclasses import dataclass, field
from enum import Enum
import numpy as np


class FHEOperation(Enum):
    """Supported FHE operations"""
    # Arithmetic operations (supported)
    ADD = "add"
    SUBTRACT = "subtract"
    MULTIPLY = "multiply"
    SCALAR_MULTIPLY = "scalar_multiply"
    
    # Aggregation operations (supported)
    SUM = "sum"
    WEIGHTED_SUM = "weighted_sum"
    
    # Unsupported operations (will be rejected)
    DIVIDE = "divide"
    MAX = "max"
    MIN = "min"
    COMPARISON = "comparison"
    MODULO = "modulo"
    EXPONENT = "exponent"
    LOGARITHM = "logarithm"
    SQRT = "sqrt"
    
    # Control flow
    CONDITIONAL = "conditional"


class OperationDepth:
    """Multiplicative depth (levels consumed) of FHE operations.

    Depends on the scheme: in CKKS a product with a plaintext scalar is
    followed by a rescale and consumes a level, while in BFV/BGV it does not
    add multiplicative depth. A product with a variable (a ciphertext, or a
    value the graph cannot know is plaintext) is counted as a ciphertext
    product, i.e. one level in every scheme.
    """
    DEPTHS = {
        FHEOperation.ADD: 0,
        FHEOperation.SUBTRACT: 0,
        FHEOperation.SUM: 0,
        FHEOperation.MULTIPLY: 1,  # Ciphertext-ciphertext multiplication
    }

    @staticmethod
    def constant_product_depth(scheme: str) -> int:
        return 1 if "ckks" in scheme.lower() else 0

    @staticmethod
    def get_depth(operation: FHEOperation, inputs: Optional[List[Any]] = None, metadata: Optional[Dict] = None,
                  scheme: str = "ckks") -> int:
        """Levels consumed by one node, on top of the deepest input."""
        inputs = inputs or []
        if operation == FHEOperation.SCALAR_MULTIPLY:
            factor = inputs[1] if len(inputs) > 1 else None
            return 1 if isinstance(factor, str) else OperationDepth.constant_product_depth(scheme)
        if operation == FHEOperation.WEIGHTED_SUM:
            num_vars = (metadata or {}).get("num_vars", len(inputs) // 2)
            weights = inputs[num_vars:]
            if any(isinstance(w, str) for w in weights):
                return 1
            return OperationDepth.constant_product_depth(scheme)
        return OperationDepth.DEPTHS.get(operation, 0)


@dataclass
class FHEOperationNode:
    """
    A node in the FHE computation graph.
    
    Attributes:
        operation: The FHE operation type
        inputs: Input node names or constants
        output_name: Name of the output variable
        metadata: Additional information
    """
    operation: FHEOperation
    inputs: List[Union[str, float, int]]
    output_name: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    depth: int = 0
    
    def __repr__(self):
        return f"FHENode({self.output_name} = {self.operation.value}({self.inputs}))"


class FHEComputationGraph:
    """
    Represents a computation graph for FHE operations.
    
    This graph can be validated and analyzed before execution.
    """
    
    # Operations that are supported in FHE
    SUPPORTED_OPS = {
        FHEOperation.ADD,
        FHEOperation.SUBTRACT,
        FHEOperation.MULTIPLY,
        FHEOperation.SCALAR_MULTIPLY,
        FHEOperation.SUM,
        FHEOperation.WEIGHTED_SUM,
    }
    
    # Operations that are NOT supported in FHE
    UNSUPPORTED_OPS = {
        FHEOperation.DIVIDE,
        FHEOperation.MAX,
        FHEOperation.MIN,
        FHEOperation.COMPARISON,
        FHEOperation.MODULO,
        FHEOperation.EXPONENT,
        FHEOperation.LOGARITHM,
        FHEOperation.SQRT,
        FHEOperation.CONDITIONAL,
    }
    
    def __init__(self, name: str = "aggregation", inputs: Optional[Iterable[str]] = None):
        """
        Args:
            name: Graph name.
            inputs: Names of the variables supplied to the graph. When given,
                validate() reports any other name a node consumes before it is
                produced (a typo, for instance). Without it, every consumed
                name that no node produces is taken to be an input, and
                missing variables are only caught by validate_against().
        """
        self.name = name
        self.nodes: List[FHEOperationNode] = []
        self.declared_inputs: Optional[Set[str]] = set(inputs) if inputs is not None else None
        self.output_names: Set[str] = set()
        self._validated = False
        self._max_depth = 0

    @property
    def input_names(self) -> Set[str]:
        """Variables the graph reads but does not compute."""
        if self.declared_inputs is not None:
            return set(self.declared_inputs)
        produced = {node.output_name for node in self.nodes}
        return {inp for node in self.nodes for inp in node.inputs
                if isinstance(inp, str) and inp not in produced}
    
    def add_operation(self, operation: FHEOperation, inputs: List[Union[str, float, int]], 
                     output_name: str, metadata: Optional[Dict] = None) -> 'FHEComputationGraph':
        """Add an operation node to the graph"""
        node = FHEOperationNode(
            operation=operation,
            inputs=inputs,
            output_name=output_name,
            metadata=metadata or {}
        )
        self.nodes.append(node)
        self.output_names.add(output_name)
        self._validated = False  # Invalidate previous validation
        return self
    
    def validate(self) -> tuple[bool, List[str]]:
        """
        Validate the computation graph.
        
        Returns:
            (is_valid, error_messages)
        """
        errors = []
        
        # Check for unsupported operations
        for node in self.nodes:
            if node.operation in self.UNSUPPORTED_OPS:
                errors.append(
                    f"Operation '{node.operation.value}' at node '{node.output_name}' "
                    f"is not supported in FHE. Supported operations: "
                    f"{[op.value for op in self.SUPPORTED_OPS]}"
                )
        
        # Check for duplicate outputs
        seen_outputs = set()
        for node in self.nodes:
            if node.output_name in seen_outputs:
                errors.append(f"Variable '{node.output_name}' is produced by more than one node")
            seen_outputs.add(node.output_name)

        # Check for undefined inputs. Before, every string input was recorded
        # as a graph input, so this check could never fail.
        if self.declared_inputs is not None:
            defined_vars = self.declared_inputs | seen_outputs
            for node in self.nodes:
                for inp in node.inputs:
                    if isinstance(inp, str) and inp not in defined_vars:
                        errors.append(
                            f"Node '{node.output_name}' references undefined variable '{inp}'"
                        )
        
        # Check for cycles (simplified check)
        if self._has_cycle():
            errors.append("Computation graph contains a cycle (circular dependencies)")
        
        self._validated = len(errors) == 0
        return self._validated, errors
    
    def validate_against(self, available: Iterable[str]) -> tuple[bool, List[str]]:
        """Check that the variables a run provides cover the graph's inputs."""
        available = set(available)
        missing = sorted(self.input_names - available)
        if not missing:
            return True, []
        return False, [f"Graph '{self.name}' needs variables {missing}, which are not provided. "
                       f"Available: {sorted(available)}"]

    def _has_cycle(self) -> bool:
        """Simple cycle detection using topological sort approach"""
        # Build dependency graph
        dependencies = {}
        for node in self.nodes:
            deps = [inp for inp in node.inputs if isinstance(inp, str)]
            dependencies[node.output_name] = deps
        
        # Attempt topological sort
        visited = set()
        rec_stack = set()
        
        def visit(var):
            if var in rec_stack:
                return True  # Cycle detected
            if var in visited:
                return False
            
            visited.add(var)
            rec_stack.add(var)
            
            for dep in dependencies.get(var, []):
                if visit(dep):
                    return True
            
            rec_stack.remove(var)
            return False
        
        for var in dependencies:
            if visit(var):
                return True
        
        return False
    
    def estimate_depth(self, scheme: str = "ckks") -> int:
        """
        Estimate the maximum multiplicative depth of the computation.

        Args:
            scheme: FHE scheme name ("ckks", "bfv", "threshold_bgv", ...).
                Defaults to CKKS, the conservative choice.

        Returns:
            Maximum multiplicative depth
        """
        if not self._validated:
            valid, errors = self.validate()
            if not valid:
                raise ValueError(f"Cannot estimate depth of invalid graph: {errors}")
        
        # Compute depth for each node
        var_depths = {inp: 0 for inp in self.input_names}
        
        # Process nodes in topological order
        sorted_nodes = self._topological_sort()
        
        for node in sorted_nodes:
            # Compute depth based on inputs
            input_depths = []
            for inp in node.inputs:
                if isinstance(inp, str):
                    input_depths.append(var_depths.get(inp, 0))
                else:
                    input_depths.append(0)  # Constant
            
            max_input_depth = max(input_depths) if input_depths else 0
            node.depth = max_input_depth + OperationDepth.get_depth(node.operation, node.inputs, node.metadata, scheme)
            var_depths[node.output_name] = node.depth
        
        self._max_depth = max(var_depths.values()) if var_depths else 0
        return self._max_depth
    
    def _topological_sort(self) -> List[FHEOperationNode]:
        """Sort nodes in topological order (dependencies first)"""
        # Node map for quick access
        node_map = {node.output_name: node for node in self.nodes}
        
        # Build dependency graph: name -> list of nodes that depend on it
        dependents = {name: [] for name in node_map}
        # In-degree: node_name -> number of inputs that are outputs of other nodes
        in_degree = {name: 0 for name in node_map}
        
        for name, node in node_map.items():
            for inp in node.inputs:
                if isinstance(inp, str) and inp in node_map:
                    dependents[inp].append(name)
                    in_degree[name] += 1
        
        # Queue nodes with 0 in-degree (no internal dependencies)
        queue = [name for name, degree in in_degree.items() if degree == 0]
        sorted_nodes = []
        
        while queue:
            # We want deterministic sort for reproducibility
            queue.sort()
            name = queue.pop(0)
            sorted_nodes.append(node_map[name])
            
            for dependent_name in dependents[name]:
                in_degree[dependent_name] -= 1
                if in_degree[dependent_name] == 0:
                    queue.append(dependent_name)
                    
        if len(sorted_nodes) != len(self.nodes):
            # This should have been caught by cycle detection, but just in case
            raise ValueError("Topological sort failed: cycle detected or missing nodes")
            
        return sorted_nodes
    
    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of the computation graph"""
        valid, errors = self.validate()
        
        summary = {
            "name": self.name,
            "num_nodes": len(self.nodes),
            "num_inputs": len(self.input_names),
            "num_outputs": len(self.output_names),
            "is_valid": valid,
            "errors": errors,
            "max_depth": None
        }
        
        if valid:
            summary["max_depth"] = self.estimate_depth()
            summary["max_depth_bfv_bgv"] = self.estimate_depth("bfv")
        
        return summary
    
    def __repr__(self):
        status = "valid" if self._validated else "unvalidated"
        return f"FHEGraph('{self.name}', {len(self.nodes)} nodes, {status})"


class FHEGraphBuilder:
    """
    Helper class to build FHE computation graphs with a fluent API.
    
    Example:
        builder = FHEGraphBuilder("weighted_aggregation")
        builder.weighted_sum(["update_1", "update_2"], [0.5, 0.5], "aggregated")
        builder.scalar_multiply("aggregated", 0.1, "final")
        graph = builder.build()
    """
    
    def __init__(self, name: str = "aggregation", inputs: Optional[Iterable[str]] = None):
        self.graph = FHEComputationGraph(name, inputs)
    
    def add(self, var1: str, var2: str, output: str) -> 'FHEGraphBuilder':
        """Add two encrypted variables"""
        self.graph.add_operation(FHEOperation.ADD, [var1, var2], output)
        return self
    
    def subtract(self, var1: str, var2: str, output: str) -> 'FHEGraphBuilder':
        """Subtract two encrypted variables"""
        self.graph.add_operation(FHEOperation.SUBTRACT, [var1, var2], output)
        return self
    
    def multiply(self, var1: str, var2: str, output: str) -> 'FHEGraphBuilder':
        """Multiply two encrypted variables (increases depth)"""
        self.graph.add_operation(FHEOperation.MULTIPLY, [var1, var2], output)
        return self
    
    def scalar_multiply(self, var: str, scalar: Union[float, int], output: str) -> 'FHEGraphBuilder':
        """Multiply encrypted variable by plaintext scalar"""
        self.graph.add_operation(FHEOperation.SCALAR_MULTIPLY, [var, scalar], output)
        return self
    
    def sum(self, variables: List[str], output: str) -> 'FHEGraphBuilder':
        """Sum multiple encrypted variables"""
        self.graph.add_operation(FHEOperation.SUM, variables, output)
        return self
    
    def weighted_sum(self, variables: List[str], weights: List[float], output: str) -> 'FHEGraphBuilder':
        """Compute weighted sum of encrypted variables"""
        self.graph.add_operation(
            FHEOperation.WEIGHTED_SUM, 
            variables + weights, 
            output,
            metadata={"num_vars": len(variables), "num_weights": len(weights)}
        )
        return self
    
    def build(self) -> FHEComputationGraph:
        """Build and return the computation graph"""
        return self.graph


# Predefined common patterns
class CommonGraphPatterns:
    """Common FHE computation patterns"""
    
    @staticmethod
    def fedavg_pattern(num_clients: int) -> FHEComputationGraph:
        """
        Standard FedAvg pattern: weighted average of client updates.

        Inputs: update_i and norm_weight_i = weight_i / sum_j weight_j
        (provided by GraphBasedAggregator). Using the raw weight_i, as before,
        returned sum_i n_i x_i instead of the average.
        Output: aggregated_update
        """
        update_vars = [f"update_{i}" for i in range(num_clients)]
        weights = [f"norm_weight_{i}" for i in range(num_clients)]
        builder = FHEGraphBuilder("fedavg", inputs=update_vars + weights)
        builder.weighted_sum(update_vars, weights, "aggregated_update")
        return builder.build()

    @staticmethod
    def fairness_weighted_pattern(num_clients: int) -> FHEComputationGraph:
        """
        Fairness-aware aggregation: average of the updates weighted by each
        client's fairness score.

        Inputs: update_i and norm_fairness_i = fairness_i / sum_j fairness_j,
        available when clients send a plaintext 'fairness' payload item
        (normalising an encrypted score would need a division).
        Output: aggregated_update
        """
        update_vars = [f"update_{i}" for i in range(num_clients)]
        weight_vars = [f"norm_fairness_{i}" for i in range(num_clients)]
        builder = FHEGraphBuilder("fairness_weighted", inputs=update_vars + weight_vars)
        builder.weighted_sum(update_vars, weight_vars, "aggregated_update")
        return builder.build()
