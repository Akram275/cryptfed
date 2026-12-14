"""Built-in aggregation rules and the name -> class registry.

CrypTFed(aggregator_name=...) looks names up in aggregator_registry. The
plaintext rules (median, Krum, FLAME, ...) need every client update in the
clear: under FHE they run only with allow_individual_decryption=True. The
secure rules aggregate ciphertexts. Rules written with
cryptfed.compiler.aggregation are not listed here: they are passed as
custom_aggregation and compiled by CompiledAggregator.
"""

from typing import Any, Dict

import warnings

# Plaintext aggregators (always available)
from .fed_trimmed_mean import FedTrimmedMean
from .plaintext_fedavg import PlaintextFedAvg
from .fed_median import FedMedian
from .krum import Krum
from .multi_krum import MultiKrum
from .fed_prox import FedProx
from .flame_byzantine import FlameByzantine
from .fools_gold import FoolsGold

# FHE aggregators need openfhe and openfhe_numpy
FHE_AVAILABLE = True
try:
    from .fedavg import FedAvg
    from .fed_avg_momentum import FedAvgMomentum
    from .secure_krum import SecureKrum
except ImportError as e:
    warnings.warn(
        f"FHE aggregators are not available ({e}); only plaintext federated "
        "learning will work. Install openfhe and openfhe-numpy.",
        stacklevel=2,
    )
    FedAvg = None  # type: ignore[assignment,misc]
    FedAvgMomentum = None  # type: ignore[assignment,misc]
    SecureKrum = None  # type: ignore[assignment,misc]
    FHE_AVAILABLE = False

# Name accepted by CrypTFed(aggregator_name=...) -> aggregator class
aggregator_registry: Dict[str, Any] = {
    # Plaintext aggregators
    "plaintext_fedavg": PlaintextFedAvg,
    "trimmed_mean": FedTrimmedMean,
    "median": FedMedian,
    "krum": Krum,
    "multi_krum": MultiKrum,
    "flame": FlameByzantine,
    "fools_gold": FoolsGold,
    "fed_prox": FedProx,
}

# Aggregators that work on ciphertexts
if FHE_AVAILABLE:
    aggregator_registry.update(
        {
            # Weighted FedAvg, compiled for the scheme (the scheme-specific names
            # are kept for compatibility).
            "fedavg": FedAvg,
            "ckks_fedavg": FedAvg,
            "integer_fedavg": FedAvg,
            "fedavgm": FedAvgMomentum,
            "secure_krum": SecureKrum,
        }
    )
