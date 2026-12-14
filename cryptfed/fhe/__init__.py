"""FHE managers: one class per scheme and key setting, behind one interface.

A manager owns the OpenFHE crypto context, encrypts and decrypts model
chunks, and (single-key mode) the key pair. The server picks the manager
class from fhe_manager_registry with CrypTFed(fhe_scheme=...).
"""

from typing import Any, Dict

from .ckks_manager import CKKSManager
from .bfv_manager import BFVManager
from .bgv_manager import BGVManager
from .threshold_bfv_manager import ThresholdBFVManager
from .threshold_bgv_manager import ThresholdBGVManager
from .threshold_ckks_manager import ThresholdCKKSManager

# Name accepted by CrypTFed(fhe_scheme=...) -> manager class
fhe_manager_registry: Dict[str, Any] = {
    # Single-Key Schemes
    "ckks": CKKSManager,
    "bfv": BFVManager,
    "bgv": BGVManager,
    # Threshold schemes: the secret key is shared among key-holding clients
    "threshold_bfv": ThresholdBFVManager,
    "threshold_bgv": ThresholdBGVManager,
    "threshold_ckks": ThresholdCKKSManager,
}
