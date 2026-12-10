from .ckks_manager import CKKSManager
from .bfv_manager import BFVManager
from .bgv_manager import BGVManager
from .threshold_bfv_manager import ThresholdBFVManager
from .threshold_bgv_manager import ThresholdBGVManager
from .threshold_ckks_manager import ThresholdCKKSManager

# The FHE Manager Registry
fhe_manager_registry = {
    # Single-Key Schemes
    "ckks": CKKSManager,
    "bfv": BFVManager,
    "bgv": BGVManager,

    # Threshold (Multi-Key) Schemes
    "threshold_bfv": ThresholdBFVManager,
    "threshold_bgv": ThresholdBGVManager,
    "threshold_ckks": ThresholdCKKSManager,
}
