from .base_fhe_manager import BaseFHEManager
from typing import Any, List, Tuple
import numpy as np
import time
from openfhe import *
import openfhe_numpy as onp
import logging

class ThresholdCKKSManager(BaseFHEManager):
    def __init__(self, security_level: str = 'standard', benchmark_manager: Any = None, threshold: int = 3):
        super().__init__(security_level, benchmark_manager)
        self.cc = None
        self.joint_public_key = None
        self.quantization_scale = 1.0
        self.threshold = threshold
        # Joint EvalSum keys are generated, as single-key CKKS does.
        self.needs_sum_keys = True

    def generate_crypto_context(self) -> Any:
        params = CCParamsCKKSRNS()
        params.SetMultiplicativeDepth(2)  # Match regular CKKS parameters
        params.SetScalingModSize(50)
        params.SetRingDim(32768)
        self.cc = GenCryptoContext(params)
        self.slot_count = self.cc.GetRingDimension() // 2
        self.cc.Enable(PKESchemeFeature.PKE)
        self.cc.Enable(PKESchemeFeature.KEYSWITCH)
        self.cc.Enable(PKESchemeFeature.LEVELEDSHE)
        self.cc.Enable(PKESchemeFeature.ADVANCEDSHE)  # EvalSum, as in single-key CKKS
        self.cc.Enable(PKESchemeFeature.MULTIPARTY)
        logging.getLogger(__name__).info(f"Threshold CKKS context generated. Slot count: {self.slot_count}")
        return self.cc

    def generate_crypto_context_and_keys(self):
        raise NotImplementedError("Single-key generation is not supported in Threshold mode.")

    def set_joint_public_key(self, joint_public_key: Any):
        """Install the joint public key produced by ThresholdChannel.collaborative_keygen.

        The manager never sees any secret key share.
        """
        if not self.cc: raise RuntimeError("CryptoContext not generated.")
        self.joint_public_key = joint_public_key

    def encrypt(self, data_chunks: List[np.ndarray], client_id: str) -> List[Any]:
        if not self.joint_public_key: raise RuntimeError("Joint public key not generated.")
        encrypted_chunks = []
        for chunk in data_chunks:
            encrypted_tensor = onp.array(
                cc=self.cc, data=chunk, public_key=self.joint_public_key, fhe_type="C"
            )
            encrypted_chunks.append(encrypted_tensor)
        return encrypted_chunks

    def merge_decryption_shares(self, decryption_shares: List[Any]) -> np.ndarray:
        final_plaintext = self.cc.MultipartyDecryptFusion(decryption_shares)
        final_plaintext.SetLength(self.slot_count)
        return np.array(final_plaintext.GetRealPackedValue(), dtype=np.float64)

    def decrypt(self, ciphertext_chunks: List[Any], length: int = 0) -> np.ndarray:
        raise NotImplementedError("Single-party decryption is not supported in Threshold mode.")
