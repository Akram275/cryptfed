from .base_fhe_manager import BaseFHEManager
from .integer_encoding import IntegerEncodingMixin
from typing import Any, List
import numpy as np
import time
from openfhe import *
import math
import logging

class ThresholdBGVManager(IntegerEncodingMixin, BaseFHEManager):
    def __init__(self, security_level: str = 'standard', benchmark_manager: Any = None, threshold: int = 1):
        super().__init__(security_level, benchmark_manager)
        self.cc = None
        self.joint_public_key = None
        # Use same quantization scale as single-key BGV for consistency
        # (reduced from 2^20 to 2^16 to avoid overflow issues)
        self.quantization_scale = float(2**16)
        self.threshold = threshold
        self.needs_sum_keys = False

    def generate_crypto_context(self) -> Any:
        params = CCParamsBGVRNS()
        params.SetMultiplicativeDepth(3)
        p = 17180557313  # A much larger prime
        params.SetPlaintextModulus(p)
        params.SetThresholdNumOfParties(self.threshold)
        self.cc = GenCryptoContext(params)
        self.slot_count = self.cc.GetRingDimension()
        self.cc.Enable(PKESchemeFeature.PKE)
        self.cc.Enable(PKESchemeFeature.KEYSWITCH)
        self.cc.Enable(PKESchemeFeature.LEVELEDSHE)
        self.cc.Enable(PKESchemeFeature.MULTIPARTY)
        logging.getLogger(__name__).info(f"Threshold BGV context generated. Slot count: {self.slot_count}, Plaintext Modulus: {p} ({np.round(math.log(p, 2))} bits)")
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
            plaintext = self.cc.MakePackedPlaintext(self._quantize(chunk))
            encrypted_chunks.append(self.cc.Encrypt(self.joint_public_key, plaintext))
        return encrypted_chunks

    def merge_decryption_shares(self, decryption_shares: List[Any]) -> np.ndarray:
        return self._decode(self.cc.MultipartyDecryptFusion(decryption_shares))

    def decrypt(self, ciphertext_chunks: List[Any], **kwargs) -> List[np.ndarray]:
        raise NotImplementedError("Single-party decryption is not supported in Threshold mode.")
