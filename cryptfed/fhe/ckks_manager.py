from .base_fhe_manager import BaseFHEManager
from .ckks_params import CKKSParameters
from typing import Any, List
import numpy as np
import time
from openfhe import *
import openfhe_numpy as onp

class CKKSManager(CKKSParameters, BaseFHEManager):
    def __init__(self, security_level: str = 'standard', benchmark_manager: Any = None):
        super().__init__(security_level, benchmark_manager)
        self.cc = None
        self.keys = None
        self.quantization_scale = 1.0
        self._init_ckks_params()

    def generate_crypto_context_and_keys(self) -> None:
        start_time = time.time()
        self.cc = GenCryptoContext(self._ckks_params())
        self.cc.Enable(PKESchemeFeature.PKE)
        self.cc.Enable(PKESchemeFeature.KEYSWITCH)
        self.cc.Enable(PKESchemeFeature.LEVELEDSHE)
        self.cc.Enable(PKESchemeFeature.ADVANCEDSHE)  # Required for EvalSumKeyGen
        self.keys = self.cc.KeyGen()
        self.cc.EvalMultKeyGen(self.keys.secretKey)
        
        # Generate automorphism keys for rotation and sum operations
        self.cc.EvalSumKeyGen(self.keys.secretKey)
        
        self._public_context = {"cc": self.cc, "pk": self.keys.publicKey}
        self._secret_key = self.keys.secretKey
        self.slot_count = self.cc.GetRingDimension() // 2
        duration = time.time() - start_time
        if self.benchmark_manager: self.benchmark_manager.log_event('FHE Setup (CKKS)', 'Setup Time', duration)
        print(f"CKKS context generated. Slot count: {self.slot_count}")

    def encrypt(self, data_chunks: List[np.ndarray], client_id: str) -> List[onp.array]:
        """Encrypts each chunk of the model into a separate ciphertext."""
        encrypted_chunks = []
        for chunk in data_chunks:
            encrypted_tensor = onp.array(
                cc=self.cc, data=chunk, public_key=self._public_context["pk"], fhe_type="C"
            )
            encrypted_chunks.append(encrypted_tensor)
        return encrypted_chunks

    def decrypt(self, ciphertext_chunks: List[onp.array], **kwargs) -> List[np.ndarray]:
        """
        Decrypts each ciphertext chunk and returns a list of padded numpy arrays.
        The server is responsible for concatenation and trimming.
        """
        self._require_secret_key()
        decrypted_chunks = []
        for chunk in ciphertext_chunks:
            if isinstance(chunk, onp.FHETensor):
                # The high-level API handles unpacking and returns a padded numpy array
                decrypted_chunks.append(chunk.decrypt(self._secret_key, unpack_type="original"))
            else:
                # Raw ciphertexts (e.g. produced by a compiled aggregation) hold
                # the chunk in slot order.
                decrypted_chunks.append(self.decrypt_raw(chunk))
        return decrypted_chunks

    def decrypt_raw(self, ciphertext: Any) -> np.ndarray:
        """Decrypt a raw OpenFHE ciphertext (e.g. a homomorphically computed scalar)."""
        self._require_secret_key()
        plaintext = self.cc.Decrypt(self._secret_key, ciphertext)
        plaintext.SetLength(self.slot_count)
        return np.array(plaintext.GetRealPackedValue(), dtype=np.float64)
