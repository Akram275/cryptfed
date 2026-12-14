"""Interface and shared helpers (chunking, key separation) of the FHE managers."""

import copy
from abc import ABC, abstractmethod
from typing import List, Any
import numpy as np


class BaseFHEManager(ABC):
    """Abstract base class for all FHE managers.

    Subclasses build the crypto context and encrypt/decrypt lists of
    chunks. The helpers here fix the chunk layout shared by every party and
    keep the secret key out of the server's copy (public_view).
    """

    def __init__(self, security_level: str = 'standard', benchmark_manager: Any = None):
        self.benchmark_manager = benchmark_manager
        # OpenFHE objects (no type information): the public context dict
        # and the secret key, which public_view() leaves out.
        self._public_context: Any = None
        self._secret_key: Any = None
        self.security_level = security_level
        self.slot_count = 0  # set by the subclass once the context exists

    @abstractmethod
    def generate_crypto_context_and_keys(self) -> None:
        """Create the crypto context and, in single-key mode, the key pair."""

    @abstractmethod
    def encrypt(self, data_chunks: List[np.ndarray], client_id: str) -> List[Any]:
        """Encrypts a list of numpy array chunks into a list of ciphertexts."""
        pass

    @abstractmethod
    def decrypt(self, ciphertext_chunks: List[Any], **kwargs: Any) -> List[np.ndarray]:
        """Decrypts each ciphertext into a padded chunk (the caller joins them).

        Threshold managers raise, since no single party holds the key.
        """

    def encrypt_scalar(self, value: float, client_id: str) -> List[Any]:
        """Encrypt one number so that it acts on every slot of a vector.

        openfhe-numpy replicates a length-1 CKKS tensor in every slot; the
        integer managers override this to replicate the value explicitly.
        """
        return self.encrypt([np.array([float(value)])], client_id)

    # --- Chunking -----------------------------------------------------------
    # A model vector is split into fixed-size chunks of `chunk_size` values,
    # one ciphertext per chunk, and the last chunk is zero-padded. Every party
    # (clients, server, decryptors) uses these two helpers, so the layout of a
    # vector never depends on who encrypted it. Zero padding (rather than the
    # tiling openfhe-numpy applies to short vectors) also keeps slot-wise sums
    # such as squared distances exact.

    @property
    def chunk_size(self) -> int:
        """Number of values packed in one ciphertext (all usable slots)."""
        if not self.slot_count:
            raise ValueError("FHE Manager slot_count is not set.")
        return self.slot_count

    def split_vector(self, vector: np.ndarray) -> List[np.ndarray]:
        """Split a flat vector into zero-padded chunks of exactly `chunk_size` values."""
        vector = np.asarray(vector, dtype=np.float64).ravel()
        size = self.chunk_size
        num_chunks = max(1, int(np.ceil(len(vector) / size)))
        padded = np.zeros(num_chunks * size, dtype=np.float64)
        padded[: len(vector)] = vector
        return [padded[i * size : (i + 1) * size] for i in range(num_chunks)]

    def join_chunks(self, chunks: List[Any], length: int) -> np.ndarray:
        """Inverse of split_vector: concatenate decrypted chunks and drop the padding."""
        size = self.chunk_size
        flat = np.concatenate([np.ravel(np.asarray(c, dtype=np.float64))[:size] for c in chunks])
        if len(flat) < length:
            raise ValueError(f"Decrypted {len(flat)} values but the model has {length}.")
        return flat[:length]

    # --- Key separation -----------------------------------------------------

    @property
    def has_secret_key(self) -> bool:
        """True if this copy of the manager can decrypt."""
        return self._secret_key is not None

    def public_view(self) -> 'BaseFHEManager':
        """A copy sharing the crypto context and public key but no secret key.

        This is what the server holds in single-key mode: it can encrypt and
        evaluate, but every decryption has to go through a key-holding client.
        """
        view = copy.copy(self)
        view._secret_key = None
        if hasattr(view, 'keys'):
            view.keys = None
        return view

    def _require_secret_key(self):
        if self._secret_key is None:
            raise PermissionError(f"{type(self).__name__} holds no secret key: only key-holding clients can decrypt.")

    def get_public_context(self) -> dict:
        """Return what clients need to encrypt: the crypto context and public key."""
        if not self._public_context:
            raise ValueError("Cryptographic context has not been generated yet.")
        return self._public_context
