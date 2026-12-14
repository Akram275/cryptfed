"""Fixed-point encoding and context parameters shared by the exact schemes
(BFV/BGV, single-key and threshold)."""

import logging
import math
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from openfhe import CCParamsBFVRNS, CCParamsBGVRNS, GenCryptoContext, PKESchemeFeature


class IntegerEncodingMixin:
    """Quantize real vectors to integers mod p and decode them back.

    A value x is encoded as round(x * quantization_scale), centred in
    (-p/2, p/2]. Managers using this mixin set `SCHEME` ('bfv' or 'bgv') and
    call _init_integer_params() in their constructor.

    Compiled aggregations (the built-in FedAvg included) size p for their
    own outputs and set `value_bound`: encryption rejects larger values, so
    no result can wrap around mod p. Without a compiled aggregation (a
    user-defined aggregator) the default context accepts |x| up to
    max_abs_value, which leaves room for weighted sums with integer weights
    totalling at most MAX_TOTAL_WEIGHT.
    """

    SCHEME = 'bfv'
    IS_THRESHOLD = False
    MAX_TOTAL_WEIGHT = 2**11

    # Provided by BaseFHEManager or by the concrete manager.
    cc: Any
    slot_count: int
    threshold: int
    benchmark_manager: Any
    _public_context: Any
    _secret_key: Any
    _require_secret_key: Callable[[], None]
    DEFAULT_PLAINTEXT_MODULUS = 17180557313  # 34 bits, = 1 mod 2^17
    DEFAULT_SCALE_BITS = 16

    # ------------------------------------------------------------ parameters
    def _init_integer_params(self, mult_depth: int):
        self.mult_depth = mult_depth
        self.plaintext_modulus = self.DEFAULT_PLAINTEXT_MODULUS
        self.quantization_scale = float(2**self.DEFAULT_SCALE_BITS)
        self.value_bound: Optional[float] = None
        self.needs_sum_keys = False
        self._ring_cache: Dict[Any, int] = {}

    def configure_integer(
        self,
        mult_depth: int,
        plaintext_bits: Optional[int] = None,
        scale_bits: Optional[int] = None,
        value_bound: Optional[float] = None,
        sum_keys: bool = False,
    ):
        """Size the context for a compiled aggregation (before key generation).

        plaintext_bits: size of the plaintext modulus (a prime = 1 mod 2^17).
        scale_bits: inputs are quantized to multiples of 2^-scale_bits.
        value_bound: encryption rejects values with a larger magnitude.
        sum_keys: generate the rotation keys used by slot sums.
        """
        if getattr(self, 'cc', None) is not None:
            raise RuntimeError("The context already exists: configure it before key generation.")
        if mult_depth < 1:
            raise ValueError("mult_depth must be at least 1.")
        from ..compiler.integer import plaintext_prime

        self.mult_depth = int(mult_depth)
        if plaintext_bits is not None:
            self.plaintext_modulus = plaintext_prime(int(plaintext_bits))
        if scale_bits is not None:
            self.quantization_scale = float(2 ** int(scale_bits))
        self.value_bound = value_bound
        self.needs_sum_keys = bool(sum_keys)
        self._ring_cache = {}

    @property
    def scale_bits(self) -> int:
        """Fixed-point precision: values are quantized to multiples of 2^-scale_bits."""
        return int(round(math.log2(self.quantization_scale)))

    @property
    def plaintext_bits(self) -> int:
        """Bit length of the plaintext modulus p."""
        return self.plaintext_modulus.bit_length()

    def _integer_params(self, mult_depth: Optional[int] = None, plaintext_modulus: Optional[int] = None):
        params = CCParamsBGVRNS() if self.SCHEME == 'bgv' else CCParamsBFVRNS()
        params.SetMultiplicativeDepth(self.mult_depth if mult_depth is None else mult_depth)
        params.SetPlaintextModulus(plaintext_modulus or self.plaintext_modulus)
        if self.IS_THRESHOLD:
            params.SetThresholdNumOfParties(self.threshold)
        return params

    def ring_dim_for(self, depth: int, plaintext_bits: int) -> int:
        """Ring dimension OpenFHE picks for this depth and plaintext modulus size."""
        from ..compiler.integer import plaintext_prime

        key = (max(1, int(depth)), int(plaintext_bits))
        if key not in self._ring_cache:
            params = self._integer_params(key[0], plaintext_prime(key[1]))
            try:
                self._ring_cache[key] = GenCryptoContext(params).GetRingDimension()
            except RuntimeError as e:
                raise ValueError(
                    f"OpenFHE has no {self.SCHEME.upper()} parameters for depth {key[0]} and a "
                    f"{key[1]}-bit plaintext modulus: {str(e).split(':')[-1].strip()}"
                ) from e
        return self._ring_cache[key]

    def verify_noise(
        self, plan: Any, depth: int, plaintext_bits: int, value_bound: float, chunks: int = 1, margin_bits: int = 4
    ) -> bool:
        """Run a compiled integer plan once in a throwaway context with this
        manager's parameters (depth, plaintext modulus, threshold settings) and
        its own key, and check that it decrypts exactly with margin_bits of noise
        to spare (see cryptfed.compiler.integer.check_noise). Single-key, so it
        also works before the session's (threshold) keys exist."""
        from ..compiler.integer import check_noise, plaintext_prime

        try:
            cc = GenCryptoContext(self._integer_params(int(depth), plaintext_prime(int(plaintext_bits))))
        except RuntimeError:
            return False
        for feature in (PKESchemeFeature.PKE, PKESchemeFeature.KEYSWITCH, PKESchemeFeature.LEVELEDSHE):
            cc.Enable(feature)
        needs_sums = any(op[0] == 'sum' for op in plan.ops)
        if needs_sums:
            cc.Enable(PKESchemeFeature.ADVANCEDSHE)
        public_key, decrypt = self._test_keys(cc, needs_sums)
        return check_noise(plan, cc, public_key, decrypt, value_bound, chunks=chunks, margin_bits=margin_bits)

    def _test_keys(self, cc: Any, sum_keys: bool):
        """Throwaway keys of the session's kind: (public key, decrypt function)."""
        keys = cc.KeyGen()
        cc.EvalMultKeyGen(keys.secretKey)
        if sum_keys:
            cc.EvalSumKeyGen(keys.secretKey)
        return keys.publicKey, lambda ct: cc.Decrypt(keys.secretKey, ct)

    def _make_context(self):
        self.cc = GenCryptoContext(self._integer_params())
        self.slot_count = self.cc.GetRingDimension()
        self.cc.Enable(PKESchemeFeature.PKE)
        self.cc.Enable(PKESchemeFeature.KEYSWITCH)
        self.cc.Enable(PKESchemeFeature.LEVELEDSHE)
        if self.needs_sum_keys:
            self.cc.Enable(PKESchemeFeature.ADVANCEDSHE)
        if self.IS_THRESHOLD:
            self.cc.Enable(PKESchemeFeature.MULTIPARTY)
        p = self.cc.GetPlaintextModulus()
        logging.getLogger(__name__).info(
            f"{'Threshold ' if self.IS_THRESHOLD else ''}{self.SCHEME.upper()} context generated. "
            f"Slot count: {self.slot_count}, depth {self.mult_depth}, plaintext modulus {p} "
            f"({p.bit_length()} bits)"
        )
        return self.cc

    # ------------------------------------------------------------ encoding
    @property
    def max_abs_value(self) -> float:
        """Largest |x| that encryption accepts."""
        if self.value_bound is not None:
            return self.value_bound
        p = self.cc.GetPlaintextModulus()
        return (p // 2) / (self.quantization_scale * self.MAX_TOTAL_WEIGHT)

    def _quantize(self, chunk: np.ndarray) -> List[int]:
        chunk = np.asarray(chunk, dtype=np.float64)
        largest = float(np.max(np.abs(chunk))) if chunk.size else 0.0
        if not np.isfinite(largest) or largest > self.max_abs_value:
            if self.value_bound is not None:
                hint = (
                    "the compiled aggregation was sized for this bound: raise it with "
                    "@aggregation(value_bound=...), or aggregator_args={'value_bound': ...} for "
                    "the built-in FedAvg, or clip the values"
                )
            else:
                hint = (
                    f"plaintext modulus {self.cc.GetPlaintextModulus()}, scale "
                    f"{self.quantization_scale:g}: a weighted sum could wrap around mod p"
                )
            raise ValueError(
                f"Value {largest:.4g} is outside the exact range +-{self.max_abs_value:.4g} "
                f"of {type(self).__name__} ({hint})."
            )
        quantized = (chunk * self.quantization_scale).round().astype(np.int64).tolist()
        if len(quantized) < self.slot_count:
            quantized.extend([0] * (self.slot_count - len(quantized)))
        return quantized

    def _decode(self, plaintext: Any) -> np.ndarray:
        plaintext.SetLength(self.slot_count)
        int_vector = np.array(plaintext.GetPackedValue(), dtype=np.int64)
        p = self.cc.GetPlaintextModulus()
        int_vector[int_vector > p // 2] -= p
        return int_vector.astype(np.float64) / self.quantization_scale

    def _encryption_key(self):
        return self._public_context["pk"]

    def encrypt(self, data_chunks: List[np.ndarray], client_id: str) -> List[Any]:
        """Quantize each chunk to integers mod p and encrypt it under the public key."""
        key = self._encryption_key()
        return [self.cc.Encrypt(key, self.cc.MakePackedPlaintext(self._quantize(chunk))) for chunk in data_chunks]

    def encrypt_scalar(self, value: float, client_id: str) -> List[Any]:
        """Encrypt a scalar in every slot, so it multiplies a whole vector slot-wise."""
        return self.encrypt([np.full(self.slot_count, float(value))], client_id)

    def decrypt_raw(self, ciphertext: Any) -> np.ndarray:
        """Decrypt a raw ciphertext (e.g. a homomorphically computed scalar)."""
        self._require_secret_key()
        return self._decode(self.cc.Decrypt(self._secret_key, getattr(ciphertext, 'data', ciphertext)))

    def decrypt(self, ciphertext_chunks: List[Any], **kwargs) -> List[np.ndarray]:
        """Decrypt each chunk; returns padded arrays (the caller trims them)."""
        return [self.decrypt_raw(chunk) for chunk in ciphertext_chunks]


class SingleKeyIntegerManager(IntegerEncodingMixin):
    """Key generation for single-key BFV/BGV."""

    def generate_crypto_context_and_keys(self) -> None:
        """Build the context and the key pair (plus EvalSum keys if a rule needs them)."""
        start = time.time()
        self._make_context()
        keys = self.cc.KeyGen()
        self.cc.EvalMultKeyGen(keys.secretKey)
        if self.needs_sum_keys:
            self.cc.EvalSumKeyGen(keys.secretKey)
        self._public_context = {"pk": keys.publicKey}
        self._secret_key = keys.secretKey
        if self.benchmark_manager:
            self.benchmark_manager.log_event(f'FHE Setup ({self.SCHEME.upper()})', 'Setup Time', time.time() - start)


class ThresholdIntegerManager(IntegerEncodingMixin):
    """Context and joint-key handling for threshold BFV/BGV (keys come from the
    ThresholdChannel; the manager never sees a secret share)."""

    IS_THRESHOLD = True

    def generate_crypto_context(self) -> Any:
        """Build the context; the joint keys come from ThresholdChannel."""
        return self._make_context()

    def generate_crypto_context_and_keys(self):
        raise NotImplementedError("Single-key generation is not supported in Threshold mode.")

    def set_joint_public_key(self, joint_public_key: Any):
        """Install the joint public key produced by ThresholdChannel.collaborative_keygen."""
        if not self.cc:
            raise RuntimeError("CryptoContext not generated.")
        self.joint_public_key = joint_public_key

    def _encryption_key(self):
        if not self.joint_public_key:
            raise RuntimeError("Joint public key not generated.")
        return self.joint_public_key

    def _test_keys(self, cc: Any, sum_keys: bool):
        """Throwaway threshold keys, generated as ThresholdChannel does (the joint
        key and its evaluation keys carry more noise than a single key's), and
        decryption by fusing every party's share."""
        cc.Enable(PKESchemeFeature.MULTIPARTY)
        parties = [cc.KeyGen()]
        for _ in range(max(2, int(self.threshold)) - 1):
            parties.append(cc.MultipartyKeyGen(parties[-1].publicKey))
        joint_tag = parties[-1].publicKey.GetKeyTag()
        switch = cc.KeySwitchGen(parties[0].secretKey, parties[0].secretKey)
        for kp in parties[1:]:
            share = cc.MultiKeySwitchGen(kp.secretKey, kp.secretKey, switch)
            switch = cc.MultiAddEvalKeys(switch, share, kp.publicKey.GetKeyTag())
        relin = None
        for kp in parties:
            part = cc.MultiMultEvalKey(kp.secretKey, switch, joint_tag)
            relin = part if relin is None else cc.MultiAddEvalMultKeys(relin, part, relin.GetKeyTag())
        cc.InsertEvalMultKey([relin])
        if sum_keys:
            cc.EvalSumKeyGen(parties[0].secretKey)
            sums = cc.GetEvalSumKeyMap(parties[0].secretKey.GetKeyTag())
            for kp in parties[1:]:
                share = cc.MultiEvalSumKeyGen(kp.secretKey, sums, kp.publicKey.GetKeyTag())
                sums = cc.MultiAddEvalSumKeys(sums, share, kp.publicKey.GetKeyTag())
            cc.InsertEvalSumKey(sums)

        def decrypt(ct):
            shares = [cc.MultipartyDecryptLead([ct], parties[0].secretKey)[0]]
            shares += [cc.MultipartyDecryptMain([ct], kp.secretKey)[0] for kp in parties[1:]]
            return cc.MultipartyDecryptFusion(shares)

        return parties[-1].publicKey, decrypt

    def merge_decryption_shares(self, decryption_shares: List[Any]) -> np.ndarray:
        """Fuse the key holders' partial decryptions and decode the fixed-point values."""
        return self._decode(self.cc.MultipartyDecryptFusion(decryption_shares))

    def decrypt(self, ciphertext_chunks: List[Any], **kwargs: Any) -> List[np.ndarray]:
        raise NotImplementedError("Single-party decryption is not supported in Threshold mode.")

    def decrypt_raw(self, ciphertext: Any):
        raise NotImplementedError("Single-party decryption is not supported in Threshold mode.")
