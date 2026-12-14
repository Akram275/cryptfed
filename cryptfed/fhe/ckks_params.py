"""CKKS parameter configuration shared by the single-key and threshold managers.

By default a CKKS context has multiplicative depth 2, a 50-bit scale and ring
dimension 32768, which is enough for weighted averaging. A compiled custom
aggregation (see cryptfed.compiler) needs a context sized for its own depth:
it calls configure_ckks() before key generation, and asks ring_dim_for_depth()
which ring OpenFHE would pick so it can weigh depth against ring size.
"""

from typing import Optional

from openfhe import CCParamsCKKSRNS, GenCryptoContext, ScalingTechnique


class CKKSParameters:
    """Mixin holding a CKKS manager's context parameters (see the module docstring)."""

    DEFAULT_MULT_DEPTH = 2
    DEFAULT_SCALE_BITS = 50
    DEFAULT_RING_DIM = 32768

    def _init_ckks_params(self):
        self.mult_depth = self.DEFAULT_MULT_DEPTH
        self.scale_bits = self.DEFAULT_SCALE_BITS
        self.ring_dim: Optional[int] = self.DEFAULT_RING_DIM
        self.scaling_technique = None  # OpenFHE's default
        self._ring_cache = {}

    def configure_ckks(
        self,
        mult_depth: int,
        ring_dim: Optional[int] = None,
        scale_bits: Optional[int] = None,
        flexible_auto: bool = True,
    ):
        """Size the context for a given multiplicative depth.

        ring_dim=None lets OpenFHE choose the smallest ring that is secure for
        the depth. flexible_auto selects FLEXIBLEAUTO rescaling, under which
        every multiplication (ciphertext or plaintext constant) consumes one
        level, which is the depth model the compiler uses.
        """
        if getattr(self, 'cc', None) is not None:
            raise RuntimeError("The CKKS context already exists: configure it before key generation.")
        if mult_depth < 1:
            raise ValueError("mult_depth must be at least 1.")
        self.mult_depth = int(mult_depth)
        self.ring_dim = ring_dim
        if scale_bits is not None:
            self.scale_bits = int(scale_bits)
        self.scaling_technique = ScalingTechnique.FLEXIBLEAUTO if flexible_auto else None
        self._ring_cache = {}

    def _ckks_params(self, mult_depth: Optional[int] = None) -> CCParamsCKKSRNS:
        params = CCParamsCKKSRNS()
        params.SetMultiplicativeDepth(self.mult_depth if mult_depth is None else mult_depth)
        params.SetScalingModSize(self.scale_bits)
        if self.ring_dim:
            params.SetRingDim(self.ring_dim)
        if self.scaling_technique is not None:
            params.SetScalingTechnique(self.scaling_technique)
        return params

    def ring_dim_for_depth(self, depth: int) -> int:
        """Ring dimension of a context with this depth and the current settings."""
        depth = max(1, int(depth))
        if depth not in self._ring_cache:
            try:
                self._ring_cache[depth] = GenCryptoContext(self._ckks_params(depth)).GetRingDimension()
            except RuntimeError as e:
                if self.ring_dim and 'ring dimension' in str(e):
                    raise ValueError(
                        f"Depth {depth} is not secure with ring dimension {self.ring_dim}; "
                        f"use configure_ckks(..., ring_dim=None) to let OpenFHE choose."
                    ) from e
                raise
        return self._ring_cache[depth]
