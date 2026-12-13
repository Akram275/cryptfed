"""Shamir t-out-of-n sharing of RLWE secret keys (Mouchet, Bertrand and Hubaux,
"An Efficient Threshold Access-Structure for RLWE-Based Multiparty
Homomorphic Encryption", J. Cryptology 2023, ePrint 2022/780).

After OpenFHE's n-of-n key generation, key holder i holds an additive share
s_i of the joint key s = sum_i s_i. Each key holder deals a Shamir sharing of
s_i over R_q: a random polynomial P_i of degree t - 1 with P_i(0) = s_i, and
sends P_i(x_j) to key holder j. Key holder j keeps s'_j = sum_i P_i(x_j), a
Shamir share of s. Any set A of t key holders recovers an additive sharing
of s locally, s = sum_{j in A} lambda_j^A s'_j with the Lagrange
coefficients of A at 0, and runs OpenFHE's n-of-n protocols (decryption,
interactive refresh) among themselves with the keys lambda_j^A s'_j.

Everything here is linear in the ring elements, so it works coefficient-wise
on each RNS tower, in OpenFHE's evaluation (NTT) representation as well as in
the coefficient one. The Python bindings do not expose key polynomials, so a
key is read from and written to its JSON serialisation. Residues are uint64
arrays (OpenFHE's moduli are below 2^61): dealing only multiplies by the small
evaluation points, which stays in uint64 by shift-and-add, and only the
Lagrange scaling, by a full-size factor, goes through Python integers.
"""
import copy
import json
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import openfhe

Towers = List[np.ndarray]          # one uint64 array of residues per RNS tower
_MAX_MODULUS = 1 << 62             # 2 * residue must fit in uint64


def _towers_node(d: dict) -> list:
    return d['value0']['ptr_wrapper']['data']['s']['v']


def key_to_towers(secret_key) -> Tuple[dict, List[int], Towers]:
    """(template, moduli, towers) of an OpenFHE PrivateKey. The template is the
    key's JSON serialisation without its residues, for towers_to_key."""
    d = json.loads(openfhe.Serialize(secret_key, openfhe.JSON))
    nodes = _towers_node(d)
    moduli = [int(tw['v']['ptr_wrapper']['data']['m']['v']) for tw in nodes]
    if max(moduli) >= _MAX_MODULUS:
        raise ValueError("Shamir key sharing needs RNS moduli below 2^62.")
    towers = [np.array(tw['v']['ptr_wrapper']['data']['v'], dtype=np.uint64) for tw in nodes]
    for tw in nodes:
        tw['v']['ptr_wrapper']['data']['v'] = []
    return d, moduli, towers


def towers_to_key(template: dict, towers: Towers):
    """The OpenFHE PrivateKey with these residues (same context, representation
    and key tag as the key the template comes from)."""
    d = copy.deepcopy(template)
    for tw, values in zip(_towers_node(d), towers):
        tw['v']['ptr_wrapper']['data']['v'] = np.asarray(values, dtype=np.uint64).tolist()
    return openfhe.DeserializePrivateKeyString(json.dumps(d), openfhe.JSON)


def uniform(size: int, q: int) -> np.ndarray:
    """size residues uniform mod q (uint64), from the OS's CSPRNG, by rejection
    sampling: no bias."""
    q = int(q)
    bits = q.bit_length()
    mask = np.uint64((1 << bits) - 1)
    out = np.empty(0, dtype=np.uint64)
    while out.size < size:
        need = size - out.size
        raw = np.frombuffer(os.urandom(8 * (2 * need + 16)), dtype=np.uint64) & mask
        out = np.concatenate([out, raw[raw < np.uint64(q)]])
    return out[:size]


def _add_mod(a: np.ndarray, b: np.ndarray, q: np.uint64) -> np.ndarray:
    s = a + b                                  # < 2q < 2^63: no overflow
    return np.where(s >= q, s - q, s)


def _mul_small(a: np.ndarray, x: int, q: np.uint64) -> np.ndarray:
    """a * x mod q for a small non-negative integer x, by shift-and-add."""
    acc = np.zeros_like(a)
    base = a.copy()
    while x:
        if x & 1:
            acc = _add_mod(acc, base, q)
        x >>= 1
        if x:
            base = _add_mod(base, base, q)
    return acc


def deal(towers: Towers, moduli: Sequence[int], xs: Sequence[int], t: int) -> Dict[int, Towers]:
    """Shamir shares P(x) of the secret `towers` for every x in xs, with P of
    degree t - 1, P(0) = secret and uniform other coefficients."""
    for x in xs:
        if not 0 < x < min(moduli):
            raise ValueError("Shamir evaluation points must be non-zero and smaller than every modulus.")
    if max(moduli) >= _MAX_MODULUS:
        raise ValueError("Shamir key sharing needs RNS moduli below 2^62.")
    coeffs = [[uniform(len(towers[k]), q) for k, q in enumerate(moduli)] for _ in range(t - 1)]
    shares = {}
    for x in xs:
        share = []
        for k, q in enumerate(moduli):
            q64 = np.uint64(q)
            acc = np.zeros(len(towers[k]), dtype=np.uint64)
            for a in reversed(coeffs):         # Horner: (((a_{t-1}) x + a_{t-2}) x + ...) x + s
                acc = _mul_small(_add_mod(acc, a[k], q64), x, q64)
            share.append(_add_mod(acc, np.asarray(towers[k], dtype=np.uint64) % q64, q64))
        shares[x] = share
    return shares


def add(parts: Sequence[Towers], moduli: Sequence[int]) -> Towers:
    """Sum of several sharings (coefficient-wise, per tower)."""
    out = []
    for k, q in enumerate(moduli):
        q64, acc = np.uint64(q), np.zeros(len(parts[0][k]), dtype=np.uint64)
        for p in parts:
            acc = _add_mod(acc, np.asarray(p[k], dtype=np.uint64), q64)
        out.append(acc)
    return out


def lagrange_at_zero(active_xs: Sequence[int], x: int, q: int) -> int:
    """Lagrange coefficient of the point x within active_xs, evaluated at 0, mod q."""
    if x not in active_xs or len(set(active_xs)) != len(active_xs):
        raise ValueError("x must be one of distinct active points.")
    num = den = 1
    for xm in active_xs:
        if xm != x:
            num = num * xm % q
            den = den * (xm - x) % q
    return num * pow(den, -1, q) % q


def scale(towers: Towers, moduli: Sequence[int], factors: Sequence[int]) -> Towers:
    """towers[k] * factors[k] mod moduli[k] (full-size factors: Python integers)."""
    return [(np.asarray(towers[k]).astype(object) * (f % q) % q).astype(np.uint64)
            for k, (q, f) in enumerate(zip(moduli, factors))]


def share_bytes(towers: Towers) -> int:
    """Size of a share sent between key holders (8 bytes per residue)."""
    return 8 * sum(len(t) for t in towers)
