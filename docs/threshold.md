# Threshold decryption (t-of-n)

OpenFHE's multiparty protocol is n-of-n: the joint secret key is the sum of
one share per party. With `decryption_threshold=t < n`, CrypTFed makes any t
key holders enough in one of two ways (`threshold_sharing`):

- **`'shamir'` (default)**, the construction of Mouchet, Bertrand and Hubaux
  (J. Cryptology 2023). After the n-of-n key generation, every key holder
  deals a Shamir t-of-n sharing of its additive share to the others and
  erases it, so each key holder ends up with one Shamir share of the joint
  key. Any t key holders scale their shares by their Lagrange coefficients,
  which gives an additive sharing of the key among them, and run the n-of-n
  decryption or refresh with t partial shares. OpenFHE's Python bindings do
  not expose key polynomials, so `core/shamir.py` works on the keys' JSON
  serialisation.
- **`'replicated'`**: OpenFHE's protocol runs over C(n, t-1) additive shares,
  one for each set of t - 1 key holders, held by every key holder outside
  that set. It uses only OpenFHE's public API, but every decryption fuses all
  C(n, t-1) shares (10 for 3-of-5, 35 for 4-of-7), so it suits small
  committees only.

| Threshold | Partial shares per decryption, Shamir | Replicated |
|-----------|-----:|-----:|
| 2-of-3 | 2 | 3 |
| 3-of-5 | 3 | 10 |
| 4-of-7 | 4 | 35 |
| 6-of-12 | 6 | 462 (refused) |

The relinearization and rotation keys come from the n-of-n key generation and
stay valid under both sharings, and the compiler costs refreshes by the
number of partial shares. To simulate a dropout, set a key holder's
`online` attribute to `False` after key generation: decryptions and refreshes
then use the others, and fail with `KeyHoldersUnavailable` when fewer than t
remain.


## Costs

Key generation runs OpenFHE's n-of-n protocol, then (with t < n) a resharing
in which every key holder sends n - 1 Shamir shares of 2.9 MB at depth 10 and
ring 2^15. Decryption and refresh then cost t partial decryptions with Shamir
sharing, against C(n, t - 1) with replicated sharing. The first decryption by
a new set of t key holders also costs each of them a local key derivation
(about 0.4 s at that size), which is then reused.

## Assumptions

Key holders are honest but curious: a key holder dealing inconsistent shares
is not detected (verifiable secret sharing would catch it). Key generation and
resharing need every key holder online. Refreshes are masked decryptions and
rely on OpenFHE's noise flooding.
