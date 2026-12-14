"""Dealer-free threshold FHE with a t-out-of-n decryption threshold.

OpenFHE's multiparty protocol is n-of-n: the joint secret key is the sum of
one share per party, and decryption needs a partial decryption with every
share. Two sharings make any t of the n key holders enough.

'shamir' (default; Mouchet, Bertrand and Hubaux, J. Cryptology 2023, see
core/shamir.py): after the n-of-n key generation, every key holder re-shares
its additive share with a Shamir t-of-n sharing, so each key holder ends up
with one Shamir share of the joint key. Any t key holders turn their shares
into an additive sharing with Lagrange coefficients, and decrypt or refresh
with t partial shares.

'replicated': OpenFHE's protocol runs over *virtual* shares, one for each set
T of t - 1 key holders, held by every key holder outside T (replicated
additive secret sharing):

- any t key holders together hold every share, since no share is held only
  by members of a set of size t - 1, so they can decrypt and refresh;
- any t - 1 key holders T miss the share of T, so they learn nothing.

With t = n each share has exactly one holder. The number of shares is C(n, t - 1): 3 for 2-of-3, 10 for 3-of-5,
35 for 4-of-7, and key generation, decryption and refresh cost grows with it.

With t = n both are OpenFHE's n-of-n protocol.
"""

import itertools
import logging
from math import comb
from typing import Any, Dict, List, Optional, Sequence, Tuple

#: Largest number of virtual shares accepted with replicated sharing (key
#: generation, decryption and refresh cost grows linearly with it).
MAX_SHARES = 256
SHARINGS = ('shamir', 'replicated')


class KeyHoldersUnavailable(RuntimeError):
    """Fewer than `threshold` key holders are online."""


def num_shares(n: int, t: int) -> int:
    """Number of virtual key shares of a t-out-of-n replicated sharing, C(n, t - 1)."""
    return comb(n, t - 1)


def check_threshold(n: int, t: Optional[int], sharing: str = 'shamir') -> int:
    """Validate a t-out-of-n threshold (t=None means n) and return t."""
    if sharing not in SHARINGS:
        raise ValueError(f"threshold_sharing must be one of {SHARINGS}, got {sharing!r}.")
    t = n if t is None else int(t)
    if n < 2:
        raise ValueError("Threshold mode needs at least 2 key holders.")
    if not 2 <= t <= n:
        raise ValueError(
            f"decryption_threshold must be between 2 and the number of key holders ({n}), got {t}. "
            f"With t = 1 any single key holder could decrypt: use crypto_setting='single_key'."
        )
    if sharing == 'replicated' and num_shares(n, t) > MAX_SHARES:
        raise ValueError(
            f"A {t}-of-{n} threshold needs {num_shares(n, t)} replicated key shares (more than "
            f"{MAX_SHARES}). Use threshold_sharing='shamir', fewer key holders, or a threshold "
            f"closer to 2 or to {n}."
        )
    return t


def decryption_shares(n: int, t: int, sharing: str = 'shamir') -> int:
    """Partial decryptions fused per decryption (and masked shares per refresh)."""
    return t if sharing == 'shamir' or t == n else num_shares(n, t)


def keygen_shares(n: int, t: int, sharing: str = 'shamir') -> int:
    """Additive shares the joint key (and its evaluation keys) is generated from."""
    return n if sharing == 'shamir' or t == n else num_shares(n, t)


def replicated_shares(n: int, t: int) -> List[Tuple[int, ...]]:
    """Holders (key-holder indices) of each virtual share of a t-of-n threshold:
    share j is held by everyone outside the j-th set of t - 1 key holders."""
    everyone = set(range(n))
    # sorted, so that with t = n share i is key holder i's (OpenFHE's n-of-n order)
    return sorted(tuple(sorted(everyone - set(T))) for T in itertools.combinations(range(n), t - 1))


class ThresholdChannel:
    """
    Simulates the broadcast channel of the dealer-free threshold protocol.

    Key holders only send public material through the channel (public-key
    shares, evaluation-key shares, partial decryptions). The exception is
    resharing when t < n, which sends secret material over private channels
    between key holders, never through the server: with Shamir sharing each
    key holder sends every other one its share P_i(x_j); with replicated
    sharing the key holder that draws a share sends a copy to the other
    holders of that share.
    """

    def __init__(self, cc: Any):
        if cc is None:
            raise ValueError("ThresholdChannel requires a valid CryptoContext.")
        self.cc = cc
        self.num_parties = 0
        self.threshold = 0
        self.key_holders: List[Any] = []
        self.shares: List[Tuple[int, ...]] = []
        self.sharing = 'shamir'
        self.points: List[int] = []  # Shamir evaluation point of each key holder
        self.share_distribution_bytes = 0

    @property
    def num_shares(self) -> int:
        """Additive key shares behind the joint key (n with Shamir sharing)."""
        return len(self.shares)

    def collaborative_keygen(
        self,
        key_holders: List[Any],
        with_sum_keys: bool = False,
        threshold: Optional[int] = None,
        sharing: str = 'shamir',
    ) -> Any:
        """
        Runs the multiparty key generation and returns the joint public key.

        threshold: number of key holders needed to decrypt (default: all of
        them). sharing: 'shamir' or 'replicated' (see the module docstring).
        The joint relinearization key (and, if requested, the joint
        EvalSum rotation keys) are inserted into the crypto context, so
        ciphertext products and slot sums work under the joint key.
        """
        logger = logging.getLogger(__name__)
        n = len(key_holders)
        if len({id(c) for c in key_holders}) != n:
            raise ValueError("The same client appears twice among the key holders.")
        t = check_threshold(n, threshold, sharing)
        cc = self.cc
        self.key_holders, self.num_parties, self.threshold = list(key_holders), n, t
        self.sharing = sharing if t < n else 'shamir'
        # Shamir: n-of-n key generation first (one share each), resharing after.
        self.shares = replicated_shares(n, t if self.sharing == 'replicated' else n)
        S = len(self.shares)
        # The holder drawing each share: the first one, so the work is spread.
        drawer = [holders[0] for holders in self.shares]
        logger.info(f"--- Channel: {t}-of-{n} threshold ({self.sharing}), {S} key shares at key generation ---")

        joint_public_key, tags = None, []
        for j in range(S):
            joint_public_key = key_holders[drawer[j]].generate_public_key_share(cc, joint_public_key, share_id=j)
            tags.append(joint_public_key.GetKeyTag())
        assert joint_public_key is not None  # S >= 1 key shares
        joint_tag = joint_public_key.GetKeyTag()
        self.share_distribution_bytes = 0
        for j, holders in enumerate(self.shares):
            for h in holders[1:]:  # private channel from the drawer to the other holders
                blob = key_holders[drawer[j]].export_key_share(j)
                self.share_distribution_bytes += len(blob)
                key_holders[h].receive_key_share(j, blob)

        logger.info("--- Channel: joint relinearization key ---")
        switch_key = key_holders[drawer[0]].generate_relinearization_key_share(cc, share_id=0)
        for j in range(1, S):
            part = key_holders[drawer[j]].generate_relinearization_key_share(cc, switch_key, share_id=j)
            switch_key = cc.MultiAddEvalKeys(switch_key, part, tags[j])
        relin_key = None
        for j in range(S):
            part = key_holders[drawer[j]].multiply_relinearization_key(cc, switch_key, joint_tag, share_id=j)
            relin_key = part if relin_key is None else cc.MultiAddEvalMultKeys(relin_key, part, relin_key.GetKeyTag())
        cc.InsertEvalMultKey([relin_key])

        if with_sum_keys:
            logger.info("--- Channel: joint EvalSum keys ---")
            sum_keys = key_holders[drawer[0]].generate_sum_key_share(cc, share_id=0)
            for j in range(1, S):
                part = key_holders[drawer[j]].generate_sum_key_share(cc, sum_keys, share_id=j)
                sum_keys = cc.MultiAddEvalSumKeys(sum_keys, part, tags[j])
            cc.InsertEvalSumKey(sum_keys)

        if self.sharing == 'shamir' and t < n:
            self._reshare_shamir()
        logger.info("--- Channel: key generation complete ---")
        return joint_public_key

    def _reshare_shamir(self):
        """Every key holder deals a Shamir t-of-n sharing of its additive share
        to the others (over private channels between key holders), and keeps
        the sum of the shares it receives."""
        from . import shamir

        logging.getLogger(__name__).info(f"--- Channel: Shamir {self.threshold}-of-{self.num_parties} resharing ---")
        self.points = list(range(1, self.num_parties + 1))
        points = dict(enumerate(self.points))
        for i, dealer in enumerate(self.key_holders):
            dealt = dealer.deal_shamir_shares(points, self.threshold)
            for j, holder in enumerate(self.key_holders):
                if j != i:
                    self.share_distribution_bytes += shamir.share_bytes(dealt[self.points[j]])
                holder.receive_shamir_share(self.points[i], dealt[self.points[j]])
        for j, holder in enumerate(self.key_holders):
            holder.finish_shamir(self.points[j], self.num_parties)

    def assignment(self, key_holders: Optional[Sequence[Any]] = None) -> List[Tuple[Any, dict]]:
        """Who contributes a partial share, using only online key holders among
        `key_holders` (default: all of them): (key holder, key arguments) pairs,
        the arguments naming the key to use (see FederatedClient.get_decryption_share).

        Replicated sharing: every share once, spread over the online holders
        as evenly as possible. Shamir sharing: t online key holders, each with
        the active set of their evaluation points.

        Raises KeyHoldersUnavailable when fewer than `threshold` are online.
        """
        if not self.num_parties:
            raise RuntimeError("Key generation has not been run on this channel.")
        offered = self.key_holders if key_holders is None else list(key_holders)
        offered_ids = {id(c) for c in offered}
        unknown = [c for c in offered if all(c is not h for h in self.key_holders)]
        if unknown:
            raise ValueError("Some of the given clients are not key holders of this channel.")
        online = [i for i, c in enumerate(self.key_holders) if id(c) in offered_ids and getattr(c, 'online', True)]
        if len(online) < self.threshold:
            raise KeyHoldersUnavailable(
                f"Threshold decryption needs {self.threshold} of the {self.num_parties} key holders, but only "
                f"{len(online)} are available."
            )
        if self.sharing == 'shamir' and self.threshold < self.num_parties:
            chosen = online[: self.threshold]
            active = tuple(self.points[i] for i in chosen)
            return [(self.key_holders[i], {'active': active}) for i in chosen]
        load = {i: 0 for i in online}
        pairs = []
        for j, holders in enumerate(self.shares):
            candidates = [h for h in holders if h in load]
            h = min(candidates, key=lambda i: (load[i], i))  # never empty: |online| >= t
            load[h] += 1
            pairs.append((self.key_holders[h], {'share_id': j}))
        return pairs

    def collect_decryption_shares(self, key_holders: Optional[List[Any]], ciphertext: Any) -> List[Any]:
        """
        Collects the partial decryptions of one ciphertext, one per key share:
        a lead share for the first and a main share for every other one,
        each computed by an online key holder of that share.

        Any `threshold` of the key holders suffice. Fewer raise
        KeyHoldersUnavailable (fusing an incomplete set would return garbage
        under BFV/BGV, or fail under CKKS).
        """
        pairs = self.assignment(key_holders)
        return [
            client.get_decryption_share(self.cc, ciphertext, lead=(k == 0), **key)
            for k, (client, key) in enumerate(pairs)
        ]

    def refresh(self, key_holders: Optional[List[Any]], ciphertexts: List[Any], joint_public_key: Any) -> List[Any]:
        """Interactive refresh of CKKS ciphertexts (OpenFHE IntMPBoot*, Mouchet et
        al.): the same values, encrypted again at the top level, in one round.

        The server sends the online key holders the c1 part of every ciphertext
        and a common random element. Each returns masked shares computed with
        its key shares (one set per share assigned to it), and the server adds
        them and re-encrypts. Like a decryption, it needs `threshold` key
        holders. Each ciphertext must have 4 unused levels (see
        cryptfed.compiler.passes.REFRESH_SPARE_LEVELS).
        """
        pairs = self.assignment(key_holders)
        cc = self.cc
        adjusted, randoms, c1s = [], [], []
        for ct in ciphertexts:
            adj = cc.IntMPBootAdjustScale(getattr(ct, 'data', ct))
            c1 = adj.Clone()
            c1.RemoveElement(0)  # the key holders only need c1
            adjusted.append(adj)
            randoms.append(cc.IntMPBootRandomElementGen(joint_public_key))
            c1s.append(c1)
        shares = [client.get_refresh_shares(cc, c1s, randoms, **key) for client, key in pairs]
        return [
            cc.IntMPBootEncrypt(joint_public_key, cc.IntMPBootAdd([s[i] for s in shares]), randoms[i], adj)
            for i, adj in enumerate(adjusted)
        ]


def share_counts(n: int, t: int) -> Dict[str, int]:
    """Shares in total and per key holder of a t-of-n threshold."""
    return {'shares': num_shares(n, t), 'per_holder': comb(n - 1, t - 1)}
