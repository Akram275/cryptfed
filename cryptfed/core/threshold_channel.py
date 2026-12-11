from typing import List, Any
import logging


class ThresholdChannel:
    """
    Simulates the broadcast channel of OpenFHE's dealer-free threshold protocol.

    Key holders only send public material through the channel (public-key
    shares, evaluation-key shares, partial decryptions); the secret shares
    never leave them, so no party, the server included, can decrypt alone.
    Decryption needs every key holder (n-of-n).
    """
    def __init__(self, cc: Any):
        if cc is None:
            raise ValueError("ThresholdChannel requires a valid CryptoContext.")
        self.cc = cc
        self.num_parties = 0

    def collaborative_keygen(self, key_holders: List[Any], with_sum_keys: bool = False) -> Any:
        """
        Runs the multiparty key generation and returns the joint public key.

        The joint relinearization key (and, if requested, the joint EvalSum
        rotation keys) are inserted into the crypto context, so ciphertext
        products and slot sums work under the joint key.
        """
        logger = logging.getLogger(__name__)
        if len(key_holders) < 2:
            raise ValueError("Threshold key generation requires at least 2 parties.")
        cc = self.cc

        logger.info("--- Channel: joint public key ---")
        joint_public_key = None
        for client in key_holders:
            joint_public_key = client.generate_public_key_share(cc, joint_public_key)
        joint_tag = joint_public_key.GetKeyTag()

        logger.info("--- Channel: joint relinearization key ---")
        switch_key = key_holders[0].generate_relinearization_key_share(cc)
        for client in key_holders[1:]:
            share = client.generate_relinearization_key_share(cc, switch_key)
            switch_key = cc.MultiAddEvalKeys(switch_key, share, client.public_key_share.GetKeyTag())
        mult_parts = [client.multiply_relinearization_key(cc, switch_key, joint_tag) for client in key_holders]
        relin_key = mult_parts[0]
        for part in mult_parts[1:]:
            relin_key = cc.MultiAddEvalMultKeys(relin_key, part, relin_key.GetKeyTag())
        cc.InsertEvalMultKey([relin_key])

        if with_sum_keys:
            logger.info("--- Channel: joint EvalSum keys ---")
            sum_keys = key_holders[0].generate_sum_key_share(cc)
            for client in key_holders[1:]:
                share = client.generate_sum_key_share(cc, sum_keys)
                sum_keys = cc.MultiAddEvalSumKeys(sum_keys, share, client.public_key_share.GetKeyTag())
            cc.InsertEvalSumKey(sum_keys)

        self.num_parties = len(key_holders)
        logger.info("--- Channel: key generation complete ---")
        return joint_public_key

    def collect_decryption_shares(self, key_holders: List[Any], ciphertext: Any) -> List[Any]:
        """
        Collects the partial decryptions of one ciphertext: a lead share from
        the first key holder and a main share from every other one.

        All key holders must take part: OpenFHE's multiparty decryption is
        n-of-n, and fusing an incomplete set returns garbage (BFV/BGV) or
        fails (CKKS), so an incomplete set is refused here.
        """
        if not self.num_parties:
            raise RuntimeError("Key generation has not been run on this channel.")
        if len(key_holders) != self.num_parties or len({id(c) for c in key_holders}) != self.num_parties:
            raise ValueError(f"Threshold decryption needs all {self.num_parties} key holders, "
                             f"got {len(key_holders)}.")
        shares = [key_holders[0].get_decryption_share(self.cc, ciphertext, lead=True)]
        shares += [client.get_decryption_share(self.cc, ciphertext) for client in key_holders[1:]]
        return shares

    def refresh(self, key_holders: List[Any], ciphertexts: List[Any], joint_public_key: Any) -> List[Any]:
        """Interactive refresh of CKKS ciphertexts (OpenFHE IntMPBoot*, Mouchet et
        al.): the same values, encrypted again at the top level, in one round.

        The server sends each key holder the c1 part of every ciphertext and a
        common random element; each key holder returns masked shares computed
        with its secret-key share; the server adds them and re-encrypts. Like a
        decryption, it needs every key holder. Each ciphertext must have 4
        unused levels (see cryptfed.compiler.passes.REFRESH_SPARE_LEVELS).
        """
        if not self.num_parties:
            raise RuntimeError("Key generation has not been run on this channel.")
        if len(key_holders) != self.num_parties or len({id(c) for c in key_holders}) != self.num_parties:
            raise ValueError(f"A refresh needs all {self.num_parties} key holders, got {len(key_holders)}.")
        cc = self.cc
        adjusted, randoms, c1s = [], [], []
        for ct in ciphertexts:
            adj = cc.IntMPBootAdjustScale(getattr(ct, 'data', ct))
            c1 = adj.Clone()
            c1.RemoveElement(0)             # the key holders only need c1
            adjusted.append(adj)
            randoms.append(cc.IntMPBootRandomElementGen(joint_public_key))
            c1s.append(c1)
        shares = [client.get_refresh_shares(cc, c1s, randoms) for client in key_holders]
        return [cc.IntMPBootEncrypt(joint_public_key, cc.IntMPBootAdd([s[i] for s in shares]), randoms[i], adj)
                for i, adj in enumerate(adjusted)]
