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
