import unittest

from pickem.swiss.swiss_rules import choose_round_2_3_pairs


class PairingTests(unittest.TestCase):
    def test_keep_seed_order_when_the_last_pair_is_blocked(self):
        history = [set() for _ in range(8)]
        history[3].add(4)
        history[4].add(3)
        self.assertEqual(
            choose_round_2_3_pairs(range(8), history),
            [(0, 7), (1, 6), (2, 4), (3, 5)],
        )
