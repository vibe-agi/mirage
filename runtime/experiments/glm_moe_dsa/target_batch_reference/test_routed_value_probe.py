import unittest
import struct
from target_batch_reference import routed_value_probe as probe


class RoutedValueProbeTest(unittest.TestCase):
    def test_m2_carry_cannot_be_replaced_by_sequential_m1(self):
        actual = {name: {role: (name + role).encode() for role in ("hidden", "residual", "topk")}
                  for name in ("m1p4", "m1p5", "m2")}
        carry = probe.next_carry(actual)
        for role in ("hidden", "residual", "topk"):
            self.assertEqual(carry["m1"][role], actual["m1p4"][role] + actual["m1p5"][role])
            self.assertEqual(carry["m2"][role], actual["m2"][role])
            self.assertNotEqual(carry["m1"][role], carry["m2"][role])
        self.assertEqual(probe.PRODUCERS, (0, 1, 2, 2, 2, 2, 6))

    def test_actual_route_union_and_invalid_rows(self):
        ids = list(range(8)) + list(range(4, 12))
        measured = probe.route_summary(struct.pack("<16i", *ids), 2)
        self.assertEqual(measured["expert_union"], 12)
        self.assertEqual(measured["adjacent_overlap"], 4)
        for ids, rows in ((list(range(8)), 2), ([0]*8, 1), (list(range(7)) + [256], 1),
                          (list(range(7)) + [-1], 1)):
            with self.subTest(ids=ids, rows=rows), self.assertRaises(ValueError):
                probe.route_summary(struct.pack("<" + "i"*len(ids), *ids), rows)


if __name__ == "__main__":
    unittest.main()
