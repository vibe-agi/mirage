import unittest

from target_batch_reference import k1_control as control


class K1ControlTest(unittest.TestCase):
    def decision(self, **changes):
        args = dict(base=4, pending=358, draft=2776, target_greedy=(2776, 264),
                    remaining_tokens=8, position_capacity=128, vocab_size=154880,
                    eos_ids=(154820,))
        return control.decide(**(args | changes))

    def test_accept_and_reject_shifted_target_hidden_catchup(self):
        accepted = self.decision()
        self.assertEqual(accepted, dict(
            accepted=True, commit_count=2, next_base=6, next_pending=264,
            emitted=(2776, 264), rejected_slot=None,
            mtp_updates=({"position": 4, "hidden_row": 0, "input_id": 2776},
                         {"position": 5, "hidden_row": 1, "input_id": 264})))
        rejected = self.decision(target_greedy=(33, 44))
        self.assertEqual(rejected, dict(
            accepted=False, commit_count=1, next_base=5, next_pending=33,
            emitted=(33,), rejected_slot=5,
            mtp_updates=({"position": 4, "hidden_row": 0, "input_id": 33},)))
        # Pending is already emitted; neither branch emits it again.
        self.assertNotIn(358, accepted["emitted"] + rejected["emitted"])
        self.assertEqual(self.decision(base=126)["next_base"], 128)

    def test_unsupported_or_ambiguous_cycles_fail_closed(self):
        for changes in ({"remaining_tokens": 1}, {"base": 127}, {"base": -1},
                        {"base": True}, {"draft": 154820}, {"pending": 154820},
                        {"target_greedy": (154820, 10)},
                        {"target_greedy": (2776, 154820)},
                        {"target_greedy": (2776,)}, {"target_greedy": (1, 2, 3)},
                        {"eos_ids": None}, {"eos_ids": (True,)},
                        {"draft": 154880}, {"pending": -1}, {"draft": 1.0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.decision(**changes)

    def test_rollback_restores_only_rejected_physical_slot(self):
        for kind, width in (("mla", 656), ("indexer", 132)):
            for pages, position in ((1, 5), (1, 63), (2, 64), (2, 127)):
                layout = dict(kind=kind, shape=(pages, 64, width),
                              strides=(64 * width, width, 1), dtype="U8",
                              position=position)
                size = pages * 64 * width
                before = bytes((index * 17) % 251 for index in range(size))
                after = bytes(255 - value for value in before)
                result = control.restore_slot(before, after, **layout)
                # Derive expected physical ownership independently for ALL slots:
                # accepted/history/future bytes must keep their post-forward value.
                for offset, value in enumerate(result):
                    page, within = divmod(offset, 64 * width)
                    slot = within // width if kind == "mla" else (
                        within // 128 if within < 8192 else (within - 8192) // 4)
                    expected = before[offset] if page * 64 + slot == position else after[offset]
                    self.assertEqual(value, expected)
                windows = control.cache_slot_windows(**layout)
                self.assertEqual(sum(length for _, length in windows), width)
                if kind == "indexer":
                    page, slot = divmod(position, 64)
                    self.assertEqual(windows, ((page * 8448 + slot * 128, 128),
                                               (page * 8448 + 8192 + slot * 4, 4)))
                    self.assertNotEqual(windows, ((position * 132, 132),))

    def test_layout_and_full_snapshot_must_match_before_any_restore(self):
        layout = dict(kind="indexer", shape=[1, 64, 132], strides=[8448, 132, 1],
                      dtype="U8", position=5)
        for changes in ({"kind": "other"}, {"dtype": "FP8"}, {"position": 64},
                        {"position": -1}, {"position": True}, {"shape": [0, 64, 132]},
                        {"shape": [1, 64, 131]}, {"shape": [1, 64]},
                        {"strides": [8448, 1, 64]}, {"strides": [8448, 132, True]}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                control.cache_slot_windows(**(layout | changes))
        before, after = bytes(8448), bytes([17]) * 8448
        for old, new in ((before[:-1], after), (before, after + b"x"),
                         (bytearray(before), after), (before, bytearray(after))):
            with self.assertRaises(ValueError):
                control.restore_slot(old, new, **layout)
        self.assertEqual(before, bytes(8448))
        self.assertEqual(after, bytes([17]) * 8448)


if __name__ == "__main__":
    unittest.main()
