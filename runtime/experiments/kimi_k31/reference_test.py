"""CPU-only reference checks. Run beside verify_prefix_state.py with NumPy."""

import hashlib
import io
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

import verify_prefix_state as ref
import verify_route_pair as pair


class RoutePairTest(unittest.TestCase):
    def test_matched_prefix_can_change_scores_before_the_winning_token_changes(self):
        a = np.array([[2., 1., 0.], [0., 3., 2.]], dtype="<f4")
        b = np.array([[2., 1.5, 0.], [0., 1., 2.]], dtype="<f4")
        result = pair.compare_scores(a, b, [0, 1])
        self.assertEqual(result["first_different_scores"], 0)
        self.assertEqual(result["first_different_choice"], 1)
        self.assertEqual(result["changed_choices"], 1)
        self.assertGreater(result["mean_tv"], 0)
        self.assertEqual(len(result["tv"]), 2)
        self.assertAlmostEqual(result["mean_tv"], sum(result["tv"]) / 2)
        self.assertEqual(pair.compare_scores(a, a, [0, 1])["mean_tv"], 0)
        for invalid in (b[:-1], b * np.nan):
            with self.assertRaises(ValueError):
                pair.compare_scores(a, invalid, [0, 1])
        with self.assertRaises(ValueError):
            pair.compare_scores(a, b, [1, 0])

    def test_rejects_partial_token_even_if_all_complete_ids_match(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "0.ids").write_bytes(bytes(4 * 1024 + 1))
            with self.assertRaisesRegex(ValueError, "partial"):
                pair.compare_capture(root, root, 0)

    def test_dsa_is_compared_after_dequantizing_each_block(self):
        u = np.array([0, 1, 0x38, 0xb8, 0x7e, 0xfe], dtype="u1")
        np.testing.assert_array_equal(pair.decode_fp8(u), [0, 1 / 512, 1, -1, 448, -448])
        with self.assertRaises(ValueError):
            pair.decode_fp8(np.array([127], dtype="u1"))
        self.assertEqual([pair.owned_rows(321, r) for r in range(4)], [128, 65, 64, 64])


@unittest.skipUnless(os.environ.get("K31_REFERENCE"), "set K31_REFERENCE and supply the upstream tokenizer")
class PromptReferenceTest(unittest.TestCase):
    """Compare the production renderer to the independently tokenized upstream template."""

    @classmethod
    def setUpClass(cls):
        from tokenization_kimi import TikTokenTokenizer
        from tokenizer import Tokenizer

        root = os.environ["K31_REFERENCE"]
        cls.vendor = TikTokenTokenizer.from_pretrained(root, local_files_only=True)
        cls.local = Tokenizer(root)

    def check_prompt(self, messages, **options):
        from chat import Prompt

        for thinking in (False, True):
            with self.subTest(thinking=thinking):
                effort = "high" if thinking else None
                expected = self.vendor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    thinking=thinking, thinking_effort=effort, **options,
                )
                req = dict(messages=messages, chat_template_kwargs={"enable_thinking": thinking},
                           reasoning_effort=effort, **options)
                self.assertEqual(Prompt(self.local, req).ids, expected)

    def test_text_run(self):
        self.check_prompt([dict(role="user", content=[dict(type="text", text=t)
                                                      for t in ("hel", "lo", " <|open|>")])])

    def test_response_format(self):
        for fmt in (dict(type="json_object"),
                    dict(type="json_schema", json_schema=dict(name="answer", schema=dict(type="object")))):
            with self.subTest(kind=fmt["type"]):
                self.check_prompt([dict(role="user", content="Return JSON")], response_format=fmt)

    def test_tool_extension(self):
        tool = dict(type="function", function=dict(name="meter", parameters=dict(type="object")))
        self.check_prompt([dict(role="user", content="Read"), dict(role="system", tools=[tool], content="")])

    def test_historical_tool_literals_and_result_order(self):
        for args in ('{"ids":[3,4],"opts":{"first":true},"threshold":1e2,"unit":"m"}',
                     dict(ids=[3, 4], opts=dict(first=True), threshold=100, unit="m")):
            calls = [dict(type="function", id=key, function=dict(name=key, arguments=args))
                     for key in ("first", "second")]
            history = [dict(role="user", content="Read"), dict(role="assistant", content="", tool_calls=calls)]
            for keys in (("second",), ("second", "first")):
                with self.subTest(kind=type(args).__name__, results=keys):
                    results = [dict(role="tool", tool_call_id=k, content="ok") for k in keys]
                    self.check_prompt(history + results)


class PrefixReferenceTest(unittest.TestCase):
    def test_weight_rounding_is_isolated_from_projection_and_accumulation(self):
        # INT8 dot cancels. Before the dot, bf16 rounds 257 and -771
        # to 256 and -772. The original dense row has a different residual.
        data = {
            "q.weight": np.array([[256, -764]], "f"),
            "q.q8_weight": np.array([[1, -3]], "i1"),
            "q.q8_scale": np.array([257], "f"),
        }

        def weights(name, rows):
            return data[name][rows]

        x = np.array([[3, 1]], "f")
        for mode, value in (("original", 4), ("bf16_weights", -4), ("q8_row_scale", 0)):
            result = ref.project(x, weights, "q", slice(None), mode)
            np.testing.assert_array_equal(result, [[value]])

    def test_difference_is_per_head_and_nonfinite_is_not_a_match(self):
        known = np.ones((2, 2, 2), dtype="f")
        observed = known.copy()
        observed[1, 0, 0] = 2
        metrics = ref.difference(known, observed)
        self.assertEqual(metrics["max_relative_l2"], 0.5)
        self.assertEqual(metrics["worst_head"], 1)
        self.assertEqual(metrics["different_elements"], 1)
        observed[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            ref.difference(known, observed)

    def test_decay_precedes_delta_and_continuation_keeps_state(self):
        # Scalar state, key 1. At t1 S = 4 * 0.5 = 2.
        # At t2 S = 0.25 * 2 + (8 - 0.25 * 2) * 0.5 = 4.25.
        k = np.ones((2, 1, 1), dtype="f")
        v = np.array([4, 8], dtype="f").reshape(k.shape)
        d = np.full_like(k, 0.25)
        beta = np.full((2, 1), 0.5, dtype="f")
        s = ref.scan(k[:1], v[:1], d[:1], beta[:1])
        np.testing.assert_array_equal(s, [[[2]]])
        np.testing.assert_array_equal(ref.scan(k[1:], v[1:], d[1:], beta[1:], s), [[[4.25]]])
        np.testing.assert_array_equal(ref.scan(k, v, d, beta), [[[4.25]]])

    def test_prefix_rejects_wrong_identity_and_corruption_after_first_layer(self):
        header = b"K31-V2 0 1024 1 " + b"0" * 64 + b"\n"
        payload = header + bytes(ref.LAYER_BYTES) + b"other layers"
        saved = payload + hashlib.sha256(payload).digest()
        state, _ = ref.read_state(io.BytesIO(saved), 0, 1024, "0" * 64)
        self.assertEqual(state.shape, (24, 128, 128))
        for data, rank, key in ((saved, 1, "0"), (saved, 0, "1"),
                                (saved[:-33] + b"!" + saved[-32:], 0, "0"),
                                (saved[:-1], 0, "0")):
            with self.assertRaises(ValueError):
                ref.read_state(io.BytesIO(data), rank, 1024, key * 64)
