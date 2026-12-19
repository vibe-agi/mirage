"""Offline checks for the short-context JANGT teacher-forced reference."""

import unittest

import numpy as np
import torch

import torch_reference as ref
from verify_prefix_state import scan


class TestTeacherPath(unittest.TestCase):
    def test_score_after_last_prompt_id_then_after_each_teacher_id(self):
        inputs, rows = ref.teacher_path([3, 5, 8], [17, 19, 23])
        self.assertEqual(inputs.tolist(), [3, 5, 8, 17, 19])
        self.assertEqual(list(range(len(inputs)))[rows], [2, 3, 4])
        with self.assertRaises(ValueError):
            ref.teacher_path([1] * 8192, [3, 4])

    def test_no_future_leakage_in_attention(self):
        torch.manual_seed(4)
        q, k, v = torch.randn(3, 7, 3, 8).unbind()
        p = torch.sigmoid(torch.randn_like(k))
        beta = torch.rand(7, 3)
        y, state = ref.recurrent(q, k, v, p, beta)
        for size in range(1, 8):
            s = scan(k.numpy()[:size], v.numpy()[:size], p.numpy()[:size], beta.numpy()[:size])
            expected = np.einsum("hi,hij->hj", q.numpy()[size-1], s)
            np.testing.assert_allclose(y[size-1].numpy(), expected, atol=2e-5)
        np.testing.assert_allclose(state.numpy(), s, atol=2e-5)
        dense = ref.causal(q, k, v)
        for i in range(len(q)):
            scores = (q[i] * k[:i+1]).sum(-1) / (8 ** .5)
            expected = (v[:i+1] * scores.softmax(0)[..., None]).sum(0)
            torch.testing.assert_close(dense[i], expected)

    def test_sparse_selection_is_per_query_causal_and_matches_direct_expansion(self):
        torch.manual_seed(3)
        q, k, v = torch.randn(3, 10, 2, 8).unbind()
        ix = torch.randn(10, 4)
        iq = torch.randn(10, 3, 4)
        weights = torch.randn(10, 3)
        mask = ref.selection(iq, ix, weights, top=3)
        values = ref.causal(q, k, v, mask)
        for i in range(10):
            ranking = torch.relu(ix[:i+1] @ iq[i].T) @ weights[i]
            keep = ranking.argsort(descending=True)[:3]
            self.assertEqual(set(keep.tolist()), set(torch.where(~mask[i])[0].tolist()))
            p = ((q[i] * k[keep]).sum(-1) / (8 ** .5)).softmax(0)
            expected = (v[keep] * p[..., None]).sum(0)
            torch.testing.assert_close(values[i], expected)

    def test_shared_projection_decodes_all_four_six_bit_fields(self):
        raw = torch.tensor([[64, 32, 252] * 16], dtype=torch.uint8)
        actual = ref.shared_weight(raw, torch.tensor([[2.]]), torch.tensor([[-1.]]))
        torch.testing.assert_close(actual.float(), torch.tensor([[-1., 1., 3., 125.] * 16]))


    def test_score_comparison_keeps_the_forced_prefix_visible(self):
        source = np.array([[3., 1., 0.], [1., 2., 0.], [1., 0., 2.]], dtype="f")
        target = np.array([[3., 1., 0.], [1., 0., 2.], [1., 0., 3.]], dtype="f")
        result = ref.score_path(source, target, [0, 1, 2])
        self.assertEqual(result["first_different_choice"], 1)
        self.assertEqual(result["matching_greedy_prefix"], 1)
        self.assertEqual(result["reference_top"], [0, 2, 2])
        self.assertEqual(result["changed_choices"], 1)
        self.assertEqual(ref.score_path(source, source, [0, 1, 2])["matching_greedy_prefix"], 3)

    def test_read_reference_rejects_stale_frames_and_partial_scores(self):
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("prompt.ids", "0.ids", "target.ids", "0.teacher"):
                (root / name).write_bytes(b"\0" * 4)
            (root / "0.ids").write_bytes(b"\1" * 4)
            with self.assertRaisesRegex(ValueError, "input"):
                ref.compare(root, root)
            (root / "0.ids").write_bytes(b"\0" * 4)
            for name in ("0.scores", "reference.scores"):
                (root / name).write_bytes(b"\0" * 10)
            with self.assertRaisesRegex(ValueError, "size"):
                ref.compare(root, root)


class TestExpertWeights(unittest.TestCase):
    def test_all_five_storage_widths_against_independent_bit_planes(self):
        from verify import decode_rows, table
        rng = np.random.default_rng(47)
        weights, expected, offsets = [], [], []
        bits = [.75, 1., 1.25, 1.5, 2.]
        for b in bits:
            rows = rng.integers(2 ** 32, size=(2, int(512 * b / 32) + 2), dtype=np.uint32)
            offsets.append(sum(x.size for x in weights))
            expected.append(decode_rows(rows, 512, b, table()))
            weights.append(rows)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        packed = torch.tensor(np.concatenate([w.flatten() for w in weights]).view("i4"), device=device)
        book = torch.tensor(table(), device=device)
        output = ref.unpack(packed, torch.tensor(offsets, device=device), torch.tensor(bits, device=device),
                            book, 2, 512)
        target = torch.tensor(np.stack(expected), device=device).bfloat16()
        torch.testing.assert_close(output, target, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
