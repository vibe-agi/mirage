from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import sequence_reference as reference


class SequenceReferenceTest(unittest.TestCase):
    def test_route_capture_mode_rejects_non_boolean_before_loading(self) -> None:
        absent = Path("/definitely-absent")
        for capture in (None, 0, 1, "false"):
            with (
                self.subTest(capture=capture),
                self.assertRaisesRegex(
                    reference.SequenceReferenceError, "capture_route_ids must be a bool"
                ),
            ):
                reference.run_reference(
                    absent,
                    absent,
                    absent,
                    absent,
                    vllm_source=absent,
                    capture_route_ids=capture,
                )

    def test_prefix_chains_all_seven_native_layers_and_restarts_each_token(
        self,
    ) -> None:
        embedding = object()
        calls = []
        output_hidden = [object() for _ in range(7)]
        output_residual = [object() for _ in range(7)]

        def native_step(layer_id, position, hidden, residual):
            self.assertIs(
                hidden, embedding if layer_id == 0 else output_hidden[layer_id - 1]
            )
            self.assertIs(
                residual, None if layer_id == 0 else output_residual[layer_id - 1]
            )
            calls.append((position, layer_id))
            return (
                output_hidden[layer_id],
                output_residual[layer_id],
                {"layer_id": layer_id},
            )

        for position in (0, 1):
            receipts = reference.run_token_prefix(position, embedding, native_step)
            self.assertEqual(
                [item["layer_id"] for item in receipts], [0, 1, 2, 3, 4, 5, 6]
            )
        self.assertEqual(
            calls,
            [
                (0, 0),
                (0, 1),
                (0, 2),
                (0, 3),
                (0, 4),
                (0, 5),
                (0, 6),
                (1, 0),
                (1, 1),
                (1, 2),
                (1, 3),
                (1, 4),
                (1, 5),
                (1, 6),
            ],
        )

    def test_sequence_reaches_tile_boundary_without_position_jumps(self) -> None:
        tokens = reference._validate_tokens(list(range(65)), 128, 100)
        calls = []
        state = []

        def reset() -> None:
            calls.append("reset")
            state.clear()

        def step(position: int, token: int) -> dict[str, object]:
            self.assertEqual(position, len(state))
            state.append(token)
            calls.append((position, token))
            return {"position": position, "state": list(state)}

        first, repeat = reference._run_twice(tokens, reset, step)
        expected = ["reset", *enumerate(tokens)]
        self.assertEqual(calls, expected + expected)
        self.assertEqual(first, repeat)
        self.assertEqual(first[64]["state"], tokens)

    def test_seven_layer_sequence_retains_each_state_through_tile_boundary_and_reset(
        self,
    ) -> None:
        # GPU-boundary stand-ins carry identities/history, never model arithmetic.
        tokens = reference._validate_tokens(list(range(65)), 128, 100)
        kv_states = [[] for _ in range(7)]
        allocations = [id(state) for state in kv_states]
        reset_lengths = []
        embedding = object()
        outputs = [object() for _ in range(7)]
        residuals = [object() for _ in range(7)]

        def reset() -> None:
            reset_lengths.append([len(state) for state in kv_states])
            for state in kv_states:
                state.clear()

        def execute(layer_id, position, hidden, residual):
            self.assertEqual(id(kv_states[layer_id]), allocations[layer_id])
            self.assertEqual(len(kv_states[layer_id]), position)
            self.assertIs(hidden, embedding if layer_id == 0 else outputs[layer_id - 1])
            self.assertIs(residual, None if layer_id == 0 else residuals[layer_id - 1])
            kv_states[layer_id].append(position)
            return (
                outputs[layer_id],
                residuals[layer_id],
                {
                    "layer_id": layer_id,
                    "kv_positions": list(kv_states[layer_id]),
                },
            )

        def step(position, token):
            return {
                "token_id": token,
                "layers": reference.run_token_prefix(position, embedding, execute),
            }

        first, repeat = reference._run_twice(tokens, reset, step)
        self.assertEqual(reset_lengths, [[0] * 7, [65] * 7])
        self.assertEqual(first, repeat)
        for layer_id in range(7):
            self.assertEqual(
                first[63]["layers"][layer_id]["kv_positions"], list(range(64))
            )
            self.assertEqual(
                first[64]["layers"][layer_id]["kv_positions"], list(range(65))
            )
        self.assertEqual(
            [item["layer_id"] for item in first[64]["layers"]], [0, 1, 2, 3, 4, 5, 6]
        )

    def test_late_native_step_failure_stops_prefix_and_does_not_restart_replay(
        self,
    ) -> None:
        # This proves scheduler failure propagation, not Torch/vLLM cleanup.
        def check_failure(failing_pass):
            pass_number = 0
            kv_states = [[] for _ in range(7)]

            def reset():
                nonlocal pass_number
                pass_number += 1
                for state in kv_states:
                    state.clear()

            def execute(layer_id, position, hidden, residual):
                if (pass_number, position, layer_id) == (failing_pass, 64, 3):
                    raise RuntimeError("native failure at position 64, layer 3")
                kv_states[layer_id].append(position)
                return hidden, residual, {"positions": list(kv_states[layer_id])}

            def step(position, token):
                return {"layers": reference.run_token_prefix(position, token, execute)}

            with self.assertRaisesRegex(RuntimeError, "position 64, layer 3"):
                reference._run_twice(list(range(65)), reset, step)
            self.assertEqual(pass_number, failing_pass)
            self.assertEqual(
                [len(state) for state in kv_states], [65, 65, 65, 64, 64, 64, 64]
            )

        for failing_pass in (1, 2):
            with self.subTest(failing_pass=failing_pass):
                check_failure(failing_pass)

    def test_sequence_validation_rejects_short_overflow_and_invalid_tokens(
        self,
    ) -> None:
        valid = [42] * 65
        for tokens, capacity in (
            (valid[:64], 128),
            ([42] * 129, 128),
            (valid, 64),
            (valid, 129),
            ({"position": 64, "token_id": 42}, 128),
            ([True, *valid[1:]], 128),
            ([-1, *valid[1:]], 128),
            ([100, *valid[1:]], 128),
            ([1.0, *valid[1:]], 128),
        ):
            with (
                self.subTest(tokens=str(tokens)[:30], capacity=capacity),
                self.assertRaises(reference.SequenceReferenceError),
            ):
                reference._validate_tokens(tokens, capacity, 100)

    def test_reset_replay_rejects_first_divergence(self) -> None:
        pass_number = 0

        def reset() -> None:
            nonlocal pass_number
            pass_number += 1

        def step(position: int, token: int) -> dict[str, object]:
            return {"value": token + (pass_number if position == 1 else 0)}

        with self.assertRaisesRegex(reference.SequenceReferenceError, "position 1"):
            reference._run_twice([42, 43], reset, step)

    def test_causal_topk_requires_every_real_token_and_minus_one_padding(self) -> None:
        reference._validate_causal_topk([2, 0, 1, -1], 2, 4)
        for row in ([0, 1, -2, -1], [0, 1, 1, -1], [0, 1, 3, -1], [0, 1, -1, -1]):
            with self.assertRaises(reference.SequenceReferenceError):
                reference._validate_causal_topk(row, 2, 4)

    def test_shared_indexer_preserves_current_producer_order_and_causality(
        self,
    ) -> None:
        current = [2, 0, 1, -1]
        reference.validate_indexer_transition(None, current, 2, 4)
        reference.validate_indexer_transition(current, list(current), 2, 4)
        for before, after in (
            (current, [0, 1, 2, -1]),  # Same set is not unchanged shared state.
            ([0, 1, -1, -1], current),  # Stale producer from the previous token.
            (current, [-2, -2, -2, -2]),  # Consumer cleared the shared buffer.
            (None, [0, 1, 3, -1]),  # Producer selected a future token.
        ):
            with (
                self.subTest(before=before, after=after),
                self.assertRaises(reference.SequenceReferenceError),
            ):
                reference.validate_indexer_transition(before, after, 2, 4)

    def test_indexer_state_rejects_non_integer_ids_and_position_metadata(self) -> None:
        for row, position, top_k in (
            ([0, True, -1, -1], 1, 4),
            ([0.0, 1, -1, -1], 1, 4),
            ([0, 1, -1, -1], True, 4),
            ([0, 1, -1, -1], 1, 4.0),
        ):
            with (
                self.subTest(row=row, position=position, top_k=top_k),
                self.assertRaises(reference.SequenceReferenceError),
            ):
                reference.validate_indexer_transition(None, row, position, top_k)

    def test_memory_preflight_accounts_for_seven_layers_and_fp8_finalize_copies(
        self,
    ) -> None:
        plan = reference.prefix_memory_plan(96 * 1024**3)
        # Independent pinned official load receipt, not a measured prefix peak.
        self.assertEqual(plan["native_parameter_bytes"], 41_217_818_624)
        self.assertEqual(plan["source_fp8_copy_bytes"], 9_881_601_152)
        self.assertEqual(plan["pre_finalize_copy_bytes"], 9_882_387_904)
        self.assertEqual(plan["bf16_conversion_copy_bytes"], 19_763_202_304)
        self.assertEqual(plan["peak_estimate_bytes"], 97_924_879_168)
        self.assertFalse(plan["uma_peak_measured"])
        for ceiling in (True, 0, 97_924_879_167, 97 * 1024**3):
            with (
                self.subTest(ceiling=ceiling),
                self.assertRaises(reference.SequenceReferenceError),
            ):
                reference.prefix_memory_plan(ceiling)

    def test_memory_stage_refuses_pending_load_and_low_system_headroom(self) -> None:
        gib = 1024**3
        counters = {
            "allocated_bytes": 38 * gib,
            "reserved_bytes": 40 * gib,
            "peak_allocated_bytes": 39 * gib,
            "peak_reserved_bytes": 41 * gib,
            "rss_bytes": 3 * gib,
            "rss_peak_bytes": 4 * gib,
            "system_available_bytes": 80 * gib,
        }
        reference.validate_memory_stage(counters, 96 * gib, pending_bytes=40 * gib)
        for changed, pending in (
            ({}, 54 * gib),
            ({"peak_allocated_bytes": 97 * gib}, 0),
            ({"rss_peak_bytes": 97 * gib}, 0),
            ({"system_available_bytes": 15 * gib}, 0),
            ({"system_available_bytes": 55 * gib}, 40 * gib),
        ):
            with (
                self.subTest(changed=changed, pending=pending),
                self.assertRaises(reference.SequenceReferenceError),
            ):
                reference.validate_memory_stage(
                    {**counters, **changed}, 96 * gib, pending_bytes=pending
                )


if __name__ == "__main__":
    unittest.main()
