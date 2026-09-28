"""Batch GQA against the same installed FA2, with exact causal KV/tail checks.

Test/reference only; the native Plugin is called through its existing seam.
No source checkpoint, alternative attention provider or Runtime is introduced.
"""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--device-position", action="store_true", help="Use an independent cursor only for the T1 tail; prefill stays unchanged")
    a = p.parse_args()
    lib = ctypes.CDLL(str(a.library.resolve(strict=True)))
    # Fail on a missing native implementation before doing reference math.
    lib.mirage_qwen_gqa_test_create_capacity.argtypes = [ctypes.c_uint64]
    lib.mirage_qwen_gqa_test_create_capacity.restype = ctypes.c_void_p
    lib.mirage_qwen_gqa_test_destroy.argtypes = [ctypes.c_void_p]
    lib.mirage_qwen_gqa_test_workspace.restype = ctypes.c_size_t
    lib.mirage_qwen_gqa_test_launch_tokens.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p]
    lib.mirage_qwen_gqa_test_launch_tokens.restype = ctypes.c_int
    if a.device_position:
        lib.mirage_qwen_gqa_test_launch_tokens_cursor.argtypes = [ctypes.c_void_p] * 7 + [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p]
        lib.mirage_qwen_gqa_test_launch_tokens_cursor.restype = ctypes.c_int
    import torch
    import vllm
    from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func
    candidates = list(Path(vllm.__file__).resolve().parent.rglob("*fa2*.so"))
    expected_dso = "ce892780f34828fb84b9f22c866566cfa09bb2825ba553bc22b984704121638d"
    if len(candidates) != 1 or hashlib.sha256(candidates[0].read_bytes()).hexdigest() != expected_dso:
        raise RuntimeError("the pinned normal-reference FA2 DSO is required")
    torch.cuda.init()
    anchor = torch.empty(1, device="cuda")
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)
    handle = lib.mirage_qwen_gqa_test_create_capacity(1024)
    if not handle:
        raise RuntimeError("native C1024 GQA activation failed")
    gen = torch.Generator(device="cuda").manual_seed(48204)
    q = torch.randn((1024, 32, 128), dtype=torch.bfloat16, device="cuda", generator=gen)
    k = torch.randn((1024, 4, 128), dtype=torch.bfloat16, device="cuda", generator=gen)
    v = torch.randn((1024, 4, 128), dtype=torch.bfloat16, device="cuda", generator=gen)
    initial = torch.randn((512, 16, 4, 256), dtype=torch.bfloat16, device="cuda", generator=gen)
    expected, actual = initial.clone(), initial.clone()
    output = torch.empty_like(q)
    scratch = torch.empty(lib.mirage_qwen_gqa_test_workspace(), dtype=torch.uint8, device="cuda")
    table = torch.arange(512, device="cuda", dtype=torch.int32).reshape(1, 512)
    cursor = torch.empty(1, device="cuda", dtype=torch.int64) if a.device_position else None
    records = []
    try:
        for position, tokens in ((0, 1024), (17, 65), (8190, 2), (8191, 1)):
            expected.copy_(initial); actual.copy_(initial)
            view = expected.view(8192, 4, 256)
            view[position:position+tokens, :, :128].copy_(k[:tokens])
            view[position:position+tokens, :, 128:].copy_(v[:tokens])
            output.fill_(float("nan"))
            tail = output[tokens:].view(torch.int16).clone()
            cuq = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)
            used = torch.tensor([position+tokens], device="cuda", dtype=torch.int32)
            ref = flash_attn_varlen_func(q[:tokens], expected[..., :128], expected[..., 128:],
                max_seqlen_q=tokens, cu_seqlens_q=cuq, max_seqlen_k=8192, seqused_k=used,
                block_table=table, causal=True, fa_version=2, out=torch.empty_like(q[:tokens]))
            if a.device_position and tokens == 1:
                cursor.fill_(position)
                status = lib.mirage_qwen_gqa_test_launch_tokens_cursor(handle, q.data_ptr(), k.data_ptr(), v.data_ptr(),
                    actual.data_ptr(), output.data_ptr(), scratch.data_ptr(), 0, 1, stream.cuda_stream, cursor.data_ptr())
            else:
                status = lib.mirage_qwen_gqa_test_launch_tokens(handle, q.data_ptr(), k.data_ptr(), v.data_ptr(),
                    actual.data_ptr(), output.data_ptr(), scratch.data_ptr(), position, tokens, stream.cuda_stream)
            torch.cuda.synchronize()
            if status or not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
                raise RuntimeError("native status/KV append mismatch")
            if a.device_position and tokens == 1 and int(cursor.item()) != position:
                raise RuntimeError("read-only cursor changed")
            if not torch.equal(output[tokens:].view(torch.int16), tail):
                raise RuntimeError("inactive output capacity was written")
            x, y = output[:tokens], ref
            matches = int((x.view(torch.int16) == y.view(torch.int16)).sum())
            row = {"position": position, "tokens": tokens, "elements": tokens*4096,
                   "matching_bf16": matches, "max_abs": float((x.float()-y.float()).abs().max())}
            records.append(row)
            if matches != tokens*4096:
                raise RuntimeError("batch GQA byte parity differs: " + json.dumps(row))
        for position, tokens in ((0, 0), (0, 1025), (8191, 2)):
            before = actual.view(torch.int16).clone()
            before_out = output.view(torch.int16).clone()
            status = lib.mirage_qwen_gqa_test_launch_tokens(handle, q.data_ptr(), k.data_ptr(), v.data_ptr(),
                actual.data_ptr(), output.data_ptr(), scratch.data_ptr(), position, tokens, stream.cuda_stream)
            torch.cuda.synchronize()
            if not status or not torch.equal(before, actual.view(torch.int16)) or not torch.equal(before_out, output.view(torch.int16)):
                raise RuntimeError("invalid batch extent reached GPU writes")
        if a.device_position:
            before_scratch = scratch.clone()
            # T2 itself is otherwise admissible on C1024; only its cursor is forbidden.
            status = lib.mirage_qwen_gqa_test_launch_tokens_cursor(handle, q.data_ptr(), k.data_ptr(), v.data_ptr(),
                actual.data_ptr(), output.data_ptr(), scratch.data_ptr(), 0, 2, stream.cuda_stream, cursor.data_ptr())
            torch.cuda.synchronize()
            if (status != 1 or not torch.equal(before, actual.view(torch.int16)) or
                    not torch.equal(before_out, output.view(torch.int16)) or not torch.equal(before_scratch, scratch)):
                raise RuntimeError("T2 device cursor reached GPU writes")
        print(json.dumps({"cases": records, "fa2_sha256": expected_dso, "kv_and_tails_equal": True,
                          "invalid_extents_rejected": True, "device_position_tail": a.device_position,
                          "t2_cursor_rejected": a.device_position, "graph_replay_checked": False,
                          "complete_model_qualified": False}, sort_keys=True))
    finally:
        torch.cuda.synchronize()
        lib.mirage_qwen_gqa_test_destroy(handle)


if __name__ == "__main__":
    main()
