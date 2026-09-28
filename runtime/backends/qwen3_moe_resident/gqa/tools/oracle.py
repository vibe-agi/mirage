"""Real Plugin/FA2 comparison; Python/Torch are reference/test-only."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--library',type=Path,required=True)
    p.add_argument('--device-position',action='store_true',help='T1 caller-owned cursor; intentionally stale host position 0')
    a=p.parse_args()
    if not a.library.is_file():
        p.error('native GQA Plugin library is missing')
    import torch
    import vllm
    from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func
    # Same installed normal-reference provider as the existing batch oracle.
    candidates=list(Path(vllm.__file__).resolve().parent.rglob('*fa2*.so'))
    expected_dso='ce892780f34828fb84b9f22c866566cfa09bb2825ba553bc22b984704121638d'
    if len(candidates)!=1 or hashlib.sha256(candidates[0].read_bytes()).hexdigest()!=expected_dso:
        raise RuntimeError('the pinned normal-reference FA2 DSO is required')
    torch.cuda.init()
    context_anchor=torch.empty(1,device='cuda')
    stream=torch.cuda.Stream()
    torch.cuda.set_stream(stream)
    lib=ctypes.CDLL(str(a.library.resolve()))
    lib.mirage_qwen_gqa_test_create.restype=ctypes.c_void_p
    lib.mirage_qwen_gqa_test_destroy.argtypes=[ctypes.c_void_p]
    lib.mirage_qwen_gqa_test_workspace.restype=ctypes.c_size_t
    lib.mirage_qwen_gqa_test_launch.argtypes=[ctypes.c_void_p]*7+[ctypes.c_uint64,ctypes.c_void_p]
    lib.mirage_qwen_gqa_test_launch.restype=ctypes.c_int
    if a.device_position:
        lib.mirage_qwen_gqa_test_launch_tokens_cursor.argtypes=[ctypes.c_void_p]*7+[
            ctypes.c_uint64,ctypes.c_uint64,ctypes.c_void_p,ctypes.c_void_p]
        lib.mirage_qwen_gqa_test_launch_tokens_cursor.restype=ctypes.c_int
    handle=lib.mirage_qwen_gqa_test_create()
    if not handle: raise RuntimeError('native GQA activation failed')
    gen=torch.Generator(device='cuda').manual_seed(48204)
    q=torch.randn((1,32,128),dtype=torch.bfloat16,device='cuda',generator=gen)
    k=torch.randn((1,4,128),dtype=torch.bfloat16,device='cuda',generator=gen)
    v=torch.randn((1,4,128),dtype=torch.bfloat16,device='cuda',generator=gen)
    initial=torch.randn((512,16,4,256),dtype=torch.bfloat16,device='cuda',generator=gen)
    expected_cache=initial.clone()
    actual_cache=initial.clone()
    output=torch.empty((1,32,128),dtype=torch.bfloat16,device='cuda')
    workspace=torch.empty(lib.mirage_qwen_gqa_test_workspace(),dtype=torch.uint8,device='cuda')
    block_table=torch.arange(512,device='cuda',dtype=torch.int32).reshape(1,512)
    cuq=torch.tensor([0,1],device='cuda',dtype=torch.int32)
    # A separate 8-byte allocation, never an alias of layer scratch or KV.
    cursor=torch.empty(1,device='cuda',dtype=torch.int64) if a.device_position else None
    results=[]
    try:
        for position in (0,17,1024,8191):
            expected_cache.copy_(initial); actual_cache.copy_(initial)
            expected_cache[position//16,position%16,:,:128].copy_(k[0])
            expected_cache[position//16,position%16,:,128:].copy_(v[0])
            used=torch.tensor([position+1],device='cuda',dtype=torch.int32)
            ref=flash_attn_varlen_func(q,expected_cache[...,:128],expected_cache[...,128:],
                max_seqlen_q=1,cu_seqlens_q=cuq,max_seqlen_k=8192,seqused_k=used,
                block_table=block_table,causal=True,fa_version=2,out=torch.empty_like(q))
            if a.device_position:
                cursor.fill_(position)
                status=lib.mirage_qwen_gqa_test_launch_tokens_cursor(handle,q.data_ptr(),k.data_ptr(),v.data_ptr(),
                    actual_cache.data_ptr(),output.data_ptr(),workspace.data_ptr(),0,1,stream.cuda_stream,cursor.data_ptr())
            else:
                status=lib.mirage_qwen_gqa_test_launch(handle,q.data_ptr(),k.data_ptr(),v.data_ptr(),
                    actual_cache.data_ptr(),output.data_ptr(),workspace.data_ptr(),position,stream.cuda_stream)
            torch.cuda.synchronize()
            if status: raise RuntimeError(f'native launch failed: {status}')
            if cursor is not None and int(cursor.item())!=position: raise RuntimeError('read-only cursor changed')
            if not torch.equal(actual_cache,expected_cache): raise RuntimeError('KV append changed the wrong bytes')
            x,y=output.float(),ref.float()
            if not (torch.isfinite(x).all() and torch.isfinite(y).all()): raise RuntimeError('nonfinite GQA output')
            matches=int((output.view(torch.int16)==ref.view(torch.int16)).sum())
            row={'position':position,'matching_bf16':matches,'elements':4096,
                 'max_abs':float((x-y).abs().max()),'cosine':float(torch.nn.functional.cosine_similarity(x.flatten(),y.flatten(),dim=0))}
            results.append(row)
            if matches!=4096: raise RuntimeError('GQA byte parity failed: '+json.dumps(row))
        # An invalid position must be rejected before touching cache/output.
        before=actual_cache.clone()
        status=lib.mirage_qwen_gqa_test_launch(handle,q.data_ptr(),k.data_ptr(),v.data_ptr(),
            actual_cache.data_ptr(),output.data_ptr(),workspace.data_ptr(),8192,
            torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        if status==0 or not torch.equal(before,actual_cache): raise RuntimeError('invalid position was not rejected')
        if a.device_position:
            before_out=output.view(torch.int16).clone()
            before_scratch=workspace.clone()
            rejected=[cursor.data_ptr()+1,(1<<(ctypes.sizeof(ctypes.c_void_p)*8))-8]
            for value in (output,actual_cache,workspace):
                rejected.extend((value.data_ptr(),value.data_ptr()+value.numel()*value.element_size()-8))
            for pointer in rejected:
                status=lib.mirage_qwen_gqa_test_launch_tokens_cursor(handle,q.data_ptr(),k.data_ptr(),v.data_ptr(),
                    actual_cache.data_ptr(),output.data_ptr(),workspace.data_ptr(),0,1,stream.cuda_stream,pointer)
                torch.cuda.synchronize()
                if (status!=1 or not torch.equal(before,actual_cache) or
                        not torch.equal(before_out,output.view(torch.int16)) or not torch.equal(before_scratch,workspace)):
                    raise RuntimeError('invalid cursor reached writable storage')
        print(json.dumps({'cases':results,'fa2_sha256':expected_dso,'device_position':a.device_position,
            'cursor_readonly_and_invalid_ranges_checked':a.device_position,'invalid_position_rejected':True,
            'graph_replay_checked':False,'model_execution_proven':False},sort_keys=True))
    finally:
        torch.cuda.synchronize()
        lib.mirage_qwen_gqa_test_destroy(handle)

if __name__=='__main__': main()
