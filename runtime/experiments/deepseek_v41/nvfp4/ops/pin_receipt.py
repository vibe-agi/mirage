"""pin_receipt.py TAG RANK: add rebuilt test/harness pins to latest-TAG-rankRANK/diagnostic-build.json."""
import hashlib, json, sys
from pathlib import Path
base = Path('/home/mirage/mirage-nvfp4-20261008')
tag, rank = sys.argv[1], int(sys.argv[2])
out = base / f'latest-{tag}-rank{rank}'
def pin(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return {'path': str(p), 'bytes': p.stat().st_size, 'sha256': h.hexdigest()}
PINS = {'nvfp4_ffn_test': 'native/backends/deepseek_v41_ffn/mirage_deepseek_v41_nvfp4_ffn_test',
        'fp8_gemv_test': 'native/backends/deepseek_v41_ffn/mirage_deepseek_v41_fp8_gemv_test',
        'target_manifest_test': 'native/experiments/deepseek_v41/serve/mirage_deepseek_v41_target_manifest_test',
        'session_backend_service_test': 'native/modules/model_runtime/mirage_session_backend_service_test',
        'cursor_backend_harness': 'native/modules/model_runtime/mirage_cursor_backend_harness',
        'engram_hash_driver_test': 'native/backends/deepseek_v41_ffn/mirage_deepseek_v41_engram_hash_driver_test',
        'nvfp4_descriptor_contract_test': 'native/backends/deepseek_v41_ffn/mirage_deepseek_v41_nvfp4_descriptor_contract_test',
        'cursor_backend_service_test': 'native/modules/model_runtime/mirage_cursor_backend_service_test'}
path = out / 'diagnostic-build.json'
r = json.loads(path.read_text()); assert r['exit_code'] == 0
for key, rel in PINS.items(): r[key] = pin(out / rel)
path.write_text(json.dumps(r, indent=2) + '\n')
print(rank, r['source_commit'][:12], {k: r[k]['sha256'][:10] for k in PINS})
