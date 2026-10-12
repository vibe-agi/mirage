"""mk_colsplit_operator.py NEW_TAG: llc2-NEW_TAG-operator.py from the EP2 operator
llc2-76c5cbd13bf2-operator.py, starting the colsplit2 generation (its draft and
ordered-pair release from runtime/experiments/deepseek_v41/nvfp4/colsplit.py)."""
import sys
from pathlib import Path
base = Path('/home/null/mirage-nvfp4-20261008')
new = sys.argv[1]
assert len(new) == 12 and all(c in '0123456789abcdef' for c in new)
s = (base / 'llc2-76c5cbd13bf2-operator.py').read_text()
assert s.count('76c5cbd13bf2') == 6, s.count('76c5cbd13bf2')
s = s.replace('76c5cbd13bf2', new)
for old, repl in (
        ("BASE/'task7d4-actual-release-inputs-pairjoin/generation-draft-unresolved.json'",
         "BASE/'colsplit2-ea69a7b-inputs/generation-draft-unresolved.json'"),
        ("BASE/'task7d4-actual-ordered-pair-pairjoin/release.json'",
         "BASE/'colsplit2-ea69a7b-ordered-pair/release.json'")):
    assert s.count(old) == 1, old
    s = s.replace(old, repl)
for path in ('colsplit2-ea69a7b-inputs/generation-draft-unresolved.json', 'colsplit2-ea69a7b-ordered-pair/release.json',
             f'latest-{new}-source', f'latest-{new}-rank0/diagnostic-build.json'):
    assert (base / path).exists(), path
s = s.replace("lease sequence window; tolerant renewals;",
              "lease sequence window; tolerant renewals; TP2 routed-expert column split (colsplit2); 20 s telemetry grace;")
# Rebuilt test binaries the artifact inventory pins (pin_receipt.py keys).
old = "for key in ('native','frontend','nvfp4_ffn_test','fp8_gemv_test') if key in receipt}"
assert s.count(old) == 1
s = s.replace(old, "for key in ('native','frontend','nvfp4_ffn_test','fp8_gemv_test','target_manifest_test','session_backend_service_test') if key in receipt}")
old = "        if gemv is not None and 'fp8_gemv_test' in receipt:\n            gemv.update(bytes=receipt['fp8_gemv_test']['bytes'],sha256=receipt['fp8_gemv_test']['sha256'])\n"
assert s.count(old) == 1
s = s.replace(old, old + "        for key, name in (('target_manifest_test','mirage_deepseek_v41_target_manifest_test'),\n"
              "                          ('session_backend_service_test','mirage_session_backend_service_test')):\n"
              "            row = next((r for r in assigned['artifacts'] if r['name']==name), None)\n"
              "            if row is not None and key in receipt:\n"
              "                row.update(bytes=receipt[key]['bytes'],sha256=receipt[key]['sha256'])\n")
compile(s, 'operator', 'exec')
(base / f'llc2-{new}-operator.py').write_text(s)
print('operator', f'llc2-{new}-operator.py', s.count(new), 'tag refs')
