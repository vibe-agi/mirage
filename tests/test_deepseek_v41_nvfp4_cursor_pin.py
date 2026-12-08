"""Exercise receipt pinning and generated diagnostic metadata on local files only."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest

OPS = Path(__file__).resolve().parents[1] / 'runtime/experiments/deepseek_v41/nvfp4/ops'
TAG = 'abcdef012345'
CURSOR = 'native/modules/model_runtime/mirage_cursor_backend_harness'
ARTIFACTS = {
    'native': 'native/experiments/deepseek_v41/layer0_ffn/mirage_deepseek_v41_serve',
    'frontend': 'target/release/mirage-model-server',
    'nvfp4_ffn_test': 'native/backends/deepseek_v41_ffn/mirage_deepseek_v41_nvfp4_ffn_test',
    'fp8_gemv_test': 'native/backends/deepseek_v41_ffn/mirage_deepseek_v41_fp8_gemv_test',
    'target_manifest_test': 'native/experiments/deepseek_v41/serve/mirage_deepseek_v41_target_manifest_test',
    'session_backend_service_test': 'native/modules/model_runtime/mirage_session_backend_service_test',
    'cursor_backend_harness': CURSOR,
    'engram_hash_driver_test': 'native/backends/deepseek_v41_ffn/mirage_deepseek_v41_engram_hash_driver_test',
    'nvfp4_descriptor_contract_test': 'native/backends/deepseek_v41_ffn/mirage_deepseek_v41_nvfp4_descriptor_contract_test',
    'cursor_backend_service_test': 'native/modules/model_runtime/mirage_cursor_backend_service_test',
}
REQUIRED_PINS = ('cursor_backend_harness', 'engram_hash_driver_test',
                 'nvfp4_descriptor_contract_test', 'cursor_backend_service_test')


def load_build():
    spec = importlib.util.spec_from_file_location('diagnostic_build', OPS.parent / 'build.py')
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    return build


def put(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def pin(path):
    data = path.read_bytes()
    return {'path': str(path), 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def run_ops(name, base, argv, monkeypatch):
    def local_path(*args, **kwargs):
        if args == ('/home/mirage/mirage-nvfp4-20261008',):
            return base
        return type(base)(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr('pathlib.Path', local_path)
        patch.setattr(sys, 'argv', [name, *argv])
        runpy.run_path(str(OPS / name), run_name='__main__')


def test_pin_receipt_emits_all_published_native_pins(tmp_path, monkeypatch):
    out = tmp_path / f'latest-{TAG}-rank0'
    for rel in ARTIFACTS.values():
        put(out / rel, b'fresh rebuilt executable')
    path = out / 'diagnostic-build.json'
    path.write_text(json.dumps({'exit_code': 0, 'source_commit': TAG + '0' * 28,
                               'native': pin(out / ARTIFACTS['native']),
                               'frontend': pin(out / ARTIFACTS['frontend'])}))

    run_ops('pin_receipt.py', tmp_path, [TAG, '0'], monkeypatch)

    receipt = json.loads(path.read_text())
    assert set(load_build().NATIVE_TARGETS) <= {
        Path(value['path']).name for value in receipt.values()
        if isinstance(value, dict) and 'path' in value}
    for key in ARTIFACTS:
        assert receipt[key] == pin(out / ARTIFACTS[key])


def historical_template():
    """Use the checked-in verifier; undo only the prior generator's additions.

    The production generator consumes an external historical operator. Deriving
    that input locally keeps the real diagnostic body under test without a host
    checkout, a frozen deployment, or a duplicate verifier implementation.
    """
    source = (OPS / 'operator_colsplit2.py').read_text()
    tree = ast.parse(source)
    diagnostic = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                      and n.name == 'diagnostic_rebuild')
    loop = next(n for n in ast.walk(diagnostic) if isinstance(n, ast.For)
                and ast.unparse(n.target) == '(key, name)')
    lines = source.splitlines(keepends=True)
    del lines[loop.lineno - 1:loop.end_lineno]
    source = ''.join(lines)
    for newer, older in (
        ('7f43478ed55f', '76c5cbd13bf2'),
        ('colsplit2-ea69a7b-inputs', 'task7d4-actual-release-inputs-pairjoin'),
        ('colsplit2-ea69a7b-ordered-pair', 'task7d4-actual-ordered-pair-pairjoin'),
        ("'fp8_gemv_test','target_manifest_test','session_backend_service_test'", "'fp8_gemv_test'"),
        (' TP2 routed-expert column split (colsplit2); 20 s telemetry grace;', ''),
        ('from mirage_prefill_policy import apply_prefill_policy\n', ''),
        ("    prefill_policy = apply_prefill_policy(manifest, BASE/'prefill-policy.json')\n", ''),
        ("    if prefill_policy is not None:\n        g.put(state/'prefill-policy.json', prefill_policy)\n", ''),
    ):
        source = source.replace(newer, older)
    return source


@pytest.fixture
def diagnostic(tmp_path, monkeypatch):
    manifest = {'hosts': []}
    release = {'build_id': 'original-pair', 'identity': {'hosts': []}}
    for rank in (0, 1):
        out = tmp_path / f'latest-{TAG}-rank{rank}'
        files = [*ARTIFACTS.values(), 'native/unchanged-library.so',
                 'native/resident-aot/artifacts.json', 'native/resident-aot/kernel.cubin']
        for rel in files:
            put(out / rel, b'old published bytes')
        inventory = {'files': [dict(pin(out / rel), path=rel) for rel in files]}
        old_inventory = tmp_path / f'original-rank{rank}.json'
        old_inventory.write_text(json.dumps(inventory))
        for key, rel in ARTIFACTS.items():
            put(out / rel, f'rebuilt {key} rank{rank}'.encode())
        cubin = out / 'native/resident-aot/kernel.cubin'
        put(cubin, b'rebuilt cubin')
        aot = {'artifact_set_id': 'fresh-aot', 'artifacts': [
            {'relative_path': 'kernel.cubin', 'bytes': cubin.stat().st_size,
             'cubin_sha256': pin(cubin)['sha256']}]}
        (out / 'native/resident-aot/artifacts.json').write_text(json.dumps(aot))
        # Supply a fresh receipt independently to isolate the generated consumer
        # from pin_receipt.py, which has its own executable regression above.
        receipt = {'exit_code': 0, 'source_commit': TAG + '0' * 28,
                   **{key: pin(out / rel) for key, rel in ARTIFACTS.items()}}
        (out / 'diagnostic-build.json').write_text(json.dumps(receipt))
        manifest['hosts'].append({'rank': rank, 'python': sys.executable,
                                  'build_host': {'artifact_bundle': {'inventory': {'path': str(old_inventory)}}}})
        release['identity']['hosts'].append({
            'local_build_id': f'original-rank{rank}', 'aot': {},
            'artifacts': [dict(row, name=Path(row['path']).name)
                          for row in inventory['files'] if row['path'] in ARTIFACTS.values()],
        })
    (tmp_path / 'llc2-76c5cbd13bf2-operator.py').write_text(historical_template())
    for rel in ('colsplit2-ea69a7b-inputs/generation-draft-unresolved.json',
                'colsplit2-ea69a7b-ordered-pair/release.json'):
        put(tmp_path / rel, b'{}')
    (tmp_path / f'latest-{TAG}-source').mkdir()
    run_ops('make_operator.py', tmp_path, [TAG], monkeypatch)
    generated = ast.parse((tmp_path / f'llc2-{TAG}-operator.py').read_text())
    function = next(n for n in generated.body if isinstance(n, ast.FunctionDef)
                    and n.name == 'diagnostic_rebuild')

    def command(host, argv, *, seconds):
        result = subprocess.run(argv, capture_output=True, text=True, timeout=seconds)
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    def publish(path, value):
        path.write_text(json.dumps(value))

    build = load_build()
    namespace = dict(BASE=tmp_path, Path=Path, build=build,
                     d=SimpleNamespace(ADAPTER=SimpleNamespace(command=command),
                                       publish_json=publish, descriptor=pin))
    exec(compile(ast.Module(body=[function], type_ignores=[]), 'generated-operator', 'exec'), namespace)
    return tmp_path, manifest, release, namespace['diagnostic_rebuild']


def restore_published_artifacts(base, rank):
    out = base / f'latest-{TAG}-rank{rank}'
    path = out / 'diagnostic-build.json'
    receipt = json.loads(path.read_text())
    for key in REQUIRED_PINS:
        put(out / ARTIFACTS[key], b'old published bytes')
        receipt[key] = pin(out / ARTIFACTS[key])
    path.write_text(json.dumps(receipt))


@pytest.mark.parametrize('unchanged_artifacts', [False, True])
def test_generated_operator_pins_rebuilt_inventory_and_both_release_hosts(diagnostic, unchanged_artifacts):
    base, manifest, release, rebuild = diagnostic
    if unchanged_artifacts:
        for rank in (0, 1):
            restore_published_artifacts(base, rank)
    updated = rebuild(manifest, release)

    for rank, assigned in enumerate(updated['identity']['hosts']):
        assert set(load_build().NATIVE_TARGETS) <= {row['name'] for row in assigned['artifacts']}
        out = base / f'latest-{TAG}-rank{rank}'
        inventory = json.loads((out / 'diagnostic-artifact-inventory.json').read_text())
        for key, rel in ARTIFACTS.items():
            expected = pin(out / rel)
            row = next(row for row in inventory['files'] if row['path'] == rel)
            assert row == dict(expected, path=rel)
            artifact = next(row for row in assigned['artifacts'] if row['name'] == Path(rel).name)
            assert (artifact['bytes'], artifact['sha256']) == (expected['bytes'], expected['sha256'])
        cubin = assigned['aot']['cubins'][0]
        assert cubin == dict(pin(out / 'native/resident-aot/kernel.cubin'),
                             path='native/resident-aot/kernel.cubin')
        assert assigned['base_local_build_id'] == f'original-rank{rank}'
    assert updated['state'] == 'diagnostic_unqualified'
    assert (base / f'latest-{TAG}-release-v2.json').is_file()


@pytest.mark.parametrize('key', REQUIRED_PINS)
@pytest.mark.parametrize('unchanged_artifacts', [False, True])
@pytest.mark.parametrize('corruption', ['unrelated', 'bytes', 'sha256', 'path', 'missing', 'path_and_identity'])
def test_generated_operator_rejects_unaccounted_or_mismatched_pin(diagnostic, corruption, unchanged_artifacts, key):
    base, manifest, release, rebuild = diagnostic
    if unchanged_artifacts:
        for rank in (0, 1):
            restore_published_artifacts(base, rank)
    out = base / f'latest-{TAG}-rank0'
    receipt_path = out / 'diagnostic-build.json'
    receipt = json.loads(receipt_path.read_text())
    if corruption == 'unrelated':
        put(out / 'native/unchanged-library.so', b'unaccounted rebuild')
    elif corruption == 'missing':
        del receipt[key]
    elif corruption == 'path_and_identity':
        receipt[key] = {
            'path': str(out / 'wrong-harness'), 'bytes': 1, 'sha256': '0' * 64,
        }
    else:
        receipt[key][corruption] = {
            'bytes': 1, 'sha256': '0' * 64, 'path': str(out / 'wrong-harness'),
        }[corruption]
    receipt_path.write_text(json.dumps(receipt))

    rejected = 'native/unchanged-library.so' if corruption == 'unrelated' else 'AssertionError'
    with pytest.raises(AssertionError, match=rejected):
        rebuild(manifest, release)

    assert not (out / 'diagnostic-artifact-inventory.json').exists()
    assert not (base / f'latest-{TAG}-release-v2.json').exists()
