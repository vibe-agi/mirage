"""Offline build gates and driver wiring without containers or toolchains."""
import hashlib
import importlib.util
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest


OPS = Path(__file__).resolve().parents[1] / 'runtime/experiments/deepseek_v41/nvfp4/ops'


def load_checks():
    path = OPS / 'build_checks.py'
    assert path.is_file(), 'the check lists must be importable independently of the build driver'
    spec = importlib.util.spec_from_file_location('build_checks', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_check_lists_import_without_argv_or_launching_commands(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('importing check lists must not launch a process')

    monkeypatch.setattr(sys, 'argv', [])
    monkeypatch.setattr(subprocess, 'run', forbidden)
    module = load_checks()
    for checks in (module.native_checks(), module.rust_checks()):
        assert json.loads(json.dumps(checks)) == checks
        assert len({name for name, _, _ in checks}) == len(checks)
        for name, argv, timeout in checks:
            assert name and argv
            assert all(isinstance(arg, str) for arg in argv)
            assert isinstance(timeout, int) and 0 < timeout <= 2400
            assert Path(argv[0]).name != 'docker'


def test_native_configures_before_build():
    checks = load_checks().native_checks()
    names = [row[0] for row in checks]
    assert names.index('native-configure') < names.index('native-build')
    assert next(argv for name, argv, _ in checks if name == 'native-configure') == [
        'cmake', '-S', '/workspace/src/runtime', '-B', '/workspace/output/native']


def test_native_builds_every_published_artifact():
    spec = importlib.util.spec_from_file_location('published_build', OPS.parent / 'build.py')
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    argv = next(argv for name, argv, _ in load_checks().native_checks() if name == 'native-build')
    assert set(build.NATIVE_TARGETS) <= set(argv[6:])


@pytest.mark.parametrize('target,directory', [
    ('mirage_tp2_speculation_test', 'modules/tp2_serving'),
    ('mirage_deepseek_v41_speculation_policy_test', 'experiments/deepseek_v41/serve'),
    ('mirage_session_backend_service_test', 'modules/model_runtime'),
    ('mirage_cursor_backend_service_test', 'modules/model_runtime'),
    ('mirage_deepseek_v41_nvfp4_descriptor_contract_test', 'backends/deepseek_v41_ffn'),
])
def test_native_builds_and_runs_correctness_gate(target, directory):
    checks = load_checks().native_checks()
    build_argv = next(argv for name, argv, _ in checks if name == 'native-build')
    assert target in build_argv
    assert any(argv == [f'/workspace/output/native/{directory}/{target}']
               for _, argv, _ in checks)


def test_existing_native_build_targets_and_checks_keep_resource_limits():
    checks = load_checks().native_checks()
    argv, timeout = next((argv, timeout) for name, argv, timeout in checks if name == 'native-build')
    assert argv[:7] == ['cmake', '--build', '/workspace/output/native', '--parallel', '2', '--target',
                       'mirage_deepseek_v41_serve']
    assert timeout == 2400
    assert set(argv[6:]) >= {
        'mirage_deepseek_v41_serve', 'mirage_deepseek_v41_nvfp4_ffn_test',
        'mirage_deepseek_v41_fp8_gemv_test', 'mirage_tp2_serving_test',
        'mirage_deepseek_v41_session_state_test', 'mirage_deepseek_v41_target_manifest_test',
        'mirage_session_backend_service_test', 'mirage_deepseek_v41_nvfp4_colsplit_prefill_test',
        'mirage_cursor_backend_harness', 'mirage_cursor_backend_service_test',
        'mirage_deepseek_v41_prefill_ffn_test', 'mirage_deepseek_v41_prefill_colsplit_waves_test',
        'mirage_deepseek_v41_prefill_driver_test', 'mirage_deepseek_v41_joint_decode_driver_test',
        'mirage_deepseek_v41_prefill_plan_test',
    }
    for row in [
        ['checkpoint-tests', ['/workspace/output/native/modules/tp2_serving/mirage_tp2_serving_test'], 90],
        ['session-tests', ['/workspace/output/native/experiments/deepseek_v41/serve/mirage_deepseek_v41_session_state_test'], 90],
        ['target-manifest-tests', ['/workspace/output/native/experiments/deepseek_v41/serve/mirage_deepseek_v41_target_manifest_test'], 90],
        ['cursor-backend-tests', ['/workspace/output/native/modules/model_runtime/mirage_cursor_backend_service_test'], 90],
        ['descriptor-contract-tests', ['/workspace/output/native/backends/deepseek_v41_ffn/mirage_deepseek_v41_nvfp4_descriptor_contract_test'], 90],
        ['colsplit-waves-tests', ['/workspace/output/native/backends/deepseek_v41_ffn/mirage_deepseek_v41_prefill_colsplit_waves_test'], 300],
        ['prefill-driver-tests', ['/workspace/output/native/experiments/deepseek_v41/serve/mirage_deepseek_v41_prefill_driver_test'], 300],
        ['joint-driver-tests', ['/workspace/output/native/experiments/deepseek_v41/serve/mirage_deepseek_v41_joint_decode_driver_test'], 300],
        ['prefill-plan-tests', ['/workspace/output/native/experiments/deepseek_v41/serve/mirage_deepseek_v41_prefill_plan_test'], 300],
    ]:
        assert row in checks


def test_rust_keeps_locked_offline_lib_bin_and_release_checks():
    common = ['--locked', '--offline', '--manifest-path',
              '/workspace/src/runtime/services/deepseek_v41_agent/Cargo.toml',
              '--jobs', '4', '--config', '/inputs/config.toml']
    assert load_checks().rust_checks() == [
        ['frontend-lib-tests', ['/opt/rust/bin/cargo', 'test', *common, '--lib'], 300],
        ['frontend-bin-tests', ['/opt/rust/bin/cargo', 'test', *common, '--bin', 'mirage-model-server'], 300],
        ['frontend-build', ['/opt/rust/bin/cargo', 'build', *common, '--release', '--bin', 'mirage-model-server'], 600],
    ]


@pytest.mark.parametrize('prior_prefix', [None, 'previous-attempt'])
def test_driver_uses_check_lists_and_bounds_full_phase_timeout(tmp_path, monkeypatch, prior_prefix):
    checks_module = load_checks()
    commit = 'a' * 40
    tag = 'latest-' + commit[:12]
    source = tmp_path / (tag + '-source')
    source.mkdir()
    (source / 'input.txt').write_text('committed input')
    archive = tmp_path / (tag + '.tar')
    archive.write_bytes(b'committed source archive')
    old = tmp_path / ((prior_prefix or 'first-model-perf-balanced') + '-rank1')
    for name in ('native', 'target', 'cargo-home', 'runtime-libraries'):
        (old / name).mkdir(parents=True)
    native = old / 'native/experiments/deepseek_v41/layer0_ffn/mirage_deepseek_v41_serve'
    frontend = old / 'target/release/mirage-model-server'
    for executable in (native, frontend):
        executable.parent.mkdir(parents=True, exist_ok=True)
        executable.write_bytes(b'built executable')
    for name in ('runtime-closure.json', 'native-consumed-files.json'):
        (old / name).write_text('{}')
    if prior_prefix:
        prior_source = tmp_path / (prior_prefix + '-source')
        prior_source.mkdir()
        (prior_source / 'input.txt').write_text('committed input')
    original = tmp_path / 'task7d2-local-540dfce-rank1'
    original.mkdir()
    for language in ('native', 'rust'):
        (original / ('rank1-' + language + '.launch.json')).write_text(json.dumps({'argv': [
            'test-container-runner', '--name', 'old-name', '--label', 'old-label',
            '-v', '/old/src:/workspace/src:ro', '-v', '/old/out:/workspace/output:rw',
            '-v', '/old/config:/inputs/config.toml:ro', 'runner', '[]']}))
    out = tmp_path / (tag + '-rank1')
    launches = []

    def run(argv, **kwargs):
        if argv[0] == 'cp':
            assert argv[:3] == ['cp', '-a', '--reflink=auto']
            shutil.copytree(argv[3], argv[4])
        else:
            assert argv[0] == 'test-container-runner'
            launches.append((argv, kwargs['timeout']))
            for name, _, _ in json.loads(argv[-1]):
                (out / (name + '.json')).write_text(json.dumps({'exit_code': 0}))
        return SimpleNamespace(returncode=0)

    class LocalPath(type(tmp_path)):
        def __new__(cls, *args, **kwargs):
            if args == ('/home/mirage/mirage-nvfp4-20261008',):
                return tmp_path
            return super().__new__(cls, *args, **kwargs)

    monkeypatch.syspath_prepend(str(OPS))
    monkeypatch.setattr(subprocess, 'run', run)
    monkeypatch.setattr(sys, 'argv', ['build_tree.py', '1', commit] + ([prior_prefix] if prior_prefix else []))
    with monkeypatch.context() as driver_patch:
        driver_patch.setattr('pathlib.Path', LocalPath)
        runpy.run_path(str(OPS / 'build_tree.py'), run_name='__main__')
    assert len(launches) == 2
    for (argv, timeout), checks, language in zip(
        launches, (checks_module.native_checks(), checks_module.rust_checks()), ('native', 'rust')
    ):
        assert json.loads(argv[-1]) == checks
        phase_budget = sum(row[2] for row in checks)
        assert phase_budget < timeout <= phase_budget + 600
        assert f'{source}:/workspace/src:ro' in argv
        assert f'{out}:/workspace/output:rw' in argv
        assert f'{original}/vendor-config.toml:/inputs/config.toml:ro' in argv
        assert f'mirage-{tag}-{language}-r1' in argv
    receipt = json.loads((out / 'diagnostic-build.json').read_text())
    assert receipt['kind'] == 'latest-source-build'
    assert receipt['source_commit'] == commit
    assert receipt['source_archive'] == {'path': str(archive), 'bytes': archive.stat().st_size,
                                         'sha256': hashlib.sha256(archive.read_bytes()).hexdigest()}
    assert receipt['rank'] == 1 and receipt['exit_code'] == 0
    assert receipt['argv'] == [argv for argv, _ in launches]
    assert [row['name'] for row in receipt['phases']] == [
        row[0] for row in checks_module.native_checks() + checks_module.rust_checks()]
    assert receipt['native']['path'] == str(out / native.relative_to(old))
    assert receipt['frontend']['path'] == str(out / frontend.relative_to(old))
    with monkeypatch.context() as driver_patch:
        driver_patch.setattr('pathlib.Path', LocalPath)
        with pytest.raises(AssertionError):
            runpy.run_path(str(OPS / 'build_tree.py'), run_name='__main__')
    assert len(launches) == 2, 'an existing output must not be reused'
