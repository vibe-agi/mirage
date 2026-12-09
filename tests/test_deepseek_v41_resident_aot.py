"""Offline orchestration tests; synthetic ELF/fake nvcc cannot qualify CUDA execution."""
import importlib.util
import hashlib
import json
import os
import shutil
import struct
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AOT = ROOT / 'runtime/backends/deepseek_v41_ffn/aot'
spec = importlib.util.spec_from_file_location('resident_aot', AOT / 'generate.py')
aot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aot)


def elf(entries, arch=121, machine=190):
    strings = b'\0' + b''.join(e.encode() + b'\0' for e in entries)
    syms = bytes(24)
    off = 1
    for entry in entries:
        syms += struct.pack('<IBBHQQ', off, 0x12, 0x10, 1, 0, 1)
        off += len(entry) + 1
    header = struct.pack('<16sHHIQQQIHHHHHH', b'\x7fELF\x02\x01\x01\x41\x08' + bytes(7),
                         2, machine, 1, 0, 0, 64, 0x0a000002 | (arch << 8), 64, 0, 0, 64, 4, 0)
    sections = bytes(64)
    sections += struct.pack('<IIQQQQIIQQ', 0, 1, 4, 0, 320, 0, 0, 0, 1, 0)
    sections += struct.pack('<IIQQQQIIQQ', 0, 3, 0, 0, 320, len(strings), 0, 0, 1, 0)
    sections += struct.pack('<IIQQQQIIQQ', 0, 2, 0, 0, 320 + len(strings), len(syms), 2, 0, 8, 24)
    return header + sections + strings + syms


@pytest.fixture
def inputs(tmp_path):
    root = tmp_path / 'backend'
    manifest = json.loads((AOT / 'manifest.json').read_text())
    base = root / 'aot'
    base.mkdir(parents=True)
    for entry in manifest['sources']:
        source = base / entry['path']
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text('// fake source\n')
        entry['bytes'] = source.stat().st_size
        entry['sha256'] = aot.sha256(source)
        entry['headers'] = []
    for item in manifest['licenses']:
        path = base / item['path']
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(AOT / item['path'], path)
    wheel = tmp_path / 'headers.whl'
    with zipfile.ZipFile(wheel, 'w') as archive:
        archive.writestr('tilelang/src/tl_templates/fake.h', '// header\n')
        archive.writestr('tilelang/3rdparty/cutlass/include/cutlass/fake.h', '// cutlass\n')
        archive.writestr('tilelang-0.1.12.dist-info/licenses/LICENSE', 'MIT')
    manifest['wheel']['bytes'] = wheel.stat().st_size
    manifest['wheel']['sha256'] = aot.sha256(wheel)
    with zipfile.ZipFile(wheel) as archive:
        selected = [{'path': n, 'bytes': len(archive.read(n)), 'sha256': hashlib.sha256(archive.read(n)).hexdigest()} for n in sorted(archive.namelist())]
    manifest['wheel']['selected_files'] = len(selected)
    manifest['wheel']['selected_inventory_id'] = aot.identity('mirage.v41.resident-aot-headers.v1', selected)
    path = base / 'manifest.json'
    path.write_text(json.dumps(manifest))
    toolkit = tmp_path / 'cuda'
    (toolkit / 'bin').mkdir(parents=True)
    host = tmp_path / 'host'
    host.mkdir()
    provenance = tmp_path / 'toolchain.json'
    provenance.write_text(json.dumps({'schema': 'mirage.v41.aot-toolchain.v1', 'inputs': [
        {'name': 'synthetic-test-toolchain', 'sha256': 'a' * 64}]}))
    nvcc = toolkit / 'bin/nvcc'
    host_cxx = host / 'g++'
    host_cxx.write_text('#!/usr/bin/python3\nimport pathlib, sys\nprint("13.3.0" if "-dumpfullversion" in sys.argv else pathlib.Path(__file__).resolve())\n')
    host_cxx.chmod(0o755)
    entries = {e['symbol']: e['entries'] for e in manifest['sources']}
    images = {symbol: elf(exports).hex() for symbol, exports in entries.items()}
    nvcc.write_text('''#!/usr/bin/python3
import json, os, pathlib, sys
args = sys.argv[1:]
if '--version' in args:
    print('Cuda compilation tools, release 13.0, V13.0.88'); sys.exit(0)
assert not any(k in os.environ for k in ['NVCC_PREPEND_FLAGS', 'CPATH', 'CUDA_VISIBLE_DEVICES'])
out = pathlib.Path(args[args.index('-o') + 1])
source = pathlib.Path(next(a for a in args if a.endswith('.cu')))
if '-M' in args:
    out.write_text('artifact: ' + str(source) + '\\n'); sys.exit(0)
images = json.loads(%r)
name = out.stem
out.write_bytes(bytes.fromhex(images[name]))
''' % json.dumps(images))
    nvcc.chmod(0o755)
    return dict(manifest=path, tilelang_wheel=wheel, nvcc=nvcc, host_cxx=host_cxx,
                toolkit_root=toolkit, host_include_roots=[host],
                toolchain_provenance=provenance, output=tmp_path / 'output')


def test_candidate_build_and_embed_are_bound_to_full_hashes(inputs, tmp_path, monkeypatch):
    monkeypatch.setenv('NVCC_PREPEND_FLAGS', '-use_fast_math')
    monkeypatch.setenv('CPATH', '/private/tilelang')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    receipt = aot.generate_aot(**inputs)
    assert len(receipt['artifacts']) == 27
    assert receipt['mode'] == 'public-source'
    assert receipt['validation'] == {'cpu_build': 'passed', 'gpu_execution': 'not_run'}
    assert not {'qualified', 'admitted'} & receipt.keys()
    assert aot.validate_aot_artifacts(manifest=inputs['manifest'], artifacts=inputs['output'] / 'artifacts.json') == receipt
    header = tmp_path / 'embedded.hpp'
    aot.embed(manifest=inputs['manifest'], artifacts=inputs['output'] / 'artifacts.json',
              symbol='shared_up', output=header, cmake=Path(shutil.which('cmake')),
              embed_script=ROOT / 'runtime/cmake/embed_cubin.cmake')
    artifact = next(r for r in receipt['artifacts'] if r['symbol'] == 'shared_up')
    assert artifact['cubin_sha256'] in header.read_text()
    monkeypatch.chdir(tmp_path)
    aot.embed(manifest=inputs['manifest'].relative_to(tmp_path), artifacts=(inputs['output'] / 'artifacts.json').relative_to(tmp_path),
              symbol='shared_up', output=Path('relative.hpp'), cmake=Path(shutil.which('cmake')),
              embed_script=ROOT / 'runtime/cmake/embed_cubin.cmake')
    assert artifact['cubin_sha256'] in Path('relative.hpp').read_text()
    assert artifact['cubin_sha256'] != json.loads(inputs['manifest'].read_text())['sources'][0]['legacy_cubin_sha256']


@pytest.mark.parametrize('change', ['source', 'missing_source', 'wheel', 'symbol', 'license', 'output_escape'])
def test_input_rejection_before_compilation(inputs, change):
    manifest = json.loads(inputs['manifest'].read_text())
    source = inputs['manifest'].parent / manifest['sources'][0]['path']
    if change == 'source': source.write_text('changed')
    elif change == 'missing_source': source.unlink()
    elif change == 'wheel': inputs['tilelang_wheel'].write_bytes(b'wrong wheel')
    elif change == 'license': (inputs['manifest'].parent / manifest['licenses'][0]['path']).write_text('changed')
    elif change == 'symbol':
        manifest['sources'][0]['symbol'] = 'unexpected'
        inputs['manifest'].write_text(json.dumps(manifest))
    else:
        manifest['sources'][0]['path'] = '../../escaped.cu'
        inputs['manifest'].write_text(json.dumps(manifest))
    with pytest.raises((ValueError, FileNotFoundError)):
        aot.generate_aot(**inputs)
    assert not (inputs['output'] / 'artifacts.json').exists()


@pytest.mark.parametrize('name', ['../escape', '/absolute', 'tilelang/src/../escape', 'tilelang/src/fake.h'])
def test_unsafe_and_duplicate_wheel_paths_fail(inputs, name):
    wheel = inputs['tilelang_wheel']
    with zipfile.ZipFile(wheel, 'a') as archive:
        archive.writestr(name, 'x')
        if name.endswith('fake.h'):
            with pytest.warns(UserWarning, match='Duplicate name'): archive.writestr(name, 'duplicate')
    manifest = json.loads(inputs['manifest'].read_text())
    manifest['wheel'].update(bytes=wheel.stat().st_size, sha256=aot.sha256(wheel))
    inputs['manifest'].write_text(json.dumps(manifest))
    with pytest.raises(ValueError): aot.generate_aot(**inputs)


@pytest.mark.parametrize('kind', ['failure', 'missing', 'wrong_arch', 'missing_export'])
def test_compiler_failure_removes_stale_success_receipt(inputs, kind):
    aot.generate_aot(**inputs)
    nvcc = inputs['nvcc']
    text = nvcc.read_text()
    if kind == 'failure': text = text.replace('out.write_bytes(', 'sys.exit(2)\nout.write_bytes(')
    elif kind == 'missing': text = text.replace('out.write_bytes(', 'sys.exit(0)\nout.write_bytes(')
    else:
        bad = elf(['not_an_entry'], arch=120 if kind == 'wrong_arch' else 121).hex()
        text = text.replace('bytes.fromhex(images[name])', f'bytes.fromhex({bad!r})')
    nvcc.write_text(text)
    with pytest.raises((ValueError, FileNotFoundError, RuntimeError)): aot.generate_aot(**inputs)
    assert not (inputs['output'] / 'artifacts.json').exists()


@pytest.mark.parametrize('kind', ['artifact', 'receipt', 'header', 'extra_header', 'source'])
def test_reuse_or_embedding_rejects_tampering(inputs, kind):
    receipt = aot.generate_aot(**inputs)
    if kind == 'artifact':
        (inputs['output'] / receipt['artifacts'][0]['relative_path']).write_bytes(b'\x7fELFtampered')
    elif kind == 'receipt':
        receipt['artifacts'][0]['cubin_sha256'] = '0' * 64
        (inputs['output'] / 'artifacts.json').write_text(json.dumps(receipt))
    elif kind in ('header', 'extra_header'):
        path = inputs['output'] / 'headers/tilelang/src/tl_templates/fake.h'
        if kind == 'extra_header': path = path.with_name('extra.h')
        path.write_text('changed')
    else:
        manifest = json.loads(inputs['manifest'].read_text())
        (inputs['manifest'].parent / manifest['sources'][0]['path']).write_text('changed')
    with pytest.raises(ValueError):
        aot.validate_aot_artifacts(manifest=inputs['manifest'], artifacts=inputs['output'] / 'artifacts.json')


def test_shipped_manifest_and_legacy_contract():
    manifest = aot.validate_manifest(AOT / 'manifest.json')
    assert len([s for s in manifest['sources'] if s['kind'] == 'frozen']) == 21
    assert len([s for s in manifest['sources'] if s['kind'] == 'local']) == 6
    cmake = (AOT.parent / 'CMakeLists.txt').read_text()
    for source in manifest['sources']:
        assert source['legacy_cubin_sha256'] in cmake
    assert manifest['corrections'][0]['historical_sha256'] == '6d10e367325bbfef8650d2b4b289c8ed3091d1a1689498112729a829a1315fb'


@pytest.mark.parametrize('kind', ['wrong_type', 'wrong_signature', 'duplicate', 'missing'])
def test_engram_entry_selection_fails_closed(kind, tmp_path):
    item = next(s for s in json.loads((AOT / 'manifest.json').read_text())['sources'] if s['symbol'] == 'engram_hash')
    entries = item['entries'].copy()
    if kind == 'wrong_type': entries[0] = entries[0][:-1] + 'l'
    elif kind == 'wrong_signature': entries[0] = entries[0].replace('PKi', 'PKl')
    elif kind == 'duplicate': entries.append(entries[0].replace('4d43f497', '123abcde'))
    else: entries.pop()
    with pytest.raises(ValueError): aot.select_entries(item, entries)


def test_engram_receipt_and_embedded_exports_are_exact(inputs, tmp_path):
    receipt = aot.generate_aot(**inputs)
    record = next(r for r in receipt['artifacts'] if r['symbol'] == 'engram_hash')
    header = tmp_path / 'engram.hpp'
    aot.embed(manifest=inputs['manifest'], artifacts=inputs['output'] / 'artifacts.json',
              symbol='engram_hash', output=header, cmake=Path(shutil.which('cmake')),
              embed_script=ROOT / 'runtime/cmake/embed_cubin.cmake')
    for actual in record['entries'].values(): assert actual in header.read_text()
    record['entries']['update_cache'] = 'wrong'
    receipt['artifact_set_id'] = aot.identity(aot.SCHEMA, {'recipe_id': receipt['recipe_id'], 'artifacts': receipt['artifacts']})
    (inputs['output'] / 'artifacts.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='entry names'):
        aot.validate_aot_artifacts(manifest=inputs['manifest'], artifacts=inputs['output'] / 'artifacts.json')


def test_embedding_reuses_original_legacy_pin(tmp_path):
    import subprocess
    path = tmp_path / 'legacy.cubin'
    path.write_bytes(elf(['entry']))
    source = tmp_path / 'source.cu'; source.write_text('// source')
    result = subprocess.run(['cmake', f'-DINPUT={path}', f'-DSOURCE={source}',
                             f'-DOUTPUT={tmp_path / "legacy.hpp"}', '-DEXPECTED_SHA256=' + 'a' * 64,
                             '-DNAMESPACE=mirage::backends::deepseek_v41_ffn::embedded',
                             '-P', str(ROOT / 'runtime/cmake/embed_cubin.cmake')], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'SHA-256 differs' in result.stderr


def cmake_configure(tmp_path, inputs, mode, evidence=None, generator='Ninja', synthetic_build=False):
    import subprocess
    wrapper = tmp_path / 'cmake-source'; wrapper.mkdir(exist_ok=True)
    backend = tmp_path / 'backends' / 'cmake-backend'  # ../../cmake = the embed script
    if not backend.exists():
        shutil.copytree(AOT.parent, backend, ignore=shutil.ignore_patterns('__pycache__'))
        cmake_file = backend / 'CMakeLists.txt'
        cmake_file.write_text(cmake_file.read_text().replace('VERSION 3.24', 'VERSION 3.22', 1) + '\n')
        graph_harness = 'file(GLOB_RECURSE stub_cuda_sources "${CMAKE_CURRENT_SOURCE_DIR}/*.cu")\nset_source_files_properties(${stub_cuda_sources} PROPERTIES LANGUAGE CXX)\n'
        cmake_file.write_text(cmake_file.read_text().replace('cmake_minimum_required(VERSION 3.22)\n', 'cmake_minimum_required(VERSION 3.22)\n' + graph_harness, 1))
        if synthetic_build:
            # Exercise the real build/embed commands with deliberately synthetic inputs.
            shutil.copytree(inputs['manifest'].parent.parent, backend, dirs_exist_ok=True)
            embed_dir = tmp_path / 'cmake'
            embed_dir.mkdir(parents=True)
            shutil.copyfile(ROOT / 'runtime/cmake/embed_cubin.cmake',
                            embed_dir / 'embed_cubin.cmake')
            with cmake_file.open('a') as stream:
                stream.write('''
add_custom_target(resident_aot_orchestration_headers DEPENDS ${generated_headers})
add_dependencies(resident_aot_orchestration_headers mirage_deepseek_v41_aot_verify)
''')
    wrapper.joinpath('CMakeLists.txt').write_text('''cmake_minimum_required(VERSION 3.22)
project(ResidentAotOrchestration LANGUAGES CXX)
enable_testing()
foreach(name cuda_driver cublas cudart)
  add_library(CUDA::${name} INTERFACE IMPORTED)
endforeach()
add_library(mirage_kernel_registry INTERFACE)
add_library(mirage_token_sampler INTERFACE)
add_library(nlohmann_json::nlohmann_json INTERFACE IMPORTED)
add_library(OpenSSL::Crypto INTERFACE IMPORTED)
file(GLOB_RECURSE cuda_sources "%s/*.cu")
set_source_files_properties(${cuda_sources} PROPERTIES LANGUAGE CXX)
add_subdirectory("%s" backend)
''' % (backend, backend))
    command = ['cmake', '-G', generator, '-S', str(wrapper), '-B', str(tmp_path / 'cmake-build'),
               f'-DMIRAGE_V41_AOT_MODE={mode}', f'-DCUDAToolkit_NVCC_EXECUTABLE={inputs["nvcc"]}',
               f'-DMIRAGE_V41_AOT_TILELANG_WHEEL={inputs["tilelang_wheel"]}',
               f'-DMIRAGE_V41_AOT_HOST_CXX={inputs["host_cxx"]}',
               f'-DMIRAGE_V41_AOT_TOOLKIT_ROOT={inputs["toolkit_root"]}',
               f'-DMIRAGE_V41_AOT_HOST_INCLUDE_ROOTS={inputs["host_include_roots"][0]}',
               f'-DMIRAGE_V41_AOT_TOOLCHAIN_PROVENANCE={inputs["toolchain_provenance"]}']
    if evidence: command.append(f'-DMIRAGE_V41_AOT_LEGACY_EVIDENCE_ROOT={evidence}')
    return subprocess.run(command, capture_output=True, text=True)


@pytest.mark.parametrize('generator', ['Unix Makefiles', 'Ninja'])
def test_cmake_cold_build_and_cached_verification(inputs, tmp_path, generator):
    """Actual build-system execution; fake nvcc/ELF is no CUDA qualification."""
    import subprocess
    compile_log = tmp_path / 'synthetic-compiles.log'
    inputs['nvcc'].write_text(inputs['nvcc'].read_text().replace(
        'name = out.stem',
        f'with pathlib.Path({str(compile_log)!r}).open("a") as log: log.write(out.stem + "\\n")\nname = out.stem'))
    result = cmake_configure(tmp_path, inputs, 'source', generator=generator, synthetic_build=True)
    assert result.returncode == 0, result.stdout + result.stderr
    build_dir = tmp_path / 'cmake-build'
    artifact_dir = build_dir / 'backend/resident-aot'
    receipt = artifact_dir / 'artifacts.json'
    assert not artifact_dir.exists()

    def build():
        return subprocess.run(['cmake', '--build', str(build_dir), '--parallel', '4',
                               '--target', 'resident_aot_orchestration_headers'],
                              capture_output=True, text=True)

    result = build()
    assert result.returncode == 0, result.stdout + result.stderr
    records = json.loads(receipt.read_text())['artifacts']
    assert len(records) == 27
    assert sorted(compile_log.read_text().splitlines()) == [r['symbol'] for r in records]
    for record in records:
        assert aot.sha256(artifact_dir / record['relative_path']) == record['cubin_sha256']
        header = build_dir / f'backend/deepseek_v41_ffn_{record["symbol"]}.hpp'
        assert record['cubin_sha256'] in header.read_text()
    original_receipt = receipt.read_bytes()
    original_mtime = receipt.stat().st_mtime_ns
    result = build()
    assert result.returncode == 0, result.stdout + result.stderr
    assert receipt.read_bytes() == original_receipt
    assert receipt.stat().st_mtime_ns == original_mtime
    assert len(compile_log.read_text().splitlines()) == 27

    # Missing secondary outputs must have a production rule, even with a receipt.
    cubin = artifact_dir / 'cubins/wo_b.cubin'
    cubin.unlink()
    result = build()
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(compile_log.read_text().splitlines()) == 54
    assert aot.sha256(cubin) == next(r['cubin_sha256'] for r in records if r['symbol'] == 'wo_b')

    # Retain timestamps so the always-run verifier, not regeneration, detects tampering.
    for path, error in ((cubin, 'SHA-256 mismatch'),
                        (artifact_dir / 'headers/tilelang/src/tl_templates/fake.h', 'extracted headers changed')):
        original = path.read_bytes()
        stat = path.stat()
        path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        result = build()
        assert result.returncode != 0
        assert error in result.stdout + result.stderr
        assert len(compile_log.read_text().splitlines()) == 54
        path.write_bytes(original)
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


def test_cmake_source_graph_has_no_private_inputs(inputs, tmp_path):
    result = cmake_configure(tmp_path, inputs, 'source')
    assert result.returncode == 0, result.stdout + result.stderr
    graph = (tmp_path / 'cmake-build/build.ninja').read_text()
    assert 'reports/deepseek-v41-flash-admission' not in graph
    assert 'TileLang-Apache' not in graph
    for symbol in aot.FROZEN | aot.LOCAL:
        assert f'cubins/{symbol}.cubin' in graph
        assert f'deepseek_v41_ffn_{symbol}.hpp' in graph
    assert '--host-cxx' in graph and '--toolchain-provenance' in graph
    ctest = (tmp_path / 'cmake-build/backend/CTestTestfile.cmake').read_text()
    assert '--cubins=' in ctest and '--evidence=' not in ctest
    assert 'MIRAGE_V41_AOT_SOURCE_MODE=1' in graph
    # Independent libraries must verify cached artifacts even when no plugin build runs.
    for consumer in ('ffn_plugin', 'prefill_attention', 'prefill_engram'):
        prefix = f'build cmake_object_order_depends_target_mirage_deepseek_v41_{consumer}:'
        order = next(line for line in graph.splitlines() if line.startswith(prefix))
        assert 'backend/mirage_deepseek_v41_aot_verify' in order, order
    gate = 'mirage_deepseek_v41_engram_hash_driver_test'
    gate_order = next(line for line in graph.splitlines() if line.startswith(f'build cmake_object_order_depends_target_{gate}:'))
    assert 'backend/mirage_deepseek_v41_aot_verify' in gate_order
    assert 'backend/deepseek_v41_ffn_engram_hash.hpp' in gate_order
    # This host-only Driver API gate must not acquire nvcc fatbinary registration.
    gate_object = f'build backend/CMakeFiles/{gate}.dir/tests/engram_hash_driver_test.cpp.o:'
    gate_compile = next((block for block in graph.split('\n\n') if block.startswith(gate_object)), '')
    assert 'CXX_COMPILER__' in gate_compile, gate_compile
    assert '-Wall -Wextra -Werror' in gate_compile
    assert '-Xcompiler' not in gate_compile
    assert gate in ctest and '--fixture=' in ctest


@pytest.mark.parametrize('mode', ['unknown', 'legacy'])
def test_cmake_invalid_mode_or_missing_legacy_evidence_fails(inputs, tmp_path, mode):
    result = cmake_configure(tmp_path, inputs, mode, tmp_path / 'missing-evidence')
    assert result.returncode != 0
    assert ('must be source or legacy' if mode == 'unknown' else 'evidence root is missing') in result.stderr


def test_current_tool_or_consumed_header_tampering_rejects(inputs):
    aot.generate_aot(**inputs)
    inputs['host_cxx'].write_text('changed host compiler')
    with pytest.raises(ValueError, match='compiler|tool'):
        aot.validate_aot_artifacts(manifest=inputs['manifest'], artifacts=inputs['output'] / 'artifacts.json')


def test_bounded_compiler_timeout_never_publishes_success(inputs, monkeypatch):
    text = inputs['nvcc'].read_text().replace('images = json.loads(', 'import time\ntime.sleep(5)\nimages = json.loads(')
    inputs['nvcc'].write_text(text)
    monkeypatch.setattr(aot, 'TIMEOUT', 0.5)
    with pytest.raises(RuntimeError, match='timed out'): aot.generate_aot(**inputs)
    assert not (inputs['output'] / 'artifacts.json').exists()


@pytest.mark.parametrize('kind', ['version', 'dependency', 'cache', 'qualified'])
def test_additional_build_contract_rejections(inputs, kind):
    if kind in ('cache', 'qualified'): aot.generate_aot(**inputs)
    if kind == 'version':
        inputs['host_cxx'].write_text(inputs['host_cxx'].read_text().replace('13.3.0', '13.2.0'))
    elif kind == 'dependency':
        text = inputs['nvcc'].read_text().replace("out.write_text('artifact: ' + str(source)", "out.write_text('artifact: /undeclared/vendor/header.h ' + str(source)")
        inputs['nvcc'].write_text(text)
    elif kind == 'cache':
        (inputs['output'] / 'headers/tilelang/src/tl_templates/fake.h').write_text('cache changed')
    else:
        path = inputs['output'] / 'artifacts.json'; receipt = json.loads(path.read_text())
        receipt['validation']['gpu_execution'] = 'passed'; path.write_text(json.dumps(receipt))
        with pytest.raises(ValueError): aot.validate_aot_artifacts(manifest=inputs['manifest'], artifacts=path)
        return
    with pytest.raises(ValueError): aot.generate_aot(**inputs)
    assert not (inputs['output'] / 'artifacts.json').exists()


def test_unrelated_output_directory_is_preserved(inputs):
    inputs['output'].mkdir()
    valuable = inputs['output'] / 'keep.txt'; valuable.write_text('user data')
    with pytest.raises(ValueError, match='unrelated'): aot.generate_aot(**inputs)
    assert valuable.read_text() == 'user data'


@pytest.mark.parametrize('kind', ['other-directory', 'cubins-file', 'nonempty-cubins', 'symlink-cubins'])
def test_build_directory_allowance_rejects_unowned_contents(inputs, tmp_path, kind):
    inputs['output'].mkdir()
    cubins = inputs['output'] / 'cubins'
    if kind == 'other-directory':
        cubins.mkdir()
        (inputs['output'] / 'unrelated').mkdir()
    elif kind == 'cubins-file':
        cubins.write_bytes(b'user data')
    elif kind == 'nonempty-cubins':
        cubins.mkdir()
        (cubins / 'valuable.cubin').write_bytes(b'user data')
    else:
        target = tmp_path / 'unowned-cubins'
        target.mkdir()
        cubins.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match='unrelated'):
        aot.generate_aot(**inputs)
    if kind == 'other-directory':
        assert (inputs['output'] / 'unrelated').is_dir()
    elif kind == 'cubins-file':
        assert cubins.read_bytes() == b'user data'
    elif kind == 'nonempty-cubins':
        assert (cubins / 'valuable.cubin').read_bytes() == b'user data'
    else:
        assert cubins.is_symlink() and target.is_dir()


def test_rehashed_header_receipt_cannot_override_reviewed_wheel_pin(inputs):
    receipt = aot.generate_aot(**inputs)
    record = next(h for h in receipt['recipe']['headers'] if h['path'].endswith('tl_templates/fake.h'))
    path = inputs['output'] / 'headers' / record['path']
    path.write_text('changed!')
    record.update(bytes=path.stat().st_size, sha256=aot.sha256(path))
    receipt['recipe_id'] = aot.identity('mirage.v41.resident-aot-recipe.v1', receipt['recipe'])
    receipt['artifact_set_id'] = aot.identity(aot.SCHEMA, {'recipe_id': receipt['recipe_id'], 'artifacts': receipt['artifacts']})
    (inputs['output'] / 'artifacts.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='header.*pin|inventory'):
        aot.validate_aot_artifacts(manifest=inputs['manifest'], artifacts=inputs['output'] / 'artifacts.json')


def test_existing_stable_pending_directory_preserves_failed_evidence(inputs):
    pending = inputs['output'].with_name('.' + inputs['output'].name + '.pending')
    pending.mkdir()
    evidence = pending / 'failed.log'; evidence.write_text('prior failure evidence')
    with pytest.raises(ValueError, match='pending'): aot.generate_aot(**inputs)
    assert evidence.read_text() == 'prior failure evidence'
    assert not (inputs['output'] / 'artifacts.json').exists()


@pytest.mark.parametrize('symbol', ['csa2', 'engram_hash', 'reindex'])
def test_actual_cuda13_abi8_header_is_supported(symbol):
    fixture = json.loads((ROOT / f'tests/fixtures/resident_aot/cuda13-abi8-{symbol}-header.json').read_text())
    header = bytes.fromhex(fixture['header_hex'])
    # An unmodified real header: NVIDIA's pinned reader reports sm=121/ABI=8.
    parsed = aot.cuda_elf_header(header)
    assert parsed[0][7:9] == b'\x41\x08'
    assert parsed[7] == {'csa2': 0x0a007902, 'engram_hash': 0x09007902, 'reindex': 0x06007902}[symbol]


@pytest.mark.parametrize('offset,value', [(7, 0), (8, 7), (8, 9), (49, 120), (49, 122), (48, 3), (50, 1), (51, 11)])
@pytest.mark.parametrize('symbol', ['csa2', 'engram_hash', 'reindex'])
def test_cuda13_header_rejects_other_abi_architecture_or_unknown_flags(offset, value, symbol):
    fixture = json.loads((ROOT / f'tests/fixtures/resident_aot/cuda13-abi8-{symbol}-header.json').read_text())
    header = bytearray.fromhex(fixture['header_hex'])
    header[offset] = value
    with pytest.raises(ValueError): aot.cuda_elf_header(header)


def test_engram_driver_gate_is_source_mode_only(inputs, tmp_path):
    evidence = tmp_path / 'legacy-evidence'; evidence.mkdir()
    result = cmake_configure(tmp_path, inputs, 'legacy', evidence)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'mirage_deepseek_v41_engram_hash_driver_test' not in (tmp_path / 'cmake-build/build.ninja').read_text()
