#!/usr/bin/env python3
"""Offline resident CUDA builds. Receipts describe GPU-unqualified candidates.

Identity JSON is UTF-8, sorted keys, separators (',', ':'), no ASCII escaping.
IDs hash schema/domain + NUL + canonical payload; absolute commands are provenance.
ELF checks use a bounded stdlib ELF64 reader (CUDA EM=190, the pinned CUDA13
OSABI/ABI/full-flags contract and STO_CUDA_ENTRY defined function symbols), never execute or rewrite the artifact.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import resource
import shutil
import signal
import stat
import struct
import subprocess
import tempfile
import zipfile

SCHEMA = 'mirage.v41.resident-aot-artifacts.v1'
FROZEN = frozenset('quant_hidden gemm_up quant_swiglu gemm_down shared_up shared_down quant_q_lora quant_o_lora quant_kv_inplace q_a q_b kv wo_b csa2 mhc quant_compressed_kv_inplace quant_index_k_inplace index_q engram_quant engram_wkv engram_hash'.split())
LOCAL = frozenset('reindex glue glue_c16 router_top6 tp2_local fp4_gemv'.split())
MAX_FILE = 256 * 1024 * 1024
MAX_EXTRACT = 512 * 1024 * 1024
TIMEOUT = 120


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')


def identity(domain, value):
    return hashlib.sha256(domain.encode() + b'\0' + canonical(value)).hexdigest()


def sha256(path):
    with Path(path).open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fail(message):
    raise ValueError(message)


def load_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result: fail(f'duplicate JSON key: {key}')
            result[key] = value
        return result
    return json.loads(Path(path).read_text(), object_pairs_hook=pairs)


def safe_relative(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or '\\' in name or any(p in ('', '.', '..') for p in name.rstrip('/').split('/')):
        fail(f'unsafe relative path: {name}')
    return path


def inside(root, name):
    safe_relative(name)
    path = root / name
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        fail(f'path escapes root or is a symlink: {name}')
    return path


def source_path(base, name):
    # Only these two public locations are permitted; old report paths are strings.
    if name.startswith('sources/'):
        return inside(base, name)
    if name.startswith('../cuda/'):
        return inside(base.parent / 'cuda', name[len('../cuda/'):])
    fail(f'undeclared source path: {name}')


def check_file(path, record):
    if path.is_symlink() or not path.is_file(): fail(f'missing or symlink input: {path}')
    if path.stat().st_size != record['bytes'] or sha256(path) != record['sha256']:
        fail(f'input size/SHA-256 mismatch: {path}')


def validate_manifest(path):
    path = Path(path).resolve()
    manifest = load_json(path)
    if manifest.get('schema') != 'mirage.v41.resident-aot-inputs.v1': fail('invalid input schema')
    sources = manifest['sources']
    symbols = [s['symbol'] for s in sources]
    if len(symbols) != 27 or set(symbols) != FROZEN | LOCAL or symbols != sorted(symbols):
        fail('unexpected, duplicate, missing or unsorted manifest symbols')
    for item in sources:
        if item['kind'] != ('frozen' if item['symbol'] in FROZEN else 'local'): fail('incorrect source kind')
        if item['code_arch'] != 'sm_121': fail('resident architecture must be sm_121')
        flags = ['--cubin', '-O3', '-lineinfo', '-arch=sm_121', '-std=c++20'] if item['kind'] == 'frozen' else ['-cubin', '--std=c++20', '-O3', '-arch=sm_121']
        if item['flags'] != flags: fail('unreviewed compiler flags')
        if not item['entries'] or len(set(item['entries'])) != len(item['entries']): fail('invalid entry list')
        if item['symbol'] == 'engram_hash':
            if item.get('entry_signatures') != {'update_cache': '12update_cacheEPKlPKhPKiPlii', 'hash_ngrams': '11hash_ngramsEPKlS1_S1_S1_liiPl'}:
                fail('invalid Engram kernel signatures')
        elif 'entry_signatures' in item: fail('unexpected dynamic entry selection')
        if not re.fullmatch('[0-9a-f]{64}', item['legacy_cubin_sha256']): fail('invalid legacy pin')
        check_file(source_path(path.parent, item['path']), item)
        for header in item['headers']:
            check_file(source_path(path.parent, header['path']), header)
    for license_ in manifest['licenses']:
        check_file(inside(path.parent, license_['path']), license_)
    if manifest['toolchain'] != {'nvcc_version': '13.0.88', 'host_cxx_version': '13.3.0'}:
        fail('unreviewed toolchain version')
    if manifest['wheel']['selection_prefixes'] != ['tilelang/src/tl_templates/', 'tilelang/3rdparty/cutlass/include/', 'tilelang-0.1.12.dist-info/licenses/']:
        fail('unreviewed wheel extraction selection')
    return manifest


def inventory(root):
    records = []
    for path in sorted(root.rglob('*'), key=lambda p: p.relative_to(root).as_posix()):
        if path.is_symlink(): fail(f'symlink in input tree: {path}')
        if path.is_file():
            records.append({'path': path.relative_to(root).as_posix(), 'bytes': path.stat().st_size, 'sha256': sha256(path)})
    return records


def extract_wheel(wheel, contract, destination):
    """Validate every archive name before extracting selected, pinned header bytes."""
    check_file(wheel, contract)
    with zipfile.ZipFile(wheel) as archive:
        names = set()
        total = 0
        selected = []
        for item in archive.infolist():
            safe_relative(item.filename)
            key = item.filename.rstrip('/')
            if key in names: fail(f'duplicate archive path: {key}')
            names.add(key)
            mode = item.external_attr >> 16
            if stat.S_ISLNK(mode) or (stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR)):
                fail(f'unsafe archive file type: {key}')
            if item.file_size > MAX_FILE: fail('archive member exceeds size limit')
            if not item.is_dir() and any(item.filename.startswith(p) for p in contract['selection_prefixes']):
                total += item.file_size
                selected.append(item)
        if total > MAX_EXTRACT: fail('header extraction exceeds size limit')
        for prefix in contract['selection_prefixes']:
            if not any(i.filename.startswith(prefix) for i in selected): fail(f'missing wheel tree: {prefix}')
        expected = []
        for item in sorted(selected, key=lambda x: x.filename):
            data = archive.read(item)
            expected.append({'path': item.filename, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
        if len(expected) != contract['selected_files'] or identity('mirage.v41.resident-aot-headers.v1', expected) != contract['selected_inventory_id']:
            fail('header inventory differs from reviewed wheel pin')
        if destination.exists():
            if inventory(destination) != expected: fail('cached extraction differs from pinned wheel')
        else:
            destination.mkdir(parents=True)
            for item in selected:
                output = inside(destination, item.filename)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(archive.read(item))
        return expected


def cuda_elf_header(data):
    """Pinned CUDA13 resident header, independently identified by NVIDIA's reader.

    CUDA13.0.88 cuobjdump identifies OSABI0x41/ABI8 and the three full
    flag values below as sm=121/toolkit13.0 across the actual 27-source
    diagnostic corpus. This accepts only those observed contracts; it does not infer a virtual architecture or generalize
    older ABI flag layouts. Unknown ABI/flags fail pending reviewed evidence.
    """
    if len(data) < 64 or data[:7] != b'\x7fELF\x02\x01\x01':
        fail('expected little-endian ELF64 cubin')
    header = struct.unpack('<16sHHIQQQIHHHHHH', data[:64])
    ident, type_, machine, version = header[:4]
    if type_ != 2 or machine != 190 or version != 1 or header[8] != 64:
        fail('invalid CUDA ELF header')
    if ident[7] != 0x41 or ident[8] != 8:
        fail('unsupported CUDA ELF OSABI/ABI: pinned CUDA13 requires 0x41/8')
    if header[7] not in (0x06007902, 0x09007902, 0x0a007902):
        fail(f'unsupported CUDA13 resident ELF flags {header[7]:#010x}: expected observed sm_121 contract')
    return header


def elf_kernels(path):
    if path.stat().st_size > MAX_FILE: fail('cubin exceeds size limit')
    data = path.read_bytes()
    def region(offset, size):
        if offset < 0 or size < 0 or offset + size > len(data): fail('truncated ELF region')
        return data[offset:offset + size]
    header = cuda_elf_header(data)
    _, _, _, _, _, _, section_offset, _, _, _, _, section_size, count, _ = header
    if section_size != 64 or not 0 < count < 65536: fail('invalid ELF section table')
    table = region(section_offset, count * 64)
    sections = [struct.unpack('<IIQQQQIIQQ', table[i * 64:(i + 1) * 64]) for i in range(count)]
    kernels = []
    for section in sections:
        if section[1] != 2: continue  # SHT_SYMTAB
        offset, size, link, entry_size = section[4], section[5], section[6], section[9]
        if entry_size != 24 or size % 24 or link >= count or sections[link][1] != 3: fail('invalid ELF symbol table')
        strings = region(sections[link][4], sections[link][5])
        syms = region(offset, size)
        for index in range(0, size, 24):
            name, info, other, defined, _, _ = struct.unpack('<IBBHQQ', syms[index:index + 24])
            if info & 15 != 2 or not other & 0x10 or not 0 < defined < count: continue
            if not sections[defined][2] & 4: fail('kernel function lacks executable section')
            if name >= len(strings) or b'\0' not in strings[name:]: fail('invalid ELF symbol name')
            kernels.append(strings[name:].split(b'\0', 1)[0].decode('ascii'))
    if not kernels: fail('no defined CUDA kernel exports')
    return kernels


def select_entries(item, kernels):
    if item['symbol'] == 'engram_hash':
        result = {}
        for logical, suffix in item['entry_signatures'].items():
            pattern = r'_ZN[0-9]+_GLOBAL__N__[0-9a-f]+_[0-9]+_[A-Za-z0-9_]+_cu_main' + re.escape(suffix)
            matches = [k for k in kernels if re.fullmatch(pattern, k)]
            if len(matches) != 1: fail(f'missing or ambiguous Engram {logical} signature')
            result[logical] = matches[0]
        return result
    if any(kernels.count(entry) != 1 for entry in item['entries']): fail(f'missing or ambiguous required kernel in {item["symbol"]}')
    return {entry: entry for entry in item['entries']}


def run(command, environment, cwd, log):
    """No shell; kill the complete process group on timeout; logs stay on disk."""
    def limits():
        resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_FILE, MAX_FILE))
        resource.setrlimit(resource.RLIMIT_AS, (8 * 1024**3, 8 * 1024**3))
    with log.open('wb') as stream:
        process = subprocess.Popen([str(v) for v in command], cwd=cwd, env=environment,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=limits)
        try:
            result = process.wait(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise RuntimeError(f'compiler command timed out; see {log}')
    if result: raise RuntimeError(f'compiler command failed ({result}); see {log}')
    if log.stat().st_size > 16 * 1024 * 1024: fail('compiler diagnostic output exceeds limit')
    return log.read_text(errors='replace')


def dependencies(path, source, roots):
    """Parse nvcc make dependency output; reject undeclared header locations."""
    text = path.read_text().replace('\\\n', '')
    if ':' not in text: fail('invalid compiler dependency output')
    tokens = re.findall(r'(?:\\.|[^\s])+', text.split(':', 1)[1])
    result = []
    for token in tokens:
        name = re.sub(r'\\(.)', r'\1', token)
        resolved = Path(name)
        if not resolved.is_absolute(): resolved = source.parent / resolved
        resolved = resolved.resolve()
        match = next(((role, root) for role, root in roots if resolved.is_relative_to(root)), None)
        if not match: fail(f'undeclared compiler dependency: {resolved}')
        role, root = match
        # Never accept ambient TileLang or CUTLASS in CUDA/host include trees.
        if role != 'wheel' and any(p in resolved.parts for p in ('tilelang', 'tl_templates', 'cutlass', 'cute')):
            fail(f'undeclared third-party header: {resolved}')
        if not resolved.is_file(): fail(f'missing dependency: {resolved}')
        result.append({'role': role, 'path': resolved.relative_to(root).as_posix(),
                       'bytes': resolved.stat().st_size, 'sha256': sha256(resolved)})
    if not result: fail('empty compiler dependency output')
    return sorted({(r['role'], r['path']): r for r in result}.values(), key=lambda r: (r['role'], r['path']))


def generate_aot(*, manifest, tilelang_wheel, nvcc, host_cxx, output,
                 toolkit_root, host_include_roots, toolchain_provenance):
    manifest = Path(manifest).resolve()
    output = Path(output).absolute()
    if output.is_symlink() or output.resolve() != output: fail('output root must not contain symlinks')
    if output == manifest.parent or manifest.is_relative_to(output): fail('output root overlaps source inputs')
    for input_path in (tilelang_wheel, nvcc, host_cxx, toolkit_root, toolchain_provenance, *host_include_roots):
        if Path(input_path).resolve().is_relative_to(output): fail('output root overlaps dependency inputs')
    if output.exists() and any(output.iterdir()) and not (output / '.resident-aot-output').is_file():
        # Ninja creates parent directories for declared outputs before invoking us.
        # Permit only that empty cubin directory, never unowned files or symlinks.
        cubins = output / 'cubins'
        if (list(output.iterdir()) != [cubins] or cubins.is_symlink()
                or not cubins.is_dir() or any(cubins.iterdir())):
            fail('refusing to replace an unrelated nonempty output directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    # Invalidate old success before any input/compiler failure; preserve logs/artifacts.
    if output.exists(): (output / 'artifacts.json').unlink(missing_ok=True)
    temporary = output.with_name(f'.{output.name}.pending')
    try:
        temporary.mkdir(mode=0o700)
    except FileExistsError:
        fail(f'pending build directory already exists; preserve/archive failed evidence: {temporary}')
    try:
        contract = validate_manifest(manifest)
        wheel = Path(tilelang_wheel).resolve()
        header_records = extract_wheel(wheel, contract['wheel'], temporary / 'headers')
        # Validate a cache from the previous attempt rather than silently reusing it.
        if (output / 'headers').exists(): extract_wheel(wheel, contract['wheel'], output / 'headers')
        nvcc, host_cxx, toolkit_root = Path(nvcc).resolve(), Path(host_cxx).resolve(), Path(toolkit_root).resolve()
        if not nvcc.is_relative_to(toolkit_root): fail('nvcc must belong to explicit toolkit root')
        host_roots = [Path(p).resolve() for p in host_include_roots]
        if not host_roots or any(not p.is_dir() for p in host_roots): fail('explicit host include roots required')
        provenance_path = Path(toolchain_provenance).resolve()
        provenance = load_json(provenance_path)
        if provenance.get('schema') != 'mirage.v41.aot-toolchain.v1' or not provenance.get('inputs'):
            fail('immutable toolchain package/image provenance required')
        for item in provenance['inputs']:
            if not item.get('name') or not re.fullmatch('[0-9a-f]{64}', item.get('sha256', '')):
                fail('invalid toolchain provenance input digest')
        (temporary / '.resident-aot-output').write_text(SCHEMA + '\n')
        logs = temporary / 'logs'; logs.mkdir()
        (temporary / 'tmp').mkdir()
        environment = {'PATH': f'{host_cxx.parent}:{nvcc.parent}:/usr/bin:/bin', 'LANG': 'C', 'LC_ALL': 'C',
                       'TMPDIR': str(temporary / 'tmp')}
        versions = {
            'nvcc': run([nvcc, '--version'], environment, temporary, logs / 'nvcc-version.log'),
            'host_cxx': run([host_cxx, '-dumpfullversion'], environment, temporary, logs / 'host-version.log')}
        if not re.search(r'\bV13\.0\.88\b', versions['nvcc']) or versions['host_cxx'].strip() != '13.3.0':
            fail('compiler versions differ from declared CUDA13.0.88/g++13.3.0')
        tools = {'nvcc': {'sha256': sha256(nvcc), 'bytes': nvcc.stat().st_size},
                 'host_cxx': {'sha256': sha256(host_cxx), 'bytes': host_cxx.stat().st_size},
                 'toolkit_executables': [], 'host_helpers': []}
        # Include nvcc's toolkit helpers as actual consumed tool identities.
        for tree in ('bin', 'nvvm/bin'):
            directory = toolkit_root / tree
            if directory.exists():
                for f in sorted(directory.iterdir()):
                    if f.is_file() and os.access(f, os.X_OK):
                        tools['toolkit_executables'].append({'path': f.relative_to(toolkit_root).as_posix(), 'bytes': f.stat().st_size, 'sha256': sha256(f)})
        host_helpers = []
        for name in ('cc1plus', 'as', 'collect2', 'ld'):
            value = run([host_cxx, f'-print-prog-name={name}'], environment, temporary, logs / f'host-{name}.log').strip()
            helper = Path(value)
            if not helper.is_absolute():
                found = shutil.which(value, path=environment['PATH'])
                if not found: fail(f'cannot identify host compiler helper: {name}')
                helper = Path(found)
            helper = helper.resolve()
            if not helper.is_file(): fail(f'missing host compiler helper: {name}')
            tools['host_helpers'].append({'name': name, 'bytes': helper.stat().st_size, 'sha256': sha256(helper)})
            host_helpers.append({'name': name, 'path': str(helper)})
        roots = [('wheel', (temporary / 'headers').resolve()), ('repository', manifest.parent.parent.resolve()),
                 ('toolkit', toolkit_root)] + [(f'host_{i}', p) for i, p in enumerate(host_roots)]
        commands = []
        consumed = {}
        artifacts = []
        (temporary / 'cubins').mkdir()
        for item in contract['sources']:
            source = source_path(manifest.parent, item['path']).resolve()
            cubin = temporary / 'cubins' / f'{item["symbol"]}.cubin'
            include = []
            if item['kind'] == 'frozen':
                include = [f'-I{temporary / "headers/tilelang/src"}', f'-I{temporary / "headers/tilelang/3rdparty/cutlass/include"}']
            command = [str(nvcc), *item['flags'], '-ccbin', str(host_cxx), *include, str(source), '-o', str(cubin)]
            dep = logs / f'{item["symbol"]}.d'
            dep_command = [str(nvcc), '-M', *[f for f in item['flags'] if f not in ('--cubin', '-cubin')],
                           '-ccbin', str(host_cxx), *include, str(source), '-o', str(dep)]
            run(dep_command, environment, source.parent, logs / f'{item["symbol"]}-dependencies.log')
            for record in dependencies(dep, source, roots): consumed[(record['role'], record['path'])] = record
            run(command, environment, source.parent, logs / f'{item["symbol"]}.log')
            if not cubin.is_file(): fail(f'compiler did not produce {cubin.name}')
            entries = select_entries(item, elf_kernels(cubin))
            artifacts.append({'symbol': item['symbol'], 'relative_path': f'cubins/{item["symbol"]}.cubin',
                              'source_sha256': item['sha256'], 'cubin_sha256': sha256(cubin),
                              'bytes': cubin.stat().st_size, 'code_arch': item['code_arch'], 'entries': entries})
            commands.append({'symbol': item['symbol'], 'compile': command, 'dependencies': dep_command, 'cwd': str(source.parent)})
        recipe = {'generator_sha256': sha256(Path(__file__)), 'input_manifest_sha256': sha256(manifest), 'wheel_sha256': contract['wheel']['sha256'],
                  'headers': header_records, 'tools': tools, 'toolchain_provenance_sha256': sha256(provenance_path),
                  'consumed_headers': sorted(consumed.values(), key=lambda r: (r['role'], r['path']))}
        recipe_id = identity('mirage.v41.resident-aot-recipe.v1', recipe)
        receipt = {'schema': SCHEMA, 'mode': 'public-source', 'input_manifest_sha256': sha256(manifest),
                   'recipe': recipe, 'recipe_id': recipe_id, 'artifacts': artifacts,
                   'artifact_set_id': identity(SCHEMA, {'recipe_id': recipe_id, 'artifacts': artifacts}),
                   'validation': {'cpu_build': 'passed', 'gpu_execution': 'not_run'},
                   'provenance': {'commands': commands, 'environment': environment, 'versions': versions,
                                  'toolchain': provenance, 'toolchain_path': str(provenance_path),
                                  'roots': {role: str(root) for role, root in roots},
                                  'nvcc': str(nvcc), 'host_cxx': str(host_cxx), 'host_helpers': host_helpers}}
        # Recheck mutable inputs after all compilation, before publishing any success.
        validate_manifest(manifest)
        check_file(wheel, contract['wheel'])
        if inventory(temporary / 'headers') != header_records: fail('headers changed during build')
        if sha256(nvcc) != tools['nvcc']['sha256'] or sha256(host_cxx) != tools['host_cxx']['sha256']:
            fail('compiler changed during build')
        shutil.rmtree(temporary / 'tmp')
        (temporary / 'artifacts.json').write_bytes(canonical(receipt) + b'\n')
        validate_aot_artifacts(manifest=manifest, artifacts=temporary / 'artifacts.json')
        # Receipt and all outputs become visible together, after complete validation.
        if output.exists(): shutil.rmtree(output)
        temporary.rename(output)
        return receipt
    except BaseException:
        (temporary / 'artifacts.json').unlink(missing_ok=True)
        # Keep bounded failure diagnostics but never a success receipt.
        raise


def validate_aot_artifacts(*, manifest, artifacts):
    manifest, artifacts = Path(manifest).resolve(), Path(artifacts).resolve()
    contract = validate_manifest(manifest)
    receipt = load_json(artifacts)
    if set(receipt) != {'schema', 'mode', 'input_manifest_sha256', 'recipe', 'recipe_id', 'artifacts', 'artifact_set_id', 'validation', 'provenance'}:
        fail('unexpected candidate receipt fields')
    if receipt.get('schema') != SCHEMA or receipt.get('mode') != 'public-source': fail('invalid candidate schema/mode')
    if receipt.get('validation') != {'cpu_build': 'passed', 'gpu_execution': 'not_run'} or {'qualified', 'admitted'} & receipt.keys():
        fail('candidate receipt cannot assert GPU qualification')
    if receipt.get('input_manifest_sha256') != sha256(manifest): fail('receipt input manifest changed')
    recipe = receipt['recipe']
    if recipe['generator_sha256'] != sha256(Path(__file__)): fail('build generator identity changed')
    if recipe['input_manifest_sha256'] != sha256(manifest) or recipe['wheel_sha256'] != contract['wheel']['sha256']:
        fail('recipe input identity mismatch')
    if receipt['recipe_id'] != identity('mirage.v41.resident-aot-recipe.v1', recipe): fail('recipe identity mismatch')
    if receipt['artifact_set_id'] != identity(SCHEMA, {'recipe_id': receipt['recipe_id'], 'artifacts': receipt['artifacts']}):
        fail('artifact-set identity mismatch')
    if len(recipe['headers']) != contract['wheel']['selected_files'] or identity('mirage.v41.resident-aot-headers.v1', recipe['headers']) != contract['wheel']['selected_inventory_id']:
        fail('receipt header inventory differs from reviewed wheel pin')
    if inventory(artifacts.parent / 'headers') != recipe['headers']: fail('extracted headers changed')
    provenance = receipt['provenance']
    for name in ('nvcc', 'host_cxx'):
        tool = Path(provenance[name])
        if not tool.is_file() or tool.stat().st_size != recipe['tools'][name]['bytes'] or sha256(tool) != recipe['tools'][name]['sha256']:
            fail(f'compiler tool identity changed: {name}')
    toolkit = Path(provenance['roots']['toolkit'])
    for tool in recipe['tools']['toolkit_executables']:
        check_file((toolkit / str(safe_relative(tool['path']))).resolve(), tool)
    helpers = {h['name']: Path(h['path']) for h in provenance['host_helpers']}
    for tool in recipe['tools']['host_helpers']:
        check_file(helpers[tool['name']], tool)
    if sha256(Path(provenance['toolchain_path'])) != recipe['toolchain_provenance_sha256'] or load_json(provenance['toolchain_path']) != provenance['toolchain']:
        fail('toolchain package/image provenance changed')
    roots = {role: Path(root) for role, root in provenance['roots'].items()}
    roots['wheel'] = artifacts.parent / 'headers'
    roots['repository'] = manifest.parent.parent
    for header in recipe['consumed_headers']:
        if header['role'] not in roots: fail('unknown consumed-header role')
        check_file(inside(roots[header['role']], header['path']), header)
    expected = {s['symbol']: s for s in contract['sources']}
    if [r['symbol'] for r in receipt['artifacts']] != sorted(expected): fail('receipt symbol closure differs')
    for record in receipt['artifacts']:
        item = expected[record['symbol']]
        if record['relative_path'] != f'cubins/{item["symbol"]}.cubin' or record['source_sha256'] != item['sha256'] or record['code_arch'] != 'sm_121':
            fail('artifact input/architecture/path mismatch')
        path = inside(artifacts.parent, record['relative_path'])
        check_file(path, {'bytes': record['bytes'], 'sha256': record['cubin_sha256']})
        if select_entries(item, elf_kernels(path)) != record['entries']: fail('artifact entry names changed')
    return receipt


def embed(*, manifest, artifacts, symbol, output, cmake, embed_script):
    manifest, artifacts = Path(manifest).resolve(), Path(artifacts).resolve()
    output, embed_script = Path(output).absolute(), Path(embed_script).resolve()
    receipt = validate_aot_artifacts(manifest=manifest, artifacts=artifacts)
    item = next((r for r in receipt['artifacts'] if r['symbol'] == symbol), None)
    if item is None: fail('unknown embedding symbol')
    source = next(r for r in validate_manifest(manifest)['sources'] if r['symbol'] == symbol)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Existing ABI and embed script; supply actual, validated full-file SHA.
    with tempfile.TemporaryDirectory(prefix='.embed-', dir=output.parent) as temp:
        target = Path(temp) / 'header.hpp'
        command = [str(cmake), f'-DINPUT={Path(artifacts).parent / item["relative_path"]}', f'-DOUTPUT={target}',
                   f'-DSOURCE={source_path(Path(manifest).parent, source["path"])}', f'-DSYMBOL_PREFIX={symbol}',
                   '-DNAMESPACE=mirage::backends::deepseek_v41_ffn::embedded', f'-DEXPECTED_SHA256={item["cubin_sha256"]}', '-P', str(embed_script)]
        run(command, {'PATH': '/usr/bin:/bin', 'LANG': 'C', 'LC_ALL': 'C'}, Path(temp), Path(temp) / 'embed.log')
        if symbol == 'engram_hash':
            with target.open('a') as stream:
                stream.write('namespace mirage::backends::deepseek_v41_ffn::embedded {\n')
                for logical, actual in sorted(item['entries'].items()):
                    stream.write(f'inline constexpr char engram_{logical}_entry[] = {json.dumps(actual)};\n')
                stream.write('}\n')
        target.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    build = sub.add_parser('build')
    for name in ('manifest', 'tilelang-wheel', 'nvcc', 'host-cxx', 'toolkit-root', 'toolchain-provenance', 'output'):
        build.add_argument('--' + name, type=Path, required=True)
    build.add_argument('--host-include-root', type=Path, action='append', required=True)
    verify = sub.add_parser('verify')
    embedding = sub.add_parser('embed')
    for command in (verify, embedding):
        command.add_argument('--manifest', type=Path, required=True)
        command.add_argument('--artifacts', type=Path, required=True)
    for name in ('symbol', 'output', 'cmake', 'embed-script'):
        embedding.add_argument('--' + name, required=True)
    args = vars(parser.parse_args())
    command = args.pop('command')
    if command == 'build':
        args['host_include_roots'] = args.pop('host_include_root')
        receipt = generate_aot(**args)
    elif command == 'verify': receipt = validate_aot_artifacts(**args)
    else:
        embed(**args)
        return
    print(receipt['artifact_set_id'])


if __name__ == '__main__':
    main()
