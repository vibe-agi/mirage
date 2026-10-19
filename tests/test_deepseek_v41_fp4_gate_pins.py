"""Exercise the real FP4 gate's CPU-only cubin admission before any CUDA call."""
import hashlib
from pathlib import Path
import shutil
import subprocess

import pytest


SYMBOLS = ('quant_hidden', 'gemm_up', 'quant_swiglu', 'gemm_down', 'glue')
SOURCE = Path(__file__).resolve().parents[1] / 'runtime/backends/deepseek_v41_ffn/tests/v41_fp4_gemv_test.cu'


@pytest.fixture(scope='module')
def gate_loaders(tmp_path_factory):
    root = tmp_path_factory.mktemp('fp4-cubin-admission')
    directory = root / 'cubins'
    directory.mkdir()
    declarations = []
    for symbol in SYMBOLS:
        raw = b'\x7fELF' + ('source-build-' + symbol).encode()
        (directory / (symbol + '.cubin')).write_bytes(raw)
        declarations.append('inline constexpr unsigned char ' + symbol + '_cubin[]{' + ','.join(map(str, raw)) + '};')
        declarations.append('inline constexpr char ' + symbol + '_cubin_sha256[]="' + hashlib.sha256(raw).hexdigest() + '";')
    text = SOURCE.read_text()
    # Compile the production admission functions themselves, with small pinned
    # header fixtures. Device/module loading is deliberately outside this gate.
    functions = text[text.index('std::string sha256('):text.index('\nCUfunction function(')]
    includes = '\n'.join('#include <' + name + '>' for name in (
        'algorithm', 'array', 'cstdint', 'cstdio', 'fstream', 'iterator', 'stdexcept', 'string', 'vector'))
    header = 'namespace mirage::backends::deepseek_v41_ffn::embedded {\n' + '\n'.join(declarations) + '\n}\n'
    main = '\nint main(int argc,char** argv) { try { load_aot(argc>1?argv[1]:""); return 0; } catch(const std::exception& e) { std::fprintf(stderr,"%s\\n",e.what()); return 2; } }\n'
    harness = root / 'admission.cpp'
    harness.write_text(includes + '\n' + header + functions + main)
    compiler = shutil.which('c++')
    assert compiler, 'a C++20 compiler is required for the CPU admission gate'
    binaries = {}
    for mode, flags in (('embedded', ['-DMIRAGE_V41_FP4_TEST_EMBEDDED']), ('standalone', [])):
        binary = root / mode
        subprocess.run([compiler, '-std=c++20', *flags, str(harness), '-o', str(binary)], check=True, capture_output=True, text=True)
        binaries[mode] = binary
    return binaries, directory


def test_embedded_gate_accepts_its_admitted_source_build(gate_loaders):
    binaries, _ = gate_loaders
    result = subprocess.run([str(binaries['embedded'])], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_external_copy_must_match_embedded_build_pins(gate_loaders, tmp_path):
    binaries, directory = gate_loaders
    copied = tmp_path / 'matching'
    shutil.copytree(directory, copied)
    result = subprocess.run([str(binaries['embedded']), str(copied)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    path = copied / 'quant_hidden.cubin'
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 1
    path.write_bytes(raw)
    result = subprocess.run([str(binaries['embedded']), str(copied)], capture_output=True, text=True)
    assert result.returncode == 2 and 'SHA-256 differs' in result.stderr


def test_standalone_gate_retains_the_legacy_oracle_pin(gate_loaders):
    binaries, directory = gate_loaders
    result = subprocess.run([str(binaries['standalone']), str(directory)], capture_output=True, text=True)
    assert result.returncode == 2
    assert 'expected 0226f36a130d6994569282245a27b891b106754f39e63019a8d682654ceb10f7' in result.stderr
