"""CPU validation of literal Engram inputs; no CUDA/toolkit/model execution."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'tests/fixtures/deepseek_v41_engram_hash'
HEADER = ROOT / 'runtime/backends/deepseek_v41_ffn/tests/engram_hash_fixture.hpp'


@pytest.fixture(scope='module')
def fixture_reader(tmp_path_factory):
    folder = tmp_path_factory.mktemp('engram-fixture-reader')
    source = folder / 'check.cpp'
    source.write_text('#include "' + str(HEADER) + '''"
#include <iostream>
int main(int argc, char** argv) try {
  if (argc != 2) return 3;
  auto fixture = mirage::backends::deepseek_v41_ffn::tests::load_hash_fixture(argv[1]);
  std::cout << fixture.calls.size() << " " << fixture.calls[0].ids.size()
            << " " << fixture.calls[1].ids.size() << "\\n";
  return 0;
} catch (const std::exception& error) { std::cerr << error.what(); return 1; }
''')
    binary = folder / 'check'
    result = subprocess.run(['g++', '-std=c++20', '-Wall', '-Wextra', '-Werror', str(source), '-o', str(binary)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return binary


def test_original_literal_receipt_and_cpu_loader(fixture_reader):
    receipt = json.loads((FIXTURE / 'receipt.json').read_text())
    assert hashlib.sha256((FIXTURE / 'receipt.json').read_bytes()).hexdigest() == '2c882d2594248377a89643773a6b257d32bddf803b80ab2f5d017a1c96433536'
    assert receipt['contract']['split_calls'] == [{'start': 0, 'tokens': 8}, {'start': 8, 'tokens': 3}]
    for record in receipt['artifacts'].values():
        data = (FIXTURE / record['artifact']).read_bytes()
        assert len(data) == record['bytes']
        assert hashlib.sha256(data).hexdigest() == record['sha256']
    result = subprocess.run([str(fixture_reader), str(FIXTURE)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout == '2 8 3\n'


@pytest.mark.parametrize('name,change', [('prefill_hashes.i64', 'bytes'), ('decode_hashes.i64', 'size'),
                                        ('prefill_mask.u8', 'missing'), ('receipt.json', 'bytes'),
                                        ('token_map.i32', 'symlink')])
def test_literal_fixture_loader_rejects_changes(fixture_reader, tmp_path, name, change):
    destination = tmp_path / 'fixture'; shutil.copytree(FIXTURE, destination)
    file = destination / name
    if change == 'bytes':
        data = bytearray(file.read_bytes()); data[0] ^= 1; file.write_bytes(data)
    elif change == 'size': file.write_bytes(file.read_bytes()[:-1])
    elif change == 'missing': file.unlink()
    else:
        file.unlink(); file.symlink_to(FIXTURE / name)
    result = subprocess.run([str(fixture_reader), str(destination)], capture_output=True, text=True)
    assert result.returncode != 0
    assert name in result.stderr
