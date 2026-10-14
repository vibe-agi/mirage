"""Bounded operations overrides on an existing generation manifest."""
import copy
import hashlib
import json

import pytest

from runtime.experiments.deepseek_v41.nvfp4.ops.mirage_prefill_policy import apply_prefill_policy


@pytest.fixture
def manifest():
    return {'scheduling': {'prefill_mode': 'adaptive', 'quantum': 32768,
                          'contended_quantum': 8192, 'duty_percent': 100,
                          'joint_decode': 4, 'prefill_overlap': True},
            'resident_states': 4, 'active_limit': 4, 'guard': {'max_temp_c': 85}}


def test_absent_policy_preserves_generation(tmp_path, manifest):
    before = copy.deepcopy(manifest)
    assert apply_prefill_policy(manifest, tmp_path/'missing') is None
    assert manifest == before


def test_fixed_policy_removes_adaptive_override_and_records_exact_bytes(tmp_path, manifest):
    path = tmp_path/'policy.json'
    raw = b'{"prefill_mode":"fixed","quantum":8192,"duty_percent":50}\n'
    path.write_bytes(raw)
    before = copy.deepcopy(manifest)
    receipt = apply_prefill_policy(manifest, path)
    assert manifest['scheduling'] == {'prefill_mode': 'fixed', 'quantum': 8192,
                                      'duty_percent': 50, 'joint_decode': 4,
                                      'prefill_overlap': True}
    assert {k:v for k,v in manifest.items() if k != 'scheduling'} == {
        k:v for k,v in before.items() if k != 'scheduling'}
    assert receipt['sha256'] == hashlib.sha256(raw).hexdigest()
    assert receipt['effective_scheduling'] == manifest['scheduling']
    manifest['scheduling']['quantum'] = 1
    assert receipt['effective_scheduling']['quantum'] == 8192


@pytest.mark.parametrize('change', [
    {'quantum': 0}, {'quantum': 32769}, {'quantum': True}, {'quantum': 8192.0},
    {'duty_percent': 0}, {'duty_percent': 101}, {'duty_percent': False},
    {'duty_percent': '50'}, {'prefill_mode': 'unknown'}, {'prefill_mode': None},
    {'extra': 1}, {'max_temp_c': 95}, {'prefill_mode': 'adaptive', 'quantum': 4096},
])
def test_invalid_override_fails_without_mutation(tmp_path, manifest, change):
    path = tmp_path/'policy.json'
    policy = {'prefill_mode': 'fixed', 'quantum': 8192, 'duty_percent': 50}
    path.write_text(json.dumps({**policy, **change}))
    before = copy.deepcopy(manifest)
    with pytest.raises(ValueError):
        apply_prefill_policy(manifest, path)
    assert manifest == before


@pytest.mark.parametrize('value', ['[]', 'null', '{}', '{"prefill_mode":"fixed"}', '{'])
def test_incomplete_policy_fails_without_mutation(tmp_path, manifest, value):
    path = tmp_path/'policy.json'
    path.write_text(value)
    before = copy.deepcopy(manifest)
    with pytest.raises(ValueError):
        apply_prefill_policy(manifest, path)
    assert manifest == before


def test_adaptive_policy_retains_contention_setting(tmp_path, manifest):
    path = tmp_path/'policy.json'
    path.write_text(json.dumps({'prefill_mode': 'adaptive', 'quantum': 16384, 'duty_percent': 100}))
    apply_prefill_policy(manifest, path)
    assert manifest['scheduling']['contended_quantum'] == 8192
