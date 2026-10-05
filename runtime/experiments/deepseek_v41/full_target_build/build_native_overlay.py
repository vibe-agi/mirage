"""Explicit CPU conversion/publication of the pinned native drowzeys TP2 overlay."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src'))

from mirage.adapters.deepseek_v41_native_overlay import (
    _PRODUCTION, _inspect_native_overlay, _json, _pin, _put, _require,
    _with_local_metadata, convert_native_overlay, make_overlay_manifest,
    verify_native_overlay,
)
from mirage.model_activation import parse_model_activation_manifest, validate_model_activation
from mirage.resident_build import _write_json_atomic
from mirage.rule_h import derive_rule_h
from runtime.experiments.deepseek_v41.full_target_build.build_package import (
    _owned_closure, _prior_records, bind_with_inheritance,
)


def definition_from_args(args):
    definition = _inspect_native_overlay(args.base, args.patch, _json(args.manifest), args.rank, _PRODUCTION)
    return _with_local_metadata(definition, activation=args.activation, memory_budget=args.memory_budget,
                               mounts=args.mounts, base_binding=args.base_binding,
                               profile_root=args.profile_root)


def publish(args, definition):
    output = args.output.absolute()
    proof = verify_native_overlay(args.base, output, definition)
    package = output / 'model'
    root_sha = proof['model_index_sha256']
    owner = _json(package / 'model.index.json')['experts'][0]['owner']
    _owned_closure(package, definition.plan, owner)
    # Rebind even on rerun; a publication never trusts a stale saved receipt.
    binding = bind_with_inheritance(package, output / 'binding.json', root_sha,
                                    _prior_records(args.prior_binding))
    activation = _json(output / 'activation.json')
    budget = _json(output / 'memory-budget.json')
    rule_h = derive_rule_h(budget, mem_total_bytes=args.mem_total)
    slots = sum(pool['slots'] for pool in activation['expert_pools'])
    stream = sum(pool.get('stream_slots', 0) for pool in activation['expert_pools'])
    _require(slots <= rule_h['expert_slots'] and stream == rule_h['stream_slots'] and
             activation['limits']['cuda_uma_ceiling_bytes'] <= rule_h['cuda_uma_ceiling_bytes'],
             'original tuned capacity exceeds Rule H')
    admitted = validate_model_activation(parse_model_activation_manifest(activation, base=output))
    receipt = {**proof, 'kind': 'deepseek-v41-native-overlay-publication',
               'output_stage': str(output), 'binding_sha256': _pin(output / 'binding.json').sha256,
               'activation_sha256': _pin(output / 'activation.json').sha256,
               'memory_budget_sha256': _pin(output / 'memory-budget.json').sha256,
               'binding_content_verified': binding.content_verified,
               'rule_h': rule_h, 'loader_ledger': admitted.budget.to_dict()}
    _write_json_atomic(output / 'publication.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    manifest = commands.add_parser('manifest', help='verify patch and hash both rank metadata trees')
    manifest.add_argument('--rank0-metadata', type=Path, required=True)
    manifest.add_argument('--rank1-metadata', type=Path, required=True)
    manifest.add_argument('--patch', type=Path, required=True)
    manifest.add_argument('--output', type=Path, required=True)
    for command in ('convert', 'verify', 'bind'):
        sub = commands.add_parser(command)
        for name in ('base', 'patch', 'manifest', 'output', 'activation', 'memory-budget', 'mounts', 'base-binding', 'profile-root'):
            sub.add_argument('--' + name, type=Path, required=True)
        sub.add_argument('--rank', type=int, choices=(0, 1), required=True)
        if command == 'bind':
            sub.add_argument('--prior-binding', type=Path, action='append', required=True)
            sub.add_argument('--mem-total', type=int, required=True, help='observed host MemTotal bytes')
    args = parser.parse_args()
    if args.command == 'manifest':
        value = make_overlay_manifest({0: args.rank0_metadata, 1: args.rank1_metadata}, args.patch)
        _require(not args.output.exists(), 'manifest output already exists')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _put(args.output, value)
        result = {'manifest_sha256': _pin(args.output).sha256, 'content_sha256': hashlib.sha256(
            json.dumps(value, separators=(',', ':'), sort_keys=True).encode()).hexdigest(),
                  'metadata_only_base_check': True, 'base_payload_verified': False}
    else:
        definition = definition_from_args(args)
        if args.command == 'convert':
            result = convert_native_overlay(definition, args.output)
        elif args.command == 'verify':
            result = verify_native_overlay(args.base, args.output, definition)
        else:
            result = publish(args, definition)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
