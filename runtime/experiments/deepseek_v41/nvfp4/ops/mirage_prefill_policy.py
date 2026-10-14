"""Optional host-local prefill pacing for the diagnostic colsplit operator.

The selected policy becomes part of the generation manifest before it is
digested. Existing native/frontend binaries already implement these controls.
This module is installed beside the generated operator on both hosts.
"""
import hashlib
import json


def apply_prefill_policy(manifest, path):
    """Load a complete, bounded override; absence preserves operator defaults.

    A fixed policy enforces duty pacing even with only one cold request.
    Adaptive scheduling may bypass duty waits when no scalar work is runnable.
    Never interpret an adaptive duty value as a sustained-load thermal cap.
    """
    if not path.exists():
        return None
    raw = path.read_bytes()
    policy = json.loads(raw)
    keys = {'prefill_mode', 'quantum', 'duty_percent'}
    if not isinstance(policy, dict) or set(policy) != keys:
        raise ValueError('prefill policy requires exactly prefill_mode, quantum and duty_percent')
    if policy['prefill_mode'] not in ('fixed', 'adaptive'):
        raise ValueError('prefill policy mode must be fixed or adaptive')
    for key, maximum in (('quantum', 32768), ('duty_percent', 100)):
        if type(policy[key]) is not int or not 1 <= policy[key] <= maximum:
            raise ValueError(f'prefill policy {key} must be an integer in 1..{maximum}')
    scheduling = {**manifest['scheduling'], **policy}
    if policy['prefill_mode'] == 'fixed':
        scheduling.pop('contended_quantum', None)
    elif scheduling.get('contended_quantum', 1) > policy['quantum']:
        raise ValueError('prefill policy quantum is below the existing contended quantum')
    manifest['scheduling'] = scheduling
    return {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest(),
            'policy': policy, 'effective_scheduling': scheduling.copy()}
