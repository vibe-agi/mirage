"""Closed native runtime policy, separate from immutable model-stage scheduling.

RDMA schema v1 pins six ordinary files at explicit runtime destinations, exact
character-device identities, one HCA/GID, and unlimited memlock. It does not
admit arbitrary loader paths, device directories, or container privileges.
"""
from __future__ import annotations

import copy
from pathlib import PurePosixPath
import re

from mirage.errors import MirageError
from . import guard


def _require(condition, message):
    if not condition:
        raise MirageError(message)


def validate_policy(value):
    fields = {'schema_version','resident_device_copy','shared_split','lookahead',
              'lookahead_k','prefill_mode','quantum','duty_percent','contended_quantum'}
    _require(type(value) is dict and set(value) == fields, 'native performance fields differ')
    _require(type(value['schema_version']) is int and value['schema_version'] == 1,
             'native performance schema differs')
    _require(all(type(value[k]) is bool for k in ('resident_device_copy','shared_split','lookahead')),
             'native performance flags require booleans')
    _require(type(value['lookahead_k']) is int and 1 <= value['lookahead_k'] <= 6,
             'native performance lookahead_k must be 1..6')
    _require(value['prefill_mode'] in ('fixed','adaptive') and
             type(value['quantum']) is int and value['quantum'] in (8192,16384,32768) and
             type(value['duty_percent']) is int and value['duty_percent'] in (75,100),
             'native performance prefill selection differs')
    contended = value['contended_quantum']
    _require((value['prefill_mode'] == 'fixed' and contended is None) or
             (value['prefill_mode'] == 'adaptive' and type(contended) is int and contended == 8192),
             'native performance contended quantum differs')
    return copy.deepcopy(value)


def _path(value):
    _require(type(value) is str and value.startswith('/') and
             not any(c in value for c in ('\x00','\n',',')) and
             str(PurePosixPath(value)) == value and '..' not in PurePosixPath(value).parts,
             'native RDMA requires a normalized absolute path')
    return PurePosixPath(value)


def validate_rdma(value, *, reserved_paths=()):
    fields = {'schema_version','files','devices','hca','gid_index','memlock'}
    _require(type(value) is dict and set(value) == fields, 'native RDMA fields differ')
    _require(type(value['schema_version']) is int and value['schema_version'] == 1,
             'native RDMA schema differs')
    _require(type(value['hca']) is str and re.fullmatch('[A-Za-z0-9_]{1,64}',value['hca']) is not None and
             type(value['gid_index']) is int and 0 <= value['gid_index'] <= 255,
             'native RDMA HCA/GID differs')
    memlock = value['memlock']
    _require(type(memlock) is dict and set(memlock) == {'soft','hard'} and
             all(type(v) is int and v == -1 for v in memlock.values()), 'native RDMA requires unlimited memlock')
    files = value['files']
    _require(type(files) is list and len(files) == 6, 'native RDMA requires the complete six-file closure')
    roles, targets = set(), set()
    library_root = r'/(?:usr/)?lib/(?:aarch64|x86_64)-linux-gnu/'
    for row in files:
        _require(type(row) is dict and set(row) == {'host_file','runtime_path'}, 'native RDMA file fields differ')
        pin = row['host_file']
        _require(type(pin) is dict and set(pin) == {'path','bytes','sha256'}, 'native RDMA pin fields differ')
        _path(pin['path'])
        _require(type(pin['bytes']) is int and pin['bytes'] > 0 and type(pin['sha256']) is str and
                 re.fullmatch('[a-f0-9]{64}',pin['sha256']) is not None, 'native RDMA file pin differs')
        target = _path(row['runtime_path'])
        role = None
        if str(target) == '/etc/libibverbs.d/mlx5.driver': role = 'config'
        match = re.fullmatch(library_root + r'(libibverbs\.so\.1|libnl-3\.so\.200|libnl-route-3\.so\.200|'
                             r'libmlx5\.so\.[0-9.]+|libibverbs/libmlx5-rdmav[0-9]+\.so)',str(target))
        if match:
            name = match.group(1)
            role = 'provider' if name.startswith('libibverbs/') else ('mlx5' if name.startswith('libmlx5.') else name)
        _require(role is not None and role not in roles and target not in targets,
                 'native RDMA destination missing, duplicated, or outside admitted library/config roots')
        for reserved in reserved_paths:
            path = _path(reserved)
            _require(target != path and path not in target.parents and target not in path.parents,
                     'native RDMA runtime mount collision')
        roles.add(role); targets.add(target)
    devices = value['devices']
    _require(type(devices) is list and 2 <= len(devices) <= 65, 'native RDMA device closure required')
    paths = set()
    for row in devices:
        _require(type(row) is dict and set(row) == {'path','major','minor'}, 'native RDMA device fields differ')
        path = row['path']
        _require(type(path) is str and re.fullmatch(r'/dev/infiniband/(?:rdma_cm|uverbs[0-9]+)',path) is not None and
                 path not in paths and all(type(row[k]) is int and 0 <= row[k] <= 0xffffffff for k in ('major','minor')),
                 'native RDMA device identity differs')
        paths.add(path)
    _require('/dev/infiniband/rdma_cm' in paths, 'native RDMA requires rdma_cm and uverbs devices')
    return copy.deepcopy(value)


def verify_rdma(value):
    """Run on the selected host at preparation, observation and initialization."""
    value = validate_rdma(value)
    for row in value['files']:
        pin = row['host_file']
        path = guard.regular(pin['path'])
        _require(path.stat().st_size == pin['bytes'] and guard.sha(path) == pin['sha256'],
                 'native RDMA host file bytes differ')
    guard.verify_devices(value['devices'])


def environment(policy):
    policy = validate_policy(policy)
    native = {'MIRAGE_V41_SHARED_SPLIT':str(int(policy['shared_split'])),
              'MIRAGE_V41_LOOKAHEAD':str(int(policy['lookahead'])),
              'MIRAGE_V41_LOOKAHEAD_K':str(policy['lookahead_k'])}
    # The current resident kernel tests presence, so even "0" enables copying.
    if policy['resident_device_copy']: native['MIRAGE_V41_RESIDENT_DEVICE_COPY'] = '1'
    frontend = {'MIRAGE_CURSOR_PREFILL_SCHEDULING':policy['prefill_mode'],
                'MIRAGE_CURSOR_QUANTUM':str(policy['quantum']),
                'MIRAGE_CURSOR_PREFILL_DUTY_PERCENT':str(policy['duty_percent'])}
    if policy['contended_quantum'] is not None:
        frontend['MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM'] = str(policy['contended_quantum'])
    return native, frontend
