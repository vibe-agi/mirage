"""Frozen identities for source-only native 1017 artifacts."""

KERNEL_ID = 'deepseek_v41.fp4_routed_expert.v1'
QUANTIZATION_ID = 'fp4-e2m1-ue8m0-group32-v1'
COMPILER_ID = 'mirage.deepseek_v41.fp4_direct.v1'
HARDWARE_SM = 'sm_121'
CODE_ARCH = 'sm_121a'


def native_build_identity(layout):
    return {
        'compiler_id': COMPILER_ID,
        'package_schema_version': 1,
        'target_sm': HARDWARE_SM,
        'kernel_id': KERNEL_ID,
        'quantization_id': QUANTIZATION_ID,
        'kernel_layout_sha256': layout.layout_sha256,
        'scratch_bytes': layout.workspace_bytes_per_token,
        'alignment': layout.alignment,
    }
