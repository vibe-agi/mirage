"""Pure check lists for the committed-source offline build runner."""


def native_checks():
    checks = [
        ['native-configure', ['cmake', '-S', '/workspace/src/runtime', '-B', '/workspace/output/native'], 300],
        ['native-build', ['cmake', '--build', '/workspace/output/native', '--parallel', '2', '--target',
                          'mirage_deepseek_v41_serve', 'mirage_deepseek_v41_nvfp4_ffn_test', 'mirage_deepseek_v41_fp8_gemv_test', 'mirage_tp2_serving_test',
                          'mirage_deepseek_v41_session_state_test', 'mirage_deepseek_v41_target_manifest_test',
                          'mirage_session_backend_service_test',
                          'mirage_cursor_backend_harness', 'mirage_cursor_backend_service_test',
                          'mirage_deepseek_v41_engram_hash_driver_test', 'mirage_deepseek_v41_nvfp4_descriptor_contract_test',
                          'mirage_tp2_speculation_test', 'mirage_deepseek_v41_speculation_policy_test',
                          'mirage_deepseek_v41_nvfp4_colsplit_prefill_test', 'mirage_deepseek_v41_prefill_ffn_test',
                          'mirage_deepseek_v41_prefill_colsplit_waves_test', 'mirage_deepseek_v41_prefill_driver_test',
                          'mirage_deepseek_v41_joint_decode_driver_test', 'mirage_deepseek_v41_prefill_plan_test'], 2400],
        ['checkpoint-tests', ['/workspace/output/native/modules/tp2_serving/mirage_tp2_serving_test'], 90],
        ['speculation-tests', ['/workspace/output/native/modules/tp2_serving/mirage_tp2_speculation_test'], 90],
        ['speculation-policy-tests', ['/workspace/output/native/experiments/deepseek_v41/serve/mirage_deepseek_v41_speculation_policy_test'], 90],
        ['session-backend-tests', ['/workspace/output/native/modules/model_runtime/mirage_session_backend_service_test'], 90],
        ['cursor-backend-tests', ['/workspace/output/native/modules/model_runtime/mirage_cursor_backend_service_test'], 90],
        ['descriptor-contract-tests', ['/workspace/output/native/backends/deepseek_v41_ffn/mirage_deepseek_v41_nvfp4_descriptor_contract_test'], 90],
        ['session-tests', ['/workspace/output/native/experiments/deepseek_v41/serve/mirage_deepseek_v41_session_state_test'], 90],
        ['target-manifest-tests', ['/workspace/output/native/experiments/deepseek_v41/serve/mirage_deepseek_v41_target_manifest_test'], 90],
        ['colsplit-waves-tests', ['/workspace/output/native/backends/deepseek_v41_ffn/mirage_deepseek_v41_prefill_colsplit_waves_test'], 300],
        ['prefill-driver-tests', ['/workspace/output/native/experiments/deepseek_v41/serve/mirage_deepseek_v41_prefill_driver_test'], 300],
        ['joint-driver-tests', ['/workspace/output/native/experiments/deepseek_v41/serve/mirage_deepseek_v41_joint_decode_driver_test'], 300],
        ['prefill-plan-tests', ['/workspace/output/native/experiments/deepseek_v41/serve/mirage_deepseek_v41_prefill_plan_test'], 300],
    ]
    return checks


def rust_checks():
    common = ['--locked', '--offline', '--manifest-path',
              '/workspace/src/runtime/services/deepseek_v41_agent/Cargo.toml',
              '--jobs', '4', '--config', '/inputs/config.toml']
    checks = [
        ['frontend-lib-tests', ['/opt/rust/bin/cargo', 'test', *common, '--lib'], 300],
        ['frontend-bin-tests', ['/opt/rust/bin/cargo', 'test', *common, '--bin', 'mirage-model-server'], 300],
        ['frontend-build', ['/opt/rust/bin/cargo', 'build', *common, '--release', '--bin', 'mirage-model-server'], 600],
    ]
    return checks
