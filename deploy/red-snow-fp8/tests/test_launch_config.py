from pathlib import Path
import subprocess


LAUNCH = (Path(__file__).parents[1] / "launch-node.sh").read_text()


def test_launch_uses_current_home_and_configured_nccl(tmp_path):
    home = tmp_path / "serving user"
    model = home / "models" / "RED-SNOW-5.3-FLASH-FP8-ATTN-BF16-de7a4bc"
    hook = home / "red-snow-fp8-deploy" / "hook"
    nccl = tmp_path / "custom nccl"
    for directory in (model, hook, nccl):
        directory.mkdir(parents=True)
    for f in ("config.json", "model.safetensors.index.json", "chat_template.jinja"):
        (model / f).touch()
    for f in ("sitecustomize.py", "patch_sglang.py", "red_snow_loader.py"):
        (hook / f).touch()
    (nccl / "libnccl.so.2.30.7").touch()
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\ncase "$1" in image) exit 0;; container) exit 1;; run) printf "%s\\n" "$@";; esac\n')
    docker.chmod(0o755)
    env = dict(HOME=str(home), PATH=f"{tmp_path}:/usr/bin:/bin", RED_SNOW_NCCL_DIR=str(nccl),
               RED_SNOW_DIST_INIT_ADDR="node-0:29999")
    run = subprocess.run(["bash", str(Path(__file__).parents[1] / "launch-node.sh"), "1"],
                         env=env, text=True, capture_output=True, check=True)
    assert f"src={model},dst=/model," in run.stdout
    assert f"src={hook},dst=/opt/red-snow-hook," in run.stdout
    assert f"src={nccl},dst=/opt/tp4-nccl/lib," in run.stdout
    assert f"src={nccl}/libnccl.so.2.30.7,dst=" in run.stdout
    assert "node-0:29999" in run.stdout.splitlines()
    assert (hook.parent / "cache").is_dir()


def test_gb10_uses_zero_rope_compatible_triton_dsa() -> None:
    assert "--dsa-prefill-backend triton_sparse_mla" in LAUNCH
    assert "--dsa-decode-backend triton" in LAUNCH
    assert "--kv-cache-dtype bfloat16" in LAUNCH


def test_gb10_uses_sm121_compatible_triton_moe() -> None:
    assert "--moe-runner-backend triton" in LAUNCH
    assert "--moe-runner-backend flashinfer_trtllm" not in LAUNCH


def test_launch_uses_selective_bf16_attention_snapshot() -> None:
    assert "RED-SNOW-5.3-FLASH-FP8-ATTN-BF16-de7a4bc" in LAUNCH


def test_launch_enables_fixed_kpool_prefix_reuse() -> None:
    assert "--disable-radix-cache" not in LAUNCH


def test_launch_uses_baked_v0523_runtime() -> None:
    assert "red-snow-sglang:v0.5.23-gb10-f07b6da" in LAUNCH
    assert 'patches_baked=${RED_SNOW_SGLANG_PATCHES_BAKED:-1}' in LAUNCH
    assert '--env "RED_SNOW_SGLANG_PATCHES_BAKED=$patches_baked"' in LAUNCH
    assert "--restart unless-stopped" in LAUNCH


def test_launch_chunks_long_prefill_for_unified_memory() -> None:
    assert "--chunked-prefill-size 2048" in LAUNCH
    assert "--max-prefill-tokens 2048" in LAUNCH
    assert "SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION=0.01" in LAUNCH


def test_launch_can_enable_local_dflash2() -> None:
    assert "RED_SNOW_DRAFT_MODEL" in LAUNCH
    assert "dst=/draft-model,readonly" in LAUNCH
    assert "--speculative-algorithm DFLASH" in LAUNCH
    assert "--speculative-draft-model-path /draft-model" in LAUNCH
    assert "--speculative-draft-model-quantization unquant" in LAUNCH
    assert "--speculative-num-draft-tokens" in LAUNCH
    assert "RED_SNOW_DFLASH_TOKENS:-5" in LAUNCH
    assert "--speculative-draft-attention-backend flashinfer" in LAUNCH
    assert "--speculative-draft-attention-backend fa4" not in LAUNCH
    assert "RED_SNOW_DFLASH_MAX_RUNNING_REQUESTS:-2" in LAUNCH
    assert "RED_SNOW_DFLASH_MAX_MAMBA_CACHE_SIZE:-12" in LAUNCH
    assert "RED_SNOW_DFLASH_MEM_FRACTION_STATIC:-0.84" in LAUNCH
    assert '--max-running-requests "$max_running_requests"' in LAUNCH
    assert '--max-mamba-cache-size "$max_mamba_cache_size"' in LAUNCH
    assert '--mem-fraction-static "$mem_fraction_static"' in LAUNCH


def test_launch_exposes_full_model_context() -> None:
    assert "--context-length 1048576" in LAUNCH
    assert "--context-length 32768" not in LAUNCH
