# L3 Unified Native Serving Shell (`runtime/modules/native_serve`)

Zero-external-dependency Python (`>= 3.9`) + C++20 serving infrastructure shared by Mirage's native multi-node inference engines (adopted by **Kimi K3.1 V2 / PP4 / TP4** and reusable by future native models).

## Components

| File | Responsibility |
| :--- | :--- |
| `worker_pipe.py` | Timeout-protected rank worker pipes (`WorkerPipe`, `WorkerTimeoutError`) preventing silent deadlocks on stalled rank I/O or container disconnects. |
| `deploy_utils.py` | Read-only container orchestration (`docker run --read-only`), LAN `stage_hosts` key-pinned SSH/SCP helpers, and Studio recipe registration helpers. |
| `vision_worker.py` | Isolated, self-healing vision encoder sidecar supervisor (auto-restarts on OOM/crash without taking down text serving; returns clean HTTP 400 on corrupt media). |
| `prefix_cache.py` | Standardized 4-rank NVMe prefix cache protocol (`run_disk_protocol`, manifest + binary + token-sequence SHA-256 verification, fail-closed corruption rejection). |
| `verify_harness.py` | Unified offline/cluster acceptance gate (`VerificationGate`) checking bit-exactness (`T99 == 0`, greedy parity), monotonic speed (`>= 1.00x`), `MemAvailable >= 8 GiB`, and board temperature `<= 89°C`. |
| `arm_sha256.cpp` | Hardware-accelerated ARMv8-A Crypto (`-march=armv8-a+crypto`) SHA-256 helper shared by NVMe prefix-cache checksums on GB10 Grace CPUs. |

## Verification

```bash
python3 -m pytest -v tests/test_native_serve.py
python3 -m unittest discover -s runtime/experiments/kimi_k31 -p "frontend_test.py"
```
