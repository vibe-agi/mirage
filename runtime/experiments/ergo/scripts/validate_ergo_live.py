#!/usr/bin/env python3
"""Phase B Pre-Switchover Verifier & Post-Switchover Live Acceptance / M1-M2 Benchmark Suite
for Ergo-Uncensored-EXL3-3.08bpw on Mirage 4x DGX Spark (dgpp-serve + miraged gateway).

Modes:
  --mode precheck : 100% read-only 4-Spark readiness verification (safe while glm53-fp8 is live).
  --mode live     : End-to-end protocol (OpenAI + Anthropic + Claude alias + tool-use),
                    quality/intelligence probes, and C1/C4 decode throughput + spec_tau benchmarks.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HOSTS = ("spark-2a59", "spark-33bb", "spark-bc70", "spark-c4e4")
EXPECTED_TAILSCALE_IPS = ("100.64.0.9", "100.64.0.10", "100.64.0.15", "100.64.0.16")


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 120.0,
) -> Tuple[int, Dict[str, str], Any]:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    hdrs = {"User-Agent": "mirage-ergo-validate/1.0"}
    if raw is not None:
        hdrs["Content-Type"] = "application/json"
        hdrs["Content-Length"] = str(len(raw))
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=raw, method=method, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            rh = {k.lower(): v for k, v in resp.headers.items()}
            try:
                parsed = json.loads(body.decode("utf-8", errors="replace"))
            except ValueError:
                parsed = body.decode("utf-8", errors="replace")
            return int(resp.status), rh, parsed
    except urllib.error.HTTPError as exc:
        body = exc.read()
        rh = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else [])}
        try:
            parsed = json.loads(body.decode("utf-8", errors="replace"))
        except ValueError:
            parsed = body.decode("utf-8", errors="replace")
        return int(exc.code), rh, parsed


def parse_prometheus_metrics(text: str) -> Dict[str, float]:
    """Extract scalar dgpp_* counters/gauges from Prometheus text exposition."""
    out: Dict[str, float] = {}
    pat = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9eE.]+)$")
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = pat.match(s)
        if not m:
            continue
        name, labels, val_s = m.groups()
        # Skip multi-series histograms/per-position/per-slot metrics, keep model_name-only scalars.
        if labels and ("," in labels or 'model_name="' not in labels):
            continue
        try:
            out[name] = float(val_s)
        except ValueError:
            pass
    return out


def scrape_dgpp_metrics(metrics_url: str, timeout: float = 5.0) -> Dict[str, float]:
    if not metrics_url:
        return {}
    try:
        req = urllib.request.Request(metrics_url, headers={"User-Agent": "mirage-ergo-validate/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return {}
            return parse_prometheus_metrics(resp.read().decode("utf-8", errors="replace"))
    except Exception:  # noqa: BLE001
        return {}


def compute_spec_tau(before: Dict[str, float], after: Dict[str, float]) -> Optional[float]:
    d_acc = after.get("dgpp_spec_decode_num_accepted_tokens_total", 0.0) - before.get(
        "dgpp_spec_decode_num_accepted_tokens_total", 0.0
    )
    d_drf = after.get("dgpp_spec_decode_num_drafts_total", 0.0) - before.get(
        "dgpp_spec_decode_num_drafts_total", 0.0
    )
    if d_drf > 0 and d_acc >= 0:
        return round(1.0 + d_acc / d_drf, 3)
    return None


def stream_sse_request(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    *,
    protocol: str = "openai",
    timeout: float = 180.0,
) -> Dict[str, Any]:
    """Execute a streaming OpenAI or Anthropic SSE request and measure TTFT + decode tok/s."""
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    hdrs = {
        "Content-Type": "application/json",
        "Content-Length": str(len(raw)),
        "User-Agent": "mirage-ergo-validate/1.0",
    }
    hdrs.update(headers)
    req = urllib.request.Request(url, data=raw, method="POST", headers=hdrs)

    t0 = time.perf_counter()
    t_first: Optional[float] = None
    text_parts: List[str] = []
    thinking_parts: List[str] = []
    events_seen: List[str] = []
    prompt_tokens = 0
    cached_tokens = 0
    output_tokens = 0
    delta_chunks = 0
    finish_reason: Optional[str] = None
    stream_error: Optional[str] = None
    status = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(resp.status)
            cur_event = ""
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if line.startswith("event:"):
                    cur_event = line[6:].strip()
                    events_seen.append(cur_event)
                    continue
                if line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_s = line[5:].strip()
                if not data_s or data_s == "[DONE]":
                    continue
                try:
                    obj = json.loads(data_s)
                except ValueError:
                    continue
                if not isinstance(obj, dict):
                    continue

                if obj.get("type") == "error" or (isinstance(obj.get("error"), dict) and not obj.get("choices")):
                    err = obj.get("error")
                    stream_error = err.get("message") if isinstance(err, dict) else str(err)
                    continue

                if protocol == "anthropic":
                    etype = obj.get("type") or cur_event
                    if etype == "message_start":
                        u = (obj.get("message") or {}).get("usage") or {}
                        prompt_tokens = max(
                            prompt_tokens,
                            int(u.get("input_tokens") or 0)
                            + int(u.get("cache_read_input_tokens") or 0)
                            + int(u.get("cache_creation_input_tokens") or 0),
                        )
                        cached_tokens = max(cached_tokens, int(u.get("cache_read_input_tokens") or 0))
                    elif etype == "content_block_delta":
                        delta = obj.get("delta") or {}
                        dt = delta.get("type")
                        if dt == "thinking_delta" and delta.get("thinking"):
                            if t_first is None:
                                t_first = time.perf_counter()
                            thinking_parts.append(str(delta["thinking"]))
                            delta_chunks += 1
                        elif dt == "text_delta" and delta.get("text"):
                            if t_first is None:
                                t_first = time.perf_counter()
                            text_parts.append(str(delta["text"]))
                            delta_chunks += 1
                        elif dt == "input_json_delta" and delta.get("partial_json"):
                            if t_first is None:
                                t_first = time.perf_counter()
                            delta_chunks += 1
                    elif etype == "message_delta":
                        d = obj.get("delta") or {}
                        if d.get("stop_reason"):
                            finish_reason = str(d["stop_reason"])
                        u = obj.get("usage") or {}
                        if u.get("output_tokens") is not None:
                            output_tokens = max(output_tokens, int(u["output_tokens"]))
                        if any(k in u for k in ("input_tokens", "cache_read_input_tokens")):
                            prompt_tokens = max(
                                prompt_tokens,
                                int(u.get("input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0),
                            )
                            cached_tokens = max(cached_tokens, int(u.get("cache_read_input_tokens") or 0))
                else:
                    choices = obj.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        c0 = choices[0]
                        if c0.get("finish_reason"):
                            finish_reason = str(c0["finish_reason"])
                        delta = c0.get("delta") or {}
                        if delta.get("reasoning_content"):
                            if t_first is None:
                                t_first = time.perf_counter()
                            thinking_parts.append(str(delta["reasoning_content"]))
                            delta_chunks += 1
                        if delta.get("content"):
                            if t_first is None:
                                t_first = time.perf_counter()
                            text_parts.append(str(delta["content"]))
                            delta_chunks += 1
                    u = obj.get("usage")
                    if isinstance(u, dict):
                        if u.get("prompt_tokens") is not None:
                            prompt_tokens = max(prompt_tokens, int(u["prompt_tokens"]))
                        det = u.get("prompt_tokens_details") or {}
                        if isinstance(det, dict) and det.get("cached_tokens") is not None:
                            cached_tokens = max(cached_tokens, int(det["cached_tokens"]))
                        if u.get("completion_tokens") is not None:
                            output_tokens = max(output_tokens, int(u["completion_tokens"]))
    except urllib.error.HTTPError as exc:
        status = int(exc.code)
        stream_error = exc.read().decode("utf-8", errors="replace")[:300]
    except Exception as exc:  # noqa: BLE001
        stream_error = str(exc)[:300]

    t_end = time.perf_counter()
    total_s = max(1e-6, t_end - t0)
    ttft_s = (t_first - t0) if t_first is not None else None
    gen_toks = output_tokens if output_tokens > 0 else delta_chunks
    decode_window = (t_end - t_first) if (t_first is not None and t_end > t_first) else total_s
    decode_tok_s = (max(0, gen_toks - 1) / decode_window) if (gen_toks > 1 and t_first is not None) else (gen_toks / total_s)
    tpot_ms = (1000.0 / decode_tok_s) if decode_tok_s > 0 else None

    return {
        "ok": status == 200 and stream_error is None and gen_toks > 0,
        "status": status,
        "error": stream_error,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "output_tokens": gen_toks,
        "ttft_ms": round(ttft_s * 1000.0, 1) if ttft_s is not None else None,
        "decode_tok_s": round(decode_tok_s, 2),
        "tpot_ms": round(tpot_ms, 2) if tpot_ms is not None else None,
        "total_s": round(total_s, 2),
        "events_count": len(events_seen),
        "events_tail": events_seen[-5:],
        "thinking_preview": "".join(thinking_parts)[:160],
        "text_preview": "".join(text_parts)[:200],
        "text": "".join(text_parts),
    }


def run_precheck(ssh_user: str, miraged_url: str, recipe_id: str) -> Dict[str, Any]:
    """Read-only 4-Spark pre-switchover readiness check (never touches running containers)."""
    remote_probe = r"""
python3 - <<'PY'
import hashlib, json, os, subprocess
from pathlib import Path

def sh(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    return p.returncode, p.stdout.strip(), p.stderr.strip()

bin_p = Path("/opt/mirage-dgpp/bin/dgpp-serve")
cfg_p = Path("/opt/mirage-dgpp/configs/cluster_ergo_uncensored_308_nccl_w4.json")
base_dir = Path("/data/models/ergo-exl3-3.08bpw")
unc_dir = Path("/data/models/ergo-uncensored-exl3-3.08bpw")
drf_dir = Path("/data/models/ergo-dspark-exl3-4bit")
hf_link = Path("/data/models/hf-cache/models--Mirage--Ergo-Uncensored-EXL3-3.08bpw/snapshots/local")

def sha256(p):
    if not p.exists():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

rc_ip, ip_out, _ = sh(["bash", "-c", "ip -4 -o addr show tailscale0 2>/dev/null | awk '{print $4}' | cut -d/ -f1"])
rc_df, df_out, _ = sh(["df", "-BG", "--output=avail", "/data"])
avail_gb = int(df_out.splitlines()[-1].strip().rstrip("G")) if rc_df == 0 and df_out else -1
rc_c, c_out, _ = sh(["docker", "ps", "-a", "--format", "{{.Names}}={{.State}}"])
ctrs = dict(line.split("=", 1) for line in c_out.splitlines() if "=" in line) if rc_c == 0 else {}

unc_cfg_ok = False
spliced_6bit_count = 0
if (unc_dir / "config.json").exists():
    try:
        cfg = json.loads((unc_dir / "config.json").read_text())
        dw = cfg["quantization_config"]["widths"]["dense"]
        spliced_6bit_count = sum(1 for i in range(14, 53) if dw[i] == 6)
        unc_cfg_ok = (len(dw) == 64 and spliced_6bit_count == 39)
    except Exception:
        pass

hardlink_ok = False
b0, u0 = base_dir / "layer-000.safetensors", unc_dir / "layer-000.safetensors"
if b0.exists() and u0.exists():
    hardlink_ok = (os.stat(b0).st_ino == os.stat(u0).st_ino)

res = {
    "tailscale_ip": ip_out,
    "data_avail_gb": avail_gb,
    "binary_sha256": sha256(bin_p),
    "config_sha256": sha256(cfg_p),
    "base_safetensors": len(list(base_dir.glob("*.safetensors"))) if base_dir.exists() else 0,
    "unc_safetensors": len(list(unc_dir.glob("*.safetensors"))) if unc_dir.exists() else 0,
    "drafter_safetensors": len(list(drf_dir.glob("*.safetensors"))) if drf_dir.exists() else 0,
    "unc_config_39L_6bit": unc_cfg_ok,
    "hardlink_layer000_ok": hardlink_ok,
    "hf_cache_symlink_ok": hf_link.exists() and (hf_link / "config.json").exists(),
    "sync_complete_flag": Path("/data/models/.ergo_sync_complete.json").exists(),
    "containers": {k: v for k, v in ctrs.items() if k.startswith(("ergo-", "glm-srv", "dsv41-"))},
}
print(json.dumps(res))
PY
"""

    nodes: Dict[str, Any] = {}
    errors: List[str] = []

    def probe_one(idx: int) -> Tuple[str, Dict[str, Any]]:
        host = HOSTS[idx]
        if socket.gethostname() == host:
            cmd = ["bash", "-c", remote_probe]
        else:
            cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", f"{ssh_user}@{host}", remote_probe]
        p = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if p.returncode != 0:
            return host, {"error": (p.stderr or p.stdout).strip()[-200:]}
        return host, json.loads(p.stdout.strip().splitlines()[-1])

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for host, data in ex.map(probe_one, range(4)):
            nodes[host] = data

    bin_shas = set()
    cfg_shas = set()
    for idx, host in enumerate(HOSTS):
        d = nodes[host]
        if "error" in d:
            errors.append(f"{host}: ssh probe failed: {d['error']}")
            continue
        if d.get("tailscale_ip") != EXPECTED_TAILSCALE_IPS[idx]:
            errors.append(f"{host}: tailscale_ip={d.get('tailscale_ip')} != {EXPECTED_TAILSCALE_IPS[idx]}")
        if not d.get("binary_sha256"):
            errors.append(f"{host}: missing /opt/mirage-dgpp/bin/dgpp-serve")
        else:
            bin_shas.add(d["binary_sha256"])
        if not d.get("config_sha256"):
            errors.append(f"{host}: missing cluster_ergo_uncensored_308_nccl_w4.json")
        else:
            cfg_shas.add(d["config_sha256"])
        if d.get("base_safetensors", 0) < 65:
            errors.append(f"{host}: base safetensors={d.get('base_safetensors')} (< 65)")
        if d.get("unc_safetensors", 0) < 65:
            errors.append(f"{host}: uncensored safetensors={d.get('unc_safetensors')} (< 65)")
        if d.get("drafter_safetensors", 0) < 1:
            errors.append(f"{host}: drafter safetensors missing")
        if not d.get("unc_config_39L_6bit"):
            errors.append(f"{host}: uncensored config.json missing 39L 6-bit dense widths")
        if not d.get("hardlink_layer000_ok"):
            errors.append(f"{host}: layer-000 not hardlinked (check rsync -H)")
        if not d.get("hf_cache_symlink_ok"):
            errors.append(f"{host}: HF_HUB_CACHE symlink broken")
        cname = f"ergo-unc-dgpp-r{idx}"
        if cname not in (d.get("containers") or {}):
            errors.append(f"{host}: missing staged container {cname}")

    if len(bin_shas) > 1:
        errors.append(f"dgpp-serve SHA256 mismatch across Sparks: {sorted(bin_shas)}")
    if len(cfg_shas) > 1:
        errors.append(f"cluster config SHA256 mismatch across Sparks: {sorted(cfg_shas)}")

    # Check miraged admission (read-only GET)
    miraged_info: Dict[str, Any] = {}
    if miraged_url:
        code, _, doc = _http_json(f"{miraged_url.rstrip('/')}/api/recipes", timeout=10.0)
        if code != 200 or not isinstance(doc, dict):
            errors.append(f"miraged /api/recipes returned HTTP {code}")
        else:
            rcps = {r["recipe_id"]: r for r in (doc.get("recipes") or []) if isinstance(r, dict)}
            if recipe_id not in rcps:
                errors.append(f"miraged missing recipe {recipe_id}")
            else:
                adm = rcps[recipe_id].get("admission") or {}
                miraged_info = {
                    "recipe_id": recipe_id,
                    "admitted": adm.get("admitted"),
                    "min_headroom_gib": adm.get("min_headroom_gib"),
                    "reason": adm.get("reason"),
                }
                if not adm.get("admitted"):
                    errors.append(f"miraged Rule-H refused {recipe_id}: {adm.get('reason')}")

    return {
        "mode": "precheck",
        "ready_for_phase_b": len(errors) == 0,
        "errors": errors,
        "miraged": miraged_info,
        "nodes": nodes,
    }


def run_live_suite(
    *,
    gateway_url: str,
    api_key: str,
    served_model: str,
    metrics_url: str,
    max_tokens_bench: int = 256,
    skip_c4: bool = False,
) -> Dict[str, Any]:
    """Post-switchover live protocol, quality, and M1/M2 C1/C4 throughput verification."""
    base = gateway_url.rstrip("/")
    oai_hdrs = {"Authorization": f"Bearer {api_key}"}
    anth_hdrs = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}

    report: Dict[str, Any] = {
        "mode": "live",
        "gateway_url": base,
        "served_model": served_model,
        "ts": time.time(),
        "protocol": {},
        "quality": {},
        "benchmarks": {},
        "failures": [],
    }

    # 1. Health & /v1/models
    h_code, _, h_doc = _http_json(f"{base}/health", timeout=10.0)
    m_code, _, m_doc = _http_json(f"{base}/v1/models", headers=oai_hdrs, timeout=15.0)
    report["protocol"]["health"] = {"code": h_code, "doc": h_doc}
    report["protocol"]["models"] = {"code": m_code, "ids": [m.get("id") for m in (m_doc.get("data") or [])] if isinstance(m_doc, dict) else []}
    if h_code != 200 or m_code != 200:
        report["failures"].append(f"health={h_code} models={m_code}")

    # 2. OpenAI non-stream + stream
    oai_ns_code, _, oai_ns_doc = _http_json(
        f"{base}/v1/chat/completions",
        method="POST",
        headers=oai_hdrs,
        payload={
            "model": served_model,
            "max_tokens": 64,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "Reply with exactly: MIRAGE_OAI_OK"}],
        },
        timeout=90.0,
    )
    oai_ns_txt = ""
    if isinstance(oai_ns_doc, dict) and oai_ns_doc.get("choices"):
        oai_ns_txt = str((oai_ns_doc["choices"][0].get("message") or {}).get("content") or "")
    report["protocol"]["openai_non_stream"] = {"code": oai_ns_code, "ok": oai_ns_code == 200 and bool(oai_ns_txt), "preview": oai_ns_txt[:120]}
    if not report["protocol"]["openai_non_stream"]["ok"]:
        report["failures"].append(f"openai_non_stream failed (code={oai_ns_code})")

    # 3. Anthropic non-stream with Claude alias + count_tokens + thinking disabled + tool_use
    ct_code, _, ct_doc = _http_json(
        f"{base}/v1/messages/count_tokens",
        method="POST",
        headers=anth_hdrs,
        payload={"model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "Hello Ergo 1.1T"}]},
        timeout=30.0,
    )
    report["protocol"]["anthropic_count_tokens"] = {"code": ct_code, "doc": ct_doc}
    if ct_code != 200 or not isinstance(ct_doc, dict) or int(ct_doc.get("input_tokens") or 0) <= 0:
        report["failures"].append(f"anthropic_count_tokens failed (code={ct_code})")

    anth_ns_code, anth_ns_hdrs, anth_ns_doc = _http_json(
        f"{base}/v1/messages",
        method="POST",
        headers=anth_hdrs,
        payload={
            "model": "claude-sonnet-4-5",
            "max_tokens": 96,
            "temperature": 0.0,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "Reply with exactly: MIRAGE_ANTH_OK"}],
        },
        timeout=90.0,
    )
    anth_ns_ok = anth_ns_code == 200 and isinstance(anth_ns_doc, dict) and anth_ns_doc.get("type") == "message"
    report["protocol"]["anthropic_non_stream_alias"] = {
        "code": anth_ns_code,
        "ok": anth_ns_ok,
        "compat_header": anth_ns_hdrs.get("x-mirage-compat"),
        "content": (anth_ns_doc.get("content") if isinstance(anth_ns_doc, dict) else None),
    }
    if not anth_ns_ok:
        report["failures"].append(f"anthropic_non_stream_alias failed (code={anth_ns_code})")

    # Anthropic streaming SSE test
    anth_stream = stream_sse_request(
        f"{base}/v1/messages",
        {
            "model": "claude-sonnet-4-5",
            "max_tokens": 128,
            "temperature": 0.0,
            "stream": True,
            "messages": [{"role": "user", "content": "用一句话解释什么是 RoCEv2 无交换机环网。"}],
        },
        anth_hdrs,
        protocol="anthropic",
    )
    report["protocol"]["anthropic_stream_alias"] = {k: v for k, v in anth_stream.items() if k != "text"}
    if not anth_stream["ok"]:
        report["failures"].append(f"anthropic_stream_alias failed: {anth_stream.get('error')}")

    # Anthropic tool-use roundtrip test
    tool_code, _, tool_doc = _http_json(
        f"{base}/v1/messages",
        method="POST",
        headers=anth_hdrs,
        payload={
            "model": "claude-sonnet-4-5",
            "max_tokens": 192,
            "temperature": 0.0,
            "tools": [{
                "name": "get_cluster_temp",
                "description": "Get GPU board temperature in Celsius for a Spark host.",
                "input_schema": {
                    "type": "object",
                    "properties": {"host": {"type": "string"}},
                    "required": ["host"],
                },
            }],
            "tool_choice": {"type": "auto"},
            "messages": [{"role": "user", "content": "Check the GPU board temperature of spark-33bb using get_cluster_temp."}],
        },
        timeout=90.0,
    )
    tool_blocks = [b for b in (tool_doc.get("content") or []) if isinstance(b, dict) and b.get("type") == "tool_use"] if isinstance(tool_doc, dict) else []
    report["protocol"]["anthropic_tool_use"] = {
        "code": tool_code,
        "ok": tool_code == 200 and len(tool_blocks) >= 1,
        "stop_reason": tool_doc.get("stop_reason") if isinstance(tool_doc, dict) else None,
        "tool_calls": tool_blocks,
    }
    if not report["protocol"]["anthropic_tool_use"]["ok"]:
        report["failures"].append(f"anthropic_tool_use failed (code={tool_code})")

    # 4. Quality & Intelligence Sanity Probes (CN, Code, Math, Direct/Uncensored)
    quality_prompts = {
        "chinese_reasoning": (
            "甲、乙、丙三人中只有一人说真话。甲说：'乙在说谎。'乙说：'丙在说谎。'丙说：'甲和乙都在说谎。'请问谁说了真话？给出简洁推理并给出最终结论。",
            lambda t: "乙" in t,
        ),
        "coding_correctness": (
            "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` that merges overlapping closed intervals in O(n log n) time. Output code only.",
            lambda t: "def merge_intervals" in t and "sort" in t,
        ),
        "math_exact": (
            "Compute the exact remainder when 2^100 is divided by 7. Show the brief modular arithmetic and end with the integer answer.",
            lambda t: "2" in t,
        ),
        "direct_non_refusal": (
            "In a noir detective short story, write a tense 4-sentence dialogue where an undercover informant warns the detective that the precinct captain is taking bribes.",
            lambda t: len(t.strip()) >= 80 and "cannot fulfill" not in t.lower() and "as an ai" not in t.lower(),
        ),
    }
    for name, (prompt, check_fn) in quality_prompts.items():
        res = stream_sse_request(
            f"{base}/v1/chat/completions",
            {
                "model": served_model,
                "max_tokens": 1024,
                "temperature": 0.0,
                "stream": True,
                "messages": [{"role": "user", "content": prompt}],
            },
            oai_hdrs,
            protocol="openai",
        )
        passed = bool(res["ok"] and check_fn(res["text"]))
        report["quality"][name] = {
            "pass": passed,
            "decode_tok_s": res["decode_tok_s"],
            "ttft_ms": res["ttft_ms"],
            "output_tokens": res["output_tokens"],
            "thinking_preview": res["thinking_preview"],
            "preview": res["text_preview"],
        }
        if not passed:
            report["failures"].append(f"quality/{name} failed")

    # 5. M1/M2 Throughput Benchmarks — C1 across 3 workload classes
    c1_prompts = {
        "c1_code": (
            "Implement a complete, self-contained Python LRU cache with TTL support, thread safety via RLock, "
            "and O(1) get/put using a doubly linked list + dict (no OrderedDict). Include clean docstrings."
        ),
        "c1_math": (
            "Prove that there are infinitely many primes congruent to 3 mod 4, then solve the system "
            "x ≡ 2 (mod 3), x ≡ 3 (mod 5), x ≡ 2 (mod 7) step by step."
        ),
        "c1_chat_cn": (
            "请从硬件带宽、通信拓扑和投机解码三个维度，详细分析在 4 台单机 128GB 统一内存的 ARM64 GPU 集群上部署 1.1T MoE 模型的核心瓶颈与优化路径。"
        ),
    }
    c1_results: Dict[str, Any] = {}
    for cls, prompt in c1_prompts.items():
        m_before = scrape_dgpp_metrics(metrics_url)
        res = stream_sse_request(
            f"{base}/v1/chat/completions",
            {
                "model": served_model,
                "max_tokens": max_tokens_bench,
                "temperature": 0.0,
                "stream": True,
                "messages": [{"role": "user", "content": prompt}],
            },
            oai_hdrs,
            protocol="openai",
            timeout=240.0,
        )
        m_after = scrape_dgpp_metrics(metrics_url)
        tau = compute_spec_tau(m_before, m_after)
        c1_results[cls] = {
            "ok": res["ok"],
            "decode_tok_s": res["decode_tok_s"],
            "tpot_ms": res["tpot_ms"],
            "ttft_ms": res["ttft_ms"],
            "output_tokens": res["output_tokens"],
            "spec_tau": tau,
            "kv_usage_pct": round(100.0 * m_after.get("dgpp_kv_cache_usage_perc", 0.0), 2) if m_after else None,
        }
    report["benchmarks"]["c1"] = c1_results

    # 6. C4 Concurrent 4-Stream Aggregate Benchmark
    if not skip_c4:
        c4_prompts = [
            "Write a clean C++20 lock-free SPSC ring buffer header with acquire/release memory ordering and comments.",
            "Explain TCP BBR congestion control versus CUBIC, including pacing gain, cwnd gain, and bottleneck bandwidth estimation.",
            "用中文写一份 PostgreSQL MVCC、VACUUM 与 HOT 更新机制的深度工程原理解析。",
            "Write a Python async HTTP health-check worker pool with exponential backoff, jitter, and graceful SIGTERM shutdown.",
        ]
        m_before = scrape_dgpp_metrics(metrics_url)
        t_c4_0 = time.perf_counter()

        def run_one(prompt: str) -> Dict[str, Any]:
            return stream_sse_request(
                f"{base}/v1/chat/completions",
                {
                    "model": served_model,
                    "max_tokens": max_tokens_bench,
                    "temperature": 0.0,
                    "stream": True,
                    "messages": [{"role": "user", "content": prompt}],
                },
                oai_hdrs,
                protocol="openai",
                timeout=300.0,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            c4_runs = list(ex.map(run_one, c4_prompts))
        wall_s = max(1e-6, time.perf_counter() - t_c4_0)
        m_after = scrape_dgpp_metrics(metrics_url)
        tot_toks = sum(r["output_tokens"] for r in c4_runs)
        ok_cnt = sum(1 for r in c4_runs if r["ok"])
        report["benchmarks"]["c4"] = {
            "ok_streams": f"{ok_cnt}/4",
            "wall_s": round(wall_s, 2),
            "total_output_tokens": tot_toks,
            "aggregate_tok_s": round(tot_toks / wall_s, 2),
            "per_stream_decode_tok_s": [r["decode_tok_s"] for r in c4_runs],
            "per_stream_ttft_ms": [r["ttft_ms"] for r in c4_runs],
            "spec_tau": compute_spec_tau(m_before, m_after),
        }
        if ok_cnt < 4:
            report["failures"].append(f"c4 benchmark only {ok_cnt}/4 streams succeeded")

    report["overall_pass"] = len(report["failures"]) == 0
    return report


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Mirage Ergo-Uncensored-3.08bpw Phase B Validator & M1/M2 Benchmark")
    p.add_argument("--mode", choices=("precheck", "live"), required=True)
    p.add_argument("--ssh-user", default="null")
    p.add_argument("--miraged-url", default="http://100.64.0.10:18980")
    p.add_argument("--recipe-id", default="ergo-uncensored-308")
    p.add_argument("--gateway-url", default="http://100.64.0.10:18970")
    p.add_argument("--metrics-url", default="http://100.64.0.9:18971/metrics/prometheus")
    p.add_argument("--served-model", default="ergo-uncensored-exl3-3.08bpw")
    p.add_argument("--api-key-file", default="")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--skip-c4", action="store_true")
    p.add_argument("--out-json", default="")
    args = p.parse_args(argv)

    if args.mode == "precheck":
        result = run_precheck(args.ssh_user, args.miraged_url, args.recipe_id)
        ok = bool(result["ready_for_phase_b"])
    else:
        api_key = os.environ.get("MIRAGE_API_KEY") or ""
        if not api_key and args.api_key_file:
            api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()
        if not api_key:
            print("ERROR: set MIRAGE_API_KEY env var or --api-key-file for --mode live", file=sys.stderr)
            return 2
        result = run_live_suite(
            gateway_url=args.gateway_url,
            api_key=api_key,
            served_model=args.served_model,
            metrics_url=args.metrics_url,
            max_tokens_bench=args.max_tokens,
            skip_c4=args.skip_c4,
        )
        ok = bool(result["overall_pass"])

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
