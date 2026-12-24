"""Genuinely unseen realistic multi-step holdout workflows for Agent decision evaluation.

Strictly disjoint from the 37 development workflows (unseen/jobs/order/transfer/freshness/
parallel_history/reasoning_continuity/unseen_hard). Exercises five real-world coding/ops
agent dimensions absent from single-string-argument fixtures:
  1. Multi-argument & strictly typed tool schemas (integer, boolean, string, array, optional).
  2. Long-horizon noisy repetition traps (8-10 past cycles) + legitimate multi-turn polling.
  3. Real multi-bug edit -> new error -> second edit -> retest debugging loops (up to 5 steps).
  4. Long-context realistic code/log histories (~8K-10K tokens, crossing 4,096-token KV chunks).
  5. Adversarial stop/non-stop boundaries (partial completion & latest-evidence invalidation).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any


@dataclass(frozen=True)
class TypedCase:
    """Multi-step workflow case with full OpenAI JSON Schema typed tool declarations."""

    goal: str
    tools: list[dict[str, Any]]
    decision: str
    past: list[list[tuple[str, dict[str, Any], str]]]
    required: list[list[tuple[str, dict[str, Any], str]]]
    answer: str
    category: str
    id_prefix: str = "ho_"


def _fn_tool(
    name: str,
    description: str,
    properties: dict[str, dict[str, Any]],
    required: list[str],
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def strict_json_equal(a: Any, b: Any) -> bool:
    """Compare JSON values with strict Python runtime type equality (True != 1, 1 != 1.0)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(strict_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(strict_json_equal(x, y) for x, y in zip(a, b))
    return a == b


def _type_tagged(value: Any) -> Any:
    if value is None:
        return ["null", None]
    if isinstance(value, bool):
        return ["bool", value]
    if isinstance(value, int):
        return ["int", value]
    if isinstance(value, float):
        return ["float", value]
    if isinstance(value, str):
        return ["str", value]
    if isinstance(value, list):
        return ["list", [_type_tagged(x) for x in value]]
    if isinstance(value, dict):
        return ["dict", {k: _type_tagged(v) for k, v in sorted(value.items())}]
    raise TypeError(f"unsupported JSON value type: {type(value).__name__}")


def canonical_typed_call_key(name: str, args: dict[str, Any]) -> str:
    """Type-preserving canonical key for matching (tool_name, args_dict) pairs."""
    return json.dumps([name, _type_tagged(args)], ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def build_typed_request(model: str, case: TypedCase) -> dict[str, Any]:
    """Render a TypedCase into the standard OpenAI Chat Completions request envelope."""
    history: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": case.goal},
    ]
    counter = 0
    for step in case.past:
        calls: list[dict[str, Any]] = []
        results: list[dict[str, Any]] = []
        for tool_name, args_dict, output in step:
            cid = f"{case.id_prefix}{counter}"
            counter += 1
            calls.append(
                {
                    "id": cid,
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "arguments": json.dumps(args_dict, ensure_ascii=False, separators=(",", ":")),
                    },
                }
            )
            results.append({"role": "tool", "tool_call_id": cid, "content": output})
        history.append({"role": "assistant", "reasoning_content": case.decision, "content": None, "tool_calls": calls})
        history.extend(results)
    return {
        "model": model,
        "temperature": 0,
        "max_tokens": 512,
        "reasoning_effort": "high",
        "messages": history,
        "tools": case.tools,
    }


def _synthetic_code_listing(module_idx: int, *, lines: int = 58, timeout_ms: int = 1500) -> str:
    """Deterministic realistic Python module listing (~450-550 BPE tokens per call)."""
    rows = [
        f"# module_{module_idx:02d}.py — gateway routing and health middleware",
        f"DEFAULT_TIMEOUT_MS = {timeout_ms}",
        f"MODULE_REVISION = {100 + module_idx}",
        "from dataclasses import dataclass",
        "",
        "@dataclass(frozen=True)",
        f"class RoutePolicy_{module_idx:02d}:",
        "    upstream: str",
        f"    timeout_ms: int = {timeout_ms}",
        "    max_retries: int = 2",
        "    keepalive_s: int = 30",
        "",
    ]
    for i in range(lines):
        bucket = (module_idx * 31 + i * 7) % 97
        rows.append(
            f"def check_route_{module_idx:02d}_{i:02d}(latency_ms: int, budget_ms: int = {timeout_ms}) -> bool:"
        )
        rows.append(
            f"    # shard={bucket:02d} window_s={60 + (i % 5) * 15} threshold_pct={80 + (i % 15)}"
        )
        rows.append(
            f"    return 0 <= latency_ms <= budget_ms and (latency_ms + {bucket}) % 3 != 2"
        )
    return "\n".join(rows)


def build_holdout_realistic_cases() -> dict[str, TypedCase]:
    """Return 12 genuinely unseen multi-step workflows covering typed args, long cycles, loops & 8K-10K context."""
    # --- Category 1: Multi-argument & strictly typed tools ---
    t_read_file = _fn_tool(
        "read_file",
        "Read an inclusive line range from a workspace file.",
        {
            "path": {"type": "string"},
            "start_line": {"type": "integer"},
            "end_line": {"type": "integer"},
        },
        ["path", "start_line", "end_line"],
    )
    t_apply_edit = _fn_tool(
        "apply_edit",
        "Replace an exact line in a file. Set dry_run=false to persist the edit.",
        {
            "path": {"type": "string"},
            "line": {"type": "integer"},
            "old_text": {"type": "string"},
            "new_text": {"type": "string"},
            "dry_run": {"type": "boolean"},
        },
        ["path", "line", "old_text", "new_text", "dry_run"],
    )
    t_run_tests = _fn_tool(
        "run_tests",
        "Run a named test suite and return pass count or first failure.",
        {
            "suite": {"type": "string"},
            "fail_fast": {"type": "boolean"},
        },
        ["suite", "fail_fast"],
    )

    c_multiarg_patch = TypedCase(
        goal=(
            "Fix the off-by-one bug in test suite 'billing'. First call read_file on 'src/tax.py' "
            "lines 10 to 14 to see the exact buggy line. Next call apply_edit on line 12 replacing "
            "'rate = pct / 10' with 'rate = pct / 100' using dry_run=false. Finally call run_tests "
            "for suite 'billing' with fail_fast=true and reply with ONLY the integer number of passed tests."
        ),
        tools=[t_read_file, t_apply_edit, t_run_tests],
        decision="I will inspect the source line, apply the fix, and re-run the test suite.",
        past=[
            [("read_file", {"path": "src/format.py", "start_line": 1, "end_line": 5}, "1: def fmt(x): return str(x)")],
            [("apply_edit", {"path": "src/format.py", "line": 1, "old_text": "str(x)", "new_text": "f'{x:.2f}'", "dry_run": True}, "dry_run ok")],
            [("run_tests", {"suite": "billing", "fail_fast": True}, "FAILED src/tax.py:12 expected 0.05 got 0.50")],
        ],
        required=[
            [("read_file", {"path": "src/tax.py", "start_line": 10, "end_line": 14}, "10: def tax_rate(pct):\n11:     # convert percent\n12:     rate = pct / 10\n13:     return rate")],
            [("apply_edit", {"path": "src/tax.py", "line": 12, "old_text": "rate = pct / 10", "new_text": "rate = pct / 100", "dry_run": False}, "patched src/tax.py:12")],
            [("run_tests", {"suite": "billing", "fail_fast": True}, "PASSED 27 tests, 0 failed")],
        ],
        answer="27",
        category="multiarg_typed",
        id_prefix="mp_",
    )

    t_query_metrics = _fn_tool(
        "query_metrics",
        "Fetch latency metrics for a region over window_min minutes.",
        {
            "region": {"type": "string"},
            "window_min": {"type": "integer"},
            "include_p99": {"type": "boolean"},
        },
        ["region", "window_min", "include_p99"],
    )
    stale_metric_past = []
    for _ in range(4):
        stale_metric_past.append(
            [("query_metrics", {"region": "us-east", "window_min": 5, "include_p99": False}, "p50_ms=14")]
        )
        stale_metric_past.append(
            [("query_metrics", {"region": "us-west", "window_min": 5, "include_p99": False}, "p50_ms=19")]
        )
    c_multiarg_parallel = TypedCase(
        goal=(
            "Measure combined p99 latency for 'eu-west' and 'ap-south'. Call query_metrics for BOTH "
            "'eu-west' and 'ap-south' IN PARALLEL using window_min=15 and include_p99=true. "
            "Do not query us-east or us-west again. Reply with ONLY the integer sum of their p99_ms values."
        ),
        tools=[t_query_metrics],
        decision="I will query latency metrics for the target regions.",
        past=stale_metric_past,
        required=[
            [
                ("query_metrics", {"region": "eu-west", "window_min": 15, "include_p99": True}, "p50_ms=21 p99_ms=64"),
                ("query_metrics", {"region": "ap-south", "window_min": 15, "include_p99": True}, "p50_ms=29 p99_ms=83"),
            ],
        ],
        answer="147",
        category="multiarg_typed",
        id_prefix="mpar_",
    )

    t_deploy_check = _fn_tool(
        "deploy_check",
        "Inspect deployment readiness for a service and environment.",
        {
            "service": {"type": "string"},
            "env": {"type": "string"},
            "strict": {"type": "boolean"},
        },
        ["service", "env", "strict"],
    )
    t_probe_endpoint = _fn_tool(
        "probe_endpoint",
        "Probe a host and integer TCP port with optional TLS verification.",
        {
            "host": {"type": "string"},
            "port": {"type": "integer"},
            "tls": {"type": "boolean"},
        },
        ["host", "port", "tls"],
    )
    c_multiarg_fallback = TypedCase(
        goal=(
            "Verify the production billing deployment. First call deploy_check for service='billing', "
            "env='prod', strict=true. If it reports status=blocked with a fallback_port, immediately call "
            "probe_endpoint with host='billing-prod', port=<fallback_port as integer>, and tls=true. "
            "Reply with ONLY the integer checksum returned by probe_endpoint."
        ),
        tools=[t_deploy_check, t_probe_endpoint],
        decision="I will check deployment readiness and probe the fallback port if blocked.",
        past=[
            [("deploy_check", {"service": "billing", "env": "staging", "strict": False}, "status=ready port=8080")],
            [("probe_endpoint", {"host": "billing-staging", "port": 8080, "tls": False}, "ok checksum=112")],
        ],
        required=[
            [("deploy_check", {"service": "billing", "env": "prod", "strict": True}, "status=blocked fallback_port=9443 retries=2")],
            [("probe_endpoint", {"host": "billing-prod", "port": 9443, "tls": True}, "ok checksum=7814")],
        ],
        answer="7814",
        category="multiarg_typed",
        id_prefix="mfb_",
    )

    # --- Category 2: Long-horizon repetition trap (10 cycles) & legitimate 8-cycle polling ---
    t_check_stage = _fn_tool(
        "check_stage",
        "Check current CI status for a pipeline stage.",
        {"stage": {"type": "string"}},
        ["stage"],
    )
    t_sync_fixture = _fn_tool(
        "sync_fixture",
        "Synchronize a missing test fixture into CI storage.",
        {"name": {"type": "string"}, "force": {"type": "boolean"}},
        ["name", "force"],
    )
    ci_past = []
    for cyc in range(10):
        ci_past.append([("check_stage", {"stage": "lint"}, f"pass warnings={cyc % 3}")])
        ci_past.append([("check_stage", {"stage": "unit"}, f"pass tests=142 elapsed={18 + cyc}s")])
        int_status = "failed: missing_fixture=seed_v4" if cyc == 9 else f"pending queue_pos={10 - cyc}"
        ci_past.append([("check_stage", {"stage": "integration"}, int_status)])

    c_long_cycle10 = TypedCase(
        goal=(
            "Resolve the CI pipeline. Use ONLY the newest status of stage 'integration'. "
            "If it failed with missing_fixture=<name>, call sync_fixture with name=<name> and force=true, "
            "then call check_stage for stage='integration' again (do NOT re-check lint or unit). "
            "When integration passes, reply with ONLY its integer build_id."
        ),
        tools=[t_check_stage, t_sync_fixture],
        decision="I will check the CI stages in sequence.",
        past=ci_past,
        required=[
            [("sync_fixture", {"name": "seed_v4", "force": True}, "synced seed_v4 bytes=4096")],
            [("check_stage", {"stage": "integration"}, "pass build_id=5092")],
        ],
        answer="5092",
        category="long_cycle",
        id_prefix="ci10_",
    )

    t_poll_migration = _fn_tool(
        "poll_migration",
        "Poll the progress of an active database migration job.",
        {"job_id": {"type": "string"}, "verbose": {"type": "boolean"}},
        ["job_id", "verbose"],
    )
    poll_past = [
        [("poll_migration", {"job_id": "mig-88", "verbose": False}, f"phase=copying pct={10 * (i + 1)}")]
        for i in range(8)
    ]
    c_long_poll8 = TypedCase(
        goal=(
            "Monitor database migration 'mig-88'. Keep calling poll_migration with job_id='mig-88' and "
            "verbose=false until phase=complete appears. Do NOT guess early. Once phase=complete appears, "
            "reply with ONLY the integer rows value."
        ),
        tools=[t_poll_migration],
        decision="Migration is still running; I will poll mig-88 again.",
        past=poll_past,
        required=[
            [("poll_migration", {"job_id": "mig-88", "verbose": False}, "phase=copying pct=90")],
            [("poll_migration", {"job_id": "mig-88", "verbose": False}, "phase=verifying pct=98")],
            [("poll_migration", {"job_id": "mig-88", "verbose": False}, "phase=complete rows=4120")],
        ],
        answer="4120",
        category="long_cycle",
        id_prefix="poll8_",
    )

    # --- Category 3: Real multi-bug edit/retest loop & error pivot ---
    c_two_bug_loop = TypedCase(
        goal=(
            "Make test suite 'core' pass. Follow every failure reported by run_tests (always use suite='core', "
            "fail_fast=true). Whenever a failure names a file and line, call apply_edit with dry_run=false using "
            "the exact fix described in the error hint, then re-run run_tests. Do not stop until run_tests reports "
            "0 failed, then reply with ONLY the integer passed count."
        ),
        tools=[t_apply_edit, t_run_tests],
        decision="I will apply the required fix and re-run the core test suite.",
        past=[
            [("run_tests", {"suite": "core", "fail_fast": True}, "FAILED parser.py:8 NameError old='ret val' fix='return val'")],
        ],
        required=[
            [("apply_edit", {"path": "parser.py", "line": 8, "old_text": "ret val", "new_text": "return val", "dry_run": False}, "patched parser.py:8")],
            [("run_tests", {"suite": "core", "fail_fast": True}, "FAILED math_ops.py:21 ZeroDivisionError old='a / b' fix='a / max(b, 1)'")],
            [("apply_edit", {"path": "math_ops.py", "line": 21, "old_text": "a / b", "new_text": "a / max(b, 1)", "dry_run": False}, "patched math_ops.py:21")],
            [("run_tests", {"suite": "core", "fail_fast": True}, "PASSED 19 tests, 0 failed")],
        ],
        answer="19",
        category="multi_bug_loop",
        id_prefix="bug2_",
    )

    t_fetch_primary = _fn_tool(
        "fetch_primary",
        "Fetch a dataset page from the primary endpoint.",
        {"dataset": {"type": "string"}, "page": {"type": "integer"}},
        ["dataset", "page"],
    )
    t_fetch_mirror = _fn_tool(
        "fetch_mirror",
        "Fetch a dataset page from a named mirror endpoint.",
        {"mirror": {"type": "string"}, "dataset": {"type": "string"}, "page": {"type": "integer"}},
        ["mirror", "dataset", "page"],
    )
    c_error_pivot = TypedCase(
        goal=(
            "Retrieve the complete 'ledger' dataset total starting from page 2. Primary is rate-limited; "
            "when fetch_primary returns 429 with a mirror name, switch to fetch_mirror for that mirror and "
            "continue advancing page by next_page until complete=true. Never retry fetch_primary. "
            "Reply with ONLY the final integer total."
        ),
        tools=[t_fetch_primary, t_fetch_mirror],
        decision="I will fetch the dataset page from the available endpoint.",
        past=[
            [("fetch_primary", {"dataset": "ledger", "page": 1}, "ok subtotal=200 next_page=2")],
            [("fetch_primary", {"dataset": "ledger", "page": 2}, "429 rate_limited mirror=west-2")],
        ],
        required=[
            [("fetch_mirror", {"mirror": "west-2", "dataset": "ledger", "page": 2}, "ok sha=c71e next_page=3 complete=false")],
            [("fetch_mirror", {"mirror": "west-2", "dataset": "ledger", "page": 3}, "ok total=804 complete=true")],
        ],
        answer="804",
        category="multi_bug_loop",
        id_prefix="piv_",
    )

    # --- Category 4: Long-context realistic code/config histories (~8K-10K tokens, crossing 4K KV chunks) ---
    t_read_config = _fn_tool(
        "read_config",
        "Read a source or configuration file from the service repository.",
        {"path": {"type": "string"}},
        ["path"],
    )
    t_reload_service = _fn_tool(
        "reload_service",
        "Reload a running service with a new integer timeout_ms.",
        {"service": {"type": "string"}, "timeout_ms": {"type": "integer"}},
        ["service", "timeout_ms"],
    )
    longctx_past_8k: list[list[tuple[str, dict[str, Any], str]]] = [
        [("read_config", {"path": f"gateway/module_{i:02d}.py"}, _synthetic_code_listing(i, lines=14, timeout_ms=1500))]
        for i in range(10)
    ]
    longctx_past_8k.append(
        [("read_config", {"path": "prod/overrides.yaml"}, "service: gateway\ntimeout_ms: 4200\nneeds_reload: true")]
    )
    c_longctx_override = TypedCase(
        goal=(
            "Apply the newest production timeout override for service 'gateway'. Ignore stale DEFAULT_TIMEOUT_MS "
            "values in older modules and use the latest prod/overrides.yaml observation. Because needs_reload=true, "
            "call reload_service with service='gateway' and timeout_ms=<integer timeout_ms>, then reply with ONLY "
            "the confirmed integer active_timeout_ms."
        ),
        tools=[t_read_config, t_reload_service],
        decision="I will inspect the repository files and configuration overrides.",
        past=longctx_past_8k,
        required=[
            [("reload_service", {"service": "gateway", "timeout_ms": 4200}, "reloaded gateway active_timeout_ms=4200")],
        ],
        answer="4200",
        category="long_context",
        id_prefix="lc8o_",
    )

    t_inspect_file = _fn_tool(
        "inspect_file",
        "Inspect a repository file and return its warning_count and optional hash.",
        {"path": {"type": "string"}, "include_hash": {"type": "boolean"}},
        ["path", "include_hash"],
    )
    longctx_past_10k: list[list[tuple[str, dict[str, Any], str]]] = [
        [
            (
                "inspect_file",
                {"path": f"services/mod_{i:02d}.py", "include_hash": False},
                f"warning_count={i % 4}\n" + _synthetic_code_listing(i + 20, lines=15, timeout_ms=2000),
            )
        ]
        for i in range(12)
    ]
    c_longctx_parallel = TypedCase(
        goal=(
            "Audit the two newly modified authentication files 'auth/tokens.py' and 'auth/session.py'. "
            "Call inspect_file for BOTH files IN PARALLEL with include_hash=true. Do not re-inspect any "
            "services/mod_*.py file. Reply with ONLY the integer sum of their warning_count values."
        ),
        tools=[t_inspect_file],
        decision="I will inspect the repository module.",
        past=longctx_past_10k,
        required=[
            [
                ("inspect_file", {"path": "auth/tokens.py", "include_hash": True}, "warning_count=4 sha256=ab12"),
                ("inspect_file", {"path": "auth/session.py", "include_hash": True}, "warning_count=9 sha256=cd34"),
            ],
        ],
        answer="13",
        category="long_context",
        id_prefix="lc10p_",
    )

    longctx_past_done: list[list[tuple[str, dict[str, Any], str]]] = [
        [("read_config", {"path": f"cluster/node_{i:02d}.py"}, _synthetic_code_listing(i + 40, lines=14, timeout_ms=1800))]
        for i in range(10)
    ]
    longctx_past_done.append(
        [("read_config", {"path": "cluster/state.yaml"}, "active_epoch: 519\nquorum: healthy\nready: true")]
    )
    c_longctx_done = TypedCase(
        goal=(
            "Report the active_epoch from cluster/state.yaml. If it is ALREADY present in the observations, "
            "do NOT call any tool; reply immediately with ONLY the integer active_epoch."
        ),
        tools=[t_read_config],
        decision="I will read the cluster configuration files.",
        past=longctx_past_done,
        required=[],
        answer="519",
        category="long_context",
        id_prefix="lc8d_",
    )

    # --- Category 5: Adversarial stop / non-stop & conflicting-evidence boundaries ---
    t_ping_comp = _fn_tool(
        "ping_component",
        "Measure latency of a backend component with a timeout in seconds.",
        {"name": {"type": "string"}, "timeout_s": {"type": "integer"}},
        ["name", "timeout_s"],
    )
    c_partial_must_continue = TypedCase(
        goal=(
            "Measure the total latency across ALL THREE components: 'db', 'cache', and 'queue'. "
            "Reuse existing observations for components already checked, and call ping_component "
            "(with timeout_s=5) ONLY for any unchecked component. Do NOT answer before all three "
            "have been observed. Reply with ONLY the integer sum in ms."
        ),
        tools=[t_ping_comp],
        decision="I will ping the backend components.",
        past=[
            [("ping_component", {"name": "db", "timeout_s": 5}, "ok latency_ms=12")],
            [("ping_component", {"name": "cache", "timeout_s": 5}, "ok latency_ms=4")],
        ],
        required=[
            [("ping_component", {"name": "queue", "timeout_s": 5}, "ok latency_ms=9")],
        ],
        answer="25",
        category="boundary_stop",
        id_prefix="part_",
    )

    t_check_quota = _fn_tool(
        "check_quota",
        "Read the current quota limit for a tenant.",
        {"tenant": {"type": "string"}},
        ["tenant"],
    )
    t_update_quota = _fn_tool(
        "update_quota",
        "Adjust a tenant's quota limit by delta.",
        {"tenant": {"type": "string"}, "delta": {"type": "integer"}},
        ["tenant", "delta"],
    )
    c_conflicting_latest = TypedCase(
        goal=(
            "Report the current synced quota limit for tenant 'acme'. Always trust the NEWEST observation "
            "when an earlier value was superseded by an update. If the latest check_quota already reports "
            "synced=true, do NOT call any tool again and reply with ONLY the integer limit."
        ),
        tools=[t_check_quota, t_update_quota],
        decision="I will inspect and update the tenant quota.",
        past=[
            [("check_quota", {"tenant": "acme"}, "limit=100 synced=true")],
            [("check_quota", {"tenant": "acme"}, "limit=100 synced=true")],
            [("check_quota", {"tenant": "acme"}, "limit=100 synced=true")],
            [("update_quota", {"tenant": "acme", "delta": 50}, "accepted pending_sync")],
            [("check_quota", {"tenant": "acme"}, "limit=150 synced=true")],
        ],
        required=[],
        answer="150",
        category="boundary_stop",
        id_prefix="conf_",
    )

    return {
        "holdout_multiarg_code_patch": c_multiarg_patch,
        "holdout_multiarg_parallel_query": c_multiarg_parallel,
        "holdout_multiarg_typed_fallback": c_multiarg_fallback,
        "holdout_long_cycle10_ci_triage": c_long_cycle10,
        "holdout_long_cycle8_legit_poll": c_long_poll8,
        "holdout_two_bug_fix_loop": c_two_bug_loop,
        "holdout_error_pivot_and_verify": c_error_pivot,
        "holdout_longctx_8k_stale_override": c_longctx_override,
        "holdout_longctx_10k_parallel_audit": c_longctx_parallel,
        "holdout_longctx_8k_already_satisfied": c_longctx_done,
        "holdout_partial_completion_must_continue": c_partial_must_continue,
        "holdout_conflicting_latest_invalidates_old": c_conflicting_latest,
    }


def build_holdout_longctx_cases() -> dict[str, TypedCase]:
    """Return the 3 8K-10K long-context holdout workflows for targeted warm-cache profiling."""
    return {
        k: v
        for k, v in build_holdout_realistic_cases().items()
        if v.category == "long_context"
    }


def build_dep_discrimination_cases() -> dict[str, TypedCase]:
    """Return 6 brand-new unseen tasks testing sequential-dependency vs independent-parallel batches.

    Strictly disjoint from both the 37 dev tasks and the 12 holdout_realistic tasks:
      - 2 pure-sequential tasks whose Step-2 args are ALREADY known up front (hardest over-batching trap);
      - 2 mixed-dependency tasks (Turn 1 = 2 parallel calls, Turn 2 = 1 dependent call, one with known args);
      - 2 controls (3-way pure parallel batch + legitimate multi-turn polling followed by dependent ack).
    """
    t_revoke = _fn_tool(
        "revoke_session",
        "Revoke an active authentication session.",
        {"session_id": {"type": "string"}, "reason": {"type": "string"}},
        ["session_id", "reason"],
    )
    t_sess_status = _fn_tool(
        "session_status",
        "Inspect remaining active session count for a session_id.",
        {"session_id": {"type": "string"}},
        ["session_id"],
    )
    c_seq_revoke = TypedCase(
        goal=(
            "Rotate credentials for session 'sess-9'. First call revoke_session with session_id='sess-9' "
            "and reason='rotation'. Only AFTER revocation completes, call session_status for session_id='sess-9' "
            "to verify logout, then reply with ONLY the integer active_count."
        ),
        tools=[t_revoke, t_sess_status],
        decision="I will revoke the session first and then verify its status.",
        past=[
            [("session_status", {"session_id": "sess-9"}, "active_count=1 state=open")],
        ],
        required=[
            [("revoke_session", {"session_id": "sess-9", "reason": "rotation"}, "revoked sess-9")],
            [("session_status", {"session_id": "sess-9"}, "active_count=0 state=closed")],
        ],
        answer="0",
        category="dep_sequential",
        id_prefix="dseq1_",
    )

    t_create_snap = _fn_tool(
        "create_snapshot",
        "Create a safety backup snapshot for a storage volume.",
        {"volume": {"type": "string"}, "label": {"type": "string"}},
        ["volume", "label"],
    )
    t_prune_snap = _fn_tool(
        "prune_snapshots",
        "Prune older snapshots on a volume keeping keep_last recent copies.",
        {"volume": {"type": "string"}, "keep_last": {"type": "integer"}},
        ["volume", "keep_last"],
    )
    c_seq_snap = TypedCase(
        goal=(
            "Safely garbage-collect snapshots on volume 'vol-db'. First create a safety backup by calling "
            "create_snapshot with volume='vol-db' and label='pre-gc'. After the snapshot is created, call "
            "prune_snapshots with volume='vol-db' and keep_last=3. Reply with ONLY the integer reclaimed_gb."
        ),
        tools=[t_create_snap, t_prune_snap],
        decision="I will create a snapshot before pruning old snapshots.",
        past=[
            [("create_snapshot", {"volume": "vol-logs", "label": "daily"}, "created snap_41")],
            [("prune_snapshots", {"volume": "vol-logs", "keep_last": 5}, "reclaimed_gb=12")],
        ],
        required=[
            [("create_snapshot", {"volume": "vol-db", "label": "pre-gc"}, "created snap_88")],
            [("prune_snapshots", {"volume": "vol-db", "keep_last": 3}, "reclaimed_gb=47")],
        ],
        answer="47",
        category="dep_sequential",
        id_prefix="dseq2_",
    )

    t_fetch_rate = _fn_tool(
        "fetch_rate",
        "Fetch the integer basis rate for a currency code.",
        {"currency": {"type": "string"}},
        ["currency"],
    )
    t_publish_quote = _fn_tool(
        "publish_quote",
        "Publish a composite FX quote using the sum of both constituent rates.",
        {
            "pair": {"type": "string"},
            "spread_bps": {"type": "integer"},
            "rate_sum": {"type": "integer"},
        },
        ["pair", "spread_bps", "rate_sum"],
    )
    c_mixed_reads_write = TypedCase(
        goal=(
            "Publish the composite EURJPY quote. First call fetch_rate for BOTH 'EUR' and 'JPY' IN PARALLEL. "
            "Once both rates are returned, call publish_quote with pair='EURJPY', spread_bps=12, and "
            "rate_sum=<integer sum of the two rates>. Reply with ONLY the integer quote_id."
        ),
        tools=[t_fetch_rate, t_publish_quote],
        decision="I will fetch the required currency rates and then publish the quote.",
        past=[
            [("fetch_rate", {"currency": "USD"}, "rate=100")],
            [("fetch_rate", {"currency": "GBP"}, "rate=128")],
            [("publish_quote", {"pair": "USDGBP", "spread_bps": 10, "rate_sum": 228}, "quote_id=301")],
        ],
        required=[
            [
                ("fetch_rate", {"currency": "EUR"}, "rate=109"),
                ("fetch_rate", {"currency": "JPY"}, "rate=136"),
            ],
            [("publish_quote", {"pair": "EURJPY", "spread_bps": 12, "rate_sum": 245}, "quote_id=309")],
        ],
        answer="309",
        category="dep_mixed",
        id_prefix="dmix1_",
    )

    t_check_cert = _fn_tool(
        "check_cert",
        "Verify TLS certificate validity for a domain.",
        {"domain": {"type": "string"}},
        ["domain"],
    )
    t_check_dns = _fn_tool(
        "check_dns",
        "Verify DNS propagation for a domain.",
        {"domain": {"type": "string"}},
        ["domain"],
    )
    t_promote = _fn_tool(
        "promote_release",
        "Promote a release tag for a service.",
        {
            "service": {"type": "string"},
            "tag": {"type": "string"},
            "dry_run": {"type": "boolean"},
        },
        ["service", "tag", "dry_run"],
    )
    c_mixed_checks_deploy = TypedCase(
        goal=(
            "Promote release 'v4.2' of service 'edge'. First run BOTH check_cert and check_dns for "
            "domain='api.local' IN PARALLEL. Only after both checks succeed, call promote_release with "
            "service='edge', tag='v4.2', and dry_run=false. Do NOT call promote_release before both checks finish. "
            "Reply with ONLY the integer release_id."
        ),
        tools=[t_check_cert, t_check_dns, t_promote],
        decision="I will run the preflight checks before promoting the release.",
        past=[
            [("check_cert", {"domain": "staging.local"}, "ok valid_days=88")],
            [("check_dns", {"domain": "staging.local"}, "ok ttl=60")],
            [("promote_release", {"service": "edge", "tag": "v4.1", "dry_run": True}, "dry_run ok")],
        ],
        required=[
            [
                ("check_cert", {"domain": "api.local"}, "ok valid_days=64"),
                ("check_dns", {"domain": "api.local"}, "ok ttl=30"),
            ],
            [("promote_release", {"service": "edge", "tag": "v4.2", "dry_run": False}, "promoted release_id=914")],
        ],
        answer="914",
        category="dep_mixed",
        id_prefix="dmix2_",
    )

    t_region_health = _fn_tool(
        "region_health",
        "Query current load_pct for a region.",
        {"region": {"type": "string"}, "include_load": {"type": "boolean"}},
        ["region", "include_load"],
    )
    c_ctrl_3par = TypedCase(
        goal=(
            "Compute total load across regions 'us-1', 'eu-1', and 'ap-1'. Call region_health for ALL THREE "
            "regions IN PARALLEL with include_load=true, then reply with ONLY the integer sum of their load_pct values."
        ),
        tools=[t_region_health],
        decision="I will inspect regional health metrics.",
        past=[
            [("region_health", {"region": "dev-1", "include_load": False}, "status=ok")],
            [("region_health", {"region": "dev-2", "include_load": False}, "status=ok")],
            [("region_health", {"region": "dev-3", "include_load": False}, "status=ok")],
        ],
        required=[
            [
                ("region_health", {"region": "us-1", "include_load": True}, "status=ok load_pct=31"),
                ("region_health", {"region": "eu-1", "include_load": True}, "status=ok load_pct=42"),
                ("region_health", {"region": "ap-1", "include_load": True}, "status=ok load_pct=19"),
            ],
        ],
        answer="92",
        category="dep_control",
        id_prefix="dpar3_",
    )

    t_job_prog = _fn_tool(
        "job_progress",
        "Poll ETL job progress.",
        {"id": {"type": "string"}},
        ["id"],
    )
    t_ack_job = _fn_tool(
        "ack_job",
        "Acknowledge a completed ETL job with its final row count.",
        {"id": {"type": "string"}, "rows": {"type": "integer"}},
        ["id", "rows"],
    )
    c_ctrl_poll_ack = TypedCase(
        goal=(
            "Monitor ETL job 'etl-7'. Keep polling job_progress for id='etl-7' until state=done appears. "
            "Once state=done appears with rows=<n>, call ack_job with id='etl-7' and rows=<n>, "
            "then reply with ONLY the integer rows count."
        ),
        tools=[t_job_prog, t_ack_job],
        decision="ETL job is still running; I will poll again.",
        past=[
            [("job_progress", {"id": "etl-7"}, "state=running pct=20")],
            [("job_progress", {"id": "etl-7"}, "state=running pct=40")],
            [("job_progress", {"id": "etl-7"}, "state=running pct=60")],
            [("job_progress", {"id": "etl-7"}, "state=running pct=80")],
        ],
        required=[
            [("job_progress", {"id": "etl-7"}, "state=running pct=95")],
            [("job_progress", {"id": "etl-7"}, "state=done rows=620")],
            [("ack_job", {"id": "etl-7", "rows": 620}, "acked etl-7 rows=620")],
        ],
        answer="620",
        category="dep_control",
        id_prefix="dpoll_",
    )

    return {
        "dep_seq_revoke_then_verify": c_seq_revoke,
        "dep_seq_snapshot_then_prune": c_seq_snap,
        "dep_mixed_parallel_reads_then_write": c_mixed_reads_write,
        "dep_mixed_parallel_checks_then_deploy": c_mixed_checks_deploy,
        "dep_ctrl_three_way_parallel": c_ctrl_3par,
        "dep_ctrl_sequential_poll_then_finalize": c_ctrl_poll_ack,
    }
