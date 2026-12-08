#!/usr/bin/env python3
"""The P1 quality gate of GLM image input (roadmap #4): does RED-SNOW 5.3 Flash understand images through our
pipeline well enough to justify the native tower (phase 2)? Its model card says the vision tower was frozen in the
fine-tune and multimodal behaviour was never evaluated. Plain Python (urllib), against glm_front.py:

  quality_gate.py run --base http://127.0.0.1:PORT --corpus DIR --label fp8 --out gate-fp8.json
                      [--max-tokens 192] [--thinking] [--api-key-file F] [--model NAME]
  quality_gate.py report --gate gate-fp8.json [--gate gate-nvfp4.json] [--tf tf.json] [--serve serve-fp8.json ...]
                         [--ref ref_report.json] --out report.md

run: every corpus case (vision_corpus.py manifest) as a chat completion at temperature 0 (the gate's template kwargs:
no thinking, direct answers), the answer checked against the case's keyword groups (case-insensitive, whole words,
'|' alternatives): recognition cases must contain every group, swap cases their own colour and not the other,
controls none of the forbidden groups (naming the shapes on a blank canvas, or without any image, is hallucination).
It also checks prefix reuse at the front: a follow-up turn reuses at least the image (sglang:cached_tokens_total
delta), the second of two same-size images reuses less than the image. Decision per format (fixed in the manifest
before any run): PASS >= 4 recognition cases right, both swaps right, no hallucinating control; POOR <= 2 right or a
swap wrong; else UNCLEAR. POOR or UNCLEAR is reported to the user (the conditional sglang control of the design was
retired with the sglang service: no such window is planned).
report: one Markdown page (answers, decisions, the teacher-forced image signal, serving checks, reference numbers)."""
import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vision_corpus as vc  # noqa: E402


def has_word(text, word):
    return any(re.search(r"(?<![a-z0-9])" + re.escape(alt.lower()) + r"(?![a-z0-9])", text)
               for alt in word.split("|"))


def group_in(text, group):
    return all(has_word(text, w) for w in group)


def judge(case, answer):
    t = (answer or "").lower()
    missing = [g for g in case["expect_all"] if not group_in(t, g)]
    forbidden = [g for g in case["expect_none"] if group_in(t, g)]
    return {"correct": not missing and not forbidden, "missing": missing, "forbidden": forbidden}


def decide(results, rule):
    rec = [r for r in results if r["kind"] == "recognition"]
    rec_ok = sum(r["correct"] for r in rec)
    swaps = [r for r in results if r["kind"] == "swap"]
    controls = [r for r in results if r["kind"] == "control"]
    swap_ok = all(r["correct"] for r in swaps) and len(swaps) == 2
    control_ok = all(r["correct"] for r in controls)
    if rec_ok >= rule["recognition_pass"] and swap_ok and control_ok:
        d = "PASS"
    elif rec_ok <= rule["recognition_poor"] or not swap_ok:
        d = "POOR"
    else:
        d = "UNCLEAR"
    return {"decision": d, "recognition_correct": rec_ok, "recognition_cases": len(rec), "swaps_correct": swap_ok,
            "controls_clean": control_ok}


class Client:
    def __init__(self, base, key, model):
        self.base, self.key, self.model = base.rstrip("/"), key, model

    def _req(self, path, body=None, timeout=900):
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = "Bearer " + self.key
        r = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                   headers=h, method="POST" if body is not None else "GET")
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.read()

    def metrics(self):
        out = {}
        for line in self._req("/metrics").decode().splitlines():
            if line and not line.startswith("#"):
                name, _, val = line.rpartition(" ")
                out[name.split("{")[0]] = float(val)
        return out

    def chat(self, messages, max_tokens, kwargs):
        body = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
                "chat_template_kwargs": kwargs}
        t0 = time.time()
        r = json.loads(self._req("/v1/chat/completions", body))
        msg = r["choices"][0]["message"]
        return {"content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
                "finish": r["choices"][0].get("finish_reason"), "usage": r.get("usage"), "seconds": time.time() - t0}


def run(a):
    with open(os.path.join(a.corpus, "manifest.json")) as f:
        man = json.load(f)
    files = {im["name"]: im["file"] for im in man["images"]}

    def url_of(name):
        with open(os.path.join(a.corpus, files[name]), "rb") as f:
            return "data:image/png;base64," + base64.b64encode(f.read()).decode()
    key = open(a.api_key_file).read().strip() if a.api_key_file else None
    c = Client(a.base, key, a.model)
    kwargs = dict(vc.TEMPLATE_KWARGS, enable_thinking=bool(a.thinking))
    results, cached, follow = [], {}, None
    for case in man["cases"]:
        before = c.metrics()
        try:
            r = c.chat(vc.messages_for(case, url_of), a.max_tokens, kwargs)
        except Exception as ex:  # an HTTP error (e.g. 400: no reference rows for an image) counts as a wrong answer
            r = {"content": "", "reasoning": "", "finish": "error", "usage": None, "seconds": 0.0,
                 "error": "%s: %s" % (type(ex).__name__, getattr(ex, "read", lambda: b"")()[:300])}
        after = c.metrics()
        j = judge(case, r["content"])
        if r.get("error"):
            j = dict(j, correct=False)
        res = dict(case_id=case["id"], kind=case["kind"], images=case["images"], question=case["question"], **r, **j,
                   cached_delta=after.get("sglang:cached_tokens_total", 0) - before.get("sglang:cached_tokens_total", 0))
        results.append(res)
        cached[case["id"]] = res["cached_delta"]
        print("%-16s %-11s %-7s %5.1f s  %s" % (case["id"], case["kind"], "ok" if j["correct"] else "WRONG",
                                               r["seconds"], " ".join(r["content"].split())[:110]), flush=True)
        if case["id"] == "shapes":
            # front-level reuse: a follow-up keeps the image. Sent right after the shapes case: the front drives one
            # engine slot and reuses the longest common prefix of that slot's history, so after any other case only
            # the template prefix would be shared (run 1117-2151 sent it after all cases: cached 178, the prefix).
            convo = vc.messages_for(case, url_of) + [
                {"role": "assistant", "content": res["content"] or "Shapes."},
                {"role": "user", "content": "Which shape is at the bottom of the image?"}]
            before = c.metrics()
            try:
                follow = c.chat(convo, a.max_tokens, kwargs)
            except Exception as ex:
                follow = {"content": "", "error": repr(ex)}
            reuse = c.metrics().get("sglang:cached_tokens_total", 0) - before.get("sglang:cached_tokens_total", 0)
            follow["cached"] = reuse
    # a same-size different image does not reuse the previous one (swap-blue right after swap-red)
    if follow is None:
        follow = {"content": "", "error": "no shapes case", "cached": 0}
    reuse = follow["cached"]
    after = c.metrics()
    serving = {"followup_cached": reuse, "followup_reuses_image": reuse >= 256,
               "followup_answer": follow["content"], "followup_mentions_triangle": has_word(follow["content"].lower(),
                                                                                          "triangle"),
               "swap_blue_cached": cached.get("swap-blue"), "swap_blue_reuses_less_than_the_image":
                   cached.get("swap-blue") is not None and cached["swap-blue"] < 256,
               "metrics": {k: v for k, v in after.items() if k.startswith("mirage:image") or k.startswith("mirage:media")}}
    print("follow-up: cached %d tokens (image 256): %s; answer: %s" % (
        reuse, "ok" if serving["followup_reuses_image"] else "FAIL", " ".join(follow["content"].split())[:100]))
    print("swap-blue after swap-red: cached %s tokens: %s" % (
        cached.get("swap-blue"), "ok" if serving["swap_blue_reuses_less_than_the_image"] else "FAIL"))
    dec = decide(results, man["decision"])
    print("%s: %s (%d of %d recognition cases, swaps %s, controls %s)" % (
        a.label, dec["decision"], dec["recognition_correct"], dec["recognition_cases"],
        "right" if dec["swaps_correct"] else "WRONG", "clean" if dec["controls_clean"] else "HALLUCINATE"))
    out = {"label": a.label, "thinking": bool(a.thinking), "max_tokens": a.max_tokens, "results": results,
           "serving": serving, **dec}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    return 0


def report(a):
    gates = [json.load(open(p)) for p in a.gate or []]
    tf = json.load(open(a.tf)) if a.tf else None
    serves = [(p, json.load(open(p))) for p in a.serve or []]
    ref = json.load(open(a.ref)) if a.ref else None
    L = ["# GLM image input, phase 1: quality gate", "",
         "Generated %s. Reference tower rows (transformers, CPU) through the native engine; the gate rule was fixed "
         "before the run (vision_corpus.py)." % time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "",
         "## Decision", "", "| format | decision | recognition | swap pair | controls | follow-up reuse |",
         "| --- | --- | --- | --- | --- | --- |"]
    for g in gates:
        L.append("| %s | **%s** | %d / %d | %s | %s | %s |" % (
            g["label"], g["decision"], g["recognition_correct"], g["recognition_cases"],
            "right" if g["swaps_correct"] else "WRONG", "clean" if g["controls_clean"] else "hallucinate",
            "%d tokens" % g["serving"]["followup_cached"]))
    if any(g["decision"] != "PASS" for g in gates):
        L += ["", "A POOR or UNCLEAR result goes to the user as it is: the design's conditional sglang control (the "
                  "same PNGs through the sglang service) was retired with that service and is not run."]
    for g in gates:
        L += ["", "## Answers (%s, %s)" % (g["label"], "thinking" if g["thinking"] else "no thinking"), "",
              "| case | kind | verdict | answer |", "| --- | --- | --- | --- |"]
        for r in g["results"]:
            ans = " ".join((r["content"] or "").split()).replace("|", "\\|")
            verdict = "ok" if r["correct"] else ("missing %s" % r["missing"] if r["missing"] else "forbidden %s" % r["forbidden"])
            L.append("| %s | %s | %s | %s |" % (r["case_id"], r["kind"], verdict, ans[:300]))
    if tf:
        L += ["", "## Teacher-forced image signal", "", "log p(reference answer | image) - log p(reference | blank image):",
              "", "| format | case | image | blank | margin |", "| --- | --- | --- | --- | --- |"]
        for s in tf.get("signal", []):
            L.append("| %s | %s | %.2f | %.2f | %+.2f |" % (s["format"], s["case"], s["logp_real"], s["logp_blank"],
                                                           s["margin"]))
        if tf.get("swap"):
            L += ["", "| format | image | own colour | other colour | prefers own |", "| --- | --- | --- | --- | --- |"]
            for s in tf["swap"]:
                L.append("| %s | %s | %.2f | %.2f | %s |" % (s["format"], s["image"], s["own"], s["other"],
                                                            "yes" if s["ok"] else "NO"))
        L += ["", "Path equivalence (bit-identical): %s. FP8 vs NVFP4 top-1 agreement: %s. Batch vs serving: %s." % (
            ", ".join("%s %s" % (k, "yes" if v else "NO") for k, v in tf.get("equivalence", {}).items()) or "-",
            "%.2f %%" % (100 * tf["agreement"]["top1"]) if tf.get("agreement") else "-",
            "%d prompts, %d mismatches" % (tf["self"]["checked"], tf["self"]["mismatches"]) if tf.get("self") else "-")]
    for p, s in serves:
        L += ["", "## Serving checks (%s)" % os.path.basename(p), ""]
        L += ["- %s: %s" % (k, "PASS" if v else "FAIL") for k, v in s.get("checks", {}).items()]
    if ref:
        L += ["", "## CPU reference (vision_ref.py)", "",
              "G0b template probes: %s. G0: %s." % (
                  ", ".join("%s %s" % (k, "ok" if v["pass"] else "FAIL") for k, v in ref.get("g0b", {}).items()),
                  "pass" if ref.get("g0", {}).get("pass") else "FAIL"), "",
              "| image | tokens | path | rows: BF16 vs FP32 cosine (min) | rel L2 | CPU s (bf16 / fp32) |",
              "| --- | --- | --- | --- | --- | --- |"]
        for im in ref.get("images", []):
            if im.get("rows"):
                L.append("| %s | %d | %s | %.5f | %.4f | %s / %s |" % (
                    im["name"], im["tokens"], "resize" if im["resized"] else "pad", im["bf16_vs_fp32_cos_min"],
                    im["bf16_vs_fp32_rel_l2"], im.get("seconds_bf16") or im.get("served", "-"), im["seconds_fp32"]))
            elif im.get("rows_error"):
                L.append("| %s | %d | %s | no rows: %s | | |" % (im["name"], im["tokens"],
                                                                "resize" if im["resized"] else "pad", im["rows_error"][:80]))
    with open(a.out, "w") as f:
        f.write("\n".join(L) + "\n")
    print("report -> %s" % a.out)
    return 0


def idle(a):
    """Idle with images in the history, through the real front (the engine on --serve-socket, as production): ask
    CASE, ask it again at once, stay idle IDLE seconds (past the TP ring's 300 s progress_timeout unless the idle
    heartbeat keeps it ticking), ask CASE again. PASS: every request answers, the answers are equal (temperature 0),
    the front is healthy after; the window adds the four rank logs (no "tp ring failed" / "heartbeat failed").
    Reported, not in the verdict: the cached tokens of the request after the gap beside those of the immediate repeat
    (the same prompt; whether the real engine restores to the front's image-end rollback point is not yet shown on a
    GPU, so no threshold is set on it)."""
    with open(os.path.join(a.corpus, "manifest.json")) as f:
        man = json.load(f)
    files = {im["name"]: im["file"] for im in man["images"]}
    image_tokens = {im["name"]: im.get("tokens_pad_only", 0) for im in man["images"]}

    def url_of(name):
        with open(os.path.join(a.corpus, files[name]), "rb") as f:
            return "data:image/png;base64," + base64.b64encode(f.read()).decode()
    key = open(a.api_key_file).read().strip() if a.api_key_file else None
    c = Client(a.base, key, a.model)
    kwargs = dict(vc.TEMPLATE_KWARGS, enable_thinking=False)
    case = next(cs for cs in man["cases"] if cs["id"] == a.case)
    need = sum(image_tokens[n] for n in case["images"])

    def ask(tag):
        before = c.metrics()
        try:
            r = c.chat(vc.messages_for(case, url_of), a.max_tokens, kwargs)
        except Exception as ex:
            r = {"content": "", "finish": "error", "error": "%s: %s" % (type(ex).__name__, ex)}
        try:
            r["cached"] = c.metrics().get("sglang:cached_tokens_total", 0) - before.get("sglang:cached_tokens_total", 0)
        except Exception as ex:
            r["cached"], r["metrics_error"] = None, repr(ex)
        print("%-6s %-12s cached %-6s %s" % (tag, case["id"], r["cached"], " ".join(r["content"].split())[:100]),
              flush=True)
        return r
    pre = ask("before")
    again = ask("repeat")  # the same prompt at once: the reuse the request after the gap is compared with
    print("idle %d s with images in the history (%s, %d image tokens)" % (a.idle, case["id"], need), flush=True)
    time.sleep(a.idle)
    post = ask("after")
    try:
        healthy = c._req("/health", timeout=30) is not None
    except Exception:
        healthy = False
    answers = [r["content"] for r in (pre, again, post)]
    checks = {"answered": not any(r.get("error") or not r["content"] for r in (pre, again, post)),
              "answers_equal": len(set(answers)) == 1,
              "healthy_after": healthy}
    for k, v in checks.items():
        print("CHECK idle_%s: %s" % (k, "PASS" if v else "FAIL"), flush=True)
    ok = all(checks.values())
    reuse = {"repeat_cached": again["cached"], "after_idle_cached": post["cached"],
             "same": again["cached"] == post["cached"]}
    with open(a.out, "w") as f:
        json.dump({"label": a.label, "case": a.case, "idle_s": a.idle, "image_tokens": need, "before": pre,
                   "repeat": again, "after": post, "checks": checks, "reuse_reported": reuse, "pass": ok}, f, indent=1)
    print("%s idle: %s (%d s, %s: answers %s; reported: cached %s after the gap, %s on the immediate repeat, image "
          "%d tokens)" % (a.label, "PASS" if ok else "FAIL", a.idle, case["id"],
                          "equal" if checks["answers_equal"] else "DIFFER", post["cached"], again["cached"], need),
          flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--base", required=True)
    r.add_argument("--corpus", required=True)
    r.add_argument("--label", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--max-tokens", type=int, default=192)
    r.add_argument("--thinking", action="store_true")
    r.add_argument("--api-key-file", default=None)
    r.add_argument("--model", default="red-snow-5.3-flash-fp8")
    i = sub.add_parser("idle")
    i.add_argument("--base", required=True)
    i.add_argument("--corpus", required=True)
    i.add_argument("--label", required=True)
    i.add_argument("--out", required=True)
    i.add_argument("--case", default="shapes")
    i.add_argument("--idle", type=int, default=330)
    i.add_argument("--max-tokens", type=int, default=192)
    i.add_argument("--api-key-file", default=None)
    i.add_argument("--model", default="red-snow-5.3-flash-fp8")
    p = sub.add_parser("report")
    p.add_argument("--gate", action="append")
    p.add_argument("--tf", default=None)
    p.add_argument("--serve", action="append")
    p.add_argument("--ref", default=None)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    return {"run": run, "idle": idle, "report": report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
