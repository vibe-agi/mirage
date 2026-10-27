#!/usr/bin/python3
"""M1 trace prompts (docs/plans/deepseek-v41-dspark-m1-trace.md). Runs ON rank 0's host against
the TP4 frontend like probe.py (whose PROMPTS, stream() and API-key handling it reuses): the
`code` and `prose` prompts, greedy (temperature 0, top_p 1), 256 tokens, one fresh session id
each, strictly one after the other, so the serve's main_hidden trace holds one sequence per
prompt. Prints one JSON object per prompt: the session id, output_tokens (the generated count
the converter's `positions` must contain), the output sha256 and the text; the integrator keeps
it next to the trace. Usage: trace_prompts.py [OUT.json] [PROMPT_NAME...] (default: code prose)."""
import json, pathlib, sys, uuid

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import probe  # noqa: E402  (reads the release's frontend-config.json; the key is never printed)


def main():
    out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else None
    names = sys.argv[2:] or ["code", "prose"]
    results = []
    for name in names:
        session = str(uuid.uuid4())
        r = probe.stream(dict(model="deepseek-v4.1-flash", max_tokens=256, temperature=0, top_p=1, stream=True,
                              messages=[dict(role="user", content=probe.PROMPTS[name])]), session=session)
        row = {"prompt": name, "session": session, **{k: r[k] for k in ("output_tokens", "total_s", "ttft_s", "decode_tok_s", "sha")},
               "text": r["text"]}
        results.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "text"}))
    if out:
        out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
