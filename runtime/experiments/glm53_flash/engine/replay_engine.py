#!/usr/bin/env python3
"""fake_engine.py (the cursor protocol, schema 3) emitting scripted tokens: the k-th accepted begin streams the k-th
token list of SCRIPT (a JSON list of lists), then an end-of-sequence token. For driving the real glm_front.py with
chosen model outputs (front_replay.py: reasoning and tool-call parsing through the whole front, CPU only). Everything
else -- the slot history, keep / digest checks, advance / yield / done, cancel -- is fake_engine.py's, unchanged.
  replay_engine.py --script SCRIPT --port P [--log F]"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_engine as fe  # noqa: E402

EOS = 154820  # <|endoftext|>, generation_config.json's first eos_token_id (the front passes it in eos_ids)


def main():
    args = sys.argv[1:]
    i = args.index("--script")
    script = json.load(open(args[i + 1]))
    del sys.argv[1 + i:1 + i + 2]
    state = {"k": -1, "pos": 0}
    handle = fe.Slot.handle

    def replay_handle(self, doc, out):
        before = self.req
        handle(self, doc, out)
        if doc.get("op") == "begin" and self.req is not before and (self.req or {}).get("id") == doc.get("request_id"):
            state["k"] += 1  # accepted: the next script
            state["pos"] = 0

    def replay_token(prefix, sampling, start):
        seq = script[state["k"]] if 0 <= state["k"] < len(script) else []
        t = seq[state["pos"]] if state["pos"] < len(seq) else EOS
        state["pos"] += 1
        return t

    fe.Slot.handle = replay_handle
    fe.next_token = replay_token
    fe.main()


if __name__ == "__main__":
    main()
