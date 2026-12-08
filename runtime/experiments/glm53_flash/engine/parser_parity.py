#!/usr/bin/env python3
"""Equivalence of glm_parsers.py (the vendored glm45 / glm47 parsers and Tool) with SGLang 297e54f (roadmap #6).

  parser_parity.py ast --upstream SRT                  structural: every class / function of glm_parsers.py against
                                                       the upstream file it was cut from (SRT = .../python/sglang/srt;
                                                       the seven files are checked by SHA-256 first). Allowed
                                                       differences: exactly the module docstring's 1-4 (WHITELIST);
                                                       the dropped upstream members are listed with their reason.
  parser_parity.py corpus [--out F]                    the behaviour corpus (deterministic): prints its size / sha256
  parser_parity.py run --impl sglang|vendored --out F  drives the implementation exactly as glm_front.py chains it
        [--sglang-src PY] [--front-dir D] [--model M]  (Tool.model_validate per tool, ReasoningParser(model_type
        [--mutate NAME]                                "glm45", stream_reasoning True, force_reasoning) or none,
                                                       FunctionCallParser(tools, "glm47") or none; the non-stream path
                                                       and the stream path) over every case and split, recording every
                                                       call's return value, exception and log record. --sglang-src:
                                                       import the real sglang sources from that python/ directory with
                                                       stubs for heavy third-party modules (IPython.display, xgrammar:
                                                       structural tags only) when sglang is not installed. --model:
                                                       also the splits at the model's real token boundaries (the
                                                       front's Detok). --mutate: a known-bad copy (MUTATIONS).
  parser_parity.py compare A B                         identical? (corpus sha256, every run); exit 0 iff IDENTICAL
Nothing here prints a rendered prompt; the corpus texts are synthetic model outputs."""
import argparse
import ast
import copy
import hashlib
import importlib
import importlib.util
import json
import logging
import os
import random
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
UPSTREAM_COMMIT = "297e54fd105e974cdf401e5b4d20253a22c16f90"
UPSTREAM_SHA256 = {  # python/sglang/srt/<path> at 297e54f (raw.githubusercontent.com, 2026-11-18) == the image's copies
    "entrypoints/openai/protocol.py": "7e21d4825126d3bc",
    "function_call/utils.py": "3c1caf6907f05ddd",
    "function_call/core_types.py": "c0b52c5bc99403e8",
    "function_call/base_format_detector.py": "4da10b590c4c9c23",
    "function_call/glm47_moe_detector.py": "ec4bb6afc0b83d2c",
    "function_call/function_call_parser.py": "1b802b9122ab7489",
    "parser/reasoning_parser.py": "e1642116539d2d89",
}

# ================================================================================================ structural check
ORIGIN = {  # glm_parsers.py top-level name -> (upstream file, upstream name)
    "Function": ("entrypoints/openai/protocol.py", "Function"),
    "Tool": ("entrypoints/openai/protocol.py", "Tool"),
    "_safe_ast_lock": ("function_call/utils.py", "_safe_ast_lock"),
    "_run_ast_quiet": ("function_call/utils.py", "_run_ast_quiet"),
    "safe_literal_eval": ("function_call/utils.py", "safe_literal_eval"),
    "ToolCallItem": ("function_call/core_types.py", "ToolCallItem"),
    "StreamingParseResult": ("function_call/core_types.py", "StreamingParseResult"),
    "BaseFormatDetector": ("function_call/base_format_detector.py", "BaseFormatDetector"),
    "FunctionCallParser": ("function_call/function_call_parser.py", "FunctionCallParser"),
    "ReasoningParseResult": ("parser/reasoning_parser.py", "StreamingParseResult"),
    "BaseReasoningFormatDetector": ("parser/reasoning_parser.py", "BaseReasoningFormatDetector"),
    "Glm45Detector": ("parser/reasoning_parser.py", "Glm45Detector"),
    "ReasoningParser": ("parser/reasoning_parser.py", "ReasoningParser"),
}
for _n in ("StreamState", "_UNSET", "_json_type", "_json_equal", "_matches_discriminators", "_argument_types",
           "_get_argument_types", "get_argument_type", "_needs_argument_context", "_convert_to_number",
           "_convert_to_integer", "_coerce_numeric_string", "parse_arguments", "Glm47MoeDetector"):
    ORIGIN[_n] = ("function_call/glm47_moe_detector.py", _n)
MIRAGE_ONLY = {"logger", "FORWARD_UNKNOWN_TOOLS"}  # the module's own (the imports are compared separately)
# the module docstring's 1-4: members whose AST may differ from upstream (shown as a diff), and why
WHITELIST = {
    "BaseFormatDetector.parse_base_json": "3: envs.SGLANG_FORWARD_UNKNOWN_TOOLS.get() -> FORWARD_UNKNOWN_TOOLS (False)",
    "FunctionCallParser.ToolCallParserEnum": "1: glm47 only",
    "FunctionCallParser.__init__": "2: the branches of (tools, 'glm47') with tokenizer / tool_choice None, prefix '', "
                                   "not constrained; SGLANG_TOOL_STRICT_LEVEL (structural tags only) dropped",
    "FunctionCallParser.parse_non_stream": "2: the response-template branch (an isinstance never true for glm47)",
    "ReasoningParser.DetectorMap": "1: glm45 only",
    "ReasoningParser.__init__": "2: the branches of (model_type='glm45', stream_reasoning, force_reasoning) without a "
                                "request, tokenizer, tool_call_parser_active or prefix",
}
DROP_REASON = {  # upstream members not vendored -> why (module docstring 1)
    "supports_structural_tag": "structural tags (xgrammar)", "get_structural_tag": "structural tags (xgrammar)",
    "get_structural_tag_name": "structural tags (xgrammar)", "structure_info": "structural tags (xgrammar)",
    "get_auto_tool_call_structural_tag": "structural tags (xgrammar)",
    "get_legacy_structural_tag": "structural tags (xgrammar)", "structural_tag_tools": "structural tags (xgrammar)",
    "get_structure_constraint": "grammar constraints", "owns_tool_format": "grammar constraints (serving_chat only)",
    "detect_and_parse": "BaseFormatDetector's JSON default (the glm47 detector overrides it)",
    "parse_streaming_increment": "BaseFormatDetector's JSON default (the glm47 detector overrides it)",
    "_ends_with_partial_token": "used only by BaseFormatDetector's JSON parse_streaming_increment",
    "get_think_end_token_ids": "tokenizer helper (serving only)",
    "get_self_opened_think_start_token_ids": "tokenizer helper (serving only)",
    "get_answer_frame": "answer frames (other detectors)", "parse_non_stream_blocks": "the Responses API only",
}
RENAME = {"StreamingParseResult": "ReasoningParseResult"}  # inside parser/reasoning_parser.py nodes (docstring 4)


class _Rename(ast.NodeTransformer):
    def visit_Name(self, node):
        if node.id in RENAME:
            node.id = RENAME[node.id]
        return node


class _EnvConst(ast.NodeTransformer):  # envs.SGLANG_FORWARD_UNKNOWN_TOOLS.get() -> FORWARD_UNKNOWN_TOOLS
    def visit_Call(self, node):
        self.generic_visit(node)
        if ast.unparse(node) == "envs.SGLANG_FORWARD_UNKNOWN_TOOLS.get()":
            return ast.copy_location(ast.Name(id="FORWARD_UNKNOWN_TOOLS", ctx=ast.Load()), node)
        return node


TRANSFORMS = {"BaseFormatDetector.parse_base_json": _EnvConst}  # whitelisted: equal to upstream after exactly this


def _names(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.Assign):
        return [t.id for t in node.targets if isinstance(t, ast.Name)]
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return [node.target.id]
    return []


def _index(body):
    out = {}
    for n in body:
        for name in _names(n):
            out[name] = n
    return out


def _dump(node):
    return ast.dump(node, include_attributes=False)


def cmd_ast(a):
    import difflib
    up = {}
    bad = []
    for rel, want in UPSTREAM_SHA256.items():
        data = open(os.path.join(a.upstream, rel), "rb").read()
        got = hashlib.sha256(data).hexdigest()[:16]
        print("upstream %-40s sha256 %s %s" % (rel, got, "= 297e54f" if got == want else "!= 297e54f (%s)" % want))
        if got != want:
            bad.append("upstream %s differs from 297e54f" % rel)
        up[rel] = ast.parse(data.decode("utf-8"))
    vend_src = open(os.path.join(a.front_dir, "glm_parsers.py"), encoding="utf-8").read()
    vend = ast.parse(vend_src)
    identical, whitelisted, dropped = 0, [], []
    for node in vend.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)) or (isinstance(node, ast.Expr) and
                                                              isinstance(node.value, ast.Constant)):
            continue  # imports / the module docstring: the module's own
        for name in _names(node) or ["<%s>" % type(node).__name__]:
            if name in MIRAGE_ONLY:
                continue
            if name not in ORIGIN:
                bad.append("%s: not in the origin table (an addition)" % name)
                continue
            rel, uname = ORIGIN[name]
            un = _index(up[rel].body).get(uname)
            if un is None:
                bad.append("%s: %s has no %s" % (name, rel, uname))
                continue
            un = copy.deepcopy(un)
            if rel == "parser/reasoning_parser.py":
                un = _Rename().visit(un)
                if isinstance(un, ast.ClassDef) and un.name in RENAME:
                    un.name = RENAME[un.name]
            if not isinstance(node, ast.ClassDef):
                if _dump(node) == _dump(un):
                    identical += 1
                else:
                    bad.append("%s: differs from %s:%s" % (name, rel, uname))
                continue
            # a class: its statement (bases, decorators, keywords, docstring) and every kept member
            head = lambda c: (c.name, [_dump(b) for b in c.bases], [_dump(k) for k in c.keywords],  # noqa: E731
                              [_dump(d) for d in c.decorator_list], ast.get_docstring(c, clean=False))
            if head(node) != head(un):
                bad.append("%s: the class statement or docstring differs" % name)
            vm, um = _index(node.body), _index(un.body)
            for mname, mnode in vm.items():
                q = "%s.%s" % (name, mname)
                if mname not in um:
                    bad.append("%s: not upstream (an addition)" % q)
                    continue
                unode = um[mname]
                if _dump(mnode) == _dump(unode):
                    if q in WHITELIST:
                        bad.append("%s: whitelisted but identical (stale whitelist)" % q)
                    identical += 1
                elif q in WHITELIST:
                    if q in TRANSFORMS and _dump(mnode) != _dump(TRANSFORMS[q]().visit(copy.deepcopy(unode))):
                        bad.append("%s: differs beyond its whitelisted change" % q)
                    diff = "".join(difflib.unified_diff((ast.unparse(unode) + "\n").splitlines(True),
                                                        (ast.unparse(mnode) + "\n").splitlines(True),
                                                        "upstream " + q, "vendored " + q, n=1))
                    whitelisted.append((q, WHITELIST[q], diff))
                else:
                    bad.append("%s: differs from upstream" % q)
            for mname in um:
                if mname not in vm and not (isinstance(um[mname], ast.Expr)):
                    dropped.append(("%s.%s" % (name, mname), DROP_REASON.get(mname)))
    for q, why, diff in whitelisted:
        print("WHITELISTED %s -- %s\n%s" % (q, why, diff))
    for q, why in dropped:
        print("dropped %-58s %s" % (q, why or "UNEXPLAINED"))
        if why is None:
            bad.append("%s dropped without a stated reason" % q)
    # every upstream top-level name of the files we cut from that is absent here: other detectors / grammar code
    print("identical members / functions: %d; whitelisted: %d; dropped members: %d" %
          (identical, len(whitelisted), len(dropped)))
    for b in bad:
        print("FAIL " + b)
    v = "ast check: %s (%d identical, %d whitelisted = WHITELIST %d)" % (
        "PASS" if not bad and len(whitelisted) == len(WHITELIST) else "FAIL", identical, len(whitelisted),
        len(WHITELIST))
    print(v)
    return 0 if v.startswith("ast check: PASS") else 1


# ================================================================================================ the corpus
P_WEATHER = {"type": "object", "properties": {"city": {"type": "string", "description": "City name"},
                                              "date": {"type": "string"}, "unit": {"type": "string",
                                                                                   "enum": ["c", "f"]}},
             "required": ["city"]}
P_TYPES = {"type": "object", "properties": {
    "s": {"type": "string"}, "i": {"type": "integer"}, "n": {"type": "number"}, "b": {"type": "boolean"},
    "o": {"type": "object"}, "a": {"type": "array", "items": {"type": "integer"}}, "z": {"type": "null"},
    "sn": {"type": ["string", "null"]}, "ni": {"type": ["number", "integer"]},
    "e": {"enum": ["7", 8, True, None]}, "c": {"const": "fixed"}}}
P_UNION = {"anyOf": [{"type": "object", "properties": {"kind": {"const": "a"}, "x": {"type": "integer"}}},
                     {"type": "object", "properties": {"kind": {"const": "b"}, "x": {"type": "string"}}}]}
P_ONEOF = {"type": "object", "properties": {"v": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
                                            "w": {"type": "boolean"}}}
P_REF = {"type": "object", "$defs": {"Pt": {"type": "object", "properties": {"x": {"type": "number"}}},
                                     "Count": {"type": "integer"}},
         "properties": {"p": {"$ref": "#/$defs/Pt"}, "k": {"$ref": "#/$defs/Count"},
                        "q": {"allOf": [{"type": "integer"}, {"minimum": 0}]}}}
P_NESTED = {"type": "object", "properties": {"query": {"type": "string"}, "filters": {
    "type": "object", "properties": {"tags": {"type": "array", "items": {"type": "string"}},
                                     "range": {"type": "object", "properties": {"lo": {"type": "number"},
                                                                                "hi": {"type": "number"}}}}},
    "limit": {"type": "integer"}}}


def fn(name, params="<none>", **extra):
    f = {"name": name, "description": "the %s tool" % name}
    if params != "<none>":
        f["parameters"] = params
    f.update(extra)
    return {"type": "function", "function": f}


TOOLSETS = {
    "weather": [fn("get_weather", P_WEATHER)],
    "multi": [fn("get_weather", P_WEATHER), fn("f_types", P_TYPES), fn("f_none"), fn("search", P_NESTED)],
    "schemas": [fn("f_types", P_TYPES), fn("f_union", P_UNION), fn("f_oneof", P_ONEOF), fn("f_ref", P_REF),
                fn("f_empty", {"type": "object", "properties": {}}), fn("f_none"),
                fn("f_strict", P_WEATHER, strict=True)],
    "edge": [{"type": "function", "defer_loading": True, "function": {"name": "get_weather", "parameters": P_WEATHER,
                                                                      "extra_field": 1}},
             {"function": {"parameters": P_TYPES, "name": "f_types", "description": None, "strict": False}}],
}
BAD_TOOLS = [  # Tool.model_validate must fail (or coerce) exactly as sglang's
    None, "get_weather", [], {}, {"type": "function"}, {"function": {}}, {"function": {"name": 5}},
    {"function": {"name": "x", "strict": "yes"}}, {"function": {"name": "x", "strict": "maybe"}},
    {"function": {"name": "x", "parameters": [1, 2]}}, {"type": 7, "function": {"name": "x"}},
    {"function": {"name": "x", "description": ["d"]}}, {"function": {"name": "x", "key_order": ["zz"]}},
    {"function": {"name": "x", "defer_loading": "no"}}, {"function": "x"}, {"function": {"name": None}},
    {"function": {"name": "x"}, "defer_loading": 1}, {"function": {"name": ""}},
]


def tc(name, *kv, sep=""):
    return "<tool_call>%s%s</tool_call>" % (name, "".join("%s<arg_key>%s</arg_key>%s<arg_value>%s</arg_value>"
                                                         % (sep, k, sep, v) for k, v in zip(kv[::2], kv[1::2])))


LONG_REASON = " ".join("step %d: consider the %s case and its consequences." % (i, w) for i, w in
                       enumerate(["first", "second", "third", "edge", "unicode", "numeric"] * 6))
TEXTS = {  # synthetic model outputs (what the engine's tokens decode to); name -> (text, toolset or None)
    "plain": ("The answer is 42.", None),
    "think": ("<think>Let me think.</think>The answer is 42.", None),
    "no-open": ("Let me think.</think>The answer is 42.", None),
    "truncated": ("<think>Let me think about it", None),
    "empty-think": ("<think></think>Answer", None),
    "newlines": ("<think>\n\nstep 1\nstep 2\n</think>\n\nFinal answer.\n", None),
    "double-open": ("<think><think>double</think>x", None),
    "lead-close": ("</think>leading close", None),
    "two-close": ("<think>a</think>b</think>c", None),
    "mention-tag": ("<think>reason <tool_call> mid-line mention</think>answer", "weather"),
    "interrupt": ("<think>reason\n" + tc("get_weather", "city", "Paris"), "weather"),
    "partial-end": ("<think>partial end </thi", None),
    "partial-end2": ("<think>abc</think", None),
    "partial-open": ("<thi", None),
    "empty": ("", None),
    "unicode": ("<think>中文推理，含表情😀和组合字符é</think>答案：四十二。", None),
    "angles": ("<think>x < y and y > z</think>a <b> tag </b> 1<2", None),
    "crlf": ("<think>\r\nwindows\r\n</think>\r\nline", None),
    "stray-eot": ("plain text with </tool_call> stray close", "weather"),
    "partial-bot": ("<think>r</think><tool_", "weather"),
    "late-think": ("text<think>late think</think>after", None),
    "long-reason": ("<think>" + LONG_REASON + "</think>So the result follows.", None),
    "call": (tc("get_weather", "city", "Beijing", "date", "2024-06-27"), "weather"),
    "two-calls": (tc("get_weather", "city", "北京", "date", "2024-06-27") +
                  tc("get_weather", "city", "上海", "date", "2024-06-27"), "weather"),
    "calls-text": ("I'll check both.\n" + tc("get_weather", "city", "Paris") + "\n" +
                   tc("get_weather", "city", "Rome", "unit", "c") + "\nDone.", "weather"),
    "think-call": ("<think>The user wants weather.</think>" + tc("get_weather", "city", "Oslo"), "weather"),
    "noarg": (tc("f_none"), "multi"),
    "ws-args": (tc("get_weather", "city", "Paris", "date", "today", sep="\n"), "weather"),
    "types": (tc("f_types", "s", "hello", "i", "5", "n", "3.14", "b", "true", "o", '{"a": [1, {"b": null}]}',
                 "a", "[1, 2, 3]", "z", "null", "sn", "null", "ni", "1e3", "e", "7", "c", "fixed"), "schemas"),
    "types2": (tc("f_types", "s", "007", "i", "1.5", "n", "abc", "b", "False", "o", "{'k': True}", "a", "(1, 2)",
                  "e", "8", "sn", '"quoted"'), "schemas"),
    "escapes": (tc("f_types", "s", 'line1\nline2 \\ back "q" \\d+ C:\\new\\path', "o",
                   '{"t": "a\\"b}", "u": "}}"}'), "schemas"),
    "unicode-args": (tc("get_weather", "city", "São Paulo 😀", "date", "２０２４年"), "weather"),
    "union-a": (tc("f_union", "kind", "a", "x", "12"), "schemas"),
    "union-b": (tc("f_union", "kind", "b", "x", "12"), "schemas"),
    "union-rev": (tc("f_union", "x", "12", "kind", "b"), "schemas"),
    "oneof": (tc("f_oneof", "v", "12", "w", "true") + tc("f_oneof", "v", "twelve"), "schemas"),
    "ref": (tc("f_ref", "p", '{"x": 1.5}', "k", "3", "q", "4"), "schemas"),
    "nested": (tc("search", "query", "gpu {prices}", "filters", '{"tags": ["a", "b}"], "range": {"lo": 1, "hi": 2.5}}',
                  "limit", "10"), "multi"),
    "multi3": (tc("get_weather", "city", "Paris") + tc("f_none") + tc("search", "query", "x", "limit", "2"), "multi"),
    "strict": (tc("f_strict", "city", "Lima"), "schemas"),
    "empty-props": (tc("f_empty", "k", "v"), "schemas"),
    "unknown-fn": (tc("not_a_tool", "a", "1") + tc("get_weather", "city", "Paris"), "weather"),
    "empty-name": ("<tool_call><arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>", "weather"),
    "no-end-value": ("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</tool_call>", "weather"),
    "no-end-call": ("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>", "weather"),
    "no-end-key": ("<tool_call>get_weather<arg_key>city<arg_value>Paris</arg_value></tool_call>", "weather"),
    "name-only": ("<tool_call>get_weather", "weather"),
    "bot-only": ("<tool_call>", "weather"),
    "key-spaces": ("<tool_call> get_weather \n<arg_key>  city  </arg_key><arg_value> Paris </arg_value></tool_call>",
                   "weather"),
    "dup-keys": (tc("get_weather", "city", "A", "city", "B"), "weather"),
    "partial-close-in-value": (tc("get_weather", "city", "a</arg_valu b"), "weather"),
    "text-after": (tc("get_weather", "city", "Paris") + " trailing text", "weather"),
    "eot-before": ("</tool_call>" + tc("get_weather", "city", "Paris"), "weather"),
    "open-in-text": ("see <tool_call> here and more text", "weather"),
    "long-arg": (tc("search", "query", "x" * 1500 + " end", "limit", "1"), "multi"),
    "edge-tools": (tc("get_weather", "city", "Kyiv") + tc("f_types", "i", "3"), "edge"),
    "py-literal": (tc("f_types", "o", "{'a': None, 'b': [1, 2]}", "a", "[True, False]"), "schemas"),
    "numbers": (tc("f_types", "i", "-2", "n", "-0.0", "ni", "12", "s", "1e5"), "schemas"),
    "quoted-numbers": (tc("f_types", "i", '"5"', "n", '"2.5"', "ni", '"7"', "sn", '"8"'), "schemas"),
    "py-strings": (tc("f_types", "s", '"tab\\x41"') + tc("f_types", "s", "'a' 'b'") + tc("f_types", "s", "'it''s'")
                   + tc("get_weather", "city", "'Paris'", "date", '"\\N{BULLET}"'), "multi"),
}


def corpus(seed=6):
    """[(case id, text, toolset or None, [splits])]: each split is a list of chunk strings."""
    rng = random.Random(seed)
    out = []
    for name in sorted(TEXTS):
        text, toolset = TEXTS[name]
        n = len(text)
        splits = [("whole", [text]), ("chars", list(text))]
        step = 1 if n <= 400 else max(1, n // 400)
        splits += [("cut%d" % i, [text[:i], text[i:]]) for i in range(1, n, step)]
        for k in range(24):
            parts = rng.randint(3, 8)
            cuts = sorted(rng.sample(range(1, n), min(parts - 1, n - 1))) if n > 1 else []
            pts = [0] + cuts + [n]
            splits.append(("rand%d" % k, [text[pts[i]:pts[i + 1]] for i in range(len(pts) - 1)]))
        out.append((name, text, toolset, splits))
    return out


def corpus_digest(cases):
    h = hashlib.sha256()
    h.update(json.dumps([[c[0], c[1], c[2], [s[1] for s in c[3]]] for c in cases], ensure_ascii=False).encode())
    h.update(json.dumps([TOOLSETS, BAD_TOOLS], sort_keys=True, ensure_ascii=False, default=repr).encode())
    return h.hexdigest()


def cmd_corpus(a):
    cases = corpus()
    runs = sum(len(c[3]) for c in cases)
    if a.out:
        json.dump({"cases": [{"id": c[0], "text": c[1], "toolset": c[2], "splits": c[3]} for c in cases],
                   "toolsets": TOOLSETS, "bad_tools": BAD_TOOLS}, open(a.out, "w"), ensure_ascii=False, default=repr)
    print("corpus: %d texts (%d with a toolset), %d splits, %d toolsets + %d invalid tool payloads, sha256 %s"
          % (len(cases), sum(1 for c in cases if c[2]), runs, len(TOOLSETS), len(BAD_TOOLS), corpus_digest(cases)))
    return 0


# ================================================================================================ the implementations
MUTATIONS = {  # known-bad vendored copies: (old, new) textual replacements, each occurring once in glm_parsers.py
    "no-strip-name": [("func_name = match.group(1).strip()", "func_name = match.group(1)")],
    "no-holdback": [("                holdback = max(\n", "                holdback = 0 * max(\n")],
    "no-strategy-2.5": [("    # Strategy 2.5: string-typed values that are not valid JSON (S1/S2 failed) —\n"
                         "    # strip the wrapping quotes and keep the raw bytes, backslashes included.\n"
                         "    # Avoids ast.literal_eval so invalid escapes neither warn nor get reinterpreted.\n"
                         "    if arg_type == \"string\":",
                         "    if False:")],
    "forward-unknown": [("\nFORWARD_UNKNOWN_TOOLS = False\n", "\nFORWARD_UNKNOWN_TOOLS = True\n")],
    "ignore-force": [('            kwargs["force_reasoning"] = force_reasoning\n', "            pass\n")],
    "optional-name": [("    description: Optional[str] = Field(default=None, examples=[None])\n    name: str\n",
                       "    description: Optional[str] = Field(default=None, examples=[None])\n"
                       "    name: Optional[str] = None\n")],
    "no-strip-normal": [('normal_text = "".join(normal_text_parts).strip()',
                         'normal_text = "".join(normal_text_parts)')],
    "no-coerce": [("    # A quoted value must not become a type its schema forbids: \"1.5\" may coerce\n"
                   "    # for number but never for integer.\n    if isinstance(value, str):",
                   "    if False:")],
    "no-arg-context": [("def _needs_argument_context(schema: Any) -> bool:\n",
                        "def _needs_argument_context(schema: Any) -> bool:\n    return False\n")],
    "no-tool-start": [('        if not self.tool_start_token:\n            return -1\n        idx = text.find',
                       '        if True:\n            return -1\n        idx = text.find')],
    "no-finish": [("        buffer = self._strip_partial_tool_start(buffer, self._streamed_reasoning_tail)\n",
                   "        buffer = \"\"\n")],
    "end-scan": [("self._end_scan_pos = max(args_start, len(text) - len(self.eot_token) + 1)",
                  "self._end_scan_pos = max(args_start, len(text))")],
}
LOGGERS = {"sglang": ["sglang.srt.function_call.glm47_moe_detector", "sglang.srt.function_call.base_format_detector",
                      "sglang.srt.function_call.function_call_parser", "sglang.srt.parser.reasoning_parser"],
           "vendored": ["glm_parsers"]}


def local_sglang(py_dir):
    """The real sglang sources from py_dir (python/), sglang/__init__.py bypassed (namespace package: it imports
    the whole runtime), stubs for the heavy third-party modules they import that are absent here. Returns the stub
    list (for the record)."""
    pkg = types.ModuleType("sglang")
    pkg.__path__ = [os.path.join(py_dir, "sglang")]
    sys.modules["sglang"] = pkg
    stubs = {}
    import pydantic

    class _Any(pydantic.BaseModel):
        model_config = {"extra": "allow"}

    def generic(name):
        m = types.ModuleType(name)
        m.__path__ = []
        made = {}

        def ga(attr):
            if attr.startswith("__"):
                raise AttributeError(attr)
            if attr not in made:
                made[attr] = type(attr, (_Any,), {"__module__": name})
                stubs.setdefault(name, set()).add(attr)
            return made[attr]
        m.__getattr__ = ga
        sys.modules[name] = m
        stubs.setdefault(name, set())

    have_ipython = importlib.util.find_spec("IPython") is not None
    for name in ("IPython", "IPython.display"):
        if not have_ipython:
            m = types.ModuleType(name)
            if name == "IPython.display":
                m.HTML, m.display = object, (lambda *a, **k: None)
            sys.modules[name] = m
            stubs[name] = {"HTML", "display"} if name == "IPython.display" else set()
    for _ in range(20):
        try:
            for name in ("sglang.srt.entrypoints.openai.protocol", "sglang.srt.function_call.function_call_parser",
                         "sglang.srt.parser.reasoning_parser"):
                importlib.import_module(name)
            break
        except ModuleNotFoundError as ex:
            top = ex.name.split(".")[0]
            if ex.name in sys.modules or top not in ("xgrammar",):
                raise  # only xgrammar (structural tags) may be stubbed; anything else must be installed
            generic(ex.name)
    return {k: sorted(v) for k, v in stubs.items()}


def load_impl(kind, front_dir, sglang_src=None, mutate=None):
    """-> (Tool, FunctionCallParser, ReasoningParser, provenance dict)"""
    if kind == "vendored":
        path = os.path.join(front_dir, "glm_parsers.py")
        src = open(path, encoding="utf-8").read()
        prov = {"impl": "vendored", "file": path, "sha256": hashlib.sha256(src.encode()).hexdigest()[:16]}
        if mutate:
            for old, new in MUTATIONS[mutate]:
                if src.count(old) != 1:
                    raise SystemExit("mutation %s: %r occurs %d times" % (mutate, old[:60], src.count(old)))
                src = src.replace(old, new)
            prov["mutation"] = mutate
        mod = types.ModuleType("glm_parsers")
        mod.__file__ = path
        sys.modules["glm_parsers"] = mod
        exec(compile(src, path, "exec"), mod.__dict__)
        return mod.Tool, mod.FunctionCallParser, mod.ReasoningParser, prov
    stubs = local_sglang(sglang_src) if sglang_src else None
    from sglang.srt.entrypoints.openai.protocol import Tool
    from sglang.srt.function_call.function_call_parser import FunctionCallParser
    from sglang.srt.parser.reasoning_parser import ReasoningParser
    import sglang.srt.function_call.function_call_parser as fcp_mod
    prov = {"impl": "sglang", "sglang_src": sglang_src, "stubs": stubs,
            "file": getattr(fcp_mod, "__file__", None)}
    files = {}
    base = os.path.dirname(os.path.dirname(fcp_mod.__file__))
    for rel in UPSTREAM_SHA256:
        try:
            files[rel] = hashlib.sha256(open(os.path.join(base, rel), "rb").read()).hexdigest()[:16]
        except OSError:
            files[rel] = None
    prov["files_sha256"] = files
    prov["files_equal_297e54f"] = files == UPSTREAM_SHA256
    return Tool, FunctionCallParser, ReasoningParser, prov


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append([record.levelname, record.getMessage()])


def jsonable(x):
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if hasattr(x, "tool_index") and hasattr(x, "parameters"):  # ToolCallItem
        return {"tool_index": x.tool_index, "name": x.name, "parameters": x.parameters}
    return repr(x)


def tool_record(Tool, payload):
    try:
        t = Tool.model_validate(payload)
    except Exception as ex:  # noqa: BLE001 -- the exception's type is part of the behaviour
        errs = ex.errors(include_url=False) if hasattr(ex, "errors") else None
        return ["err", type(ex).__name__, jsonable(errs), str(ex)]
    f = t.function
    return ["ok", jsonable(t.model_dump()), jsonable(t.model_dump(mode="json")), t.model_dump_json(),
            [f.name, jsonable(f.parameters), f.strict, f.defer_loading, f.description, list(f.key_order)],
            [t.type, t.defer_loading], f.parameters is payload["function"].get("parameters")
            if isinstance(payload, dict) and isinstance(payload.get("function"), dict) else None]


def call(ev, label, fn_, *args):
    try:
        r = fn_(*args)
    except Exception as ex:  # noqa: BLE001
        ev.append([label, "raised", type(ex).__name__, str(ex)])
        raise
    ev.append([label, jsonable(r)])
    return r


def front_non_stream(ev, rparser, tparser, full):
    """glm_front.py chat(), stream false: the parser calls in its order."""
    reasoning, content = call(ev, "rp.non_stream", rparser.parse_non_stream, full) if rparser else (None, full)
    if tparser and content and call(ev, "tp.has_tool_call", tparser.has_tool_call, content):
        content, items = call(ev, "tp.non_stream", tparser.parse_non_stream, content)


def front_stream(ev, rparser, tparser, chunks):
    """glm_front.py chat() sse(): per text delta, then the end."""
    def normal_text(text):
        if not text or not tparser:
            return
        call(ev, "tp.chunk", tparser.parse_stream_chunk, text)

    for x in chunks:
        reasoning, normal = call(ev, "rp.chunk", rparser.parse_stream_chunk, x) if rparser else (None, x)
        normal_text(normal)
    if rparser:
        r_end, n_end = call(ev, "rp.end", rparser.parse_stream_end)
        normal_text(n_end)


def token_splits(model, front_dir, cases):
    """Per text and skip_special (the front's rule: skip unless tools): the Detok deltas of its real tokens."""
    from transformers import AutoTokenizer
    spec = importlib.util.spec_from_file_location("glm_front_under_test", os.path.join(front_dir, "glm_front.py"))
    gf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gf)
    tok = AutoTokenizer.from_pretrained(model)
    out = {}
    for name, text, toolset, _ in cases:
        ids = tok.encode(text, add_special_tokens=False)
        d = gf.Detok(tok, toolset is None)
        deltas = [x for x in (d.push(t) for t in ids)]
        out[name] = (len(ids), hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16], [x for x in deltas if x])
    return out


def cmd_run(a):
    Tool, FunctionCallParser, ReasoningParser, prov = load_impl(a.impl, a.front_dir, a.sglang_src, a.mutate)
    cap = Capture()
    for name in LOGGERS[a.impl]:
        lg = logging.getLogger(name)
        lg.disabled, lg.propagate = False, False
        lg.setLevel(logging.DEBUG)
        lg.addHandler(cap)
    cases = corpus()
    toks = token_splits(a.model, a.front_dir, cases) if a.model else {}
    out = open(a.out, "w", encoding="utf-8")
    head = {"corpus_sha256": corpus_digest(cases), "provenance": prov, "python": sys.version,
            "token_splits": {k: v[:2] for k, v in sorted(toks.items())}}
    out.write(json.dumps({"header": head}, ensure_ascii=False) + "\n")
    n_runs = n_raised = 0
    # 1. Tool.model_validate on every tool payload (the valid toolsets and the invalid ones)
    payloads = [("set:%s:%d" % (k, i), t) for k in sorted(TOOLSETS) for i, t in enumerate(TOOLSETS[k])]
    payloads += [("bad:%d" % i, t) for i, t in enumerate(BAD_TOOLS)]
    for pid, p in payloads:
        out.write(json.dumps({"id": "tool " + pid, "rec": tool_record(Tool, p)}, ensure_ascii=False) + "\n")
        n_runs += 1
    # 2. the parser chains: every text x configuration x split
    for name, text, toolset, splits in cases:
        tsets = [None] + ([toolset] if toolset else ["weather"])
        if name in ("call", "think-call", "plain", "think"):
            tsets.append("multi")
        if name in toks:
            splits = splits + [("tokens", toks[name][2])]
        for ts in tsets:
            tools_raw = TOOLSETS[ts] if ts else None
            for force in (None, True, False):  # None: separate_reasoning false (no reasoning parser)
                for kind, chunks in [("non-stream", None)] + splits:
                    ev = []
                    cap.records = []
                    try:
                        tools = [Tool.model_validate(t) for t in tools_raw] if tools_raw else None
                        rparser = ReasoningParser(model_type="glm45", stream_reasoning=True,
                                                  force_reasoning=force) if force is not None else None
                        tparser = FunctionCallParser(tools, "glm47") if tools else None
                        if chunks is None:
                            front_non_stream(ev, rparser, tparser, text)
                        else:
                            front_stream(ev, rparser, tparser, chunks)
                    except Exception as ex:  # noqa: BLE001
                        n_raised += 1
                        if not ev or ev[-1][1] != "raised":
                            ev.append(["setup", "raised", type(ex).__name__, str(ex)])
                    rid = "%s | tools=%s | reasoning=%s | %s" % (name, ts, force, kind)
                    out.write(json.dumps({"id": rid, "ev": ev, "log": cap.records}, ensure_ascii=False) + "\n")
                    n_runs += 1
    out.close()
    print("run %s%s: %d runs (%d raised), corpus %s, %s" % (
        a.impl, " (mutation %s)" % a.mutate if a.mutate else "", n_runs, n_raised, head["corpus_sha256"][:16], a.out))
    if a.impl == "sglang":
        print("sglang provenance: files equal 297e54f: %s; stubs: %s" % (prov["files_equal_297e54f"], prov["stubs"]))
    return 0


def cmd_compare(a):
    def load(p):
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        return rows[0]["header"], {r["id"]: r for r in rows[1:]}, [r["id"] for r in rows[1:]]
    ha, ra, oa = load(a.a)
    hb, rb, ob = load(a.b)
    bad = []
    if ha["corpus_sha256"] != hb["corpus_sha256"]:
        bad.append("corpus differs: %s vs %s" % (ha["corpus_sha256"][:16], hb["corpus_sha256"][:16]))
    if ha.get("token_splits") != hb.get("token_splits"):
        bad.append("token splits differ (tokenizer ids)")
    if oa != ob:
        bad.append("run ids / order differ (%d vs %d runs)" % (len(oa), len(ob)))
    if a.require_real_sglang:  # the host comparison: the reference is the installed sglang, its files 297e54f's
        for side, hd in (("A", ha), ("B", hb)):
            pv = hd["provenance"]
            if pv.get("impl") == "sglang" and (pv.get("stubs") is not None or pv.get("files_equal_297e54f") is not True):
                bad.append("%s: the sglang reference was stubbed or its files are not 297e54f's (%s, stubs %s)"
                           % (side, pv.get("files_sha256"), pv.get("stubs")))
        if "sglang" not in (ha["provenance"].get("impl"), hb["provenance"].get("impl")) and \
                a.require_real_sglang == "one":
            bad.append("neither side is the sglang reference")
    diffs = [i for i in oa if i in rb and {k: v for k, v in ra[i].items() if k != "id"} !=
             {k: v for k, v in rb[i].items() if k != "id"}]
    for i in diffs[:a.show]:
        print("DIFF %s\n  A %s\n  B %s" % (i, json.dumps({k: v for k, v in ra[i].items() if k != "id"},
                                                        ensure_ascii=False)[:600],
                                          json.dumps({k: v for k, v in rb[i].items() if k != "id"},
                                                     ensure_ascii=False)[:600]))
    kinds = {}
    for i in oa:
        k = "tool" if i.startswith("tool ") else i.split(" | ")[-1].rstrip("0123456789")
        kinds[k] = kinds.get(k, 0) + 1
    calls = sum(len(r.get("ev", [])) for r in ra.values())
    raised = sum(1 for r in ra.values() if any(len(e) > 1 and e[1] == "raised" for e in r.get("ev", [])))
    logs = sum(len(r.get("log", [])) for r in ra.values())
    print("A %s (%s)\nB %s (%s)" % (a.a, ha["provenance"].get("impl"), a.b, hb["provenance"].get("impl")))
    print("runs: %d (%s); parser calls %d, runs that raised %d, log records %d" % (
        len(oa), ", ".join("%s %d" % kv for kv in sorted(kinds.items())), calls, raised, logs))
    v = "parser parity: %s (%d runs, %d differ%s)" % ("IDENTICAL" if not diffs and not bad else "DIFFER", len(oa),
                                                      len(diffs), "; " + "; ".join(bad) if bad else "")
    print(v)
    return 0 if v.startswith("parser parity: IDENTICAL") else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ast")
    p.add_argument("--upstream", required=True)
    p.add_argument("--front-dir", default=HERE)
    p = sub.add_parser("corpus")
    p.add_argument("--out")
    p = sub.add_parser("run")
    p.add_argument("--impl", choices=("sglang", "vendored"), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--front-dir", default=HERE)
    p.add_argument("--sglang-src")
    p.add_argument("--model")
    p.add_argument("--mutate", choices=sorted(MUTATIONS))
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--show", type=int, default=5)
    p.add_argument("--require-real-sglang", nargs="?", const="one", default=None,
                   help="the host comparison: a side that ran sglang must be the installed one (no stubs, 297e54f's "
                        "files); bare: one side must be sglang; 'any': only checked where a side is sglang")
    a = ap.parse_args()
    return {"ast": cmd_ast, "corpus": cmd_corpus, "run": cmd_run, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
