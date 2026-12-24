"""Exact token-level JSON Schema constrained decoding for Kimi K3.1 XTML responses.

Pure Python standard library (zero external dependencies). Operates strictly by
masking disallowed token logits to -inf prior to greedy selection or temperature/
top-k/top-p sampling, without ever post-patching model output or modifying weights.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
import json
import math
import os
from typing import Any, Callable, Sequence
import weakref

from tokenizer import CLOSE, END, EOS, OPEN, SEP

_WS_BYTES = frozenset((0x20, 0x09, 0x0A, 0x0D))
_DIGIT_BYTES = frozenset(range(0x30, 0x3A))
_NZ_DIGIT_BYTES = frozenset(range(0x31, 0x3A))
_HEX_BYTES = frozenset((*range(0x30, 0x3A), *range(0x41, 0x47), *range(0x61, 0x67)))
_SIMPLE_ESC_BYTES = frozenset(b'"\\/bfnrt')
_ANNOTATION_KEYS = frozenset(("title", "description", "default", "examples", "$schema", "$comment", "$id"))
_MAX_JSON_DEPTH = 16
_MAX_TRAILING_WS = 1

# Valid RFC 3629 UTF-8 lead bytes -> (remaining continuation bytes, first-cont lo, first-cont hi).
_UTF8_LEADS: dict[int, tuple[int, int, int]] = {}
for _b in range(0xC2, 0xE0):
    _UTF8_LEADS[_b] = (1, 0x80, 0xBF)
_UTF8_LEADS[0xE0] = (2, 0xA0, 0xBF)
for _b in range(0xE1, 0xED):
    _UTF8_LEADS[_b] = (2, 0x80, 0xBF)
_UTF8_LEADS[0xED] = (2, 0x80, 0x9F)  # Reject UTF-16 surrogates U+D800..U+DFFF
for _b in range(0xEE, 0xF0):
    _UTF8_LEADS[_b] = (2, 0x80, 0xBF)
_UTF8_LEADS[0xF0] = (3, 0x90, 0xBF)
for _b in range(0xF1, 0xF4):
    _UTF8_LEADS[_b] = (3, 0x80, 0xBF)
_UTF8_LEADS[0xF4] = (3, 0x80, 0x8F)

_JSON_VALUE_FIRST_BYTES = frozenset(
    (ord("{"), ord("["), ord('"'), ord("-"), ord("t"), ord("f"), ord("n"), *_DIGIT_BYTES)
)


@dataclass(frozen=True)
class _NullNode:
    pass


@dataclass(frozen=True)
class _BoolNode:
    allowed: tuple[bool, ...] = (True, False)


@dataclass(frozen=True)
class _NumberNode:
    integer: bool = False
    enum_literals: tuple[bytes, ...] | None = None


@dataclass(frozen=True)
class _StringNode:
    min_len: int = 0
    max_len: int | None = None
    enum_values: tuple[str, ...] | None = None


@dataclass(frozen=True)
class _ArrayNode:
    item_id: int
    min_items: int = 0
    max_items: int | None = None


@dataclass(frozen=True)
class _ObjectNode:
    properties: tuple[tuple[str, int], ...]
    prop_map: dict[str, int]
    required: frozenset[str]
    additional: bool | int  # False, True (any), or schema_id
    min_props: int = 0
    max_props: int | None = None


@dataclass(frozen=True)
class _UnionNode:
    branch_ids: tuple[int, ...]
    exclusive: bool = False


@dataclass(frozen=True)
class _AnyNode:
    pass


def _check_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


class CompiledSchema:
    """Validated, immutable table of JSON Schema nodes indexed by integer ID."""

    def __init__(self, raw_schema: dict[str, Any]):
        if not isinstance(raw_schema, dict):
            raise ValueError("json_schema must be a JSON object")
        self.nodes: list[Any] = []
        self.any_id = self._add(_AnyNode())
        self.open_obj_id = self._add(
            _ObjectNode(properties=(), prop_map={}, required=frozenset(), additional=True)
        )
        self.open_arr_id = self._add(_ArrayNode(item_id=self.any_id))
        self.root_id = self._compile(raw_schema, depth=0)

    def _add(self, node: Any) -> int:
        idx = len(self.nodes)
        self.nodes.append(node)
        return idx

    def _compile(self, schema: dict[str, Any], *, depth: int) -> int:
        if depth > _MAX_JSON_DEPTH:
            raise ValueError("json_schema exceeds maximum nesting depth")
        if not isinstance(schema, dict):
            raise ValueError("json_schema subschema must be an object")

        keys = set(schema) - _ANNOTATION_KEYS
        if not keys:
            return self.any_id

        allowed_kw = {
            "type", "properties", "required", "additionalProperties",
            "minProperties", "maxProperties", "items", "minItems", "maxItems",
            "minLength", "maxLength", "enum", "const", "anyOf", "oneOf",
        }
        unsupported = keys - allowed_kw
        if unsupported:
            raise ValueError(f"unsupported json_schema keyword(s): {sorted(unsupported)}")

        if "anyOf" in schema or "oneOf" in schema:
            if "anyOf" in schema and "oneOf" in schema:
                raise ValueError("json_schema cannot combine anyOf and oneOf in the same node")
            comb_key = "oneOf" if "oneOf" in schema else "anyOf"
            extra = keys - {comb_key}
            if extra:
                raise ValueError(f"unsupported keywords alongside {comb_key}: {sorted(extra)}")
            branches = schema[comb_key]
            if not isinstance(branches, list) or not branches:
                raise ValueError(f"{comb_key} must be a nonempty list")
            ids = tuple(self._compile(sub, depth=depth + 1) for sub in branches)
            return self._add(_UnionNode(ids, exclusive=(comb_key == "oneOf")))

        if "const" in schema:
            if keys - {"const", "type"}:
                raise ValueError(f"unsupported keywords alongside const: {sorted(keys - {'const', 'type'})}")
            return self._compile_enum([schema["const"]], explicit_type=schema.get("type"))

        if "enum" in schema:
            extra = keys - {"enum", "type", "minLength", "maxLength"}
            if extra:
                raise ValueError(f"unsupported keywords alongside enum: {sorted(extra)}")
            vals = schema["enum"]
            if not isinstance(vals, list) or not vals:
                raise ValueError("enum must be a nonempty list")
            return self._compile_enum(
                vals,
                explicit_type=schema.get("type"),
                min_len=schema.get("minLength"),
                max_len=schema.get("maxLength"),
            )

        typ = schema.get("type")
        if isinstance(typ, list):
            if not typ or not all(isinstance(t, str) for t in typ):
                raise ValueError("type array must contain type strings")
            sub_ids = []
            for t in typ:
                sub_schema = dict(schema, type=t)
                sub_ids.append(self._compile_single_type(sub_schema, t, depth=depth))
            return sub_ids[0] if len(sub_ids) == 1 else self._add(_UnionNode(tuple(sub_ids)))

        if typ is None:
            if "properties" in schema or "required" in schema or "additionalProperties" in schema:
                typ = "object"
            elif "items" in schema or "minItems" in schema or "maxItems" in schema:
                typ = "array"
            elif "minLength" in schema or "maxLength" in schema:
                typ = "string"
            else:
                return self.any_id

        if not isinstance(typ, str):
            raise ValueError(f"invalid json_schema type: {typ!r}")
        return self._compile_single_type(schema, typ, depth=depth)

    def _compile_enum(
        self,
        values: list[Any],
        *,
        explicit_type: Any = None,
        min_len: Any = None,
        max_len: Any = None,
    ) -> int:
        allowed_types: set[str] | None = None
        if isinstance(explicit_type, str):
            allowed_types = {explicit_type}
        elif isinstance(explicit_type, list):
            allowed_types = set(explicit_type)

        min_l = _check_nonneg_int(min_len, "minLength") if min_len is not None else 0
        max_l = _check_nonneg_int(max_len, "maxLength") if max_len is not None else None
        if max_l is not None and min_l > max_l:
            raise ValueError("minLength exceeds maxLength")

        strs: list[str] = []
        bools: list[bool] = []
        has_null = False
        num_lits: list[bytes] = []
        for v in values:
            if v is None:
                if allowed_types is None or "null" in allowed_types:
                    has_null = True
            elif isinstance(v, bool):
                if allowed_types is None or "boolean" in allowed_types:
                    if v not in bools:
                        bools.append(v)
            elif isinstance(v, str):
                if allowed_types is None or "string" in allowed_types:
                    if len(v) >= min_l and (max_l is None or len(v) <= max_l):
                        if v not in strs:
                            strs.append(v)
            elif isinstance(v, (int, float)):
                if isinstance(v, float) and not math.isfinite(v):
                    raise ValueError("enum number must be finite")
                if allowed_types is None or (
                    ("integer" in allowed_types and isinstance(v, int))
                    or "number" in allowed_types
                ):
                    lit = json.dumps(v, allow_nan=False).encode("ascii")
                    if lit not in num_lits:
                        num_lits.append(lit)
            else:
                raise ValueError(f"unsupported non-scalar enum/const value: {type(v).__name__}")

        branch_ids: list[int] = []
        if has_null:
            branch_ids.append(self._add(_NullNode()))
        if bools:
            branch_ids.append(self._add(_BoolNode(tuple(bools))))
        if strs:
            branch_ids.append(self._add(_StringNode(min_len=min_l, max_len=max_l, enum_values=tuple(strs))))
        if num_lits:
            branch_ids.append(self._add(_NumberNode(integer=False, enum_literals=tuple(num_lits))))
        if not branch_ids:
            raise ValueError("unsatisfiable enum/const constraint")
        return branch_ids[0] if len(branch_ids) == 1 else self._add(_UnionNode(tuple(branch_ids)))

    def _compile_single_type(self, schema: dict[str, Any], typ: str, *, depth: int) -> int:
        if typ == "null":
            return self._add(_NullNode())
        if typ == "boolean":
            return self._add(_BoolNode())
        if typ == "integer":
            return self._add(_NumberNode(integer=True))
        if typ == "number":
            return self._add(_NumberNode(integer=False))
        if typ == "string":
            min_len = _check_nonneg_int(schema.get("minLength", 0), "minLength")
            max_len = (
                _check_nonneg_int(schema["maxLength"], "maxLength")
                if schema.get("maxLength") is not None
                else None
            )
            if max_len is not None and min_len > max_len:
                raise ValueError("minLength exceeds maxLength")
            return self._add(_StringNode(min_len=min_len, max_len=max_len))
        if typ == "array":
            min_items = _check_nonneg_int(schema.get("minItems", 0), "minItems")
            max_items = (
                _check_nonneg_int(schema["maxItems"], "maxItems")
                if schema.get("maxItems") is not None
                else None
            )
            if max_items is not None and min_items > max_items:
                raise ValueError("minItems exceeds maxItems")
            items_raw = schema.get("items")
            if items_raw is None:
                item_id = self.any_id
            elif isinstance(items_raw, dict):
                item_id = self._compile(items_raw, depth=depth + 1)
            else:
                raise ValueError("array items must be a schema object")
            return self._add(_ArrayNode(item_id=item_id, min_items=min_items, max_items=max_items))
        if typ == "object":
            raw_props = schema.get("properties")
            if raw_props is None:
                raw_props = {}
            if not isinstance(raw_props, dict):
                raise ValueError("object properties must be an object")
            props_list: list[tuple[str, int]] = []
            prop_map: dict[str, int] = {}
            for k, v in raw_props.items():
                if not isinstance(k, str):
                    raise ValueError("property key must be string")
                cid = self._compile(v, depth=depth + 1)
                props_list.append((k, cid))
                prop_map[k] = cid
            raw_req = schema.get("required") or []
            if not isinstance(raw_req, list) or not all(isinstance(k, str) for k in raw_req):
                raise ValueError("required must be a list of strings")
            req = frozenset(raw_req)
            add_raw = schema.get("additionalProperties", True)
            if isinstance(add_raw, bool):
                additional: bool | int = add_raw
            elif isinstance(add_raw, dict):
                additional = self._compile(add_raw, depth=depth + 1)
            else:
                raise ValueError("additionalProperties must be bool or schema object")
            if additional is False and not req.issubset(prop_map):
                missing = sorted(req - set(prop_map))
                raise ValueError(f"required keys absent from closed properties: {missing}")
            min_props = _check_nonneg_int(schema.get("minProperties", 0), "minProperties")
            max_props = (
                _check_nonneg_int(schema["maxProperties"], "maxProperties")
                if schema.get("maxProperties") is not None
                else None
            )
            if max_props is not None and min_props > max_props:
                raise ValueError("minProperties exceeds maxProperties")
            if max_props is not None and len(req) > max_props:
                raise ValueError("required key count exceeds maxProperties")
            if additional is False and min_props > len(prop_map):
                raise ValueError("minProperties exceeds closed properties count")
            return self._add(
                _ObjectNode(
                    properties=tuple(props_list),
                    prop_map=prop_map,
                    required=req,
                    additional=additional,
                    min_props=min_props,
                    max_props=max_props,
                )
            )
        raise ValueError(f"unsupported json_schema type: {typ!r}")


class _JsonMachine:
    """Byte-level incremental JSON Schema NFA operating on immutable branch states.

    Branch representation: (stack, leaf)
    where stack is a tuple of container / oneOf-guard frames and leaf is the active
    scalar or structural delimiter state.
    """

    def __init__(self, compiled: CompiledSchema):
        self.schema = compiled
        self.nodes = compiled.nodes

    def initial_states(self) -> frozenset[Any]:
        return self._expand_value((), self.schema.root_id)

    def _collect_accepting_stacks(self, states: frozenset[Any]) -> list[tuple[Any, ...]]:
        """Return stacks of branches currently at a valid top-level accepting position."""
        out: list[tuple[Any, ...]] = []
        for stack, leaf in states:
            if leaf[0] == "done":
                out.append(stack)
            elif leaf[0] == "num" and leaf[2] in (2, 3, 5, 8):
                # Only top-level numbers (possibly wrapped only in oneOf frames) can end at EOF.
                if all(f[0] == "oneof" for f in stack):
                    out.append(stack)
        return out

    def is_accepting(self, states: frozenset[Any]) -> bool:
        acc_stacks = self._collect_accepting_stacks(states)
        if not acc_stacks:
            return False
        # Resolve any pending top-level oneOf guards (must match exactly 1 branch).
        cur = set(acc_stacks)
        while cur:
            if () in cur:
                return True
            grouped: dict[tuple[tuple[Any, ...], int], set[int]] = {}
            for st in cur:
                if st[-1][0] != "oneof":
                    continue
                _, uid, bidx = st[-1]
                grouped.setdefault((st[:-1], uid), set()).add(bidx)
            nxt: set[tuple[Any, ...]] = set()
            for (parent_st, _uid), matched in grouped.items():
                if len(matched) == 1:
                    nxt.add(parent_st)
            cur = nxt
        return False

    def _expand_value(self, stack: tuple[Any, ...], node_id: int) -> frozenset[Any]:
        if len(stack) > _MAX_JSON_DEPTH * 2:
            return frozenset()
        node = self.nodes[node_id]
        if isinstance(node, _UnionNode):
            out: set[Any] = set()
            for bidx, bid in enumerate(node.branch_ids):
                sub_stack = stack + (("oneof", node_id, bidx),) if node.exclusive else stack
                out.update(self._expand_value(sub_stack, bid))
            return frozenset(out)
        return frozenset(((stack, ("ws_val", node_id)),))

    def _finish_value_raw(self, stack: tuple[Any, ...]) -> list[tuple[Any, ...]]:
        """Emit raw completed-value transitions (including pending oneOf exits for post-filtering)."""
        if not stack:
            return [((), ("done", 0))]
        frame = stack[-1]
        rest = stack[:-1]
        kind = frame[0]
        if kind == "oneof":
            return [(rest, ("oneof_exit", frame[1], frame[2]))]
        if kind == "obj":
            return [(rest, ("ws_obj_next", frame[1], frame[2]))]
        if kind == "arr":
            return [(rest, ("ws_arr_next", frame[1], frame[2]))]
        return []

    def _resolve_oneof_exits(self, raw_states: set[Any]) -> frozenset[Any]:
        """Filter pending oneOf exits so a value passes a oneOf node iff EXACTLY 1 branch matched."""
        out: set[Any] = set()
        pending: list[tuple[tuple[Any, ...], int, int]] = []
        for stack, leaf in raw_states:
            if leaf[0] == "oneof_exit":
                pending.append((stack, leaf[1], leaf[2]))
            else:
                out.add((stack, leaf))
        while pending:
            grouped: dict[tuple[tuple[Any, ...], int], set[int]] = {}
            for pstack, uid, bidx in pending:
                grouped.setdefault((pstack, uid), set()).add(bidx)
            pending = []
            for (pstack, _uid), matched in grouped.items():
                if len(matched) != 1:
                    continue
                for nstack, nleaf in self._finish_value_raw(pstack):
                    if nleaf[0] == "oneof_exit":
                        pending.append((nstack, nleaf[1], nleaf[2]))
                    else:
                        out.add((nstack, nleaf))
        return frozenset(out)

    def _start_value_byte(self, stack: tuple[Any, ...], node_id: int, b: int) -> set[Any]:
        node = self.nodes[node_id]
        if isinstance(node, _AnyNode):
            if b == ord("{"):
                return {(stack, ("ws_obj_first", self.schema.open_obj_id))}
            if b == ord("["):
                return {(stack, ("ws_arr_first", self.schema.open_arr_id))}
            if b == ord('"'):
                return {(stack, ("str", ("val", 0, None), 0, 0, 0, None))}
            if b == ord("t"):
                return {(stack, ("lit", b"true", 1))}
            if b == ord("f"):
                return {(stack, ("lit", b"false", 1))}
            if b == ord("n"):
                return {(stack, ("lit", b"null", 1))}
            if b == ord("-"):
                return {(stack, ("num", False, 1))}
            if b == ord("0"):
                return {(stack, ("num", False, 2))}
            if b in _NZ_DIGIT_BYTES:
                return {(stack, ("num", False, 3))}
            return set()
        if isinstance(node, _NullNode):
            return {(stack, ("lit", b"null", 1))} if b == ord("n") else set()
        if isinstance(node, _BoolNode):
            out: set[Any] = set()
            if True in node.allowed and b == ord("t"):
                out.add((stack, ("lit", b"true", 1)))
            if False in node.allowed and b == ord("f"):
                out.add((stack, ("lit", b"false", 1)))
            return out
        if isinstance(node, _NumberNode):
            if node.enum_literals is not None:
                out = {
                    (stack, ("lit", lit, 1))
                    for lit in node.enum_literals
                    if lit[0] == b and len(lit) > 1
                }
                if any(lit[0] == b and len(lit) == 1 for lit in node.enum_literals):
                    out.update(self._finish_value_raw(stack))
                return out
            if b == ord("-"):
                return {(stack, ("num", node.integer, 1))}
            if b == ord("0"):
                return {(stack, ("num", node.integer, 2))}
            if b in _NZ_DIGIT_BYTES:
                return {(stack, ("num", node.integer, 3))}
            return set()
        if isinstance(node, _StringNode):
            if b != ord('"'):
                return set()
            if node.enum_values is not None:
                return {(stack, ("str", ("enum", node.enum_values), 0, 0, 0, ""))}
            return {(stack, ("str", ("val", node.min_len, node.max_len), 0, 0, 0, None))}
        if isinstance(node, _ArrayNode):
            if b != ord("["):
                return set()
            return {(stack, ("ws_arr_first", node_id))}
        if isinstance(node, _ObjectNode):
            if b != ord("{"):
                return set()
            return {(stack, ("ws_obj_first", node_id))}
        return set()

    def _step_str_byte(self, stack: tuple[Any, ...], leaf: tuple[Any, ...], b: int) -> set[Any]:
        _, mode, count, utf8_st, esc_st, buf = leaf
        mkind = mode[0]

        def restricted_next_chars() -> set[str] | None:
            if mkind == "enum":
                return {s[len(buf)] for s in mode[1] if len(s) > len(buf)}
            if mkind == "key":
                obj: _ObjectNode = self.nodes[mode[1]]
                if obj.additional is False:
                    seen = mode[2]
                    return {
                        k[len(buf)]
                        for k in obj.prop_map
                        if k not in seen and len(k) > len(buf) and k.startswith(buf)
                    }
            return None

        def char_utf16_first_hex(ch: str) -> str:
            cp = ord(ch)
            if cp < 0x10000:
                return f"{cp:04x}"
            return f"{0xD800 + ((cp - 0x10000) >> 10):04x}"

        def emit_char(ch: str, new_count: int) -> set[Any]:
            if mkind == "val":
                max_l = mode[2]
                if max_l is not None and new_count > max_l:
                    return set()
                return {(stack, ("str", mode, new_count, 0, 0, None))}
            new_buf = buf + ch
            if mkind == "enum":
                kept = tuple(s for s in mode[1] if s.startswith(new_buf))
                if not kept:
                    return set()
                return {(stack, ("str", ("enum", kept), new_count, 0, 0, new_buf))}
            obj: _ObjectNode = self.nodes[mode[1]]
            if obj.additional is False:
                seen = mode[2]
                if not any(k not in seen and k.startswith(new_buf) for k in obj.prop_map):
                    return set()
            return {(stack, ("str", mode, new_count, 0, 0, new_buf))}

        def can_start_char() -> bool:
            if mkind == "val":
                return mode[2] is None or count < mode[2]
            rc = restricted_next_chars()
            return True if rc is None else bool(rc)

        if utf8_st != 0:
            rem, lo, hi, acc = utf8_st
            if not (lo <= b <= hi):
                return set()
            new_acc = acc + bytes((b,))
            rc = restricted_next_chars()
            if rc is not None and not any(ch.encode("utf-8").startswith(new_acc) for ch in rc):
                return set()
            if rem == 1:
                ch = new_acc.decode("utf-8")
                return emit_char(ch, count + 1)
            return {(stack, ("str", mode, count, (rem - 1, 0x80, 0xBF, new_acc), 0, buf))}

        if esc_st != 0:
            if esc_st == 1:
                if b in _SIMPLE_ESC_BYTES:
                    ch = {
                        ord('"'): '"', ord("\\"): "\\", ord("/"): "/",
                        ord("b"): "\b", ord("f"): "\f", ord("n"): "\n",
                        ord("r"): "\r", ord("t"): "\t",
                    }[b]
                    return emit_char(ch, count + 1)
                if b == ord("u"):
                    return {(stack, ("str", mode, count, 0, ("u", "", None), buf))}
                return set()
            ekind = esc_st[0]
            if ekind == "u":
                if b not in _HEX_BYTES:
                    return set()
                hx = esc_st[1] + chr(b)
                hx_low = hx.lower()
                hi_surr = esc_st[2]
                rc = restricted_next_chars()
                if len(hx) < 4:
                    if rc is not None:
                        if hi_surr is None:
                            if not any(char_utf16_first_hex(ch).startswith(hx_low) for ch in rc):
                                return set()
                        else:
                            if not any(
                                ord(ch) >= 0x10000
                                and (0xD800 + ((ord(ch) - 0x10000) >> 10)) == hi_surr
                                and f"{0xDC00 + ((ord(ch) - 0x10000) & 0x3FF):04x}".startswith(hx_low)
                                for ch in rc
                            ):
                                return set()
                    return {(stack, ("str", mode, count, 0, ("u", hx, hi_surr), buf))}
                code = int(hx, 16)
                if hi_surr is None:
                    if 0xD800 <= code <= 0xDBFF:
                        if rc is not None and not any(
                            ord(ch) >= 0x10000 and (0xD800 + ((ord(ch) - 0x10000) >> 10)) == code
                            for ch in rc
                        ):
                            return set()
                        return {(stack, ("str", mode, count, 0, ("hi_bs", code), buf))}
                    if 0xDC00 <= code <= 0xDFFF:
                        return set()
                    return emit_char(chr(code), count + 1)
                if not (0xDC00 <= code <= 0xDFFF):
                    return set()
                cp = 0x10000 + ((hi_surr - 0xD800) << 10) + (code - 0xDC00)
                return emit_char(chr(cp), count + 1)
            if ekind == "hi_bs":
                return {(stack, ("str", mode, count, 0, ("hi_u", esc_st[1]), buf))} if b == ord("\\") else set()
            if ekind == "hi_u":
                return {(stack, ("str", mode, count, 0, ("u", "", esc_st[1]), buf))} if b == ord("u") else set()
            return set()

        if b == ord('"'):
            if mkind == "val":
                if count < mode[1]:
                    return set()
                return set(self._finish_value_raw(stack))
            if mkind == "enum":
                if buf not in mode[1]:
                    return set()
                return set(self._finish_value_raw(stack))
            obj_id, seen = mode[1], mode[2]
            obj = self.nodes[obj_id]
            if buf in seen:
                return set()
            if buf in obj.prop_map:
                val_id = obj.prop_map[buf]
            elif obj.additional is True:
                val_id = self.schema.any_id
            elif isinstance(obj.additional, int) and not isinstance(obj.additional, bool):
                val_id = obj.additional
            else:
                return set()
            return {(stack, ("ws_colon", obj_id, seen | {buf}, val_id))}

        if b < 0x20:
            return set()

        if not can_start_char():
            return set()

        if b == ord("\\"):
            return {(stack, ("str", mode, count, 0, 1, buf))}
        if b < 0x80:
            return emit_char(chr(b), count + 1)
        lead = _UTF8_LEADS.get(b)
        if lead is None:
            return set()
        rc = restricted_next_chars()
        first_b = bytes((b,))
        if rc is not None and not any(ch.encode("utf-8").startswith(first_b) for ch in rc):
            return set()
        rem, lo, hi = lead
        return {(stack, ("str", mode, count, (rem, lo, hi, first_b), 0, buf))}

    def step_byte(self, states: frozenset[Any], b: int) -> frozenset[Any]:
        nxt: set[Any] = set()
        num_finished_raw: set[Any] = set()

        for stack, leaf in states:
            tag = leaf[0]
            if tag == "str":
                nxt.update(self._step_str_byte(stack, leaf, b))
            elif tag == "ws_val":
                if b in _WS_BYTES:
                    nxt.add((stack, leaf))
                else:
                    nxt.update(self._start_value_byte(stack, leaf[1], b))
            elif tag == "lit":
                target, idx = leaf[1], leaf[2]
                if b == target[idx]:
                    if idx + 1 == len(target):
                        nxt.update(self._finish_value_raw(stack))
                    else:
                        nxt.add((stack, ("lit", target, idx + 1)))
            elif tag == "num":
                integer_only, sub = leaf[1], leaf[2]
                if sub == 1:
                    if b == ord("0"):
                        nxt.add((stack, ("num", integer_only, 2)))
                    elif b in _NZ_DIGIT_BYTES:
                        nxt.add((stack, ("num", integer_only, 3)))
                elif sub == 2:
                    if not integer_only and b == ord("."):
                        nxt.add((stack, ("num", integer_only, 4)))
                    elif not integer_only and b in (ord("e"), ord("E")):
                        nxt.add((stack, ("num", integer_only, 6)))
                    else:
                        num_finished_raw.update(self._finish_value_raw(stack))
                elif sub == 3:
                    if b in _DIGIT_BYTES:
                        nxt.add((stack, ("num", integer_only, 3)))
                    elif not integer_only and b == ord("."):
                        nxt.add((stack, ("num", integer_only, 4)))
                    elif not integer_only and b in (ord("e"), ord("E")):
                        nxt.add((stack, ("num", integer_only, 6)))
                    else:
                        num_finished_raw.update(self._finish_value_raw(stack))
                elif sub == 4:
                    if b in _DIGIT_BYTES:
                        nxt.add((stack, ("num", integer_only, 5)))
                elif sub == 5:
                    if b in _DIGIT_BYTES:
                        nxt.add((stack, ("num", integer_only, 5)))
                    elif b in (ord("e"), ord("E")):
                        nxt.add((stack, ("num", integer_only, 6)))
                    else:
                        num_finished_raw.update(self._finish_value_raw(stack))
                elif sub == 6:
                    if b in (ord("+"), ord("-")):
                        nxt.add((stack, ("num", integer_only, 7)))
                    elif b in _DIGIT_BYTES:
                        nxt.add((stack, ("num", integer_only, 8)))
                elif sub == 7:
                    if b in _DIGIT_BYTES:
                        nxt.add((stack, ("num", integer_only, 8)))
                elif sub == 8:
                    if b in _DIGIT_BYTES:
                        nxt.add((stack, ("num", integer_only, 8)))
                    else:
                        num_finished_raw.update(self._finish_value_raw(stack))
            elif tag == "ws_obj_first":
                obj_id = leaf[1]
                obj: _ObjectNode = self.nodes[obj_id]
                if b in _WS_BYTES:
                    nxt.add((stack, leaf))
                elif b == ord("}"):
                    if not obj.required and obj.min_props == 0:
                        nxt.update(self._finish_value_raw(stack))
                elif b == ord('"'):
                    can_add = (obj.max_props is None or obj.max_props > 0) and (
                        obj.additional is not False or bool(obj.prop_map)
                    )
                    if can_add:
                        nxt.add((stack, ("str", ("key", obj_id, frozenset()), 0, 0, 0, "")))
            elif tag == "ws_obj_next":
                obj_id, seen = leaf[1], leaf[2]
                obj = self.nodes[obj_id]
                if b in _WS_BYTES:
                    nxt.add((stack, leaf))
                elif b == ord("}"):
                    if obj.required.issubset(seen) and len(seen) >= obj.min_props:
                        nxt.update(self._finish_value_raw(stack))
                elif b == ord(","):
                    can_more = (obj.max_props is None or len(seen) < obj.max_props) and (
                        obj.additional is not False or len(seen) < len(obj.prop_map)
                    )
                    if can_more:
                        nxt.add((stack, ("ws_obj_key", obj_id, seen)))
            elif tag == "ws_obj_key":
                obj_id, seen = leaf[1], leaf[2]
                if b in _WS_BYTES:
                    nxt.add((stack, leaf))
                elif b == ord('"'):
                    nxt.add((stack, ("str", ("key", obj_id, seen), 0, 0, 0, "")))
            elif tag == "ws_colon":
                obj_id, seen, val_id = leaf[1], leaf[2], leaf[3]
                if b in _WS_BYTES:
                    nxt.add((stack, leaf))
                elif b == ord(":"):
                    nxt.update(self._expand_value(stack + (("obj", obj_id, seen),), val_id))
            elif tag == "ws_arr_first":
                arr_id = leaf[1]
                arr: _ArrayNode = self.nodes[arr_id]
                if b in _WS_BYTES:
                    nxt.add((stack, leaf))
                elif b == ord("]"):
                    if arr.min_items == 0:
                        nxt.update(self._finish_value_raw(stack))
                elif arr.max_items is None or arr.max_items > 0:
                    expanded = self._expand_value(stack + (("arr", arr_id, 1),), arr.item_id)
                    nxt.update(self.step_byte(expanded, b))
            elif tag == "ws_arr_next":
                arr_id, count = leaf[1], leaf[2]
                arr = self.nodes[arr_id]
                if b in _WS_BYTES:
                    nxt.add((stack, leaf))
                elif b == ord("]"):
                    if count >= arr.min_items:
                        nxt.update(self._finish_value_raw(stack))
                elif b == ord(","):
                    if arr.max_items is None or count < arr.max_items:
                        nxt.update(self._expand_value(stack + (("arr", arr_id, count + 1),), arr.item_id))
            elif tag == "done":
                ws_used = leaf[1]
                if b in _WS_BYTES and ws_used < _MAX_TRAILING_WS:
                    nxt.add((stack, ("done", ws_used + 1)))

        resolved = self._resolve_oneof_exits(nxt)
        if num_finished_raw:
            parent_states = self._resolve_oneof_exits(num_finished_raw)
            if parent_states:
                resolved = resolved | self.step_byte(parent_states, b)
        return resolved

    def step_bytes(self, states: frozenset[Any], data: bytes) -> frozenset[Any]:
        cur = states
        for b in data:
            cur = self.step_byte(cur, b)
            if not cur:
                return cur
        return cur

    def _first_bytes_for_node(self, node_id: int) -> set[int]:
        node = self.nodes[node_id]
        if isinstance(node, _AnyNode):
            return set(_JSON_VALUE_FIRST_BYTES)
        if isinstance(node, _NullNode):
            return {ord("n")}
        if isinstance(node, _BoolNode):
            out = set()
            if True in node.allowed:
                out.add(ord("t"))
            if False in node.allowed:
                out.add(ord("f"))
            return out
        if isinstance(node, _NumberNode):
            if node.enum_literals is not None:
                return {lit[0] for lit in node.enum_literals}
            return {ord("-"), *_DIGIT_BYTES}
        if isinstance(node, _StringNode):
            return {ord('"')}
        if isinstance(node, _ArrayNode):
            return {ord("[")}
        if isinstance(node, _ObjectNode):
            return {ord("{")}
        if isinstance(node, _UnionNode):
            out = set()
            for bid in node.branch_ids:
                out.update(self._first_bytes_for_node(bid))
            return out
        return set()

    def hint_for_candidates(self, states: frozenset[Any]) -> tuple[str, Any]:
        """Classify candidate token pruning strategy for the current NFA state set."""
        if len(states) == 1:
            stack, leaf = next(iter(states))
            if leaf[0] == "str" and leaf[3] == 0 and leaf[4] == 0:
                mode = leaf[1]
                if mode[0] == "val":
                    count = leaf[2]
                    if mode[2] is not None and count >= mode[2]:
                        return ("exact_bytes", frozenset((ord('"'),)))
                    return ("plain_str", (mode[1], mode[2], count))
                if mode[0] == "key":
                    obj: _ObjectNode = self.nodes[mode[1]]
                    if obj.additional is not False:
                        return ("plain_str", (0, None, 0))

        ws_allowed = False
        exact_bytes: set[int] = set()
        non_ws_bytes: set[int] = set()
        for stack, leaf in states:
            tag = leaf[0]
            if tag == "ws_val":
                ws_allowed = True
                non_ws_bytes.update(self._first_bytes_for_node(leaf[1]))
            elif tag == "ws_obj_first":
                ws_allowed = True
                obj = self.nodes[leaf[1]]
                if not obj.required and obj.min_props == 0:
                    non_ws_bytes.add(ord("}"))
                if (obj.max_props is None or obj.max_props > 0) and (
                    obj.additional is not False or bool(obj.prop_map)
                ):
                    non_ws_bytes.add(ord('"'))
            elif tag == "ws_obj_next":
                ws_allowed = True
                obj = self.nodes[leaf[1]]
                seen = leaf[2]
                if obj.required.issubset(seen) and len(seen) >= obj.min_props:
                    non_ws_bytes.add(ord("}"))
                if (obj.max_props is None or len(seen) < obj.max_props) and (
                    obj.additional is not False or len(seen) < len(obj.prop_map)
                ):
                    non_ws_bytes.add(ord(","))
            elif tag == "ws_obj_key":
                ws_allowed = True
                non_ws_bytes.add(ord('"'))
            elif tag == "ws_colon":
                ws_allowed = True
                non_ws_bytes.add(ord(":"))
            elif tag == "ws_arr_first":
                ws_allowed = True
                arr: _ArrayNode = self.nodes[leaf[1]]
                if arr.min_items == 0:
                    non_ws_bytes.add(ord("]"))
                if arr.max_items is None or arr.max_items > 0:
                    non_ws_bytes.update(self._first_bytes_for_node(arr.item_id))
            elif tag == "ws_arr_next":
                ws_allowed = True
                arr = self.nodes[leaf[1]]
                if leaf[2] >= arr.min_items:
                    non_ws_bytes.add(ord("]"))
                if arr.max_items is None or leaf[2] < arr.max_items:
                    non_ws_bytes.add(ord(","))
            elif tag == "done":
                if leaf[1] < _MAX_TRAILING_WS:
                    ws_allowed = True
            elif tag == "lit":
                exact_bytes.add(leaf[1][leaf[2]])
            elif tag == "num":
                integer_only, sub = leaf[1], leaf[2]
                if sub in (1, 4, 7):
                    exact_bytes.update(_DIGIT_BYTES)
                elif sub == 6:
                    exact_bytes.update((*_DIGIT_BYTES, ord("+"), ord("-")))
                else:
                    if sub in (3, 5, 8):
                        exact_bytes.update(_DIGIT_BYTES)
                    if not integer_only and sub in (2, 3):
                        exact_bytes.add(ord("."))
                    if not integer_only and sub in (2, 3, 5):
                        exact_bytes.update((ord("e"), ord("E")))
                    ws_allowed = True
                    parent = self._resolve_oneof_exits(set(self._finish_value_raw(stack)))
                    if parent:
                        pk, pv = self.hint_for_candidates(parent)
                        if pk == "non_ws_bytes":
                            non_ws_bytes.update(pv[1])
                        elif pk == "exact_bytes":
                            exact_bytes.update(pv)
            elif tag == "str":
                _, mode, count, utf8_st, esc_st, buf = leaf
                if utf8_st != 0:
                    exact_bytes.update(range(utf8_st[1], utf8_st[2] + 1))
                elif esc_st == 1:
                    exact_bytes.update((*_SIMPLE_ESC_BYTES, ord("u")))
                elif isinstance(esc_st, tuple) and esc_st[0] == "u":
                    exact_bytes.update(_HEX_BYTES)
                elif isinstance(esc_st, tuple) and esc_st[0] == "hi_bs":
                    exact_bytes.add(ord("\\"))
                elif isinstance(esc_st, tuple) and esc_st[0] == "hi_u":
                    exact_bytes.add(ord("u"))
                elif mode[0] == "enum":
                    if buf in mode[1]:
                        exact_bytes.add(ord('"'))
                    for s in mode[1]:
                        if len(s) > len(buf):
                            exact_bytes.add(s[len(buf)].encode("utf-8")[0])
                            exact_bytes.add(ord("\\"))
                elif mode[0] == "key":
                    obj = self.nodes[mode[1]]
                    if obj.additional is False:
                        seen = mode[2]
                        for k in obj.prop_map:
                            if k not in seen and k.startswith(buf):
                                if len(k) == len(buf):
                                    exact_bytes.add(ord('"'))
                                else:
                                    exact_bytes.add(k[len(buf)].encode("utf-8")[0])
                                    exact_bytes.add(ord("\\"))
                    else:
                        return ("all_text", None)
                else:
                    return ("all_text", None)
            else:
                return ("all_text", None)

        if ws_allowed:
            return ("non_ws_bytes", (True, frozenset(non_ws_bytes | exact_bytes)))
        if exact_bytes or non_ws_bytes:
            return ("exact_bytes", frozenset(exact_bytes | non_ws_bytes))
        return ("exact_bytes", frozenset())


class VocabIndex:
    """One-time static byte-BPE vocabulary index for sub-millisecond token candidate pruning."""

    def __init__(self, pieces: Sequence[bytes]):
        self.pieces: tuple[bytes, ...] = tuple(pieces)
        self.num_text = len(self.pieces)

        by_first: list[list[int]] = [[] for _ in range(256)]
        single_byte: list[int | None] = [None] * 256
        by_prefix2: dict[bytes, list[int]] = {}
        by_first_non_ws: list[list[int]] = [[] for _ in range(256)]
        pure_ws: list[int] = []
        plain_str_by_len: dict[int, list[int]] = {}
        plain_str_all: list[int] = []
        non_plain_str_valid_bytes: list[int] = []
        always_bad_in_str: list[int] = []

        for tid, piece in enumerate(self.pieces):
            if not piece:
                always_bad_in_str.append(tid)
                continue
            by_first[piece[0]].append(tid)
            if len(piece) == 1:
                if single_byte[piece[0]] is None:
                    single_byte[piece[0]] = tid
            else:
                by_prefix2.setdefault(piece[:2], []).append(tid)

            i = 0
            plen = len(piece)
            while i < plen and piece[i] in _WS_BYTES:
                i += 1
            if i == plen:
                pure_ws.append(tid)
            else:
                by_first_non_ws[piece[i]].append(tid)

            has_ctrl = any(b < 0x20 for b in piece)
            if has_ctrl:
                first_q = piece.find(b'"')
                first_ctrl = next(idx for idx, b in enumerate(piece) if b < 0x20)
                if first_q != -1 and first_q < first_ctrl:
                    non_plain_str_valid_bytes.append(tid)
                else:
                    always_bad_in_str.append(tid)
                continue

            if b'"' not in piece and b"\\" not in piece:
                try:
                    decoded = piece.decode("utf-8")
                except UnicodeDecodeError:
                    non_plain_str_valid_bytes.append(tid)
                else:
                    clen = len(decoded)
                    plain_str_by_len.setdefault(clen, []).append(tid)
                    plain_str_all.append(tid)
            else:
                non_plain_str_valid_bytes.append(tid)

        self.by_first_byte: tuple[tuple[int, ...], ...] = tuple(tuple(x) for x in by_first)
        self.single_byte: tuple[int | None, ...] = tuple(single_byte)
        self.by_prefix2: dict[bytes, tuple[int, ...]] = {k: tuple(v) for k, v in by_prefix2.items()}
        self.by_first_non_ws: tuple[tuple[int, ...], ...] = tuple(tuple(x) for x in by_first_non_ws)
        self.pure_ws: tuple[int, ...] = tuple(pure_ws)
        self.plain_str_by_len: dict[int, tuple[int, ...]] = {
            k: tuple(v) for k, v in sorted(plain_str_by_len.items())
        }
        self.max_plain_chars: int = max(self.plain_str_by_len, default=0)
        self.plain_str_all: tuple[int, ...] = tuple(plain_str_all)
        self.plain_str_set: frozenset[int] = frozenset(plain_str_all)
        self.non_plain_str_candidates: tuple[int, ...] = tuple(non_plain_str_valid_bytes)
        self.always_bad_in_str: tuple[int, ...] = tuple(always_bad_in_str)


_VOCAB_CACHE: dict[int, tuple[weakref.ref[Any] | None, VocabIndex]] = {}


def get_vocab_index(tokenizer: Any) -> VocabIndex:
    key = id(tokenizer)
    entry = _VOCAB_CACHE.get(key)
    if entry is not None:
        ref, idx = entry
        if ref is None or ref() is tokenizer:
            if len(tokenizer.pieces) == idx.num_text:
                return idx
    idx = VocabIndex(tokenizer.pieces)
    try:
        ref = weakref.ref(tokenizer, lambda _r, k=key: _VOCAB_CACHE.pop(k, None))
    except TypeError:
        ref = None
    _VOCAB_CACHE[key] = (ref, idx)
    return idx


def _match_tag_bytes(target: bytes, pos: int, piece: bytes) -> int | None:
    end = pos + len(piece)
    if end <= len(target) and target[pos:end] == piece:
        return end
    return None


class XTMLJsonConstraint:
    """Stateful XTML + JSON Schema token constraint for one generation request.

    Phases:
      - "think":       inside <think>...</think>; all text tokens + CLOSE allowed; END/EOS blocked.
      - "close_think": expecting "think" + SEP.
      - "open_resp_0": expecting OPEN.
      - "open_resp_1": expecting "response" + SEP.
      - "json":        inside <response>...</response>; exact JSON Schema NFA active.
      - "close_resp":  after JSON completed & CLOSE seen; expecting "response" + SEP.
      - "close_msg_0": expecting CLOSE (or END/EOS).
      - "close_msg_1": expecting "message" + SEP.
      - "close_end":   expecting END or EOS.
    """

    def __init__(self, vocab: VocabIndex, compiled: CompiledSchema, *, thinking: bool):
        self.vocab = vocab
        self.machine = _JsonMachine(compiled)
        self.phase: str = "think" if thinking else "json"
        self.tag_pos: int = 0
        self.json_states: frozenset[Any] = self.machine.initial_states()
        self._state_cache: dict[tuple[Any, ...], tuple[str, Any]] = {}

    def _next_for_token(self, tok: int, vocab_len: int) -> tuple[str, int, frozenset[Any]] | None:
        phase = self.phase
        if phase == "think":
            if 0 <= tok < self.vocab.num_text:
                return ("think", 0, self.json_states)
            if tok == CLOSE and CLOSE < vocab_len:
                return ("close_think", 0, self.json_states)
            return None

        if phase == "close_think":
            if self.tag_pos == len(b"think") and tok == SEP and SEP < vocab_len:
                return ("open_resp_0", 0, self.json_states)
            if 0 <= tok < self.vocab.num_text:
                np = _match_tag_bytes(b"think", self.tag_pos, self.vocab.pieces[tok])
                if np is not None:
                    return ("close_think", np, self.json_states)
            return None

        if phase == "open_resp_0":
            if tok == OPEN and OPEN < vocab_len:
                return ("open_resp_1", 0, self.json_states)
            return None

        if phase == "open_resp_1":
            if self.tag_pos == len(b"response") and tok == SEP and SEP < vocab_len:
                return ("json", 0, self.json_states)
            if 0 <= tok < self.vocab.num_text:
                np = _match_tag_bytes(b"response", self.tag_pos, self.vocab.pieces[tok])
                if np is not None:
                    return ("open_resp_1", np, self.json_states)
            return None

        if phase == "json":
            if self.machine.is_accepting(self.json_states):
                if tok == CLOSE and CLOSE < vocab_len:
                    return ("close_resp", 0, self.json_states)
                if tok in (END, EOS) and tok < vocab_len:
                    return ("finished", 0, self.json_states)
            if 0 <= tok < self.vocab.num_text:
                piece = self.vocab.pieces[tok]
                if not piece:
                    return None
                nxt = self.machine.step_bytes(self.json_states, piece)
                if nxt:
                    return ("json", 0, nxt)
            return None

        if phase == "close_resp":
            if self.tag_pos == len(b"response") and tok == SEP and SEP < vocab_len:
                return ("close_msg_0", 0, self.json_states)
            if 0 <= tok < self.vocab.num_text:
                np = _match_tag_bytes(b"response", self.tag_pos, self.vocab.pieces[tok])
                if np is not None:
                    return ("close_resp", np, self.json_states)
            return None

        if phase == "close_msg_0":
            if tok == CLOSE and CLOSE < vocab_len:
                return ("close_msg_1", 0, self.json_states)
            if tok in (END, EOS) and tok < vocab_len:
                return ("finished", 0, self.json_states)
            return None

        if phase == "close_msg_1":
            if self.tag_pos == len(b"message") and tok == SEP and SEP < vocab_len:
                return ("close_end", 0, self.json_states)
            if 0 <= tok < self.vocab.num_text:
                np = _match_tag_bytes(b"message", self.tag_pos, self.vocab.pieces[tok])
                if np is not None:
                    return ("close_msg_1", np, self.json_states)
            return None

        if phase == "close_end":
            if tok in (END, EOS) and tok < vocab_len:
                return ("finished", 0, self.json_states)
            return None

        return None

    def accepts(self, tok: int, vocab_len: int) -> bool:
        return self._next_for_token(tok, vocab_len) is not None

    def advance(self, tok: int, vocab_len: int) -> None:
        nxt = self._next_for_token(tok, vocab_len)
        if nxt is None:
            raise RuntimeError(f"token {tok} is invalid for constrained phase={self.phase!r}")
        self.phase, self.tag_pos, self.json_states = nxt

    def allowed_spec(self, vocab_len: int) -> tuple[str, Any]:
        """Return either ('allow', tuple[int, ...]) or ('disallow', frozenset[int])."""
        cache_key = (self.phase, self.tag_pos, self.json_states, vocab_len)
        cached = self._state_cache.get(cache_key)
        if cached is not None:
            return cached

        res = self._compute_allowed_spec(vocab_len)
        if len(self._state_cache) < 256:
            self._state_cache[cache_key] = res
        return res

    def _tag_candidates(self, target: bytes, pos: int, sep_tok: int, vocab_len: int) -> tuple[int, ...]:
        out: list[int] = []
        if pos == len(target):
            if sep_tok < vocab_len:
                out.append(sep_tok)
            return tuple(out)
        for tid in self.vocab.by_first_byte[target[pos]]:
            if tid < vocab_len and _match_tag_bytes(target, pos, self.vocab.pieces[tid]) is not None:
                out.append(tid)
        return tuple(out)

    def _compute_allowed_spec(self, vocab_len: int) -> tuple[str, Any]:
        phase = self.phase
        if phase == "think":
            dis = frozenset(
                tid for tid in range(self.vocab.num_text, vocab_len) if tid != CLOSE
            )
            return ("disallow", dis)
        if phase == "close_think":
            return ("allow", self._tag_candidates(b"think", self.tag_pos, SEP, vocab_len))
        if phase == "open_resp_0":
            return ("allow", (OPEN,) if OPEN < vocab_len else ())
        if phase == "open_resp_1":
            return ("allow", self._tag_candidates(b"response", self.tag_pos, SEP, vocab_len))
        if phase == "close_resp":
            return ("allow", self._tag_candidates(b"response", self.tag_pos, SEP, vocab_len))
        if phase == "close_msg_0":
            return ("allow", tuple(t for t in (CLOSE, END, EOS) if t < vocab_len))
        if phase == "close_msg_1":
            return ("allow", self._tag_candidates(b"message", self.tag_pos, SEP, vocab_len))
        if phase == "close_end":
            return ("allow", tuple(t for t in (END, EOS) if t < vocab_len))
        if phase != "json":
            return ("allow", ())

        special_allowed: list[int] = []
        if self.machine.is_accepting(self.json_states):
            for t in (CLOSE, END, EOS):
                if t < vocab_len:
                    special_allowed.append(t)

        hint_kind, hint_val = self.machine.hint_for_candidates(self.json_states)
        if hint_kind == "plain_str":
            _min_len, max_len, count = hint_val
            rem = None if max_len is None else (max_len - count)
            if rem is None or rem >= self.vocab.max_plain_chars:
                dis_list = list(self.vocab.always_bad_in_str)
                for tid in range(self.vocab.num_text, vocab_len):
                    if tid not in special_allowed:
                        dis_list.append(tid)
                for tid in self.vocab.non_plain_str_candidates:
                    if tid < vocab_len and not self.machine.step_bytes(self.json_states, self.vocab.pieces[tid]):
                        dis_list.append(tid)
                return ("disallow", frozenset(dis_list))
            allowed = list(special_allowed)
            for clen, tids in self.vocab.plain_str_by_len.items():
                if clen <= rem:
                    allowed.extend(t for t in tids if t < vocab_len)
            for tid in self.vocab.non_plain_str_candidates:
                if tid < vocab_len and self.machine.step_bytes(self.json_states, self.vocab.pieces[tid]):
                    allowed.append(tid)
            return ("allow", tuple(allowed))

        if hint_kind == "non_ws_bytes":
            allow_pure_ws, byte_set = hint_val
            cands: list[int] = []
            if allow_pure_ws:
                cands.extend(self.vocab.pure_ws)
            for b in byte_set:
                cands.extend(self.vocab.by_first_non_ws[b])
            allowed = list(special_allowed)
            for tid in cands:
                if tid < vocab_len and self.machine.step_bytes(self.json_states, self.vocab.pieces[tid]):
                    allowed.append(tid)
            return ("allow", tuple(allowed))

        if hint_kind == "exact_bytes":
            allowed = list(special_allowed)
            for b in hint_val:
                # 2-byte lookahead pruning: check 1-byte token + only 2-byte prefixes whose
                # first byte advances to a state that accepts the second byte!
                s1 = self.machine.step_byte(self.json_states, b)
                if not s1:
                    continue
                sb_tid = self.vocab.single_byte[b]
                if sb_tid is not None and sb_tid < vocab_len:
                    allowed.append(sb_tid)
                h2_kind, h2_val = self.machine.hint_for_candidates(s1)
                if h2_kind == "exact_bytes":
                    next_bs = h2_val
                elif h2_kind == "non_ws_bytes":
                    next_bs = h2_val[1] | _WS_BYTES if h2_val[0] else h2_val[1]
                else:
                    next_bs = None
                if next_bs is not None:
                    for b2 in next_bs:
                        for tid in self.vocab.by_prefix2.get(bytes((b, b2)), ()):
                            if tid < vocab_len and self.machine.step_bytes(s1, self.vocab.pieces[tid][1:]):
                                allowed.append(tid)
                else:
                    for tid in self.vocab.by_first_byte[b]:
                        if tid < vocab_len and tid != sb_tid and self.machine.step_bytes(s1, self.vocab.pieces[tid][1:]):
                            allowed.append(tid)
            return ("allow", tuple(allowed))

        allowed = list(special_allowed)
        for tid in range(min(self.vocab.num_text, vocab_len)):
            piece = self.vocab.pieces[tid]
            if piece and self.machine.step_bytes(self.json_states, piece):
                allowed.append(tid)
        return ("allow", tuple(allowed))

    def choose(
        self,
        logits: Sequence[float],
        sampler: Any,
        *,
        on_dead_end: Callable[[str], Exception] | None = None,
    ) -> int:
        """Select the exact next token under the constraint without modifying non-finite checks."""
        vocab_len = len(logits)
        best_val = max(logits)
        if not math.isfinite(best_val) or (
            not math.isfinite(sum(logits)) and not all(map(math.isfinite, logits))
        ):
            raise FloatingPointError("non-finite target logits")

        # Exact O(1)-check fast path for greedy decoding (~2 us when argmax is already legal!).
        if not sampler.temp:
            best_id = logits.index(best_val)
            if self.accepts(best_id, vocab_len):
                return best_id

        kind, spec = self.allowed_spec(vocab_len)
        if kind == "allow":
            if not spec:
                msg = f"constrained json_schema reached dead end in phase={self.phase!r}"
                raise (on_dead_end(msg) if on_dead_end else RuntimeError(msg))
            if not sampler.temp:
                return max(spec, key=logits.__getitem__)
            ranks = sorted(spec, key=logits.__getitem__, reverse=True)
            if sampler.k:
                ranks = ranks[: sampler.k]
            top_val = logits[ranks[0]]
            values = [math.exp((logits[i] - top_val) / sampler.temp) for i in ranks]
            cutoff = sum(values) * sampler.p
            total = 0.0
            j = 1
            for j, w in enumerate(values, 1):
                total += w
                if total >= cutoff:
                    break
            return sampler.rng.choices(ranks[:j], values[:j])[0]

        dis: frozenset[int] = spec
        if len(dis) >= vocab_len:
            msg = f"constrained json_schema disallowed full vocabulary in phase={self.phase!r}"
            raise (on_dead_end(msg) if on_dead_end else RuntimeError(msg))
        masked = array("f", logits)
        neg_inf = float("-inf")
        for tid in dis:
            if tid < vocab_len:
                masked[tid] = neg_inf
        best_masked = max(masked)
        if not math.isfinite(best_masked):
            msg = f"constrained json_schema found no finite allowed token in phase={self.phase!r}"
            raise (on_dead_end(msg) if on_dead_end else RuntimeError(msg))
        if not sampler.temp:
            return masked.index(best_masked)
        ranks = [i for i in range(vocab_len) if i not in dis]
        ranks.sort(key=masked.__getitem__, reverse=True)
        if sampler.k:
            ranks = ranks[: sampler.k]
        top_val = masked[ranks[0]]
        values = [math.exp((masked[i] - top_val) / sampler.temp) for i in ranks]
        cutoff = sum(values) * sampler.p
        total = 0.0
        j = 1
        for j, w in enumerate(values, 1):
            total += w
            if total >= cutoff:
                break
        return sampler.rng.choices(ranks[:j], values[:j])[0]


_SCHEMA_CACHE: dict[str, CompiledSchema] = {}


def compile_cached_schema(raw_schema: dict[str, Any]) -> CompiledSchema:
    key = json.dumps(raw_schema, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    compiled = _SCHEMA_CACHE.get(key)
    if compiled is None:
        compiled = CompiledSchema(raw_schema)
        if len(_SCHEMA_CACHE) >= 64:
            _SCHEMA_CACHE.clear()
        _SCHEMA_CACHE[key] = compiled
    return compiled


def resolve_constrained_json_flag(request: dict[str, Any]) -> bool:
    """Resolve opt-in constrained JSON flag: per-request chat_template_kwargs overrides env default OFF."""
    kwargs = request.get("chat_template_kwargs") or {}
    if not isinstance(kwargs, dict):
        raise ValueError("chat_template_kwargs must be an object")
    req_flag = kwargs.get("constrained_json")
    if req_flag is not None:
        if not isinstance(req_flag, bool):
            raise ValueError("constrained_json must be a boolean")
        return req_flag
    return os.environ.get("MIRAGE_K31_CONSTRAINED_JSON") == "1"


def build_json_constraint(tokenizer: Any, request: dict[str, Any], prompt: Any) -> XTMLJsonConstraint | None:
    """Build an XTMLJsonConstraint when opt-in constrained_json is active for a json_schema response_format."""
    enabled = resolve_constrained_json_flag(request)
    if not enabled:
        return None
    fmt = request.get("response_format") or {}
    if not isinstance(fmt, dict) or fmt.get("type") != "json_schema":
        return None
    choice = request.get("tool_choice")
    if choice == "required" or isinstance(choice, dict):
        raise ValueError("constrained json_schema cannot be combined with tool_choice=required")
    js = fmt.get("json_schema")
    if not isinstance(js, dict):
        raise ValueError("response_format.json_schema must be an object")
    raw_schema = js.get("schema", js.get("json_schema", js))
    compiled = compile_cached_schema(raw_schema)
    vocab = get_vocab_index(tokenizer)
    return XTMLJsonConstraint(vocab, compiled, thinking=bool(prompt.thinking))
