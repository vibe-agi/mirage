# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
# Modified by the Mirage authors, 2026-11-18. Derived from SGLang v0.5.23 (https://github.com/sgl-project/sglang,
# commit 297e54fd105e974cdf401e5b4d20253a22c16f90, the commit the red-snow-sglang:v0.5.23-gb10-f07b6da image was
# built from), python/sglang/srt/: entrypoints/openai/protocol.py, function_call/utils.py, function_call/core_types.py,
# function_call/base_format_detector.py, function_call/glm47_moe_detector.py, function_call/function_call_parser.py
# and parser/reasoning_parser.py. Changes: reduced to the classes and functions below, merged into one module; see the
# module docstring and third_party/sglang/README.md (the record, the upstream files' SHA-256 and the license).
"""SGLang's glm45 reasoning parser, glm47 tool-call parser and Tool model, as glm_front.py uses them (roadmap #6:
the GLM front without sglang). Everything below the imports is a verbatim copy of the upstream class or function
(cut by its AST line range, never retyped), except:

  1. only what the front reaches is kept: FunctionCallParser(tools, "glm47") with has_tool_call / parse_non_stream /
     parse_stream_chunk / parse_stream_end, ReasoningParser(model_type="glm45", stream_reasoning, force_reasoning)
     with parse_non_stream / parse_stream_chunk / parse_stream_end, and Tool / Function; dropped: the structural-tag
     and grammar-constraint members (xgrammar), the other detectors, BaseFormatDetector's JSON-format defaults
     (detect_and_parse, parse_streaming_increment, _ends_with_partial_token: the glm47 detector overrides or never
     reaches them) and the tokenizer helpers of the reasoning detectors;
  2. FunctionCallParser.__init__ and ReasoningParser.__init__ keep the branches the front's arguments take
     (tokenizer None, tool_choice None, no request, no prefix): the same detector, constructed the same way;
     FunctionCallParser.parse_non_stream drops its response-template branch (never taken by the glm47 detector);
  3. envs.SGLANG_FORWARD_UNKNOWN_TOOLS.get() is the constant FORWARD_UNKNOWN_TOOLS = False, sglang's default
     (EnvBool(False); neither the image nor glm_service.sh sets it); envs.SGLANG_TOOL_STRICT_LEVEL (read only for the
     dropped structural tags) is gone;
  4. reasoning_parser.py's StreamingParseResult is ReasoningParseResult here (core_types.py has a class of that name).

parser_parity.py checks all of it: `ast` compares every class and function with the upstream file (the whitelist is
exactly 1-4), `run` / `compare` drive this module and sglang itself through the front's call sequence on a corpus of
model outputs (stream splits at every boundary) and require identical results."""
from __future__ import annotations

import ast
import json
import logging
import re
import threading
import warnings
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Type

from pydantic import BaseModel, Field, model_serializer, model_validator

logger = logging.getLogger(__name__)

# sglang.srt.environ: SGLANG_FORWARD_UNKNOWN_TOOLS = EnvBool(False), unset in the GLM containers
FORWARD_UNKNOWN_TOOLS = False


# ---------------------------------------- entrypoints/openai/protocol.py

class Function(BaseModel):
    """Function descriptions."""

    description: Optional[str] = Field(default=None, examples=[None])
    name: str
    parameters: Optional[object] = None
    strict: Optional[bool] = None
    defer_loading: Optional[bool] = None
    key_order: List[str] = Field(default_factory=list, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def _capture_key_order(cls, data):
        if isinstance(data, dict):
            data = dict(data)
            data["key_order"] = list(data.keys())
        return data

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        # Chat templates render the tool schema as given; do not inject fields
        # the client left out or reorder the ones it sent.
        data = handler(self)
        if self.defer_loading is None:
            data.pop("defer_loading", None)
        if self.strict is None:
            data.pop("strict", None)
        order = self.key_order
        if order:
            rest = [k for k in data if k not in order]
            data = {k: data[k] for k in order + rest if k in data}
        return data


class Tool(BaseModel):
    """Function wrapper."""

    type: str = Field(default="function", examples=["function"])
    function: Function
    defer_loading: Optional[bool] = None

    @model_validator(mode="after")
    def _propagate_defer_loading(self) -> Tool:
        if self.defer_loading is not None and self.function.defer_loading is None:
            self.function.defer_loading = self.defer_loading
        return self


# ---------------------------------------- function_call/utils.py

# ``warnings.catch_warnings`` mutates the *process-global* warning filters and
# is therefore not thread-safe (CPython docs). Tool-call parsing runs on the
# request path and may execute concurrently, so the enter/eval/restore window
# is serialized. These helpers are microsecond-cheap; the lock has no perf impact.
_safe_ast_lock = threading.Lock()


def _run_ast_quiet(fn, *args):
    """Run an ``ast`` function with invalid-escape warnings suppressed.

    CPython parses invalid escapes (e.g. ``"\\d+"``) with the backslash kept
    and only emits a warning, so the parsed value is already correct —
    promoting the warning to an error would drop otherwise-valid tool calls.

    Holds ``_safe_ast_lock`` because ``catch_warnings`` touches global state."""
    with _safe_ast_lock, warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=SyntaxWarning)
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        return fn(*args)


def safe_literal_eval(value: str) -> Any:
    return _run_ast_quiet(ast.literal_eval, value)


# ---------------------------------------- function_call/core_types.py

class ToolCallItem(BaseModel):
    """Simple encapsulation of the parsed ToolCall result for easier usage in streaming contexts."""

    tool_index: int
    name: Optional[str] = None
    parameters: str  # JSON string


class StreamingParseResult(BaseModel):
    """Result of streaming incremental parsing."""

    normal_text: str = ""
    calls: List[ToolCallItem] = []


# ---------------------------------------- function_call/base_format_detector.py

class BaseFormatDetector(ABC):
    """Base class providing two sets of interfaces: one-time and streaming incremental."""

    def __init__(self):
        # Streaming state management
        # Buffer for accumulating incomplete patterns that arrive across multiple streaming chunks
        self._buffer = ""
        # Stores complete tool call info (name and arguments) for each tool being parsed.
        # Used by serving layer for completion handling when streaming ends.
        # Format: [{"name": str, "arguments": dict}, ...]
        self.prev_tool_call_arr: List[Dict] = []
        # Index of currently streaming tool call. Starts at -1 (no active tool),
        # increments as each tool completes. Tracks which tool's arguments are streaming.
        self.current_tool_id: int = -1
        # Flag for whether current tool's name has been sent to client.
        # Tool names sent first with empty parameters, then arguments stream incrementally.
        self.current_tool_name_sent: bool = False
        # Tracks raw JSON string content streamed to client for each tool's arguments.
        # Critical for serving layer to calculate remaining content when streaming ends.
        # Each index corresponds to a tool_id. Example: ['{"location": "San Francisco"', '{"temp": 72']
        self.streamed_args_for_tool: List[str] = []

        # Token configuration (override in subclasses)
        self.bot_token = ""
        self.eot_token = ""
        self.tool_call_separator = ", "

    def _get_tool_indices(self, tools: List[Tool]) -> Dict[str, int]:
        """
        Get a mapping of tool names to their indices in the tools list.

        This utility method creates a dictionary mapping function names to their
        indices in the tools list, which is commonly needed for tool validation
        and ToolCallItem creation.

        Args:
            tools: List of available tools

        Returns:
            Dictionary mapping tool names to their indices
        """
        return {
            tool.function.name: i for i, tool in enumerate(tools) if tool.function.name
        }

    def parse_base_json(self, action: Any, tools: List[Tool]) -> List[ToolCallItem]:
        tool_indices = self._get_tool_indices(tools)
        if not isinstance(action, list):
            action = [action]

        results = []
        for act in action:
            name = act.get("name")
            if not (name and name in tool_indices):
                logger.warning(f"Model attempted to call undefined function: {name}")
                if not FORWARD_UNKNOWN_TOOLS:
                    continue  # Skip unknown tools (default legacy behavior)

            results.append(
                ToolCallItem(
                    tool_index=tool_indices.get(name, -1),
                    name=name,
                    parameters=json.dumps(
                        act.get("parameters") or act.get("arguments", {}),
                        ensure_ascii=False,
                    ),
                )
            )

        return results

    @abstractmethod
    def has_tool_call(self, text: str) -> bool:
        """
        Check if the given text contains function call markers specific to this format.
        """
        raise NotImplementedError()

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        """Called once when the stream ends; flush any buffered state.

        Detectors that hold text back while waiting for a marker that can no
        longer arrive (the stream is over) override this to release it.
        """
        return StreamingParseResult()

    def parses_required_natively(self) -> bool:
        """Return True if ``tool_choice="required"`` must skip grammar
        constraints and parse the model's native output format instead."""
        return False

    @classmethod
    def parses_without_tools(cls) -> bool:
        """Return True if tool-call markup is parsed even when a request
        declares no tools, so a call to an undeclared tool is not left in content."""
        return False

    def get_required_tool_parser(self, tool_choice):
        return None


# ---------------------------------------- function_call/glm47_moe_detector.py

class StreamState(str, Enum):
    """State machine states for XML to JSON streaming conversion."""

    INIT = "INIT"
    BETWEEN = "BETWEEN"
    IN_KEY = "IN_KEY"
    WAITING_VALUE = "WAITING_VALUE"
    IN_VALUE = "IN_VALUE"


_UNSET = object()


def _json_type(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return "integer"
    return {
        type(None): "null",
        bool: "boolean",
        int: "integer",
        float: "number",
        str: "string",
        list: "array",
        dict: "object",
    }[type(value)]


def _json_equal(left: Any, right: Any) -> bool:
    if _json_type(left) != _json_type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _json_equal(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    return left == right


def _matches_discriminators(schema: Any, root: Any, arguments: Dict[str, Any]) -> bool:
    for name, value in arguments.items():
        types = _argument_types(schema, root, name, value=value)
        if types is not None and _json_type(value) not in types:
            return False
    return True


def _argument_types(
    schema: Any,
    root: Any,
    key: Optional[str] = None,
    seen: frozenset[int] = frozenset(),
    arguments: Optional[Dict[str, Any]] = None,
    value: Any = _UNSET,
) -> Optional[set[str]]:
    """Keep every possible type until the argument value disambiguates a union."""
    if not isinstance(schema, dict) or id(schema) in seen:
        return None
    seen = seen | {id(schema)}
    constraints = []
    ref = schema.get("$ref")
    if isinstance(ref, str) and (ref == "#" or ref.startswith("#/")):
        target = root
        try:
            for part in ref[2:].split("/") if ref != "#" else []:
                part = part.replace("~1", "/").replace("~0", "~")
                target = target[int(part)] if isinstance(target, list) else target[part]
            types = _argument_types(target, root, key, seen, arguments, value)
            if types is not None:
                constraints.append(types)
        except (KeyError, IndexError, TypeError, ValueError):
            pass
    if key is not None:
        field = schema.get("properties", {}).get(key)
        types = _argument_types(field, root, seen=seen, value=value)
        if types is not None:
            constraints.append(types)
    else:
        types = schema.get("type")
        if isinstance(types, str):
            constraints.append({types, "integer"} if types == "number" else {types})
        elif isinstance(types, list):
            constraints.append(
                set(types) | ({"integer"} if "number" in types else set())
            )
        values = [schema["const"]] if "const" in schema else schema.get("enum")
        if isinstance(values, list):
            constraints.append(
                {
                    _json_type(allowed)
                    for allowed in values
                    if value is _UNSET or _json_equal(value, allowed)
                }
            )
    for keyword in ("anyOf", "oneOf"):
        if isinstance(schema.get(keyword), list):
            alternatives = [
                _argument_types(branch, root, key, seen, arguments, value)
                for branch in schema[keyword]
                if key is None or _matches_discriminators(branch, root, arguments or {})
            ]
            if alternatives and all(types is not None for types in alternatives):
                constraints.append(set().union(*alternatives))
    if isinstance(schema.get("allOf"), list):
        for branch in schema["allOf"]:
            types = _argument_types(branch, root, key, seen, arguments, value)
            if types is not None:
                constraints.append(types)
    return set.intersection(*constraints) if constraints else None


def _get_argument_types(
    func_name, arg_key, defined_tools, arguments=None, value=_UNSET
):
    for tool in defined_tools:
        if tool.function.name == func_name:
            schema = tool.function.parameters
            return _argument_types(
                schema, schema, arg_key, arguments=arguments, value=value
            )
    return None


def get_argument_type(
    func_name: str,
    arg_key: str,
    defined_tools: List[Tool],
    arguments: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    types = _get_argument_types(func_name, arg_key, defined_tools, arguments)
    if types == {"number", "integer"}:
        return "number"
    return next(iter(types)) if types and len(types) == 1 else None


def _needs_argument_context(schema: Any) -> bool:
    keys, seen = set(), set()
    has_union = False

    def visit(node):
        nonlocal has_union
        if not isinstance(node, dict) or id(node) in seen:
            return
        seen.add(id(node))
        keys.update(node.get("properties", {}))
        ref = node.get("$ref")
        if isinstance(ref, str) and (ref == "#" or ref.startswith("#/")):
            target = schema
            try:
                for part in ref[2:].split("/") if ref != "#" else []:
                    part = part.replace("~1", "/").replace("~0", "~")
                    target = (
                        target[int(part)] if isinstance(target, list) else target[part]
                    )
                visit(target)
            except (KeyError, IndexError, TypeError, ValueError):
                pass
        for keyword in ("anyOf", "oneOf", "allOf"):
            branches = node.get(keyword)
            if isinstance(branches, list):
                has_union |= keyword != "allOf"
                for branch in branches:
                    visit(branch)

    visit(schema)
    for key in keys if has_union else ():
        types = _argument_types(schema, schema, key)
        if types is None or len(types) > 1 and types != {"number", "integer"}:
            return True
    return False


def _convert_to_number(value: str) -> Any:
    """Convert string to appropriate number type (int or float).

    Args:
        value: String value to convert

    Returns:
        Converted number or original string if conversion fails
    """
    try:
        if "." in value or "e" in value.lower():
            return float(value)
        else:
            return int(value)
    except (ValueError, AttributeError):
        return value


def _convert_to_integer(value: str) -> Any:
    try:
        return int(value)
    except (ValueError, AttributeError):
        return value


def _coerce_numeric_string(value: Any, arg_type: Optional[str]) -> Any:
    # A quoted value must not become a type its schema forbids: "1.5" may coerce
    # for number but never for integer.
    if isinstance(value, str):
        if arg_type == "integer":
            return _convert_to_integer(value)
        if arg_type == "number":
            return _convert_to_number(value)
    return value


def parse_arguments(
    json_value: str, arg_type: Optional[str] = None
) -> Tuple[Any, bool]:
    """Parse argument value with multiple fallback strategies.

    Args:
        json_value: Raw string value to parse
        arg_type: Expected type hint ('string', 'number', 'object', etc.)

    Returns:
        Tuple of (parsed_value, is_valid_json)
    """
    # Strategy 1: Direct JSON parsing
    try:
        return _coerce_numeric_string(json.loads(json_value), arg_type), True
    except (json.JSONDecodeError, ValueError):
        pass

    # Strategy 2: Unescape and parse
    try:
        wrapped = json.loads('{"tmp": "' + json_value + '"}')
        return _coerce_numeric_string(json.loads(wrapped["tmp"]), arg_type), True
    except (json.JSONDecodeError, ValueError, KeyError):
        pass

    # Strategy 2.5: string-typed values that are not valid JSON (S1/S2 failed) —
    # strip the wrapping quotes and keep the raw bytes, backslashes included.
    # Avoids ast.literal_eval so invalid escapes neither warn nor get reinterpreted.
    if arg_type == "string":
        if (
            len(json_value) >= 2
            and json_value[0] == json_value[-1]
            and json_value[0] in {'"', "'"}
        ):
            return json_value[1:-1], True
        return json_value, True

    # Strategy 3: ast.literal_eval
    try:
        parsed_value = safe_literal_eval(json_value)
        return parsed_value, True
    except (ValueError, SyntaxError):
        pass

    # Strategy 4: Treat as string
    try:
        quoted_value = json.dumps(str(json_value))
        return json.loads(quoted_value), True
    except (json.JSONDecodeError, ValueError):
        return json_value, False


class Glm47MoeDetector(BaseFormatDetector):
    """
    Detector for GLM-4.7 and GLM-5 models.
    Assumes function call format:
      <tool_call>get_weather<arg_key>city</arg_key><arg_value>北京</arg_value><arg_key>date</arg_key><arg_value>2024-06-27</arg_value></tool_call><tool_call>get_weather<arg_key>city</arg_key><arg_value>上海</arg_value><arg_key>date</arg_key><arg_value>2024-06-27</arg_value></tool_call>
    """

    _STREAMING_PARTIAL_PATTERN = re.compile(
        r"<tool_call>(.*?)(?:(<arg_key.*?))?(?:(</tool_call>)|$)", re.DOTALL
    )

    _TOOL_CALL_END_PATTERN = re.compile(r"</tool_call>|$")

    def __init__(self):
        super().__init__()
        self.use_full_assistant_constraint = False
        self.bot_token = "<tool_call>"
        self.eot_token = "</tool_call>"
        self.func_call_regex = r"<tool_call>.*?</tool_call>"
        self.func_detail_regex = re.compile(
            r"<tool_call>(.*?)(<arg_key>.*?)?</tool_call>", re.DOTALL
        )
        self.func_arg_regex = re.compile(
            r"<arg_key>(.*?)</arg_key>(?:\\n|\s)*<arg_value>(.*?)</arg_value>",
            re.DOTALL,
        )
        self._last_arguments = ""
        self.current_tool_id = -1
        self.current_tool_name_sent = False
        self._streamed_raw_length = 0
        self._tool_call_completed = False  # Track if tool call has been completed
        self._sent_empty_object = (
            False  # Track if empty object has been sent for no-arg functions
        )
        self._open_call: Optional[tuple[str, int]] = None
        self._end_scan_pos = 0
        self._reset_streaming_state()

    def _reset_streaming_state(self) -> None:
        """Reset the streaming state machine for a new tool call."""
        self._stream_state = StreamState.INIT
        self._current_key = ""
        self._current_value = ""
        self._xml_tag_buffer = ""
        self._is_first_param = True
        self._value_started = False
        self._cached_value_type: Optional[str] = (
            None  # Cache the value type for consistency
        )
        self._tool_call_completed = False  # Reset tool call completion status
        self._sent_empty_object = False  # Reset empty object sent status
        self._buffer_arguments = None

    def has_tool_call(self, text: str) -> bool:
        """Check if the text contains a glm-4.5 / glm-4.6 format tool call."""
        return self.bot_token in text

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses tool calls in the provided text.

        :param text: The complete text to parse.
        :param tools: List of available tools.
        :return: ParseResult indicating success or failure, consumed text, leftover text, and parsed calls.
        """
        if self.bot_token not in text:
            return StreamingParseResult(normal_text=text, calls=[])

        # Extract all normal text (before, between, and after tool calls)
        normal_text_parts = []
        last_end = 0

        # Find all tool call matches
        for match in re.finditer(self.func_call_regex, text, re.DOTALL):
            # Add text before this tool call
            if match.start() > last_end:
                normal_text_parts.append(text[last_end : match.start()])
            last_end = match.end()

        # Add any remaining text after the last tool call
        if last_end < len(text):
            normal_text_parts.append(text[last_end:])

        # Combine all normal text parts
        normal_text = "".join(normal_text_parts).strip()

        # Parse tool calls
        match_result_list = re.findall(self.func_call_regex, text, re.DOTALL)
        calls = []
        try:
            for match_result in match_result_list:
                # Get function name
                func_detail = self.func_detail_regex.search(match_result)
                if func_detail is None:
                    continue
                func_name = func_detail.group(1) if func_detail.group(1) else ""
                func_args = func_detail.group(2) if func_detail.group(2) else ""
                arguments = {}
                if func_args:
                    pairs = self.func_arg_regex.findall(func_args)
                    # Parse arguments using shared method
                    arguments = self._parse_argument_pairs(pairs, func_name, tools)

                # construct match_result for parse_base_json
                match_result = {"name": func_name, "parameters": arguments}
                calls.extend(self.parse_base_json(match_result, tools))
            return StreamingParseResult(normal_text=normal_text, calls=calls)
        except Exception as e:
            logger.error(f"Error in detect_and_parse: {e}", exc_info=True)
            # return the normal text if parsing fails
            return StreamingParseResult(normal_text=text)

    def _get_value_type(self, func_name: str, key: str, tools: List[Tool]) -> str:
        return get_argument_type(func_name, key, tools) or "auto"

    def _format_value_complete(self, value: str, value_type: str) -> str:
        """Format a value that completed in one chunk; number/integer/auto never
        reach here (they are parsed at value close instead)."""
        if value_type == "string":
            return json.dumps(value, ensure_ascii=False)
        # object/array/boolean values arrive as JSON already
        return value

    def _process_xml_to_json_streaming(
        self, raw_increment: str, func_name: str, tools: List[Tool]
    ) -> str:
        """Convert XML increment to JSON streaming output using state machine.

        This method processes XML fragments character by character and converts them
        to JSON format incrementally. It maintains state across calls to handle
        partial XML tags and values.

        Args:
            raw_increment: New XML content to process
            func_name: Name of the function being called
            tools: List of available tools for type inference

        Returns:
            JSON string increment to append to the output
        """
        json_output = ""

        for char in raw_increment:
            self._xml_tag_buffer += char

            if self._stream_state in [StreamState.INIT, StreamState.BETWEEN]:
                if self._xml_tag_buffer.endswith("<arg_key>"):
                    self._stream_state = StreamState.IN_KEY
                    self._current_key = ""
                    self._xml_tag_buffer = ""
                    json_output += "{" if self._is_first_param else ", "
                    self._is_first_param = False

            elif self._stream_state == StreamState.IN_KEY:
                if self._xml_tag_buffer.endswith("</arg_key>"):
                    self._current_key = self._xml_tag_buffer[:-10].strip()
                    self._xml_tag_buffer = ""
                    self._stream_state = StreamState.WAITING_VALUE
                    json_output += (
                        json.dumps(self._current_key, ensure_ascii=False) + ": "
                    )

            elif self._stream_state == StreamState.WAITING_VALUE:
                if self._xml_tag_buffer.endswith("<arg_value>"):
                    self._stream_state = StreamState.IN_VALUE
                    self._current_value = ""
                    self._xml_tag_buffer = ""
                    self._value_started = False
                    self._cached_value_type = self._get_value_type(
                        func_name, self._current_key, tools
                    )

            elif self._stream_state == StreamState.IN_VALUE:
                if self._xml_tag_buffer.endswith("</arg_value>"):
                    final_value = self._xml_tag_buffer[:-12]
                    self._current_value += final_value

                    value_type = self._cached_value_type or "string"
                    if value_type in ("auto", "number", "integer"):
                        parsed = self._parse_argument_pairs(
                            [(self._current_key, self._current_value)], func_name, tools
                        )[self._current_key]
                        json_output += json.dumps(parsed, ensure_ascii=False)
                    elif self._value_started:
                        if final_value:
                            if value_type == "string":
                                json_output += json.dumps(
                                    final_value, ensure_ascii=False
                                )[1:-1]
                            else:
                                json_output += final_value
                        if value_type == "string":
                            json_output += '"'
                    else:
                        # Value never started: empty, or completed in one chunk.
                        json_output += self._format_value_complete(
                            self._current_value, value_type
                        )

                    self._xml_tag_buffer = ""
                    self._stream_state = StreamState.BETWEEN
                    self._current_value = ""
                    self._value_started = False
                    self._cached_value_type = None
                else:
                    closing_tag = "</arg_value>"
                    is_potential_closing = len(self._xml_tag_buffer) <= len(
                        closing_tag
                    ) and closing_tag.startswith(self._xml_tag_buffer)

                    if not is_potential_closing:
                        content = self._xml_tag_buffer
                        value_type = self._cached_value_type or "string"

                        if value_type in ("auto", "number", "integer"):
                            self._current_value += content
                            self._xml_tag_buffer = ""
                        elif value_type == "string":
                            if not self._value_started:
                                json_output += '"'
                                self._value_started = True
                            if content:
                                json_output += json.dumps(content, ensure_ascii=False)[
                                    1:-1
                                ]
                                self._current_value += content
                                self._xml_tag_buffer = ""
                        else:
                            # object/array/boolean values stream through verbatim
                            if content:
                                if not self._value_started:
                                    self._value_started = True
                                json_output += content
                                self._current_value += content
                                self._xml_tag_buffer = ""

        return json_output

    def _extract_match_groups(self, match: re.Match) -> tuple[str, str, str]:
        """Extract function name, arguments and end marker from regex match.

        Args:
            match: Regex match object

        Returns:
            (func_name, func_args_raw, is_tool_end)
        """
        func_name = match.group(1).strip()
        func_args_raw = match.group(2).strip() if match.group(2) else ""
        is_tool_end = match.group(3) or ""
        return func_name, func_args_raw, is_tool_end

    def _match_tool_call(self, text: str) -> Optional[tuple[str, str, str, int]]:
        """Same as `_extract_match_groups` plus end() on the streaming pattern.

        Once an open call reaches its args, text only grows at the end, so the
        name and args start stay put and only the new tail needs scanning for
        the closer. Rescanning the whole buffer every chunk is O(n^2) for a
        long arg.
        """
        if self._open_call is None:
            match = self._STREAMING_PARTIAL_PATTERN.search(text)
            if match is None:
                return None
            if match.group(2) is None or match.group(3):
                return *self._extract_match_groups(match), match.end()
            self._open_call = match.group(1).strip(), match.start(2)
            self._end_scan_pos = match.start(2)
        func_name, args_start = self._open_call
        end = self._TOOL_CALL_END_PATTERN.search(text, self._end_scan_pos)
        if end.group():
            self._open_call = None
        else:
            self._end_scan_pos = max(args_start, len(text) - len(self.eot_token) + 1)
        return func_name, text[args_start : end.start()].strip(), end.group(), end.end()

    def _send_tool_name_if_needed(
        self, func_name: str, has_arg_key: bool, is_tool_end: str
    ) -> Optional[ToolCallItem]:
        """Send tool name if needed.

        Args:
            func_name: Function name
            has_arg_key: Whether current text contains <arg_key
            is_tool_end: Whether end marker is encountered

        Returns:
            Tool call item or None
        """
        if self.current_tool_name_sent:
            return None

        # Function name completeness check
        is_func_name_complete = has_arg_key or is_tool_end == self.eot_token

        if not is_func_name_complete:
            return None

        if not func_name:
            logger.warning("Empty function name detected, skipping tool call")
            return None

        # Send tool name
        self.current_tool_name_sent = True
        self._streamed_raw_length = 0
        self._reset_streaming_state()

        # Record tool info
        self.prev_tool_call_arr[self.current_tool_id] = {
            "name": func_name,
            "arguments": {},
        }

        return ToolCallItem(
            tool_index=self.current_tool_id,
            name=func_name,
            parameters="",
        )

    def _process_arguments_streaming(
        self, func_name: str, func_args_raw: str, tools: List[Tool]
    ) -> Optional[ToolCallItem]:
        """Process streaming arguments.

        Args:
            func_name: Function name
            func_args_raw: Raw argument string
            tools: List of available tools

        Returns:
            Tool call item with parameter updates or None
        """
        current_raw_length = len(func_args_raw)

        if self._buffer_arguments is None:
            self._buffer_arguments = any(
                tool.function.name == func_name
                and _needs_argument_context(tool.function.parameters)
                for tool in tools
            )
        if self._buffer_arguments:
            return None

        if current_raw_length <= self._streamed_raw_length:
            return None

        raw_increment = func_args_raw[self._streamed_raw_length :]

        json_increment = self._process_xml_to_json_streaming(
            raw_increment, func_name, tools
        )

        # CRITICAL: Update streamed length BEFORE early return
        # Even if json_increment is empty, the input has been consumed by the state machine
        self._streamed_raw_length = current_raw_length

        if not json_increment:
            return None

        self._last_arguments += json_increment
        self.streamed_args_for_tool[self.current_tool_id] += json_increment

        return ToolCallItem(
            tool_index=self.current_tool_id,
            name=None,
            parameters=json_increment,
        )

    def _finalize_tool_call(
        self,
        func_name: str,
        func_args_raw: str,
        tools: List[Tool],
        match_end_pos: int,
        current_text: str,
    ) -> List[ToolCallItem]:
        """Complete tool call processing.

        Args:
            func_name: Function name
            func_args_raw: Raw argument string
            tools: List of available tools
            match_end_pos: Match end position
            current_text: Current text

        Returns:
            List of tool call items to add
        """
        calls = []

        if self._buffer_arguments:
            arguments = self._parse_argument_pairs(
                self.func_arg_regex.findall(func_args_raw), func_name, tools
            )
            serialized = json.dumps(arguments, ensure_ascii=False)
            calls.append(
                ToolCallItem(
                    tool_index=self.current_tool_id, name=None, parameters=serialized
                )
            )
            self._last_arguments += serialized
            self.streamed_args_for_tool[self.current_tool_id] += serialized
            self._sent_empty_object = True

        # Handle no-arg function or need to close braces
        if self._is_first_param and not self._sent_empty_object:
            calls.append(
                ToolCallItem(
                    tool_index=self.current_tool_id,
                    name=None,
                    parameters="{}",
                )
            )
            self._last_arguments += "{}"
            self.streamed_args_for_tool[self.current_tool_id] += "{}"
            self._sent_empty_object = True
        elif not self._is_first_param and not self._sent_empty_object:
            # The streamed outer `{` is only closed here; a trailing "}" in
            # _last_arguments may belong to a nested object value.
            calls.append(
                ToolCallItem(
                    tool_index=self.current_tool_id,
                    name=None,
                    parameters="}",
                )
            )
            self._last_arguments += "}"
            self.streamed_args_for_tool[self.current_tool_id] += "}"
            self._sent_empty_object = True

        if func_args_raw:
            try:
                pairs = self.func_arg_regex.findall(func_args_raw)
                if pairs:
                    arguments = self._parse_argument_pairs(pairs, func_name, tools)
                    self.prev_tool_call_arr[self.current_tool_id]["arguments"] = (
                        arguments
                    )
            except Exception as e:
                logger.debug(f"Failed to parse arguments: {e}", exc_info=True)

        self._buffer = current_text[match_end_pos:]

        # Reset state for next tool call
        self._tool_call_completed = True
        self.current_tool_id += 1
        self._last_arguments = ""
        self.current_tool_name_sent = False
        self._streamed_raw_length = 0
        self._reset_streaming_state()

        return calls

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        """
        Streaming incremental parsing tool calls for GLM-4.5 and GLM-4.6 format.
        Uses a state machine to convert XML to JSON incrementally for true character-by-character streaming.
        Outputs JSON increments immediately as XML data arrives.
        """
        self._buffer += new_text
        current_text = self._buffer

        # Check if we have a tool call
        has_tool_call = self.bot_token in current_text

        if not has_tool_call:
            # Check if buffer could be the start of a tool call
            # Keep buffer if it could be a partial match of bot_token
            is_potential_start = any(
                self.bot_token.startswith(current_text[-i:])
                for i in range(1, min(len(current_text), len(self.bot_token)) + 1)
            )

            if not is_potential_start:
                # Not a potential tool call, return as normal text
                # Must return the entire buffer (current_text), not just new_text,
                # because buffer may contain previously accumulated characters like '<'
                # that turned out not to be part of a tool call
                output_text = current_text
                self._buffer = ""
                if self.eot_token in output_text:
                    output_text = output_text.replace(self.eot_token, "")
                return StreamingParseResult(normal_text=output_text)
            else:
                # Could be start of tool call, keep buffering
                return StreamingParseResult(normal_text="", calls=[])

        # Extract any text before the first bot_token and return it as normal_text
        normal_text = ""
        first_bot_token_idx = current_text.find(self.bot_token)
        if first_bot_token_idx > 0:
            normal_text = current_text[:first_bot_token_idx]
            current_text = current_text[first_bot_token_idx:]
            # Update buffer to only include from the bot token onwards
            self._buffer = current_text

        if not hasattr(self, "_tool_indices"):
            self._tool_indices = self._get_tool_indices(tools)

        calls: list[ToolCallItem] = []
        try:
            # Try to match a partial or complete tool call
            # Use a single flexible regex pattern that handles all cases
            partial_match = self._match_tool_call(current_text)

            if not partial_match:
                return StreamingParseResult(normal_text=normal_text, calls=[])

            func_name, func_args_raw, is_tool_end, match_end = partial_match

            # Initialize tool call state if needed (keeping existing logic)
            if self.current_tool_id == -1:
                self.current_tool_id = 0
                self.prev_tool_call_arr = []
                self.streamed_args_for_tool = [""]
                self._streamed_raw_length = 0
                self.current_tool_name_sent = False  # Reset for new tool call
                self._reset_streaming_state()
            # Check if this is a continuation of an existing tool call or a new one
            elif not self.current_tool_name_sent:
                # Only increment tool_id if we're truly starting a NEW tool call
                # Don't increment if this is just the first time we're processing
                # a tool call that was received in the buffer
                # The key insight: only increment when we've COMPLETED a previous tool call
                # and now see another bot_token in new_text
                pass  # Remove the problematic auto-increment logic

            # Ensure tracking arrays are large enough (keeping existing logic)
            while len(self.prev_tool_call_arr) <= self.current_tool_id:
                self.prev_tool_call_arr.append({})
            while len(self.streamed_args_for_tool) <= self.current_tool_id:
                self.streamed_args_for_tool.append("")

            # Determine if function name is complete by checking for <arg_key> in the full text
            # This is important for streaming scenarios where args come in later chunks
            has_arg_key = "<arg_key" in current_text

            # Send tool name if needed
            tool_name_item = self._send_tool_name_if_needed(
                func_name, has_arg_key, is_tool_end
            )
            if tool_name_item:
                calls.append(tool_name_item)

            # Process streaming arguments if tool name has been sent
            if self.current_tool_name_sent:
                arg_item = self._process_arguments_streaming(
                    func_name, func_args_raw, tools
                )
                if arg_item:
                    calls.append(arg_item)

                # Finalize tool call if end token is encountered
                if is_tool_end == self.eot_token and not self._tool_call_completed:
                    finalize_calls = self._finalize_tool_call(
                        func_name,
                        func_args_raw,
                        tools,
                        match_end,
                        current_text,
                    )
                    calls.extend(finalize_calls)
                    return StreamingParseResult(normal_text=normal_text, calls=calls)

        except Exception as e:
            logger.error(f"Error in parse_streaming_increment: {e}", exc_info=True)
            return StreamingParseResult(normal_text=current_text)

        return StreamingParseResult(normal_text=normal_text, calls=calls)

    def _parse_argument_pairs(
        self, pairs: List[Tuple[str, str]], func_name: str, tools: List[Tool]
    ) -> Dict[str, Any]:
        """Parse argument key-value pairs with type coercion.

        Args:
            pairs: List of (key, value) tuples from regex matching
            func_name: Name of the function
            tools: List of available tools

        Returns:
            Dictionary of parsed arguments
        """
        arguments = {}
        known_arguments = {}
        # Values with a certain type are resolved first so completed sibling
        # discriminators (e.g. kind=const) can steer root-union branch selection.
        if len(pairs) > 1 and any(
            tool.function.name == func_name
            and _needs_argument_context(tool.function.parameters)
            for tool in tools
        ):
            for key, raw in pairs:
                key = key.strip()
                parsed = self._parse_argument_pairs([(key, raw)], func_name, tools)[key]
                native_types = _get_argument_types(func_name, key, tools, value=raw)
                if (
                    isinstance(parsed, str)
                    or native_types is None
                    or "string" not in native_types
                ):
                    known_arguments[key] = parsed
        for arg_key, arg_value in pairs:
            arg_key = arg_key.strip()
            arg_type = get_argument_type(func_name, arg_key, tools, known_arguments)
            parsed_value, is_good_json = parse_arguments(
                arg_value, arg_type or "string"
            )

            if arg_type == "string":
                if isinstance(parsed_value, str):
                    arguments[arg_key] = parsed_value
                else:
                    arguments[arg_key] = arg_value
            elif arg_type is None:
                # A value whose parsed JSON type is inadmissible stays the raw
                # string when the schema allows a string (e.g. enum ["7", 8]).
                allowed = _get_argument_types(
                    func_name, arg_key, tools, known_arguments, parsed_value
                )
                native = _get_argument_types(
                    func_name, arg_key, tools, known_arguments, arg_value
                )
                if (
                    allowed is not None
                    and _json_type(parsed_value) not in allowed
                    and native is not None
                    and "string" in native
                ):
                    parsed_value = arg_value
                arguments[arg_key] = parsed_value if is_good_json else arg_value
            else:
                arguments[arg_key] = parsed_value if is_good_json else arg_value
            known_arguments[arg_key] = arguments[arg_key]

        return arguments

    def parses_required_natively(self) -> bool:
        return self.use_full_assistant_constraint


# ---------------------------------------- function_call/function_call_parser.py

class FunctionCallParser:
    """
    Parser for function/tool calls in model outputs.

    This class handles both streaming and non-streaming parsing of function calls using a detector.
    In streaming scenarios, each time new_text is received, it calls detector.parse_streaming_increment
    and returns the resulting normal_text and calls to the upper layer (or SSE).
    """

    ToolCallParserEnum: Dict[str, Type[BaseFormatDetector]] = {
        "glm47": Glm47MoeDetector,
    }

    def __init__(
        self,
        tools: List[Tool],
        tool_call_parser: str,
    ):
        self.tools = tools
        detector_class = self.ToolCallParserEnum.get(tool_call_parser)
        if detector_class:
            detector = detector_class()
        else:
            raise ValueError(f"Unsupported tool_call_parser: {tool_call_parser}")

        if isinstance(detector, Glm47MoeDetector):
            detector.use_full_assistant_constraint = not any(
                tool.function.strict for tool in tools
            )
        self._required_tool_parser = detector.get_required_tool_parser(None)
        self.detector = self._required_tool_parser or detector

    def has_tool_call(self, text: str) -> bool:
        """
        Check if the given text contains a tool call in the format supported by this parser.
        This delegates to the detector's implementation.

        Args:
            text: The text to check for tool calls

        Returns:
            True if the text contains a tool call, False otherwise
        """
        if not self.tools and not self.detector.parses_without_tools():
            return False
        return self.detector.has_tool_call(text)

    def parse_non_stream(
        self, full_text: str, *, preserve_incomplete: bool = False
    ) -> Tuple[str, list[ToolCallItem]]:
        """
        One-time parsing of the full text to extract tool calls.

        Args:
            full_text: The complete text to parse
            preserve_incomplete: Keep a call that a response-template parser
                recognized but the text cut off, as streaming does

        Returns:
            A tuple containing:
            - The remaining text after parsing that was not consumed by the detector (can be treated as normal text)
            - A list of tool calls parsed from the text
        """
        if not self.tools and not self.detector.parses_without_tools():
            return full_text, []
        has_tool_call = self.detector.has_tool_call(full_text)
        parsed_result = self.detector.detect_and_parse(full_text, self.tools)
        tool_call_list = parsed_result.calls
        if tool_call_list or has_tool_call:
            return parsed_result.normal_text, tool_call_list
        else:
            return full_text, []

    def parse_stream_chunk(self, chunk_text: str) -> Tuple[str, list[ToolCallItem]]:
        """
        Streaming incremental parsing of chunks of text as they arrive.

        Args:
            chunk_text: The new chunk of text to parse

        Returns:
            A tuple containing:
            - The normal text that should be displayed to the user
            - A list of tool calls parsed from the chunk
        """
        if not self.tools and not self.detector.parses_without_tools():
            return chunk_text, []
        final_normal_text = ""
        final_calls = []

        sp_result = self.detector.parse_streaming_increment(chunk_text, self.tools)
        if sp_result.normal_text:
            final_normal_text = sp_result.normal_text
        if sp_result.calls:
            final_calls.extend(sp_result.calls)
            final_normal_text = sp_result.normal_text

        return final_normal_text, final_calls

    def parse_stream_end(self) -> Tuple[str, list[ToolCallItem]]:
        """Flush detector state once the stream ends.

        Text a detector held back waiting for a marker (which can no longer
        arrive) is released as normal text; see BaseFormatDetector.finish().
        """
        if not self.tools and not self.detector.parses_without_tools():
            return "", []
        sp_result = self.detector.finish(self.tools)
        return sp_result.normal_text, sp_result.calls


# ---------------------------------------- parser/reasoning_parser.py

class ReasoningParseResult:
    """Result of streaming incremental parsing."""

    def __init__(
        self,
        normal_text: Optional[str] = None,
        reasoning_text: Optional[str] = None,
    ):
        self.normal_text = normal_text or ""
        self.reasoning_text = reasoning_text or ""


class BaseReasoningFormatDetector:
    """Base class providing two sets of interfaces: one-time and streaming incremental."""

    def __init__(
        self,
        think_start_token: str,
        think_end_token: str,
        think_excluded_tokens: Optional[List[str]] = None,
        force_reasoning: bool = False,
        stream_reasoning: bool = True,
        tool_start_token: Optional[str] = None,
        continue_final_message: bool = False,
        previous_content: str = "",
        thinks_internally: bool = False,
        reasoning_default: str = "always",
        force_nonempty_content: bool = False,
        tool_start_at_line_start: bool = False,
    ):
        self.think_start_token = think_start_token
        self.think_end_token = think_end_token
        self.think_excluded_tokens = think_excluded_tokens
        self.tool_start_token = tool_start_token
        # Only a tool_start_token that begins a line interrupts reasoning, so
        # the model mentioning the tag mid-sentence does not end the block.
        self.tool_start_at_line_start = tool_start_at_line_start
        self.force_reasoning = force_reasoning
        self._in_reasoning = force_reasoning
        self.stream_reasoning = stream_reasoning
        self.thinks_internally = thinks_internally
        self.reasoning_default = reasoning_default

        self._buffer = ""
        self._streamed_reasoning_tail = ""
        self.stripped_think_start = False
        self.think_start_self_label = ""

        self._force_nonempty_content = force_nonempty_content
        self._accumulated_reasoning = ""

        self.continue_final_message = continue_final_message
        if self.continue_final_message:
            self.previous_content = previous_content
            self.previous_count = len(previous_content)
        else:
            self.previous_content = ""
            self.previous_count = 0

        if self.think_start_token in self.previous_content:
            self._in_reasoning = True
        if self.think_end_token in self.previous_content:
            self._in_reasoning = False

    def _maybe_apply_force_nonempty_content(
        self, ret: ReasoningParseResult
    ) -> ReasoningParseResult:
        if self._force_nonempty_content and not ret.normal_text:
            ret.normal_text, ret.reasoning_text = ret.reasoning_text, ret.normal_text
        return ret

    def _find_tool_start(self, text: str, preceded_by: str = "") -> int:
        """Index of the first tool_start_token that interrupts reasoning, or -1.

        `preceded_by` is the character just before `text`, for a streaming
        buffer whose leading newline was already emitted as reasoning."""
        if not self.tool_start_token:
            return -1
        idx = text.find(self.tool_start_token)
        while idx != -1:
            prev = text[idx - 1] if idx > 0 else preceded_by
            # Nothing precedes the token at the absolute start of generation;
            # that counts as line start too.
            if not self.tool_start_at_line_start or prev in ("", "\n"):
                return idx
            idx = text.find(self.tool_start_token, idx + 1)
        return -1

    def detect_and_parse(self, text: str) -> ReasoningParseResult:
        """
        One-time parsing: Detects and parses reasoning sections in the provided text.
        Returns both reasoning content and normal text separately.
        """
        return self._maybe_apply_force_nonempty_content(
            self._detect_and_parse_impl(text)
        )

    def _detect_and_parse_impl(self, text: str) -> ReasoningParseResult:
        in_reasoning = self._in_reasoning or self.think_start_token in text

        if not in_reasoning:
            return ReasoningParseResult(normal_text=text)

        # The text is considered to be in a reasoning block.
        think_start_text = self.think_start_token + self.think_start_self_label
        processed_text = text
        while processed_text.startswith(think_start_text):
            processed_text = processed_text[len(think_start_text) :]

        if (
            self.think_end_token not in processed_text
            and self.think_end_token not in self.previous_content
        ):
            # Check for tool_start_token interruption
            tool_idx = self._find_tool_start(processed_text) if in_reasoning else -1
            if tool_idx != -1:
                reasoning_text = processed_text[:tool_idx]
                # Preserve tool_start_token in normal text
                normal_text = processed_text[tool_idx:]
                return ReasoningParseResult(
                    normal_text=normal_text, reasoning_text=reasoning_text
                )
            # Assume reasoning was truncated before end token
            return ReasoningParseResult(
                reasoning_text=self._strip_partial_tool_start(processed_text)
            )

        # Extract reasoning content
        if self.think_end_token in processed_text:
            splits = processed_text.split(self.think_end_token, maxsplit=1)
            reasoning_text = splits[0]
            normal_text = splits[1]

            return ReasoningParseResult(
                normal_text=normal_text, reasoning_text=reasoning_text
            )
        else:
            # think_end_token is in self.previous_content for continue_final_message=True case
            return ReasoningParseResult(normal_text=processed_text)

    def parse_streaming_increment(self, new_text: str) -> ReasoningParseResult:
        """
        Streaming incremental parsing for reasoning content.
        Handles partial reasoning tags and content.

        If stream_reasoning is False:
            Accumulates reasoning content until the end tag is found
        If stream_reasoning is True:
            Streams reasoning content as it arrives
        """
        ret = self._parse_streaming_increment_impl(new_text)
        if self._force_nonempty_content:
            if self._in_reasoning:
                self._accumulated_reasoning += ret.reasoning_text
            else:
                self._accumulated_reasoning = ""
        return ret

    def _parse_streaming_increment_impl(self, new_text: str) -> ReasoningParseResult:
        self._buffer += new_text
        current_text = self._buffer

        think_start_text = self.think_start_token + self.think_start_self_label

        # If the current text is a prefix of the think token, keep buffering
        tokens_to_check = [think_start_text, self.think_end_token]
        if self.tool_start_token:
            tokens_to_check.append(self.tool_start_token)
        if any(
            token.startswith(current_text) and token != current_text
            for token in tokens_to_check
        ):
            return ReasoningParseResult()

        # Strip `<think>` token if present
        if not self.stripped_think_start and think_start_text in current_text:
            current_text = current_text.replace(think_start_text, "", 1)
            # Write back, or stream_reasoning=False carries the token into finish().
            self._buffer = current_text
            self.stripped_think_start = True
            self._in_reasoning = True

        # Handle end of reasoning block
        if self._in_reasoning and self.think_end_token in current_text:
            end_idx = current_text.find(self.think_end_token)

            reasoning_text = current_text[:end_idx]

            self._buffer = ""
            self._in_reasoning = False
            normal_text = current_text[end_idx + len(self.think_end_token) :]

            return ReasoningParseResult(
                normal_text=normal_text, reasoning_text=reasoning_text
            )

        # Continue with reasoning content
        if self._in_reasoning:
            # Check for tool_start_token interruption. Streaming cannot see a
            # think_end_token that has not arrived yet; see the chunk_dependent test.
            tool_idx = self._find_tool_start(
                current_text, self._streamed_reasoning_tail
            )
            if tool_idx != -1:
                reasoning_text = current_text[:tool_idx]
                # Preserve tool_start_token in normal text
                normal_text = current_text[tool_idx:]
                self._buffer = ""
                self._in_reasoning = False
                return ReasoningParseResult(
                    normal_text=normal_text, reasoning_text=reasoning_text
                )
            if self.stream_reasoning:
                # Minus any trailing slice that could be a token split across chunks.
                holdback_tokens = [self.think_end_token]
                if self.tool_start_token:
                    holdback_tokens.append(self.tool_start_token)
                if not self.stripped_think_start:
                    # force_reasoning never saw the opening token; it can still split.
                    holdback_tokens.append(think_start_text)
                holdback = max(
                    self._ends_with_partial_token(current_text, token)
                    for token in holdback_tokens
                )
                self._buffer = current_text[len(current_text) - holdback :]
                reasoning_text = current_text[: len(current_text) - holdback]
                if reasoning_text:
                    self._streamed_reasoning_tail = reasoning_text[-1]
                return ReasoningParseResult(reasoning_text=reasoning_text)
            else:
                return ReasoningParseResult()

        # If we're not in a reasoning block return as normal text
        if not self._in_reasoning:
            self._buffer = ""
            return ReasoningParseResult(normal_text=current_text)

        return ReasoningParseResult()

    def _strip_leading_think_start(self, text: str) -> str:
        think_start_text = self.think_start_token + self.think_start_self_label
        if text.startswith(think_start_text):
            return text[len(think_start_text) :]
        return text

    @staticmethod
    def _ends_with_partial_token(buffer: str, token: str) -> int:
        """Length of the longest trailing slice of `buffer` that is a strict prefix
        of `token`. Longest, so a token whose prefix repeats inside itself does not
        get cut short and leak the rest of the marker."""
        for i in range(min(len(buffer), len(token) - 1), 0, -1):
            if token.startswith(buffer[-i:]):
                return i
        return 0

    def _strip_partial_tool_start(self, text: str, preceded_by: str = "") -> str:
        """Drop a trailing partial tool-start token that begins a line: generation
        ended mid-tag, and flushing the fragment as reasoning would surface raw
        markup to the client. `preceded_by` is as in `_find_tool_start`."""
        if not self.tool_start_at_line_start or not text:
            return text
        n = self._ends_with_partial_token(text, self.tool_start_token or "")
        if n == 0:
            return text
        start = len(text) - n
        prev = text[start - 1] if start > 0 else preceded_by
        if prev in ("", "\n"):
            return text[:start]
        return text

    def finish(self) -> ReasoningParseResult:
        """Flush reasoning still buffered when the stream ends before the end token
        (e.g. max_tokens cut it short), instead of dropping it: the whole block under
        stream_reasoning=False, the held-back token suffix under stream_reasoning=True.
        force_nonempty_content emits it as normal_text, else as reasoning_text."""
        if not self._in_reasoning:
            # Same as the reasoning-side flush below: a held-back slice that never
            # became a token is content.
            leftover = self._buffer
            self._buffer = ""
            return ReasoningParseResult(normal_text=leftover)

        # Defensive: subclasses that fill _buffer themselves may not have stripped
        # the opening think token that _parse_streaming_increment_impl removes.
        buffer = self._strip_leading_think_start(self._buffer)
        buffer = self._strip_partial_tool_start(buffer, self._streamed_reasoning_tail)
        self._buffer = ""

        if self._force_nonempty_content:
            normal_text = self._accumulated_reasoning + buffer
            self._accumulated_reasoning = ""
            if normal_text:
                return ReasoningParseResult(normal_text=normal_text)
            return ReasoningParseResult()

        if buffer:
            return ReasoningParseResult(reasoning_text=buffer)

        return ReasoningParseResult()


class Glm45Detector(BaseReasoningFormatDetector):
    """
    Detector for GLM-4.5 models.
    Assumes reasoning format:
      (<think>)*(.*)</think>

    GLM-4.5 uses `<tool_call>` as the tool start token to switch from reasoning mode to normal mode.

    Args:
        stream_reasoning (bool): If False, accumulates reasoning content until the end tag.
            If True, streams reasoning content as it arrives.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        force_nonempty_content: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        reasoning_default: str = "enable_thinking",
    ):
        think_excluded_tokens = [
            "<tool_call>",
            "</tool_call>",
            "<eop>",
            "<|user|>",
            "<|endoftext|>",
        ]
        super().__init__(
            "<think>",
            "</think>",
            think_excluded_tokens=think_excluded_tokens,
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            tool_start_token="<tool_call>",
            thinks_internally=True,
            reasoning_default=reasoning_default,
            force_nonempty_content=force_nonempty_content,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
        )


class ReasoningParser:
    """
    Parser that handles both streaming and non-streaming scenarios for extracting
    reasoning content from model outputs.

    Args:
        model_type (str): Type of model to parse reasoning from
        stream_reasoning (bool): If False, accumulates reasoning content until complete.
            If True, streams reasoning content as it arrives.
        tool_call_parser_active (bool): True when this parser's normal text feeds a
            function-call parser rather than going straight to the client. Passed on
            to detectors that accept it (channel-framed formats keep tool framing
            intact for the downstream detector).
    """

    DetectorMap: Dict[str, Type[BaseReasoningFormatDetector]] = {
        "glm45": Glm45Detector,
    }

    def __init__(
        self,
        model_type: Optional[str] = None,
        stream_reasoning: bool = True,
        force_reasoning: Optional[bool] = None,
    ):
        if not model_type:
            raise ValueError("Model type must be specified")

        detector_class = self.DetectorMap.get(model_type.lower())
        if not detector_class:
            raise ValueError(f"Unsupported model type: {model_type}")

        # Only pass force_reasoning if explicitly set, let detectors use their defaults
        kwargs = {"stream_reasoning": stream_reasoning}
        if force_reasoning is not None:
            kwargs["force_reasoning"] = force_reasoning

        self.detector = detector_class(**kwargs)

    def parse_non_stream(self, full_text: str) -> Tuple[Optional[str], Optional[str]]:
        """Non-streaming call: one-time parsing"""
        ret = self.detector.detect_and_parse(full_text)
        return ret.reasoning_text, ret.normal_text

    def parse_stream_chunk(
        self, chunk_text: str
    ) -> Tuple[Optional[str], Optional[str]]:
        """Streaming call: incremental parsing"""
        ret = self.detector.parse_streaming_increment(chunk_text)
        return ret.reasoning_text, ret.normal_text

    def parse_stream_end(self) -> Tuple[Optional[str], Optional[str]]:
        """Streaming call: flush any detector-specific buffered state once
        the stream ends."""
        ret = self.detector.finish()
        return ret.reasoning_text, ret.normal_text
