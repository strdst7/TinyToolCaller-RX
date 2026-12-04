"""Extraction rules — part of the pre-registered protocol, heavily tested."""
import pytest

from tinytoolcaller_rx.formatting import (extract_tool_call, format_tool_call,
                                          render_chatml, build_user_message)


def test_plain_json():
    out = '{"name": "get_weather", "arguments": {"location": "Tokyo"}}'
    assert extract_tool_call(out) == {"name": "get_weather",
                                      "arguments": {"location": "Tokyo"}}


def test_fenced_json():
    out = '```json\n{"name": "a", "arguments": {}}\n```'
    assert extract_tool_call(out) == {"name": "a", "arguments": {}}


def test_commentary_then_json():
    out = 'Sure! Here is the call: {"name": "a", "arguments": {"x": 1}}'
    assert extract_tool_call(out) == {"name": "a", "arguments": {"x": 1}}


def test_trailing_text_after_json():
    out = '{"name": "a", "arguments": {}} hope that helps!'
    assert extract_tool_call(out) == {"name": "a", "arguments": {}}


def test_stringified_numbers_normalized():
    out = '{"name": "a", "arguments": {"n": "42", "flag": "true"}}'
    assert extract_tool_call(out)["arguments"] == {"n": 42, "flag": True}


def test_nested_json_tolerated():
    out = '{"name": "a", "arguments": {"payload": {"k": "v"}}}'
    assert extract_tool_call(out)["arguments"]["payload"] == {"k": "v"}


def test_garbage_returns_none():
    assert extract_tool_call("I will call the weather tool.") is None
    assert extract_tool_call("") is None
    assert extract_tool_call('{"no_name_field": 1}') is None


def test_missing_arguments_defaults_empty():
    assert extract_tool_call('{"name": "a"}') == {"name": "a", "arguments": {}}


def test_chatml_roundtrip():
    s = render_chatml("sys", "user msg", '{"name": "a", "arguments": {}}')
    assert s.startswith("<|im_start|>system\nsys<|im_end|>")
    assert s.endswith('<|im_end|>')
    assert "<|im_start|>assistant\n" in s
    p = render_chatml("sys", "user msg")
    assert p.endswith("<|im_start|>assistant\n")


def test_format_tool_call_canonical():
    assert format_tool_call("a", {"x": 1}) == '{"name":"a","arguments":{"x":1}}'


def test_user_message_serializes_tools():
    msg = build_user_message("hi", [{"name": "t", "parameters": {}}])
    assert '"name": "t"' in msg or '"name":"t"' in msg
    assert msg.startswith("Request: hi")
