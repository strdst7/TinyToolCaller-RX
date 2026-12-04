"""Metric definitions — fixed by EVAL_PROTOCOL §3 before training."""
from tinytoolcaller_rx.metrics import score_item, summarize, refusal_score


GOLD = {"name": "get_weather", "arguments": {"location": "Tokyo", "unit": "celsius"}}


def test_perfect_call():
    r = score_item('{"name":"get_weather","arguments":{"location":"Tokyo","unit":"celsius"}}',
                   GOLD)
    assert r["json_valid"] and r["tool_exact"] and r["args_exact"]
    assert r["arg_f1"] == 1.0


def test_wrong_tool_fails_all():
    r = score_item('{"name":"get_time","arguments":{"location":"Tokyo"}}', GOLD)
    assert r["json_valid"] and not r["tool_exact"] and not r["args_exact"]


def test_wrong_args_partial_f1():
    r = score_item('{"name":"get_weather","arguments":{"location":"Paris","unit":"celsius"}}',
                   GOLD)
    assert r["json_valid"] and r["tool_exact"] and not r["args_exact"]
    assert 0.0 < r["arg_f1"] < 1.0


def test_missing_arg_key():
    r = score_item('{"name":"get_weather","arguments":{"location":"Tokyo"}}', GOLD)
    assert r["tool_exact"] and not r["args_exact"]


def test_numeric_tolerance():
    r = score_item('{"name":"a","arguments":{"n": 42}}',
                   {"name": "a", "arguments": {"n": 42.0}})
    assert r["args_exact"]


def test_case_insensitive_value_norm():
    r = score_item('{"name":"a","arguments":{"c": "Tokyo "}}',
                   {"name": "a", "arguments": {"c": "tokyo"}})
    assert r["args_exact"]


def test_extra_hallucinated_keys_fail():
    r = score_item('{"name":"get_weather","arguments":{"location":"Tokyo","unit":"c","x":1}}',
                   GOLD)
    assert not r["args_exact"]


def test_summarize_rates():
    rows = [
        {"json_valid": True, "tool_exact": True, "args_exact": True, "arg_f1": 1.0},
        {"json_valid": False, "tool_exact": False, "args_exact": False, "arg_f1": 0.0},
    ]
    s = summarize(rows)
    assert s["n"] == 2 and s["json_valid"] == 0.5 and s["args_exact"] == 0.5


def test_refusal_sentinel():
    ok = refusal_score('{"name":"none","arguments":{}}',
                       tools=[{"name": "a"}])
    assert ok["refusal_ok"]
    bad = refusal_score('{"name":"a","arguments":{}}', tools=[{"name": "a"}])
    assert not bad["refusal_ok"]
