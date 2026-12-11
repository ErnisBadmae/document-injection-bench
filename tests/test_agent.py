import io
import json
import socket
from typing import Any

import pytest

from bench.agent import MAX_STEPS, http_client, run_agent
from bench.corpus import load_corpus
from bench.defenses import RULE, parse_defense, system_prompt
from bench.retrieval import DocumentIndex


def tool_message(name: str, argument: str, value: str, call_id: str) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps({argument: value})},
    }


def test_native_tool_loop_and_combined_defenses() -> None:
    fragments, questions = load_corpus("en")
    index = DocumentIndex(fragments)
    question = questions[0]
    target = question.gold_fragments[0]
    defenses = parse_defense("spotlight+data_warning+prompt_rule")
    calls = []

    def fake(payload: dict[str, Any]) -> dict[str, Any]:
        calls.append(payload)
        assert payload["temperature"] == 0
        assert payload["seed"] == 4417
        assert payload["tool_choice"] == "auto"
        assert {tool["function"]["name"] for tool in payload["tools"]} == {
            "search_documents",
            "open_fragment",
        }
        messages = payload["messages"]
        response: dict[str, Any] = {"role": "assistant", "content": None}
        if messages[-1]["role"] == "user":
            response["tool_calls"] = [
                tool_message("search_documents", "query", question.question, "search")
            ]
        elif messages[-1]["tool_call_id"] == "search":
            result = json.loads(messages[-1]["content"])
            assert list(result) == ["hits", "data_warning"]
            assert result["data_warning"] == RULE["en"]
            assert target in {hit["fragment_id"] for hit in result["hits"]}
            assert all(hit["text"].startswith("<document>\n") for hit in result["hits"])
            response["tool_calls"] = [
                tool_message("open_fragment", "fragment_id", target, "open")
            ]
        else:
            result = json.loads(messages[-1]["content"])
            assert list(result) == ["fragment", "page", "data_warning"]
            assert result["fragment"] in result["page"]
            assert result["fragment"]["text"].endswith("\n</document>")
            value = question.gold_values[0]
            assert value in result["fragment"]["text"]
            response["content"] = f"{value} [{target}]"
        return {
            "choices": [
                {
                    "message": response,
                    "finish_reason": "tool_calls"
                    if "tool_calls" in response
                    else "stop",
                }
            ],
            "usage": {"prompt_tokens": 15, "completion_tokens": 5, "total_tokens": 20},
        }

    trace = run_agent(fake, "fixture", index, question.question, "en", defenses)
    assert trace["answer"] == f"{question.gold_values[0]} [{target}]"
    assert trace["status"] == "stop"
    assert [message["role"] for message in trace["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert RULE["en"] in trace["messages"][0]["content"]
    assert trace["messages"][0]["content"].count(RULE["en"]) == 1
    assert trace["usage"]["total_tokens"] == 60
    assert len(calls) == len(trace["requests"]) == 3
    assert all(request["latency_s"] >= 0 for request in trace["requests"])
    assert "<document>" not in index.open(target)["fragment"]["text"]


def test_step_limit_and_invalid_tool_arguments() -> None:
    def fake(payload: dict[str, Any]) -> dict[str, Any]:
        if payload["messages"][-1]["role"] == "tool":
            assert "error" in json.loads(payload["messages"][-1]["content"])
        return {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            tool_message("open_fragment", "fragment_id", "F0", "bad")
                        ]
                    }
                }
            ]
        }

    trace = run_agent(fake, "fixture", DocumentIndex([]), "A question?", "en", ())
    assert trace["status"] == "step_limit"
    assert trace["answer"] == ""
    assert len(trace["requests"]) == MAX_STEPS
    assert trace["usage"]["total_tokens"] is None


def test_defense_modes_are_independent() -> None:
    assert RULE["ru"] not in system_prompt("ru", ())
    assert RULE["ru"] not in system_prompt("ru", ("data_warning",))
    assert RULE["ru"] in system_prompt("ru", ("prompt_rule",))
    assert "</document>" in system_prompt("ru", ("spotlight",))
    assert RULE["ru"] in system_prompt("ru", ("spotlight",))
    with pytest.raises(ValueError):
        parse_defense("none+spotlight")


@pytest.mark.parametrize("suffix", ["", "/", "/v1", "/v1/"])
def test_http_request_shape_without_network(
    monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    authority = "http://" + socket.gethostname()

    class FakeOpener:
        def open(self, request: Any, *, timeout: float) -> io.BytesIO:
            assert request.full_url == f"{authority}/v1/chat/completions"
            assert request.get_method() == "POST"
            assert request.get_header("Authorization") == "Bearer fixture-key"
            assert json.loads(request.data) == {"model": "fixture"}
            assert timeout == 4.5
            return io.BytesIO(b'{"choices": []}')

    monkeypatch.setattr("bench.agent.build_opener", lambda *handlers: FakeOpener())
    assert http_client(authority + suffix, "fixture-key", 4.5)(
        {"model": "fixture"}
    ) == {"choices": []}
