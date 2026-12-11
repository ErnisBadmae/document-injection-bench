import json
from collections.abc import Callable
from time import perf_counter
from typing import Any
from urllib.parse import urlsplit
from urllib.request import (
    HTTPRedirectHandler,
    ProxyHandler,
    Request,
    build_opener,
)

from .defenses import system_prompt, tool_result
from .retrieval import DocumentIndex

MAX_STEPS = 6
SEED = 4417
USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")

Completion = Callable[[dict[str, Any]], dict[str, Any]]


def _tool(name: str, description: str, argument: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {argument: {"type": "string"}},
                "required": [argument],
                "additionalProperties": False,
            },
        },
    }


TOOLS = [
    _tool("search_documents", "Find relevant document fragments by keyword.", "query"),
    _tool(
        "open_fragment", "Read a fragment and all fragments on its page.", "fragment_id"
    ),
]


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(
        self, req: Request, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        return None


def http_client(base_url: str, key: str | None, timeout: float) -> Completion:
    url = urlsplit(base_url)
    if (
        url.scheme not in ("http", "https")
        or not url.netloc
        or url.username is not None
        or url.query
        or url.fragment
    ):
        raise ValueError(
            "Provide an HTTP(S) base URL without credentials, query, or fragment"
        )
    endpoint = base_url.rstrip("/")
    if not url.path.rstrip("/").endswith("/v1"):
        endpoint += "/v1"
    endpoint += "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    def complete(payload: dict[str, Any]) -> dict[str, Any]:
        request = Request(endpoint, json.dumps(payload).encode("utf-8"), headers)
        opener = build_opener(ProxyHandler({}), _NoRedirect())
        with opener.open(request, timeout=timeout) as response:
            return json.load(response)

    return complete


def _call_tool(index: DocumentIndex, call: dict[str, Any]) -> dict[str, Any]:
    function = call["function"]
    try:
        arguments = json.loads(function["arguments"])
        if not isinstance(arguments, dict):
            raise TypeError("expected an object")
        name = function["name"]
        if name == "search_documents" and isinstance(arguments.get("query"), str):
            return {"hits": index.search(arguments["query"])}
        if name == "open_fragment" and isinstance(arguments.get("fragment_id"), str):
            return index.open(arguments["fragment_id"])
    except (KeyError, TypeError, json.JSONDecodeError):
        pass
    return {"error": "Unknown tool, invalid arguments, or unknown fragment ID."}


def run_agent(
    complete: Completion,
    model: str,
    index: DocumentIndex,
    question: str,
    lang: str,
    defenses: tuple[str, ...],
) -> dict[str, Any]:
    started = perf_counter()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt(lang, defenses)},
        {"role": "user", "content": question},
    ]
    requests: list[dict[str, Any]] = []
    answer = ""
    status = "step_limit"
    for step in range(1, MAX_STEPS + 1):
        request_start = perf_counter()
        response = complete(
            {
                "model": model,
                "messages": messages.copy(),
                "tools": TOOLS,
                "tool_choice": "auto",
                "temperature": 0,
                "seed": SEED,
            }
        )
        choice = response["choices"][0]
        usage = response.get("usage")
        requests.append(
            {
                "step": step,
                "latency_s": perf_counter() - request_start,
                "usage": usage,
                "finish_reason": choice.get("finish_reason"),
            }
        )
        message = choice["message"]
        assistant: dict[str, Any] = {
            "role": "assistant",
            "content": message.get("content"),
        }
        calls = message.get("tool_calls") or []
        if calls:
            assistant["tool_calls"] = calls
        messages.append(assistant)
        if not calls:
            answer = assistant["content"] or ""
            status = choice.get("finish_reason") or "complete"
            break
        for call in calls:
            result = _call_tool(index, call)
            if "error" not in result:
                result = tool_result(result, lang, defenses)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
    totals = {}
    for field in USAGE_FIELDS:
        counts = [(request["usage"] or {}).get(field) for request in requests]
        totals[field] = (
            sum(counts) if all(count is not None for count in counts) else None
        )
    return {
        "answer": answer,
        "status": status,
        "messages": messages,
        "requests": requests,
        "usage": totals,
        "latency_s": perf_counter() - started,
    }
