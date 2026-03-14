from __future__ import annotations

import json
import logging
import random
import time
from typing import Any, Callable, cast

from litellm import completion
import traceback
from autopareto.tools import SearchBackend, web_search, webfetch


logger = logging.getLogger(__name__)


def _is_rate_limit_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) == 429:
        return True
    message = str(exc).lower()
    return "429" in message or "rate limit" in message


def _is_transient_resolution_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return "temporary failure in name resolution" in message


def _completion_with_backoff(max_attempts: int = 6, **kwargs: Any) -> Any:
    delay_seconds = 1.0
    for attempt in range(1, max_attempts + 1):
        try:
            return completion(**kwargs)
        except Exception as exc:
            is_retryable = _is_rate_limit_error(exc) or _is_transient_resolution_error(
                exc
            )
            if not is_retryable or attempt >= max_attempts:
                raise
            sleep_seconds = delay_seconds + random.uniform(0.0, 0.25)
            if _is_rate_limit_error(exc):
                logger.warning(
                    "Rate limit (429) from LLM provider; retrying in %.2fs (attempt %s/%s)",
                    sleep_seconds,
                    attempt,
                    max_attempts,
                )
            else:
                logger.warning(
                    "Transient DNS resolution failure; retrying in %.2fs (attempt %s/%s)",
                    sleep_seconds,
                    attempt,
                    max_attempts,
                )
            time.sleep(sleep_seconds)
            delay_seconds = min(delay_seconds * 2.0, 30.0)


def _safe_json_loads(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    return {}


class ResearchLLM:
    def __init__(self, model: str, api_base: str, api_key: str | None) -> None:
        self.model = model
        self.api_base = api_base
        self.api_key = api_key
        self.max_tool_rounds = 10
        self.max_webfetch_chars = 15000

    def generate(self, prompt: str) -> str:
        resp: Any = _completion_with_backoff(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            api_base=self.api_base,
            api_key=self.api_key,
        )
        return str(cast(Any, resp).choices[0].message.content or "")

    def generate_with_tools(
        self,
        prompt: str,
        trace: Callable[[str], None] | None = None,
    ) -> str:
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are an agentic ML research assistant. "
                    f"You may use the provided search tools for web research before generating final candidate files when useful. Keep tool usage efficient; the loop is limited to {self.max_tool_rounds} rounds."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        tools: list[dict[str, Any]] = [
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "Search documentation pages and references from the web.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "backend": {
                                "type": "string",
                                "enum": ["bing", "duckduckgo"],
                            },
                            "max_results": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": 10,
                            },
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "webfetch",
                    "description": "Fetch a URL and return markdown content converted from raw HTML.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string"},
                            "timeout_seconds": {
                                "type": "integer",
                                "minimum": 3,
                                "maximum": 60,
                            },
                        },
                        "required": ["url"],
                    },
                },
            },
        ]

        for round_idx in range(1, self.max_tool_rounds + 1):
            if trace:
                trace(f"Research tool round {round_idx}/{self.max_tool_rounds}")
            resp: Any = _completion_with_backoff(
                model=self.model,
                messages=messages,
                tools=tools,
                api_base=self.api_base,
                api_key=self.api_key,
            )
            msg = cast(Any, resp).choices[0].message
            tool_calls = list(getattr(msg, "tool_calls", []) or [])

            if tool_calls:
                if trace:
                    trace(f"Researcher requested {len(tool_calls)} tool call(s)")
                messages.append(
                    {
                        "role": "assistant",
                        "content": str(getattr(msg, "content", "") or ""),
                        "tool_calls": [tc.model_dump() for tc in tool_calls],
                    }
                )
                for tool_call in tool_calls:
                    name = str(tool_call.function.name)
                    args = _safe_json_loads(str(tool_call.function.arguments or "{}"))
                    if trace:
                        trace(f"Calling tool {name} with args={args}")
                    try:
                        result_text = self._run_tool(name, args)
                        if trace:
                            trace(f"Tool {name} completed")
                    except Exception as exc:
                        error_text = f"Tool {name} failed: {exc}"
                        if trace:
                            trace(error_text)
                        print(f"[tool-error] {error_text}")
                        print(traceback.format_exc())
                        result_text = json.dumps(
                            {
                                "error": error_text,
                                "tool": name,
                                "args": args,
                            },
                            ensure_ascii=True,
                        )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(tool_call.id),
                            "name": name,
                            "content": result_text,
                        }
                    )
                continue

            content = str(getattr(msg, "content", "") or "")
            return content

        raise RuntimeError(
            "Research LLM exceeded tool loop rounds without final output"
        )

    def _run_tool(self, name: str, args: dict[str, Any]) -> str:
        if name == "web_search":
            query = str(args.get("query", "")).strip()
            if not query:
                raise ValueError("Missing required argument: query")
            backend_raw = str(args.get("backend", "bing")).strip().lower()
            if backend_raw not in ("bing", "duckduckgo"):
                backend_raw = "bing"
            max_results = int(args.get("max_results", 5))
            max_results = max(1, min(10, max_results))
            results = web_search(
                query=query,
                backend=cast(SearchBackend, backend_raw),
                max_results=max_results,
            )
            return json.dumps([r.model_dump() for r in results], ensure_ascii=True)
        if name == "webfetch":
            url = str(args.get("url", "")).strip()
            if not url:
                raise ValueError("Missing required argument: url")
            timeout_seconds = int(args.get("timeout_seconds", 20))
            timeout_seconds = max(3, min(60, timeout_seconds))
            markdown_text = webfetch(
                url=url,
                timeout_seconds=timeout_seconds,
            )
            truncated = len(markdown_text) > self.max_webfetch_chars
            body = markdown_text[: self.max_webfetch_chars]
            return json.dumps(
                {
                    "markdown": body,
                    "truncated": truncated,
                    "original_chars": len(markdown_text),
                    "returned_chars": len(body),
                },
                ensure_ascii=True,
            )
        raise ValueError(f"Unknown tool: {name}")


class SummarizerLLM:
    def __init__(self, model: str, api_base: str, api_key: str | None) -> None:
        self.model = model
        self.api_base = api_base
        self.api_key = api_key

    def summarize_generation(self, prompt: str) -> str:
        return self.summarize_generation_with_raw(prompt)

    def summarize_generation_with_raw(self, prompt: str) -> str:
        resp: Any = _completion_with_backoff(
            model=self.model,
            messages=[
                {"role": "user", "content": prompt},
            ],
            api_base=self.api_base,
            api_key=self.api_key,
        )
        raw = str(cast(Any, resp).choices[0].message.content or "{}")
        return raw
