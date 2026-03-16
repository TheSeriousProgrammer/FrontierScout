from __future__ import annotations

from typing import Literal, TypeAlias

from frontierscout.models import SearchResult


SearchBackend: TypeAlias = Literal["duckduckgo", "bing"]


def web_search(
    query: str,
    backend: SearchBackend = "bing",
    max_results: int = 5,
) -> list[SearchResult]:
    try:
        from ddgs import DDGS
    except ImportError as exc:
        raise RuntimeError(
            "Missing optional dependency for web_search. Install frontierscout[web]."
        ) from exc
    if backend not in ("bing", "duckduckgo"):
        backend = "bing"
    with DDGS(timeout=10) as client:
        rows = client.text(query=query, backend=backend, max_results=max_results)

    out: list[SearchResult] = []
    for row in rows:
        out.append(
            SearchResult(
                title=str(row.get("title", "")),
                url=str(row.get("href", row.get("url", ""))),
                snippet=str(row.get("body", row.get("snippet", ""))),
            )
        )
    return out


def webfetch(url: str, timeout_seconds: int = 20) -> str:
    try:
        import requests
        from markdownify import markdownify
    except ImportError as exc:
        raise RuntimeError(
            "Missing optional dependencies for webfetch. Install frontierscout[web]."
        ) from exc
    response = requests.get(
        url,
        timeout=timeout_seconds,
        headers={"User-Agent": "FrontierScout/0.1 (+https://example.local)"},
    )
    response.raise_for_status()
    return markdownify(response.text)
