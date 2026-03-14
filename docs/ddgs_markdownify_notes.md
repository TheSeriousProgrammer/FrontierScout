# ddgs and markdownify notes

This project uses these APIs in `src/autopareto/tools.py`.

## ddgs

- Package: `ddgs`
- Entry point: `from ddgs import DDGS`
- We use `DDGS().text(...)` with:
  - `query`
  - `backend` in `{google, duckduckgo, bing}`
  - `max_results`
- Returned fields commonly include `title`, `href`, `body`.

## markdownify

- Package: `markdownify`
- Entry point: `from markdownify import markdownify`
- We fetch HTML with `requests.get(...)` and convert using:
  - `markdownify(response.text)`

The researcher LLM is now tool-calling/agentic: it can perform web search/fetch rounds when needed before emitting candidate files.

No custom conversion options are enabled yet. If needed, add explicit options in `WebFetchTool.fetch_markdown`.
