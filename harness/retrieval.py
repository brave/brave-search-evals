"""Retrievers: one class per search API preset, each run at that API's documented defaults.

Every request a run can send is in this file, side by side, so the configurations can be compared
line by line. A retriever sends the agent's query plus a fixed preset, never anything a benchmark
chose: result counts, budgets and ranking are each provider's own defaults. The agent sees every
provider through the same tool, the same query string and the same renderer (`format_hits`).

To add one, subclass `Retriever` (`name`, `endpoint`, `key_envs`), implement `request()` (the HTTP
call) and `parse()` (the JSON as `Hit`s), and list it in `REGISTRY`.
"""

from __future__ import annotations

import asyncio
import contextlib
import html
import os
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

# Treated as transient and retried, 409 and 425 included to be safe; any other error status is final.
RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

# Search is rate-limited per key, so calls share one process-wide gate rather than one per task:
# without it a wide run spends its budget on 429s. `--concurrency-search` overrides it.
DEFAULT_CONCURRENCY = 16
# The furthest a shared pacing slot can legitimately be ahead of now; anything later is stale.
MAX_AHEAD_S = 600.0


def valid_utf8(text: str | None) -> str:
    """`text` with lone surrogates replaced by "?": a broken `\\ud83d`-style escape decodes to one, and
    no request or file write accepts it."""
    return (text or "").encode("utf-8", "replace").decode()


@dataclass
class Hit:
    """One search result, in the shape every provider's parser produces."""

    url: str
    title: str
    snippets: list[str] = field(default_factory=list)
    date: str | None = None

    def __post_init__(self) -> None:
        self.url, self.title = valid_utf8(self.url), valid_utf8(self.title)
        self.snippets = [valid_utf8(s) for s in self.snippets]
        self.date = valid_utf8(self.date) or None

    @property
    def text(self) -> str:
        return "\n\n".join(s for s in self.snippets if s)


@dataclass
class Outcome:
    """One search: the query as sent, and its hits or an error."""

    query: str
    hits: list[Hit] = field(default_factory=list)
    error: str | None = None
    latency_s: float = 0.0  # from the call to its result: queueing, pacing and retries included
    attempts: int = 0
    status: int | None = None  # the last attempt's HTTP status; None on a transport error

    @property
    def n_urls(self) -> int:
        return len(self.hits)

    @property
    def chars(self) -> int:
        """Characters of page text delivered: snippets only, since titles and URLs are not page
        text. The agent's thin-result note quotes this number to the model."""
        return sum(len(s) for h in self.hits for s in h.snippets if s)


def format_hits(hits: list[Hit]) -> str:
    """The agent-visible rendering. One renderer for every benchmark and every provider, so a score
    difference is never a formatting difference."""
    if not hits:
        return (
            "(no results — drop the rarest qualifier and re-issue, or search a different "
            "anchor entity from the question)"
        )
    parts = []
    for i, h in enumerate(hits, 1):
        header = f"[{i}] {h.title}".rstrip()
        if h.url:
            header += f" — {h.url}"
        if h.date:
            # Neutral wording: some providers return a publication date, others a last-modified one.
            header += f" (dated {h.date})"
        parts.append(f"{header}\n{h.text}" if h.text else header)
    return "\n\n---\n\n".join(parts)


def retry_after(value: str) -> float:
    """A wait header's first value in seconds, capped so that one header cannot stall a run."""
    try:
        return min(float(value.partition(",")[0] or 0), 60.0)
    except ValueError:  # the HTTP-date form
        return 0.0


def clip(query: str, chars: int, words: int | None = None) -> str:
    """Cut to `chars` (and `words`) at a word boundary, collapsing runs of whitespace."""
    out = query.split()[:words]
    while out and len(" ".join(out)) > chars:
        out.pop()
    return " ".join(out) or query[:chars]  # one over-long word: hard-cut, never sent empty


class Retriever:
    """Shared plumbing: the key, a process-wide gate, and retries on FAILURE only. A query that
    succeeded but returned little is never re-issued, so one tool call is one search result."""

    name: str
    endpoint: str
    key_envs: tuple[str, ...]
    method = "POST"
    # The API's query limit. A longer query is cut before the call and recorded as cut: a 4xx
    # mid-loop costs the search, where a shorter query still returns something.
    max_chars: int | None = None
    max_words: int | None = None
    # The response header that says how long to wait before a retry.
    wait_header = "retry-after"

    def __init__(
        self, *, concurrency: int = DEFAULT_CONCURRENCY, rate: float = 0.0, rate_file: str = ""
    ) -> None:
        self.key = next((v for e in self.key_envs if (v := os.environ.get(e))), "")
        if not self.key:
            raise SystemExit(f"retriever {self.name}: set {' or '.join(self.key_envs)}")
        self.concurrency = concurrency
        self.gate = asyncio.Semaphore(concurrency)
        # Calls started per second (0: unpaced). A slot cap bounds calls in flight, not their rate, and
        # an agent's turn can fire several searches at once: a burst past the API's limit is a 429.
        self.rate = rate
        self.next_start = 0.0
        # Shared by every process pacing the same key: one budget, first come first served, so a task
        # firing hundreds of searches is not starved by a fixed per-run slice.
        self.rate_file = rate_file
        if rate_file:
            try:
                import fcntl  # noqa: F401  (the shared file is locked with it: absent on Windows)

                open(rate_file, "a").close()  # created now, so a bad path fails before any search
            except (OSError, ImportError) as e:
                raise SystemExit(f"--search-rate-file: {e}") from None
        self.dump: Callable[[dict], None] | None = None  # under `--trace`, takes every raw response
        # One timeout for every API; a slower call is retried, then returned as an error.
        self.http = httpx.AsyncClient(timeout=60.0)
        self.n_calls = self.n_retried = 0

    def request(self, query: str) -> dict[str, Any]:
        """`httpx.request` keyword arguments other than method, URL and the key."""
        raise NotImplementedError

    def auth(self) -> dict[str, str]:
        """The key's header, kept out of `request()` so that `provenance()` never records it."""
        return {"Authorization": f"Bearer {self.key}"}

    def parse(self, data: dict) -> list[Hit]:
        """The response JSON as hits."""
        raise NotImplementedError

    def provenance(self) -> dict[str, Any]:
        """The endpoint and the request with a placeholder query, so a reader can reissue it."""
        return {
            "retriever": self.name,
            "endpoint": self.endpoint,
            "request": self.request("<query>"),
            "concurrency": self.concurrency,
            "rate": self.rate,
            "rate_file": self.rate_file,
        }

    async def pace(self) -> None:
        """Wait for this call's start slot: starts are at least `1 / rate` seconds apart."""
        if not self.rate:
            return
        # The monotonic clock is system-wide, so processes sharing `rate_file` agree on it, and NTP
        # never steps it.
        now = time.monotonic()
        start = max(now, self.next_start)
        if self.rate_file:
            with contextlib.suppress(OSError):  # an unusable file falls back to this process's own pacing
                start = self.shared_slot(now)
        self.next_start = start + 1 / self.rate
        await asyncio.sleep(start - time.monotonic())

    def shared_slot(self, now: float) -> float:
        """Take the next start slot in `rate_file`, under a lock held only to read and write it."""
        import fcntl  # POSIX, and only needed with `rate_file`

        with open(self.rate_file, "r+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                stored = float(f.read() or 0)
            except ValueError:  # unreadable: as if empty
                stored = 0.0
            # A slot far ahead is stale: a reboot resets the clock, a killed run leaves its backlog.
            start = stored if now <= stored <= now + MAX_AHEAD_S else now
            f.seek(0)
            f.truncate()
            f.write(repr(start + 1 / self.rate))
        return start

    async def search(self, query: str) -> Outcome:
        """One search. A transport, HTTP or parse failure comes back as an error outcome the agent
        can react to, not as an exception."""
        # Whitespace collapsed for every API alike; `clip` alone would do it only where there is a limit.
        query = " ".join((query or "").split())
        if not query:
            return Outcome(query, error="empty query")  # not a call; not counted as one
        if self.max_chars:
            query = clip(query, self.max_chars, self.max_words)
        self.n_calls += 1
        t0 = time.monotonic()
        # The slot is held through the backoff, so a rate-limited API sees the run slow down.
        async with self.gate:
            wait = 0.0
            for attempt in range(4):
                if attempt:
                    self.n_retried += 1
                    # Jittered exponential backoff, at least the API's requested wait (capped at 60 s).
                    await asyncio.sleep(max(wait, 2**attempt * (0.5 + random.random())))
                await self.pace()
                out, wait = await self.fetch(query)
                if wait is None:
                    break
        out.latency_s, out.attempts = round(time.monotonic() - t0, 3), attempt + 1
        return out

    def log(self, entry: dict) -> None:
        """An attempt as the API answered it, for the raw dump."""
        if self.dump:
            self.dump({"retriever": self.name, **entry})

    async def fetch(self, query: str) -> tuple[Outcome, float | None]:
        """One attempt: the outcome, and the minimum wait before a retry (None when it is final)."""
        kw = self.request(query)
        kw["headers"] = {"Accept": "application/json", **self.auth(), **kw.get("headers", {})}
        t0 = time.monotonic()
        try:
            r = await self.http.request(self.method, self.endpoint, **kw)
        except httpx.HTTPError as e:  # transport: worth another try
            self.log({"query": query, "latency_s": round(time.monotonic() - t0, 3), "error": repr(e)})
            return Outcome(query, error=f"{type(e).__name__}: {str(e)[:200]}"), 0.0
        self.log(
            {
                "query": query,
                "latency_s": round(time.monotonic() - t0, 3),
                "status": r.status_code,
                "headers": dict(r.headers),
                "body": r.text,
            }
        )
        if not 200 <= r.status_code < 300:  # a 3xx too: redirects are not followed; its body holds no results
            out = Outcome(query, error=f"HTTP {r.status_code}: {r.text[:200]}", status=r.status_code)
            if r.status_code not in RETRY_STATUS:
                return out, None
            return out, retry_after(r.headers.get(self.wait_header, ""))
        # A malformed body is a final error, not an exception: the same request buys the same body.
        try:
            return Outcome(query, self.parse(r.json()), status=r.status_code), None
        except Exception as e:
            error = f"unparseable response: {type(e).__name__}: {str(e)[:200]}"
            return Outcome(query, error=error, status=r.status_code), None

    async def preflight(self) -> None:
        """One real call before the run. A bad key or a plan without this endpoint stops here, rather than
        becoming thousands of failed searches and a run scored on the model's memory."""
        out = await self.search("capital of France")
        # No page text fails too: a 200 in an unexpected shape parses to zero hits, not to an error.
        if out.error or not out.chars:
            raise SystemExit(f"retriever preflight failed ({self.name}): {out.error or 'no page text'}")

    async def aclose(self) -> None:
        await self.http.aclose()


# ── Brave ─────────────────────────────────────────────────────────────────────────────────────


class Brave(Retriever):
    """Brave Search API: both endpoints share the key header, the query limit and the wait header."""

    key_envs = ("BRAVE_SEARCH_API_KEY", "BRAVE_API_KEY")
    method = "GET"
    # The limit both endpoints enforce: a longer query is a 422.
    max_chars, max_words = 600, 75
    # Seconds until each rate-limit window resets, per-second window first: "1, 1419704".
    wait_header = "x-ratelimit-reset"
    # The preset's query parameters.
    params: dict[str, str] = {}

    def auth(self) -> dict[str, str]:
        return {"X-Subscription-Token": self.key}


class BraveContext(Brave):
    """LLM Context: pre-extracted page content. No `count`, `maximum_number_of_urls` or
    `maximum_number_of_tokens_per_url` is sent, so the API chooses how many pages and how much of each."""

    name = "brave"
    endpoint = "https://api.search.brave.com/res/v1/llm/context"

    def request(self, query: str) -> dict[str, Any]:
        return {
            "params": {"q": query, **self.params},
            # No `Api-Version` is sent: the API's default version on the day of the run.
            "headers": {"Accept-Encoding": "gzip"},
        }

    def parse(self, data: dict) -> list[Hit]:
        sources = data.get("sources") or {}
        hits = []
        for item in (data.get("grounding") or {}).get("generic") or []:
            url = item.get("url", "")
            # `age` is one date in four slots: full date, `YYYY-MM-DD`, relative, ISO timestamp.
            # Slot 1 is machine-readable and, unlike slot 3, carries no time of day.
            age = (sources.get(url) or {}).get("age") or []
            hits.append(
                Hit(
                    url=url,
                    title=item.get("title") or item.get("name") or "",
                    snippets=[s for s in item.get("snippets") or [] if s],
                    date=age[1] if len(age) > 1 else (age[0] if age else None),
                )
            )
        return hits


class BraveContextFast(BraveContext):
    """LLM Context with `mode=fast`, the API's lower-latency mode."""

    name = "brave-fast"
    params = {"mode": "fast"}


class BraveWeb(Brave):
    """Web Search: ranked results, one description each. Plans that include extra snippets get them
    by default, so they are turned off explicitly to get the descriptions alone."""

    name = "brave-web"
    endpoint = "https://api.search.brave.com/res/v1/web/search"
    params = {"extra_snippets": "false"}

    def request(self, query: str) -> dict[str, Any]:
        # `text_decorations=false` drops the `<strong>` markers meant for a results page.
        return {
            "params": {"q": query, "text_decorations": "false", **self.params},
            "headers": {"Accept-Encoding": "gzip"},
        }

    def parse(self, data: dict) -> list[Hit]:
        # Web Search HTML-escapes these fields (`&#x27;`, `&quot;`); unescaped so the model reads plain text.
        return [
            Hit(
                url=r.get("url", ""),
                title=html.unescape(r.get("title") or ""),
                snippets=[
                    html.unescape(s) for s in [r.get("description"), *(r.get("extra_snippets") or [])] if s
                ],
                date=r.get("page_age") or r.get("age"),
            )
            for r in (data.get("web") or {}).get("results") or []
        ]


class BraveWebLong(BraveWeb):
    """Web Search with long snippets: the description plus up to five extra excerpts each, lengthened
    by `snippet_mode=Long`."""

    name = "brave-web-long"
    params = {"extra_snippets": "true", "snippet_mode": "Long"}


# ── Exa ───────────────────────────────────────────────────────────────────────────────────────


class Exa(Retriever):
    """`/search` with highlights; `type=auto` is the configuration Exa publishes for its own evaluations."""

    name = "exa"
    endpoint = "https://api.exa.ai/search"
    key_envs = ("EXA_API_KEY",)
    search_type = "auto"

    def auth(self) -> dict[str, str]:
        return {"x-api-key": self.key}

    def request(self, query: str) -> dict[str, Any]:
        return {"json": {"query": query, "type": self.search_type, "contents": {"highlights": True}}}

    def parse(self, data: dict) -> list[Hit]:
        # Highlights are strings; an object form (`{"text": ...}`) is read too.
        return [
            Hit(
                url=r.get("url", ""),
                title=r.get("title") or "",
                snippets=[h if isinstance(h, str) else h.get("text", "") for h in r.get("highlights") or []],
                date=r.get("publishedDate"),
            )
            for r in data.get("results") or []
        ]


class ExaLite(Exa):
    """The same request with `type=lite`."""

    name = "exa-lite"
    search_type = "lite"


# ── Parallel ──────────────────────────────────────────────────────────────────────────────────


class Parallel(Retriever):
    """`/v1/search`. It takes a natural-language `objective` plus keyword `search_queries`; the agent
    writes one query per call for every provider, so that query is sent as both. `mode` is always
    sent, since omitting it means `advanced`."""

    endpoint = "https://api.parallel.ai/v1/search"
    key_envs = ("PARALLEL_API_KEY",)
    # Documented limits: 5,000 characters for the objective, 200 for each keyword query.
    max_chars = 5000
    mode: str

    def auth(self) -> dict[str, str]:
        return {"x-api-key": self.key}

    def request(self, query: str) -> dict[str, Any]:
        return {"json": {"objective": query, "search_queries": [clip(query, 200)], "mode": self.mode}}

    def parse(self, data: dict) -> list[Hit]:
        return [
            Hit(
                url=r.get("url", ""),
                title=r.get("title") or "",
                snippets=[str(e) for e in r.get("excerpts") or [] if e],
                date=r.get("publish_date"),
            )
            for r in data.get("results") or []
        ]


class ParallelTurbo(Parallel):
    name, mode = "parallel-turbo", "turbo"


class ParallelFast(Parallel):
    name, mode = "parallel-fast", "fast"


class ParallelBasic(Parallel):
    name, mode = "parallel-basic", "basic"


class ParallelAdvanced(Parallel):
    name, mode = "parallel-advanced", "advanced"


# ── Tavily ────────────────────────────────────────────────────────────────────────────────────


class Tavily(Retriever):
    """`/search`: ranked results with their content snippet. No generated answer, no raw page."""

    name = "tavily"
    endpoint = "https://api.tavily.com/search"
    key_envs = ("TAVILY_API_KEY",)
    # What the API enforces: a longer query is refused.
    max_chars = 1500
    depth = "basic"

    def request(self, query: str) -> dict[str, Any]:
        return {"json": {"query": query, "search_depth": self.depth}}

    def parse(self, data: dict) -> list[Hit]:
        return [
            Hit(
                url=r.get("url", ""),
                title=r.get("title") or "",
                snippets=[r["content"]] if r.get("content") else [],
                date=r.get("published_date"),  # absent at the defaults, so Tavily hits are undated
            )
            for r in data.get("results") or []
        ]


class TavilyAdvanced(Tavily):
    """`search_depth=advanced`: Tavily's deeper search."""

    name = "tavily-advanced"
    depth = "advanced"


# ── Perplexity ────────────────────────────────────────────────────────────────────────────────


class Perplexity(Retriever):
    """`/search`, the raw retrieval API rather than the Sonar answer engine."""

    name = "perplexity"
    endpoint = "https://api.perplexity.ai/search"
    key_envs = ("PERPLEXITY_API_KEY",)
    search_type: str | None = None

    def request(self, query: str) -> dict[str, Any]:
        body = {"query": query}
        if self.search_type:  # unset: the API's own default
            body["search_type"] = self.search_type
        return {"json": body}

    def parse(self, data: dict) -> list[Hit]:
        return [
            Hit(
                url=r.get("url", ""),
                title=r.get("title") or "",
                snippets=[r["snippet"]] if r.get("snippet") else [],
                date=r.get("date") or r.get("last_updated"),
            )
            for r in data.get("results") or []
        ]


class PerplexityFast(Perplexity):
    """`search_type=fast`: Perplexity's low-latency search."""

    name = "perplexity-fast"
    search_type = "fast"


# ── Keenable ──────────────────────────────────────────────────────────────────────────────────


class Keenable(Retriever):
    """`/v1/search` in its default `pro` mode. The text is `snippet` (`description` is its deprecated
    predecessor); the date is `published_at`, not `acquired_at`, which is when Keenable fetched the page."""

    name = "keenable"
    endpoint = "https://api.keenable.ai/v1/search"
    key_envs = ("KEENABLE_API_KEY",)

    def auth(self) -> dict[str, str]:
        return {"X-API-Key": self.key}

    def request(self, query: str) -> dict[str, Any]:
        return {"json": {"query": query}}

    def parse(self, data: dict) -> list[Hit]:
        return [
            Hit(
                url=r.get("url", ""),
                title=r.get("title") or "",
                snippets=[r["snippet"]] if r.get("snippet") else [],
                date=r.get("published_at"),
            )
            for r in data.get("results") or []
        ]


REGISTRY: dict[str, type[Retriever]] = {
    r.name: r
    for r in (
        BraveContext,
        BraveContextFast,
        BraveWeb,
        BraveWebLong,
        Exa,
        ExaLite,
        ParallelTurbo,
        ParallelFast,
        ParallelBasic,
        ParallelAdvanced,
        Tavily,
        TavilyAdvanced,
        Perplexity,
        PerplexityFast,
        Keenable,
    )
}


def make_retriever(
    name: str, *, concurrency: int = DEFAULT_CONCURRENCY, rate: float = 0.0, rate_file: str = ""
) -> Retriever:
    if not (cls := REGISTRY.get(name)):
        raise SystemExit(f"unknown retriever {name!r}; one of {', '.join(REGISTRY)}")
    return cls(concurrency=concurrency, rate=rate, rate_file=rate_file)
