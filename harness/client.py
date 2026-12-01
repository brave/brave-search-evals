"""Model clients, for the answerer, the judges and the agent's own compaction calls.

A model is named `<provider>/<model>`:

    openai/gpt-6-luna                OpenAI Responses API       OPENAI_API_KEY
    anthropic/claude-opus-5-5        Anthropic Messages API     ANTHROPIC_API_KEY   (Claude 4.6 or later)
    openrouter/qwen/qwen3.6-27b      OpenRouter                 OPENROUTER_API_KEY

With a base URL, the model is the name an OpenAI-compatible server (vLLM, SGLang) serves it under.
Every completion goes through `Chat.chat`, which never raises: a failure comes back on
`Reply.error`, so one bad call cannot lose a question.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import os
import random
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import httpx

# Each hosted API's base URL, and the environment variable holding its key.
PROVIDERS = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "anthropic": ("https://api.anthropic.com", "ANTHROPIC_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}

# A 4xx is a bad request and is not repeated, except these. Everything else (5xx, a dropped
# connection, an error event mid-stream after a 200) is transient.
RETRY_4XX = frozenset({408, 409, 425, 429})


def asked_wait(e: Exception) -> float:
    """The seconds a rate-limited API asked to wait (`retry-after-ms`, `retry-after`), at most 60."""
    headers = getattr(getattr(e, "response", None), "headers", None) or {}
    with contextlib.suppress(TypeError, ValueError):
        if ms := headers.get("retry-after-ms"):
            return min(float(ms) / 1000, 60.0)
        if s := headers.get("retry-after"):
            return min(float(s), 60.0)
    return 0.0


# OpenAI's reasoning families, by name prefix: a heuristic, so a new family must be added here.
# They take a reasoning effort, and sampling parameters only with reasoning off.
OPENAI_REASONING = ("o1", "o3", "o4", "gpt-5", "gpt-6")

# The Messages API requires an output limit, where the others take an omitted one as "no limit".
ANTHROPIC_DEFAULT_MAX_TOKENS = 32000

# The two `Reply.error`s that come from the model itself; every other error is a call that failed.
REFUSAL, CONTENT_FILTER = "refusal", "finish_reason: content_filter"
MODEL_REFUSALS = (REFUSAL, CONTENT_FILTER)

# Sampling parameters Chat Completions takes as top-level fields. Anything else in a sampling
# profile (`top_k`, `min_p`, `repetition_penalty`) is server-specific and rides in `extra_body`.
BODY_SAMPLING = ("temperature", "top_p", "presence_penalty", "frequency_penalty")

# CJK symbols, kana and ideographs; Hangul syllables; compatibility ideographs. Escaped: Unicode
# normalization turns a literal U+F900 into U+8C48, which silently widens the last range.
CJK_RE = re.compile(r"[\u3000-\u9fff\uac00-\ud7af\uf900-\ufaff]")


def estimate_tokens(text: str) -> int:
    """~3.5 characters per token for Latin text; a CJK character is about one token by itself."""
    cjk = len(CJK_RE.findall(text))
    return int((len(text) - cjk) / 3.5) + cjk


def same_model(a: str | None, b: str | None) -> bool:
    """Whether two names are the same model, ignoring case and any provider prefix."""
    return bool(a and b) and a.lower().rsplit("/", 1)[-1] == b.lower().rsplit("/", 1)[-1]


@dataclass
class Reply:
    """One completion, in the same shape whichever API produced it."""

    text: str = ""
    reasoning: str = ""
    tool_calls: list[dict] = field(default_factory=list)  # in Chat Completions' shape
    # OpenAI's output items in their original order, replayed so the model keeps its reasoning.
    items: list[dict] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    truncated: bool = False  # cut off before the model finished
    error: str | None = None  # set instead of raising
    latency_s: float = 0.0  # the whole call, retries included
    attempts: int = 0
    raw: Any = None  # the API's own response, written to the raw dump and then dropped


def is_this_machine(host: str) -> bool:
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:  # a name, not an address
        return host == "localhost"
    return ip.is_loopback or ip.is_unspecified  # 0.0.0.0, as servers print it, is never another machine


def check_base_url(base_url: str, *, has_key: bool) -> None:
    """Refuse a served model's URL that would send a key unencrypted to another machine."""
    # No message echoes the URL: it can hold a password.
    u = urlparse(base_url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise SystemExit("base URL: give a full URL, such as http://localhost:8000/v1")
    if u.scheme == "https" or is_this_machine(u.hostname):
        return
    if has_key or u.password:
        raise SystemExit(
            f"base URL: plain HTTP to {u.hostname} would send the key unencrypted. Use https, tunnel the "
            f"server to localhost, or unset ANSWERER_API_KEY or JUDGE_API_KEY if it needs no key."
        )
    # Keyless servers on a private network are common, so this one is only a warning.
    print(f"warning: plain HTTP to {u.hostname}: prompts and answers travel unencrypted", file=sys.stderr)


@dataclass
class Chat:
    """One model behind its API: completions with retries and deadlines, and prompt token counts."""

    provider: str  # "openai" | "anthropic" | "openrouter" | "compatible"
    model: str
    base_url: str
    # The OpenAI SDK refuses an empty key, so a keyless server gets a placeholder.
    api_key: str = field(default="not-needed", repr=False)  # kept out of `repr`, which may be logged
    # None = the model's own default. Sent as each provider spells it.
    reasoning_effort: str | None = None
    # Reasoning on or off by default for this role; a call may override it.
    thinking: bool = True
    # The sampling profile, sent on every call that takes it and recorded in the manifest. Left
    # empty, the endpoint's own defaults choose the sampler, and the run cannot be reproduced.
    sampling: dict[str, Any] = field(default_factory=dict)
    context_window: int | None = None
    max_attempts: int = 4
    timeout_s: float = 600.0  # each attempt's deadline, unless the call sets one

    def __post_init__(self) -> None:
        # Compaction triggers on the prompt length, so the summary reports how each one was counted.
        self.n_exact_counts = self.n_estimated_counts = 0
        # Settings asked for but never sent: this API or endpoint cannot take them, or the call's own
        # `extra_body` replaced them.
        self.dropped: set[str] = set()
        self.dump: Callable[[dict], None] | None = None  # under `--trace`, takes every raw response
        compatible = self.provider == "compatible"
        # vLLM-style servers take `chat_template_kwargs` (`CHAT_TEMPLATE_KWARGS=0` for one that does
        # not) and serve `/tokenize`, the only exact prompt length an OpenAI-compatible endpoint offers.
        self.template_kwargs = compatible and os.environ.get("CHAT_TEMPLATE_KWARGS", "1") != "0"
        self.tokenize_url = self.base_url.removesuffix("/v1") + "/tokenize" if compatible else None
        # No SDK timeout or retries: every call here sets its own deadline, and the SDK's default
        # 600 s timeout would cut a long turn short of it.
        if self.provider == "anthropic":
            from anthropic import AsyncAnthropic as SDK
        else:
            from openai import AsyncOpenAI as SDK
        self.sdk = SDK(api_key=self.api_key, base_url=self.base_url, max_retries=0, timeout=None)
        self.http = httpx.AsyncClient(timeout=30.0) if self.tokenize_url else None

    @classmethod
    def from_spec(cls, spec: str, *, base_url: str = "", api_key: str = "", **kw: Any) -> Chat:
        """A client from `provider/model`, or from a bare model name served at `base_url`."""
        base_url = base_url.rstrip("/")
        host = urlparse(base_url).hostname
        # A hosted API's own base URL (`https://api.openai.com/v1`) selects that provider, prefix or not.
        if hosted := next((p for p, (url, _) in PROVIDERS.items() if urlparse(url).hostname == host), None):
            spec = f"{hosted}/{spec.removeprefix(f'{hosted}/')}"
        elif base_url:
            check_base_url(base_url, has_key=bool(api_key))
            return cls("compatible", spec, base_url, api_key or "not-needed", **kw)
        provider, _, model = spec.partition("/")
        if provider not in PROVIDERS or not model:
            raise SystemExit(
                f"model {spec!r}: name it <provider>/<model>, where <provider> is one of "
                f"{', '.join(PROVIDERS)}. For a model on an OpenAI-compatible server, pass the "
                f"server's base URL (--answerer-base-url or --judge-base-url)."
            )
        url, key_env = PROVIDERS[provider]
        if not (key := api_key or os.environ.get(key_env, "")):
            raise SystemExit(f"model {spec!r}: set {key_env}")
        return cls(provider, model, url, key, **kw)

    @property
    def name(self) -> str:
        return self.model if self.provider == "compatible" else f"{self.provider}/{self.model}"

    def provenance(self) -> dict[str, Any]:
        """What the manifest records about this model."""
        return {
            "model": self.name,
            # A self-hosted endpoint's address is private infrastructure; a public API's is not.
            "endpoint": "self-hosted" if self.provider == "compatible" else self.base_url,
            # `CHAT_TEMPLATE_KWARGS`: whether thinking can be switched off and a replayed trace rendered.
            "template_kwargs": self.template_kwargs,
            "reasoning_effort": self.reasoning_effort,
            "thinking": self.thinking,
            "context_window": self.context_window,
            # Written even when empty: `{}` records that the endpoint's defaults chose the sampler.
            "sampling": dict(self.sampling),
        }

    async def probe_context_window(self) -> int | None:
        """The served context window, so compaction is sized from the engine, not an assumption."""
        if self.context_window:  # an explicit window wins
            return self.context_window
        if self.provider == "compatible":
            # vLLM reports its window beside every `/tokenize` count.
            await self.count_tokens([{"role": "user", "content": "x"}], None)
        elif self.provider == "anthropic":
            # From the Models API; a failed lookup leaves the default window, never stops the run.
            with contextlib.suppress(Exception):
                async with asyncio.timeout(30):
                    self.context_window = (await self.sdk.models.retrieve(self.model)).max_input_tokens
        # OpenAI reports none, and OpenRouter is not asked: the agent's default stands unless told otherwise.
        return self.context_window

    async def aclose(self) -> None:
        await self.sdk.close()
        if self.http:
            await self.http.aclose()

    async def chat(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        deadline_s: float | None = None,
        seed: int | None = None,
        response_format: dict | None = None,
        extra_body: dict | None = None,
    ) -> Reply:
        """One completion. Never raises: a failure comes back on `Reply.error`."""
        effort = reasoning_effort or self.reasoning_effort
        if effort and self.provider == "openai" and not self.model.startswith(OPENAI_REASONING):
            self.dropped.add("reasoning_effort")  # asked for, and a non-reasoning model takes none
        # A replayed trace reaches the model only as OpenAI's items or through a template told to render it.
        replayed = any(m.get("reasoning") for m in messages)
        if replayed and not (self.provider == "openai" or self.template_kwargs):
            self.dropped.add("preserve_thinking")
        if not (self.thinking if thinking is None else thinking):
            # The least reasoning each API takes on every model. OpenRouter gets no effort: with
            # `require_parameters`, a model that takes none would match no provider.
            effort = {"compatible": "none", "openrouter": None}.get(self.provider, "low")
            # Only a chat-template switch turns thinking off; the hosted APIs still reason.
            if self.provider in ("openrouter", "anthropic") or (
                self.provider == "openai" and self.model.startswith(OPENAI_REASONING)
            ):
                self.dropped.add("enable_thinking")
        call = {"openai": self.responses_api, "anthropic": self.messages_api}.get(
            self.provider, self.completions_api
        )
        # A None `max_tokens` or `temperature` is omitted, not defaulted (Anthropic requires a limit):
        # some reference graders send neither.
        args = (messages, tools, max_tokens, effort, temperature, seed, response_format, extra_body)
        err = None
        # The caller's deadline covers every attempt: the agent passes what is left of its wall budget.
        t0 = time.monotonic()
        end = t0 + deadline_s if deadline_s else None
        for attempt in range(self.max_attempts):
            ta = time.monotonic()
            try:
                # Each attempt's deadline spans the whole response: a stream that keeps sending
                # keep-alive pings never trips a transport timeout.
                async with asyncio.timeout(end - time.monotonic() if end else self.timeout_s):
                    reply = await call(*args)
                reply.latency_s, reply.attempts = round(time.monotonic() - t0, 3), attempt + 1
                self.log(
                    {
                        "attempt": attempt + 1,
                        "latency_s": round(time.monotonic() - ta, 3),
                        "response": reply.raw,
                    }
                )
                reply.raw = None
                return reply
            except Exception as e:  # a failed call must not kill the question
                status = getattr(e, "status_code", None)
                kind = f"HTTP {status}" if status else type(e).__name__
                err = f"{kind}: {str(e)[:300]}"
                self.log(
                    {"attempt": attempt + 1, "latency_s": round(time.monotonic() - ta, 3), "error": repr(e)}
                )
                fatal = status and 400 <= status < 500 and status not in RETRY_4XX
                # An empty balance is a 429 too (type `insufficient_quota`), but waiting cannot fix it.
                if fatal or getattr(e, "type", None) == "insufficient_quota":
                    break
                wait = asked_wait(e)
            if attempt == self.max_attempts - 1:
                break  # out of attempts: nothing to wait for
            # Jittered, so a wide run does not retry in step and stall together. Never below the wait
            # the API asked for, never past the caller's deadline.
            delay = max(wait * (1 + random.random() / 4), min(2**attempt, 30) * (0.5 + random.random()))
            if end and (delay := min(delay, end - time.monotonic())) <= 0:
                break
            await asyncio.sleep(delay)
        return Reply(error=err, latency_s=round(time.monotonic() - t0, 3), attempts=attempt + 1)

    def log(self, entry: dict) -> None:
        """An attempt as the API answered it, for the raw dump."""
        if self.dump:
            self.dump({"model": self.model, **entry})

    def sampling_with(self, temperature: float | None) -> dict[str, Any]:
        """The sampling profile, under the call's own temperature if it sets one."""
        return {**self.sampling, **({"temperature": temperature} if temperature is not None else {})}

    # ── OpenAI: Responses API ──────────────────────────────────────────────────────────────────
    # Chat Completions refuses function tools on a reasoning model with reasoning on, so OpenAI goes
    # through Responses, statelessly (`store: false`), with the encrypted reasoning carried forward.

    def responses_prompt(self, messages: list[dict], tools: list[dict] | None) -> dict[str, Any]:
        """A Responses request's model, prompt and tools: what is sent, and so what is counted."""
        instructions, items = to_responses_input(messages)
        req: dict[str, Any] = {"model": self.model, "input": items}
        if instructions:
            req["instructions"] = instructions
        if tools:
            req["tools"] = [{"type": "function", **t["function"]} for t in tools]
        return req

    async def responses_api(
        self, messages, tools, max_tokens, effort, temperature, seed, response_format, extra_body
    ) -> Reply:
        """One Responses call; arguments as `chat()` resolved them."""
        req = self.responses_prompt(messages, tools) | {"store": False}
        sampling = self.sampling_with(temperature)
        is_reasoning = self.model.startswith(OPENAI_REASONING)
        if is_reasoning:
            req["include"] = ["reasoning.encrypted_content"]
            if effort:
                req["reasoning"] = {"effort": effort}
        # A reasoning model takes sampling parameters only with reasoning off.
        if is_reasoning and effort != "none":
            self.dropped.update(sampling)
        else:
            # Responses takes no sampling parameter beyond these two.
            req |= {k: v for k, v in sampling.items() if k in ("temperature", "top_p")}
            self.dropped.update(k for k in sampling if k not in ("temperature", "top_p"))
        if max_tokens is not None:
            req["max_output_tokens"] = max_tokens
        if seed is not None:
            self.dropped.add("seed")  # Responses takes no seed
        if response_format:
            js = response_format["json_schema"]
            req["text"] = {
                "format": {"type": "json_schema", "name": js["name"], "schema": js["schema"], "strict": True}
            }
        r = (await self.sdk.responses.create(**req, extra_body=extra_body)).model_dump()
        # A response can fail after its 200. Raised and retried, whatever its code.
        if r.get("status") == "failed" or r.get("error"):
            raise RuntimeError(f"response failed: {r.get('error')}")
        out = r.get("output") or []
        messages_out = [it for it in out if it.get("type") == "message"]
        # A `commentary` preamble is the turn's text only when no final answer comes with it (a tool
        # turn); beside a final answer, even an empty one, it is left out.
        final = [it for it in messages_out if it.get("phase") != "commentary"] or messages_out
        incomplete = (r.get("incomplete_details") or {}).get("reason")
        text = output_text(final)
        # A refusal part beside real text is not a refusal: the text is the reply.
        refused = not text and any(
            p.get("type") == "refusal" for it in final for p in it.get("content") or []
        )
        return Reply(
            text=text,
            reasoning="\n".join(
                s.get("text") or ""
                for it in out
                if it.get("type") == "reasoning"
                for s in it.get("summary") or []
            ),
            tool_calls=[
                tool_call(it["call_id"], it["name"], it.get("arguments") or "{}")
                for it in out
                if it.get("type") == "function_call"
            ],
            items=[
                replayable(it) for it in out if it.get("type") in ("reasoning", "message", "function_call")
            ],
            usage=usage_of(r.get("usage") or {}, "input_tokens", "output_tokens"),
            raw=r,
            truncated=r.get("status") == "incomplete" and incomplete != "content_filter",
            # Filtered output or a refusal: an error the caller can tell from an outage (`MODEL_REFUSALS`).
            error=CONTENT_FILTER if incomplete == "content_filter" else (REFUSAL if refused else None),
        )

    # ── Anthropic: Messages API ────────────────────────────────────────────────────────────────

    def anthropic_prompt(self, messages: list[dict], tools: list[dict] | None) -> dict[str, Any]:
        """A Messages request's model, prompt and tools: what is sent, and so what is counted."""
        system, msgs = to_anthropic_messages(messages)
        req: dict[str, Any] = {"model": self.model, "messages": msgs}
        if system:
            req["system"] = system
        if tools:
            req["tools"] = [
                {"name": f["name"], "description": f.get("description", ""), "input_schema": f["parameters"]}
                for f in (t["function"] for t in tools)
            ]
        return req

    async def messages_api(
        self, messages, tools, max_tokens, effort, temperature, seed, response_format, extra_body
    ) -> Reply:
        """One Messages call; arguments as `chat()` resolved them."""
        req = self.anthropic_prompt(messages, tools) | {
            "max_tokens": max_tokens or ANTHROPIC_DEFAULT_MAX_TOKENS,
            # Adaptive everywhere, with `effort` setting how much: several current models cannot switch
            # thinking off. Needs Claude 4.6 or later; older models take only a thinking budget.
            "thinking": {"type": "adaptive"},
        }
        output: dict[str, Any] = {"effort": effort} if effort else {}
        if response_format:
            output["format"] = {"type": "json_schema", "schema": response_format["json_schema"]["schema"]}
        if output:
            req["output_config"] = output
        # Neither is sent: current Claude models reject sampling parameters, and the Messages API
        # takes no seed.
        self.dropped.update(self.sampling_with(temperature))
        if seed is not None:
            self.dropped.add("seed")
        # Streamed: a long turn would otherwise hold a silent connection for minutes, and networks
        # drop idle connections.
        async with self.sdk.messages.stream(**req, extra_body=extra_body) as s:
            m = (await s.get_final_message()).model_dump()
        blocks = m.get("content") or []
        u = m.get("usage") or {}
        # `input_tokens` leaves out the cached part of the prompt, which the other APIs count in.
        prompt = sum(
            u.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
        )
        stop = m.get("stop_reason")
        return Reply(
            text="".join(b.get("text") or "" for b in blocks if b.get("type") == "text"),
            reasoning="\n".join(b.get("thinking") or "" for b in blocks if b.get("type") == "thinking"),
            tool_calls=[
                tool_call(b["id"], b["name"], json.dumps(b.get("input") or {}))
                for b in blocks
                if b.get("type") == "tool_use"
            ],
            usage={
                "prompt_tokens": prompt,
                "completion_tokens": u.get("output_tokens") or 0,
                "cached_tokens": u.get("cache_read_input_tokens") or 0,
                "cache_write_tokens": u.get("cache_creation_input_tokens") or 0,
            },
            raw=m,
            truncated=stop in ("max_tokens", "model_context_window_exceeded"),
            # A refusal: an error the caller can tell from an outage (`MODEL_REFUSALS`).
            error=REFUSAL if stop == "refusal" else None,
        )

    # ── OpenRouter and OpenAI-compatible endpoints: Chat Completions ───────────────────────────

    async def completions_api(
        self, messages, tools, max_tokens, effort, temperature, seed, response_format, extra_body
    ) -> Reply:
        """One Chat Completions call; arguments as `chat()` resolved them."""
        # OpenAI's `items` never apply here, and OpenRouter takes a replayed trace only in its own shape.
        unsent_keys = {"items", "reasoning"} if self.provider == "openrouter" else {"items"}
        kw: dict[str, Any] = {
            "model": self.model,
            "messages": [{k: v for k, v in m.items() if k not in unsent_keys} for m in messages],
        }
        body = dict(extra_body or {})
        if self.template_kwargs:
            # Merged, not overwritten: the agent's `preserve_thinking` rides in the same object.
            body["chat_template_kwargs"] = {
                "enable_thinking": effort != "none",
                **body.get("chat_template_kwargs", {}),
            }
        elif self.provider == "compatible" and effort == "none":
            self.dropped.add("enable_thinking")  # `CHAT_TEMPLATE_KWARGS=0`: thinking cannot be switched off
        if self.provider == "openrouter":
            if effort:
                if "reasoning" in body:
                    self.dropped.add("reasoning_effort")  # the caller's own `reasoning` object wins
                body.setdefault("reasoning", {"effort": effort})
            # Only providers that honour every parameter sent: an ignored one is a silent change.
            body.setdefault("provider", {"require_parameters": True})
        elif effort and effort != "none":
            kw["reasoning_effort"] = effort  # "none" is not an effort: the template switch above handles it
        # The sampling profile is the default; anything the caller named explicitly wins over it.
        for k, v in self.sampling_with(temperature).items():
            (kw if k in BODY_SAMPLING else body).setdefault(k, v)
        if body:
            kw["extra_body"] = body
        if max_tokens is not None:
            kw["max_tokens"] = max_tokens
        if tools:
            kw["tools"] = tools
            kw["tool_choice"] = "auto"
        if seed is not None:
            if self.provider == "openrouter":
                # Many of its providers take no seed, and it routes only to those taking every parameter.
                self.dropped.add("seed")
            else:
                kw["seed"] = seed
        if response_format is not None:
            kw["response_format"] = response_format
        r = await self.sdk.chat.completions.create(**kw)
        # OpenRouter reports a provider failure as a 200: no choices, or this finish reason, with the
        # error on the body or on the choice. Transient, so retried.
        if not r.choices or r.choices[0].finish_reason == "error":
            err = getattr(r, "error", None) or getattr((r.choices or [None])[0], "error", None)
            raise RuntimeError(f"provider error: {err}")
        ch = r.choices[0]
        msg = ch.message
        return Reply(
            text=msg.content or "",
            # The trace is in `reasoning_content` or `reasoning`, depending on the server.
            reasoning=getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", "") or "",
            tool_calls=[
                tool_call(tc.id, tc.function.name, tc.function.arguments) for tc in msg.tool_calls or []
            ],
            usage=usage_of(r.usage.model_dump() if r.usage else {}, "prompt_tokens", "completion_tokens"),
            raw=r.model_dump(),
            truncated=ch.finish_reason == "length",
            # Filtered output, or a refusal with no text: an error the caller can tell from an outage
            # (`MODEL_REFUSALS`).
            error=CONTENT_FILTER
            if ch.finish_reason == "content_filter"
            else (REFUSAL if getattr(msg, "refusal", None) and not msg.content else None),
        )

    # ── token counting ─────────────────────────────────────────────────────────────────────────

    async def count_tokens(self, messages: list[dict], tools: list[dict] | None) -> int:
        """The prompt's length in tokens: exact where the API counts it, else estimated."""
        n = None
        # Any failure falls back to the estimate; the counters record which one it was.
        with contextlib.suppress(Exception):
            async with asyncio.timeout(30):
                n = await self.exact_count(messages, tools)
        if n is not None:
            self.n_exact_counts += 1
            return n
        self.n_estimated_counts += 1
        text = "".join(
            # An OpenAI turn is counted from its `items`, which hold its text and calls. Their encrypted
            # reasoning over-counts, which is the safe side for a compaction trigger.
            str(m["items"])
            if m.get("items")
            else f"{m.get('content') or ''}{m.get('reasoning') or ''}{m.get('tool_calls') or ''}"
            for m in messages
        )
        # Plus a few tokens of chat-template framing per message.
        return estimate_tokens(text + str(tools or "")) + 8 * len(messages)

    async def exact_count(self, messages: list[dict], tools: list[dict] | None) -> int | None:
        """The API's own count of the prompt, or None where it offers none."""
        if self.provider == "openai":
            r = await self.sdk.responses.input_tokens.count(**self.responses_prompt(messages, tools))
            return r.input_tokens
        if self.provider == "anthropic":
            r = await self.sdk.messages.count_tokens(**self.anthropic_prompt(messages, tools))
            return r.input_tokens
        if not self.tokenize_url:
            return None
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            body["tools"] = tools
        if self.template_kwargs and any(m.get("reasoning") for m in messages):
            # Replayed traces render only under this flag (the agent sends it): without it, the count is low.
            body["chat_template_kwargs"] = {"preserve_thinking": True}
        r = await self.http.post(self.tokenize_url, json=body)
        if r.status_code in (404, 405):
            # Not a vLLM-style backend: stop asking, or every compaction check pays a failed round trip.
            self.tokenize_url = None
            return None
        r.raise_for_status()
        data = r.json()
        # The served window arrives with the count. It never replaces a window that is already set.
        if (n := data.get("max_model_len")) and self.context_window is None:
            self.context_window = int(n)
        return int(data["count"])


def usage_of(u: dict, prompt_key: str, completion_key: str) -> dict[str, int]:
    """Responses or Chat Completions usage in one shape, with the cached, cache-write and reasoning
    parts where the API reports them (`<key>_details`): each is billed at its own rate."""
    return {
        "prompt_tokens": u.get(prompt_key) or 0,
        "completion_tokens": u.get(completion_key) or 0,
        "cached_tokens": (u.get(f"{prompt_key}_details") or {}).get("cached_tokens") or 0,
        "cache_write_tokens": (u.get(f"{prompt_key}_details") or {}).get("cache_write_tokens") or 0,
        "reasoning_tokens": (u.get(f"{completion_key}_details") or {}).get("reasoning_tokens") or 0,
    }


def tool_call(call_id: str, name: str, arguments: str) -> dict:
    """A tool call in Chat Completions' shape."""
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def output_text(items: list[dict]) -> str:
    """The text of Responses `message` items."""
    return "".join(
        p.get("text") or "" for it in items for p in it.get("content") or [] if p.get("type") == "output_text"
    )


def replayable(item: dict) -> dict:
    """A Responses output item in the shape the API takes back as input."""
    if item["type"] == "reasoning":
        # Reasoning keeps its id, which the API pairs with the item after it; with `store: false` the
        # encrypted content carries the reasoning itself. Other items' ids are dropped.
        return {k: item[k] for k in ("type", "id", "summary", "encrypted_content") if item.get(k) is not None}
    if item["type"] == "message":
        # `phase` tells a preamble from a final answer; without it, OpenAI warns, a preamble can read as one.
        phase = {"phase": item["phase"]} if item.get("phase") else {}
        return {"role": "assistant", "content": output_text([item])} | phase
    return {
        "type": "function_call",
        "call_id": item["call_id"],
        "name": item["name"],
        "arguments": item.get("arguments") or "{}",
    }


def to_responses_input(messages: list[dict]) -> tuple[str, list[dict]]:
    """Chat-shaped history -> Responses `instructions` + `input` items."""
    instructions, items = [], []
    for m in messages:
        role = m["role"]
        if role == "system":
            instructions.append(m["content"])
        elif role == "tool":
            items.append(
                {"type": "function_call_output", "call_id": m["tool_call_id"], "output": m["content"]}
            )
        elif role == "assistant" and m.get("items"):
            items.extend(m["items"])  # the model's own output, in its own order
        elif role == "assistant":
            if m.get("content"):
                items.append({"role": "assistant", "content": m["content"]})
            for tc in m.get("tool_calls") or []:
                fn = tc["function"]
                items.append(
                    {
                        "type": "function_call",
                        "call_id": tc["id"],
                        "name": fn["name"],
                        "arguments": fn.get("arguments") or "{}",
                    }
                )
        else:
            items.append({"role": "user", "content": m["content"]})
    return "\n\n".join(instructions), items


def to_anthropic_messages(messages: list[dict]) -> tuple[str, list[dict]]:
    """Chat-shaped history -> Anthropic `system` + `messages`."""
    system, out = [], []
    for m in messages:
        role = m["role"]
        if role == "system":
            system.append(m["content"])
        elif role == "tool":
            # A space stands in for empty content, which the API can refuse.
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"] or " "}
            # Each result must arrive in the message right after its call, so adjacent ones share a user turn.
            prev = out[-1]["content"] if out and out[-1]["role"] == "user" else None
            if isinstance(prev, list) and prev and prev[-1].get("type") == "tool_result":
                prev.append(block)
            else:
                out.append({"role": "user", "content": [block]})
        elif role == "assistant":
            # Thinking is not replayed: a block is only valid in the exact history that produced it,
            # which compaction rewrites.
            blocks: list[dict] = [{"type": "text", "text": m["content"]}] if m.get("content") else []
            for tc in m.get("tool_calls") or []:
                try:
                    args = json.loads(tc["function"].get("arguments") or "{}")
                except ValueError:
                    args = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["function"]["name"],
                        # `input` must be an object, so malformed arguments replay as an empty one.
                        "input": args if isinstance(args, dict) else {},
                    }
                )
            if blocks:
                out.append({"role": "assistant", "content": blocks})
        else:
            out.append({"role": "user", "content": m["content"] or " "})
    return "\n\n".join(system), out


# ── judging ───────────────────────────────────────────────────────────────────────────────────
#
# A judge profile sets the turns and the call parameters; a None or missing one is omitted, not
# defaulted. SimpleQA Verified's grader sends only `model` and `messages`; adding a temperature changes it.

FENCE_RE = re.compile(r"^```\s*[\w+-]*\s*|\s*```$")  # the Markdown fence some graders wrap JSON in


def judge_messages(prompt: str, profile: dict) -> list[dict]:
    """The turns a judge profile sends for one grading prompt."""
    # A builder wins: some reference graders are called inside a multi-turn exchange, and a bare
    # user turn is a different grader.
    if build := profile.get("messages"):
        return build(prompt)
    system = [{"role": "system", "content": profile["system"]}] if profile.get("system") else []
    return [*system, {"role": "user", "content": prompt}]


def call_args(judge: Chat, profile: dict) -> dict:
    """What each judge call asks for, from a profile that describes the reference grader."""
    reference = any(same_model(judge.model, profile.get(k)) for k in ("model", "official_model"))
    # A substitute keeps the temperature, but not the reference's output budget (a reasoning model
    # can spend it all before its verdict) or its provider-specific knobs.
    return {
        "max_tokens": profile.get("max_tokens") if reference else None,
        "temperature": profile.get("temperature"),
        "reasoning_effort": profile.get("reasoning_effort") if reference else None,
        "extra_body": profile.get("extra_body") if reference else None,
    }


async def judge_text(judge: Chat, prompt: str, profile: dict, *, attempts: int = 3) -> tuple[str, int]:
    """Grade to free text. Returns (reply, attempts used), the last reply if none was complete."""
    msgs = judge_messages(prompt, profile)
    args = call_args(judge, profile)
    last = ""
    for n in range(1, attempts + 1):
        r = await judge.chat(msgs, **args)
        last = "" if r.error else r.text  # a failed call's fragment is not a verdict
        # Retried on a failed call, a cut-off verdict or a blank reply, never on what it says:
        # re-rolling a parseable verdict until it comes out favourable is a one-way ratchet.
        if not r.error and not r.truncated and last.strip():
            return last, n
    # Cut off or empty, it is still handed to the benchmark's parser, as its reference harness would.
    return last, attempts


async def judge_json(
    judge: Chat,
    prompt: str,
    schema: dict,
    name: str,
    profile: dict,
    *,
    attempts: int = 3,
) -> tuple[dict | None, int]:
    """Grade into a strict JSON schema. Returns (verdict, attempts used); None if it never parsed."""
    msgs = judge_messages(prompt, profile)
    args = call_args(judge, profile)
    fmt = {"type": "json_schema", "json_schema": {"name": name, "schema": schema, "strict": True}}
    for n in range(1, attempts + 1):
        r = await judge.chat(msgs, response_format=fmt, **args)
        if not r.error and not r.truncated:
            with contextlib.suppress(ValueError):  # an unparseable verdict is retried like a failed call
                return json.loads(FENCE_RE.sub("", r.text.strip())), n
    return None, attempts
