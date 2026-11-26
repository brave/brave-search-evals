#!/usr/bin/env python3
"""Run one benchmark.

  export BRAVE_SEARCH_API_KEY=... OPENAI_API_KEY=...
  python run.py simpleqa --answerer openai/gpt-6-luna --limit 50
  python run.py frames --answerer anthropic/claude-opus-5-5 --retriever exa --limit 20
  python run.py browsecomp --answerer Qwen/Qwen3.6-27B --answerer-base-url http://localhost:8000/v1 --limit 20

Models are `openai/...`, `anthropic/...` or `openrouter/...`, keyed by OPENAI_API_KEY,
ANTHROPIC_API_KEY and OPENROUTER_API_KEY; with `--answerer-base-url`, any model an OpenAI-compatible
server (vLLM, SGLang) serves. Each search API reads its own key too (BRAVE_SEARCH_API_KEY,
EXA_API_KEY, ...). `--judge` defaults to the benchmark's reference judge. Search costs money per
call and an agentic benchmark issues tens of calls per question, so use `--limit` first. HLE needs
HF_TOKEN; the README covers CHAT_TEMPLATE_KWARGS for self-hosted servers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os

from harness import runner
from harness.retrieval import DEFAULT_CONCURRENCY, REGISTRY
from harness.spec import available, load_bench

# Help suffix for the concurrency and pacing flags: unlike most tuning knobs, the manifest pins them too.
PINNED = "; recorded in the manifest, so a resume must pass the same value"


def main() -> None:
    env = os.environ.get
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("benchmark", choices=available(), help="the benchmark to run")
    p.add_argument(
        "--answerer",
        default=env("ANSWERER_MODEL", ""),
        help="required: provider/model, e.g. openai/gpt-6-luna, or the server's model name with "
        "--answerer-base-url (env: ANSWERER_MODEL)",
    )
    p.add_argument(
        "--answerer-base-url",
        default=env("ANSWERER_BASE_URL", ""),
        help="base URL of an OpenAI-compatible server (vLLM, SGLang) that serves --answerer; set "
        "ANSWERER_API_KEY if it needs a key (env: ANSWERER_BASE_URL)",
    )
    p.add_argument(
        "--reasoning-effort",
        default=env("ANSWERER_REASONING_EFFORT", ""),
        help="the answerer's reasoning effort, e.g. low, medium or high (default: the model's own; "
        "env: ANSWERER_REASONING_EFFORT)",
    )
    p.add_argument(
        "--sampling",
        default=env("ANSWERER_SAMPLING", ""),
        help="the answerer's decoding settings as a JSON object, e.g. "
        '\'{"temperature":1.0,"top_p":0.95,"top_k":20}\' '
        "(default: the endpoint's own; env: ANSWERER_SAMPLING)",
    )
    p.add_argument(
        "--context-window",
        type=int,
        default=env("ANSWERER_CONTEXT_WINDOW") or 0,
        help="the most input tokens the answerer accepts (if the advertised window also counts output, "
        "subtract the output limit), for the APIs that do not report it: OpenAI, OpenRouter (default: "
        "what the endpoint reports, else 262,144; env: ANSWERER_CONTEXT_WINDOW)",
    )
    p.add_argument(
        "--judge",
        default=env("JUDGE_MODEL", ""),
        help="provider/model, or the server's model name with --judge-base-url (default: the "
        "benchmark's reference judge; env: JUDGE_MODEL)",
    )
    p.add_argument(
        "--judge-base-url",
        default=env("JUDGE_BASE_URL", ""),
        help="base URL of an OpenAI-compatible server that serves --judge; set JUDGE_API_KEY if it "
        "needs a key (env: JUDGE_BASE_URL)",
    )
    p.add_argument(
        "--judge-reasoning-effort",
        default=env("JUDGE_REASONING_EFFORT", ""),
        help="the judge's reasoning effort; the reference judge keeps any reasoning setting its benchmark "
        "gives it (default: the model's own; env: JUDGE_REASONING_EFFORT)",
    )
    p.add_argument(
        "--retriever", default="brave", choices=list(REGISTRY), help="the search API (default: %(default)s)"
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        metavar="N",
        help="run a seeded random sample of N tasks (default: 0, all of them)",
    )
    p.add_argument(
        "--out",
        default="runs",
        help="where run directories go, as OUT/<benchmark>/<tag> (default: %(default)s)",
    )
    p.add_argument(
        "--tag",
        default="",
        help="run directory name (default: UTC time and process id); pass an existing one to resume that run",
    )
    p.add_argument(
        "--cache", default=".datasets", help="where datasets are downloaded (default: %(default)s)"
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="tasks run at once (default: %(default)s)" + PINNED,
    )
    p.add_argument(
        "--concurrency-search",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help="search calls run at once, across all tasks (default: %(default)s)" + PINNED,
    )
    p.add_argument(
        "--search-rate",
        type=float,
        default=0.0,
        help="search calls started per second, across all tasks (default: 0, no pacing); set it so that "
        "the runs sharing a key stay under the key's rate limit" + PINNED,
    )
    p.add_argument(
        "--search-rate-file",
        default="",
        help="a file every run on one key paces through, so --search-rate is their shared budget rather "
        "than a fixed slice each (POSIX)" + PINNED,
    )
    p.add_argument(
        "--subset",
        default="",
        help="one official split: seal-0 or seal-hard for seal (default: seal-0); en or zh for widesearch "
        "(default: both)",
    )
    p.add_argument(
        "--as-of",
        default="",
        help='the date the prompts state, e.g. "August 20, 2026" (default: today in UTC; FinanceAgent uses '
        "its pinned March 1, 2026); a resumed run keeps its original date",
    )
    p.add_argument(
        "--allow-nonreference-judge",
        action="store_true",
        help="accept a judge other than the benchmark's default or published one; the manifest then records "
        "`judge.official: false`",
    )
    p.add_argument(
        "--trace",
        action="store_true",
        help="keep what the model read and wrote in each task file, and every raw API response under raw/; "
        "large, and needed to audit a grade",
    )
    p.add_argument(
        "--no-gap-check",
        action="store_true",
        help="disable the coverage checkpoint (WideSearch, DRACO): at the agent's first stop, a prompt "
        "to list what is still missing and search for it",
    )
    args = p.parse_args()
    if not args.answerer:
        p.error("--answerer (or ANSWERER_MODEL) is required")
    if args.judge_base_url and not args.judge:
        p.error("--judge-base-url needs --judge, the model that server serves")
    # A gate with no slots admits nothing, and the run would wait forever.
    if args.concurrency < 1 or args.concurrency_search < 1:
        p.error("--concurrency and --concurrency-search must be at least 1")
    if args.limit < 0 or args.context_window < 0:
        p.error("--limit and --context-window cannot be negative")
    # NaN and inf pass a `< 0` test and would silently turn pacing off.
    if not (math.isfinite(args.search_rate) and args.search_rate >= 0):
        p.error("--search-rate must be a finite number, 0 or more")
    if args.search_rate_file and not args.search_rate:
        p.error("--search-rate-file needs --search-rate, the budget it shares")
    try:
        args.sampling = json.loads(args.sampling or "{}")
    except json.JSONDecodeError as e:
        p.error(f"--sampling is not valid JSON: {e}")
    if not isinstance(args.sampling, dict):
        p.error("--sampling must be a JSON object")

    bench = load_bench(args.benchmark)
    if args.subset:
        if not (splits := bench.dataset.get("splits")):
            raise SystemExit(f"{bench.name} has no official splits: drop --subset")
        if args.subset not in splits:
            raise SystemExit(f"{bench.name}: --subset must be one of {', '.join(splits)}")
        bench.subset = args.subset
    if args.as_of:
        bench.today = args.as_of
    if args.no_gap_check:
        bench.agent = {**bench.agent, "gap_check_on_stop": False}

    summary = asyncio.run(runner.run(bench, args))
    print(json.dumps({k: v for k, v in summary.items() if k != "manifest"}, indent=1))
    if not summary["complete"]:
        # Non-zero, so a pipeline cannot mistake a partial run for a result. The message names --tag:
        # without it, a re-invocation starts a fresh run in a new directory.
        raise SystemExit(
            "run incomplete: some tasks are still pending. Re-run the same command with "
            "--tag <run directory name> to finish them"
        )


if __name__ == "__main__":
    main()
