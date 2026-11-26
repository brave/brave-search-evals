"""Run one benchmark: fan out over tasks, write one JSON per task, rebuild the score from disk.

Three rules, each more important than speed:

  The score covers the tasks this invocation assigned, never the directory. A glob would let a
  `--limit 100` rerun of a finished 4,326-task directory divide 4,326 numerators by 100.

  A resume is safe or it refuses. The run directory holds the manifest that produced it, down to a
  digest of the harness source; resuming with any of it changed would pool two configurations.

  An answer is generated once; only its grade is retried. A row the judge failed on is parked in
  `pending/<id>.json` and re-graded against the stored answer, since re-generating would resample
  exactly the rows a grader struggled with. A generation that failed stores no answer and is
  generated again. Both are capped at `MAX_ATTEMPTS`, after which the row scores zero.
"""

from __future__ import annotations

import asyncio
import dataclasses
import gzip
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import metrics
from .agent import SEARCH_TOOL, AgentConfig, make_query_guard, run_agent
from .client import MODEL_REFUSALS, Chat, call_args, same_model
from .retrieval import make_retriever
from .spec import Bench, Task

# Task ids become filenames and come from datasets fetched over the network.
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._#-]*")
RESERVED_IDS = {"manifest", "summary"}

# `AgentConfig` fields holding prompt text, kept out of the scaffold: prompt files are hashed under
# `prompts`, the built-in defaults by `harness_sha256`.
PROMPT_FIELDS = (
    "system_prompt",
    "finalize_system_prompt",
    "force_answer_msg",
    "ledger_prompt",
    "gap_check_prompt",
)

# The prompts injected mid-task, which may embed the question as `{question}`. The config is built once
# per run, so the substitution happens per task.
INJECTED_PROMPTS = ("force_answer_msg", "gap_check_prompt", "finalize_system_prompt")

# Caps grading and generation attempts alike; the row is then final as UNGRADED, which scores zero.
# Five failures on one task are not an outage.
MAX_ATTEMPTS = 5


def check_ids(tasks: list[Task]) -> None:
    """Refuse an id that is unsafe as a filename, or that two tasks share."""
    seen: set[str] = set()
    for t in tasks:
        # `fullmatch`: an anchored `match` accepts a trailing newline, since `$` matches before it.
        if not SAFE_ID.fullmatch(t.id) or ".." in t.id or t.id in RESERVED_IDS:
            raise SystemExit(f"unsafe task id {t.id!r}: ids are written as filenames")
        if t.id in seen:
            raise SystemExit(f"duplicate task id {t.id!r}: one task would overwrite the other")
        seen.add(t.id)


def agent_config(bench: Bench, llm: Chat, **prompts: str) -> AgentConfig:
    """The benchmark's loop config, sized to the answerer's context window where one is known."""
    window = {"context_window": llm.context_window} if llm.context_window else {}
    return AgentConfig(**window, **bench.agent, **prompts)


def scaffold(bench: Bench, llm: Chat) -> dict:
    """The scaffold settings recorded in the manifest, without the prompt texts."""
    # Single-search mode runs no loop: its few answer-call settings go in as written.
    if bench.mode != "agent":
        return dict(bench.agent)
    # The resolved loop config, not just the benchmark's overrides: an unnamed default still
    # decides the number.
    cfg = dataclasses.asdict(agent_config(bench, llm, system_prompt=""))
    return {k: v for k, v in cfg.items() if k not in PROMPT_FIELDS}


def manifest(bench: Bench, llm: Chat, judge: Chat, retriever, tasks: list[Task], args) -> dict:
    """Everything that decides the number. Written into the run directory and compared on resume."""
    files = sorted(p.name for p in bench.dir.glob("*.txt"))
    ids = "\n".join(t.id for t in tasks)
    return {
        "benchmark": bench.name,
        "mode": bench.mode,
        "subset": getattr(bench, "subset", None),
        "n_assigned": len(tasks),
        # The assignment itself, so a resume cannot quietly change which questions are scored.
        "task_ids_sha256": hashlib.sha256(ids.encode()).hexdigest(),
        "dataset": {k: v for k, v in bench.dataset.items() if k != "token_env"},
        "prompts": {f: bench.prompt_sha256(f) for f in files},
        "scaffold": scaffold(bench, llm),
        "as_of": bench.today,
        # The profile is the reference grader's; `requested` is what each call asks for (a substitute
        # keeps only the profile's temperature). `official`: the judge is the published grader itself.
        "judge": {
            **{k: v for k, v in bench.judge.items() if k != "prompt"},
            "resolved": judge.provenance(),
            "requested": call_args(judge, bench.judge),
            "official": same_model(
                judge.model, bench.judge.get("official_model") or bench.judge.get("model")
            ),
        },
        "answerer": llm.provenance(),
        "retrieval": retriever.provenance(),
        # `max_wall_s` is wall-clock and includes waiting for a search slot, so a wider run
        # force-answers more tasks on identical inputs: concurrency decides part of the number.
        "concurrency": {"questions": args.concurrency, "search": args.concurrency_search},
        "harness_sha256": harness_sha256(bench),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
    }


def harness_sha256(bench: Bench) -> str:
    """Digest of the harness and benchmark source: code moves a score as much as a prompt does, so a
    resume must refuse across an edit."""
    h = hashlib.sha256()
    root = Path(__file__).resolve().parent
    for p in sorted(root.rglob("*.py")) + sorted(bench.dir.rglob("*.py")):
        # The name, not the path: the digest must not depend on where the checkout lives.
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def check_resume(path: Path, current: dict) -> dict:
    """The manifest to keep using; exits if this invocation's differs from the stored one."""
    old = json.loads(path.read_text(encoding="utf-8"))
    # The original as-of date: several system prompts state it, and a run resumed after a UTC midnight
    # must keep stating the same one.
    current = {**current, "as_of": old.get("as_of", current["as_of"])}
    if diffs := sorted(k for k in set(old) | set(current) if old.get(k) != current.get(k)):
        raise SystemExit(
            f"refusing to resume: {', '.join(diffs)} changed since this run directory was created, "
            f"and resuming would mix two configurations into one number. Start a new run with a "
            f"different --tag or --out."
        )
    return current


def read_json(path: Path) -> dict | None:
    """The parsed file, or None if it is absent. A file that does not parse is deleted, so its task
    runs again; an I/O error propagates."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (json.JSONDecodeError, UnicodeDecodeError):
        # Only on a parse error: a transient I/O error must not delete a finished, paid-for task.
        print(f"warning: {path} is unreadable; deleting it so its task runs again", flush=True)
        path.unlink(missing_ok=True)
        return None


def write_atomic(path: Path, obj: Any) -> None:
    """Write JSON so that a crash cannot leave a task file that counts as done but fails to parse."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
            f.flush()
            os.fsync(f.fileno())  # data on disk before the rename: a crash cannot leave an empty file
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def task_seed(bench: str, task_id: str) -> int:
    """Per-task sampling seed, equal across configurations. Only an OpenAI-compatible server takes
    one; elsewhere it is not sent, and `params_not_sent` lists `seed`."""
    # Not `hash()`: it is salted per process unless PYTHONHASHSEED is set, which no artifact records.
    return int.from_bytes(hashlib.sha256(f"{bench}/{task_id}".encode()).digest()[:4], "big")


def inject_question(cfg: AgentConfig, question: str) -> AgentConfig:
    """This task's config: `{question}` filled in wherever an injected prompt names it."""
    subs = {
        k: v.replace("{question}", question)
        for k in INJECTED_PROMPTS
        if "{question}" in (v := getattr(cfg, k))
    }
    return dataclasses.replace(cfg, **subs) if subs else cfg


async def answer_agent(t: Task, bench: Bench, llm: Chat, retriever, cfg: AgentConfig, trace: bool) -> dict:
    """One agent-mode answer: the search loop, then the record fields it produced."""
    await bench.prepare(t)
    query_guard = make_query_guard(re.compile(bench.banned_query, re.I)) if bench.banned_query else None
    user_prompt = bench.user_prompt(t)
    ar = await run_agent(
        t.question,
        llm=llm,
        retriever=retriever,
        cfg=inject_question(cfg, t.question),
        query_guard=query_guard,
        user_prompt=user_prompt,
        seed_base=task_seed(bench.name, t.id),
    )
    # One failed search is an observation the agent reacts to; every search failing is an outage,
    # and the answer behind it is closed-book.
    if (searched := [c for c in ar.search_calls if not c.blocked]) and all(c.error for c in searched):
        raise RuntimeError(f"every search failed, the last with: {searched[-1].error}")
    raw = ar.final_text
    answer = bench.extract(raw)
    fields: dict[str, Any] = {
        "answer": answer,
        "raw_answer": raw if raw != answer else None,
        "stop_reason": ar.stop_reason,
        "forced_by": ar.forced_by,
        "error": ar.error,
        "n_turns": ar.n_turns,
        "n_search_calls": ar.n_tool_calls,
        "n_search_errors": sum(1 for c in ar.search_calls if c.error),
        "n_policy_blocked": ar.n_policy_blocked,
        "n_compactions": ar.n_compactions,
        "n_ledger_folds": ar.n_ledger_folds,
        "n_plan_nudges": ar.n_plan_nudges,
        "n_gap_checks": ar.n_gap_checks,
        "peak_prompt_tokens": ar.peak_prompt_tokens,
        "llm_s": round(ar.llm_s, 3),
        # Plus `prepare`'s own model call (DSQA's brief), part of the pipeline that is scored.
        "usage": sum_usage([*ar.usage, bench.prepare_usage.pop(t.id, {})]),
        "queries": [
            {
                "q": c.query,
                "urls": c.n_urls,
                "chars": c.chars,
                "blocked": c.blocked,
                "error": c.error,
                "latency_s": c.latency_s,
                "attempts": c.attempts,
                "status": c.status,
            }
            for c in ar.search_calls
        ],
    }
    # Stored even without `--trace`: DSQA's first message is model-written and cannot be rebuilt.
    if user_prompt not in (None, t.question):
        fields["user_prompt"] = user_prompt
    if trace:
        fields["turns"] = ar.turns
    return fields


async def answer_single(t: Task, bench: Bench, llm: Chat, retriever, trace: bool) -> dict:
    """One single-search answer: one search, one model call, then the record fields they produced."""
    out = await retriever.search(t.question)
    # A failed search is not an empty result: answered anyway, the row would be scored closed-book.
    if out.error:
        raise RuntimeError(f"search failed: {out.error}")
    msgs = bench.build_messages(t, out.hits)
    r = await llm.chat(
        msgs,
        max_tokens=bench.agent.get("max_output_tokens", 8192),
        seed=task_seed(bench.name, t.id),
    )
    # Cut off before any text is a failed call; left empty, the graders would score it as an abstention.
    if r.truncated and not r.text.strip():
        raise RuntimeError("answerer cut off before any text")
    raw = r.text
    answer = bench.extract(raw)
    fields: dict[str, Any] = {
        "answer": answer,
        "raw_answer": raw if raw != answer else None,
        "stop_reason": "error" if r.error else ("truncated" if r.truncated else "answered"),
        "error": r.error,
        "n_search_calls": 1,
        "n_urls": out.n_urls,
        "search": {"latency_s": out.latency_s, "attempts": out.attempts, "status": out.status},
        "llm_s": r.latency_s,
        "usage": sum_usage([r.usage or {}]),
    }
    if trace:
        # What the answerer read, evidence included: what an audit of the grade starts from.
        fields["messages"] = msgs
        if r.reasoning:
            fields["reasoning"] = r.reasoning
    return fields


async def answer_task(
    t: Task,
    bench: Bench,
    llm: Chat,
    retriever,
    cfg: AgentConfig | None,
    trace: bool,
) -> dict:
    """Generate one task's answer and its record, ungraded."""
    rec: dict[str, Any] = {"id": t.id, "question": t.question, "extra": t.extra}
    t0 = time.perf_counter()
    if bench.mode == "agent":
        assert cfg is not None
        rec |= await answer_agent(t, bench, llm, retriever, cfg, trace)
    else:
        rec |= await answer_single(t, bench, llm, retriever, trace)
    # A failed call is an outage, not the model's empty answer: raised, so the caller parks the row
    # with no answer and generates it again, under the cap.
    if rec["stop_reason"] == "error" and rec["error"] not in MODEL_REFUSALS:
        raise RuntimeError(f"answerer call failed: {rec['error']}")
    rec["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return rec


async def grade_task(rec: dict, t: Task, bench: Bench, judge: Chat) -> tuple[dict, bool]:
    """Grade the stored answer. Returns (record, terminal); a row that is not terminal is parked."""
    rec["grade_attempts"] = rec.get("grade_attempts", 0) + 1
    # An earlier attempt's judge error: a verdict does not overwrite it, so it would outlive the retry.
    rec.pop("judge_error", None)
    try:
        # An empty answer is a model outcome and is graded too: every grader here defines its grade
        # (an abstention, a NULL, a pass on criteria requiring absence); deciding it here would invent one.
        rec |= await bench.grade(t, rec.get("answer") or "", judge)
    except Exception as e:  # a judge outage is not a wrong answer
        rec |= {"grade": "UNGRADED", "graded": False, "judge_error": f"{type(e).__name__}: {e}"}
    # A verdict the reference parser rejects (`invalid_reason`) is an outcome, not an outage, so it
    # is final. Anything else ungraded is retried against the same answer, up to the cap.
    terminal = rec.get("graded") or bool(rec.get("invalid_reason")) or rec["grade_attempts"] >= MAX_ATTEMPTS
    if terminal and not rec.get("graded"):
        rec.setdefault("grade", "UNGRADED")
    return rec, terminal


class RawLog:
    """Every raw API response of a run, one file per task: `raw/<task id>.jsonl.gz`, in call order,
    searches, answerer and judge calls alike (see `kind`). Calls outside a task go to `raw/run.jsonl.gz`.
    A resume appends; each line carries the `invocation` that wrote it."""

    task: ContextVar[str | None] = ContextVar("raw_task", default=None)

    def __init__(self, directory: Path) -> None:
        self.dir = directory
        directory.mkdir(exist_ok=True)
        # Time plus pid: parallel runs start in the same second, and a resume appends to the same files.
        self.invocation = f"{datetime.now(UTC).isoformat(timespec='milliseconds')}-{os.getpid()}"
        self.n_errors = 0

    def writer(self, kind: str) -> Callable[[dict], None]:
        """A sink for one kind of call, routing each entry to the current task's file."""

        def write(entry: dict) -> None:
            task = self.task.get()
            # Never raises: a failed write must not change a call's outcome. Counted in the summary.
            try:
                # ASCII-escaped: a lone surrogate in a body cannot fail the encode.
                line = json.dumps(
                    {"t": time.time(), "invocation": self.invocation, "kind": kind, "task": task, **entry},
                    default=str,
                )
                with gzip.open(
                    self.dir / f"{task or 'run'}.jsonl.gz", "at", encoding="utf-8", compresslevel=1
                ) as f:
                    f.write(line + "\n")
            except Exception:
                self.n_errors += 1

        return write


def latency_summary(results: list[dict]) -> dict[str, Any]:
    """Search-call latency percentiles (queueing, pacing and retries included) and model seconds per task."""
    search = sorted(
        x
        for r in results
        for x in [q.get("latency_s") for q in r.get("queries") or []]
        + [(r.get("search") or {}).get("latency_s")]
        if x
    )
    llm = [r["llm_s"] for r in results if r.get("llm_s")]

    def pct(p: float) -> float | None:
        # Nearest rank, rounded up: the p50 of an even count is the upper of the two middle values.
        return search[min(len(search) - 1, int(p * len(search)))] if search else None

    return {
        "search": {"n": len(search), "p50": pct(0.5), "p90": pct(0.9), "p99": pct(0.99)},
        "llm_s_per_task_mean": round(sum(llm) / len(llm), 1) if llm else None,
    }


def sum_usage(usages: list[dict]) -> dict[str, int]:
    """Token counts summed across replies."""
    total: dict[str, int] = {}
    for u in usages:
        for k, v in u.items():
            if isinstance(v, int):
                total[k] = total.get(k, 0) + v
    return total


def sample_tasks(bench: Bench, all_tasks: list[Task], limit: int) -> list[Task]:
    """The tasks to run: all of them, or `--limit`'s seeded sample."""
    if not limit or limit >= len(all_tasks):
        return all_tasks
    # A seeded sample (seed 0, as simple-evals draws it), not a prefix: nothing promises an upstream
    # file's first N rows are representative. Fixed, so a resume re-derives the same assignment.
    if (repeats := bench.repeats) > 1:
        # Whole questions (`extra["base"]`) with every repeat, as a full run has them, so the pooled
        # mean and the cluster interval are over questions.
        bases = sorted({t.extra["base"] for t in all_tasks})
        keep = set(random.Random(0).sample(bases, max(1, limit // repeats)))
        return [t for t in all_tasks if t.extra["base"] in keep]
    keep = set(random.Random(0).sample(range(len(all_tasks)), limit))
    return [t for i, t in enumerate(all_tasks) if i in keep]


def make_models(bench: Bench, args) -> tuple[Chat, Chat]:
    """The answerer and the judge; exits on a judge that is not the benchmark's unless allowed."""
    # ANSWERER_API_KEY and JUDGE_API_KEY key a server named by base URL; a hosted provider reads its
    # own variable.
    llm = Chat.from_spec(
        args.answerer,
        base_url=args.answerer_base_url,
        api_key=os.environ.get("ANSWERER_API_KEY", "") if args.answerer_base_url else "",
        reasoning_effort=args.reasoning_effort or None,
        thinking=bench.agent.get("thinking", True),
        sampling=json.loads(args.sampling or "{}"),
        context_window=args.context_window or None,
    )
    judge = Chat.from_spec(
        args.judge or bench.judge["model"],
        base_url=args.judge_base_url,
        api_key=os.environ.get("JUDGE_API_KEY", "") if args.judge_base_url else "",
        reasoning_effort=args.judge_reasoning_effort or None,
    )
    # The published grader (`official_model`) is accepted too where it is one callable model (HLE:
    # o3-mini). FinanceAgent's names a jury, which no single judge matches, so its runs are never official.
    accepted = [m for m in (bench.judge.get("model"), bench.judge.get("official_model")) if m]
    if not any(same_model(judge.model, m) for m in accepted) and not args.allow_nonreference_judge:
        raise SystemExit(
            f"the judge is {judge.name!r}, not this benchmark's reference judge "
            f"{bench.judge['model']!r}. A different judge is a different metric under the same "
            f"name. Pass --allow-nonreference-judge to run it anyway; the summary then marks the run "
            f"non-comparable."
        )
    return llm, judge


async def preflight(bench: Bench, llm: Chat, judge: Chat) -> None:
    """One real call to each model before any search is bought; exits if either fails."""
    # A bad key or a wrong model name stops here, and so does an agent answerer that makes no tool
    # call (a server that drops `tools` or parses none).
    agent = bench.mode == "agent"
    ask = "Use search_web to look up the capital of France." if agent else "Reply with OK."
    r = await llm.chat([{"role": "user", "content": ask}], tools=[SEARCH_TOOL] if agent else None)
    if r.error or (agent and not r.tool_calls):
        raise SystemExit(
            f"answerer preflight failed ({llm.name}): "
            f"{r.error or 'it made no tool call (does the server parse tool calls?)'}"
        )
    probe = [{"role": "user", "content": "Reply with OK."}]
    if err := (await judge.chat(probe, **call_args(judge, bench.judge))).error:
        raise SystemExit(f"judge preflight failed ({judge.name}): {err}")


def write_or_check_manifest(out_dir: Path, mf: dict, bench: Bench, args) -> dict:
    """Write a fresh directory's manifest, or check a resume against the stored one, which is returned."""
    mf_path = out_dir / "manifest.json"
    try:
        # Exclusive create: of two processes racing on a fresh directory, one writes and the other
        # is checked against what it wrote.
        with open(mf_path, "x", encoding="utf-8") as f:
            json.dump(mf, f, ensure_ascii=False, indent=1)
    except FileExistsError:
        mf = check_resume(mf_path, mf)
        if (as_of := getattr(args, "as_of", None)) and as_of != mf["as_of"]:
            print(f"note: a resume keeps the run's --as-of {mf['as_of']!r}, not {as_of!r}", flush=True)
        bench.today = mf["as_of"]
    return mf


def read_results(tasks: list[Task], out_dir: Path) -> tuple[list[dict], int]:
    """The assigned tasks' records, and how many of them are still parked."""
    # Only the assigned tasks, read by id, never a glob. A parked row is read too, so it shows in
    # `health` as ungraded rather than missing; either way it scores zero.
    results, n_pending = [], 0
    for t in tasks:
        if (rec := read_json(out_dir / f"{t.id}.json")) is None:
            # Pending only without a final file: a crash between the final write and the unpark
            # leaves both, and a finished task is never re-run to clear the parked copy.
            if (rec := read_json(out_dir / "pending" / f"{t.id}.json")) is None:
                continue
            n_pending += 1
        if rec.get("id") != t.id:
            raise SystemExit(f"{t.id}.json holds a record for task {rec.get('id')!r}")
        results.append(rec)
    return results, n_pending


async def run(bench: Bench, args) -> dict:
    """Answer, grade and score the assigned tasks; returns the summary, also written to disk."""
    all_tasks = bench.load(Path(args.cache).expanduser())
    check_ids(all_tasks)
    tasks = sample_tasks(bench, all_tasks, args.limit)

    llm, judge = make_models(bench, args)
    await preflight(bench, llm, judge)
    retriever = make_retriever(
        args.retriever,
        concurrency=args.concurrency_search,
        rate=args.search_rate,
        rate_file=args.search_rate_file,
    )
    await retriever.preflight()
    # Compaction is sized from the served window, measured now rather than discovered at the first
    # overflow. A backend that does not report one keeps the default.
    await llm.probe_context_window()

    # The process id keeps two untagged runs started in the same second in separate directories.
    tag = args.tag or f"{datetime.now(UTC):%Y%m%d_%H%M%S}_{os.getpid()}"
    out_dir = Path(args.out) / bench.name / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    mf = write_or_check_manifest(out_dir, manifest(bench, llm, judge, retriever, tasks, args), bench, args)
    raw = None
    if args.trace:
        raw = RawLog(out_dir / "raw")
        llm.dump, judge.dump, retriever.dump = (
            raw.writer("answerer"),
            raw.writer("judge"),
            raw.writer("search"),
        )

    # Built after the resume check, which can restore an earlier as-of date the system prompt states.
    cfg = None
    if bench.mode == "agent":
        prompts = {k: bench.read(f) for k, f in bench.agent_prompts.items()}
        cfg = agent_config(bench, llm, system_prompt=bench.system_prompt(), **prompts)
    await bench.setup(retriever, llm, out_dir)

    pending = out_dir / "pending"
    pending.mkdir(exist_ok=True)
    # Parsed, not just `.exists()`: an unreadable task file must be re-run now, not found at scoring.
    todo = [t for t in tasks if read_json(out_dir / f"{t.id}.json") is None]
    print(
        f"{out_dir}: {len(tasks)} assigned, {len(tasks) - len(todo)} already done, {len(todo)} to run",
        flush=True,
    )

    sem = asyncio.Semaphore(args.concurrency)
    done = 0

    async def run_task(t: Task) -> None:
        nonlocal done
        RawLog.task.set(t.id)  # this task's own context: its calls land in its own raw file
        async with sem:
            # A parked answer is re-graded, never re-generated. The test is the `answer` key, not its
            # truthiness: an empty answer is a model outcome too.
            rec = read_json(pending / f"{t.id}.json")
            attempts = (rec or {}).get("answer_attempts", 0)
            try:
                if rec is None or "answer" not in rec:
                    # A hard ceiling: the agent checks `max_wall_s` only between turns, so one wedged
                    # call would otherwise hold a concurrency slot for the rest of the run.
                    budget = cfg.max_wall_s if cfg else AgentConfig.max_wall_s  # single mode has no loop
                    async with asyncio.timeout(budget * 1.5 + 300):
                        rec = await answer_task(t, bench, llm, retriever, cfg, args.trace)
                    # Parked before grading, so an interrupt mid-grade cannot cost a generated answer;
                    # marked ungraded until `grade_task` says otherwise (`metrics` defaults to graded).
                    rec |= {"answer_attempts": attempts + 1, "graded": False}
                    write_atomic(pending / f"{t.id}.json", rec)
                rec, terminal = await grade_task(rec, t, bench, judge)
            except Exception:  # one task must not kill the run
                # Parked, not final: one transient error must not become a permanent zero. With no
                # `answer` key, the next invocation re-generates it, under the same cap.
                rec = {
                    "id": t.id,
                    "question": t.question,
                    # So a failed row still lands in its own slice and repeat.
                    "extra": t.extra,
                    "grade": "UNGRADED",
                    "graded": False,
                    "error": traceback.format_exc(limit=3),
                    "answer_attempts": attempts + 1,
                }
                terminal = rec["answer_attempts"] >= MAX_ATTEMPTS
            if terminal:
                write_atomic(out_dir / f"{t.id}.json", rec)
                (pending / f"{t.id}.json").unlink(missing_ok=True)
            else:
                write_atomic(pending / f"{t.id}.json", rec)
            done += 1
            if done % 25 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)}", flush=True)

    try:
        # `return_exceptions`: otherwise the first failure propagates while its siblings still run,
        # and the `finally` below closes the clients underneath them.
        outcomes = await asyncio.gather(*(run_task(t) for t in todo), return_exceptions=True)
        for t, err in zip(todo, outcomes, strict=True):
            if isinstance(err, BaseException):
                # The row stays missing and re-runs on resume; say why rather than lose it silently.
                print(f"warning: task {t.id} failed: {err!r}", file=sys.stderr, flush=True)
    finally:
        await llm.aclose()
        await judge.aclose()
        await retriever.aclose()

    results, n_pending = read_results(tasks, out_dir)
    summary = {
        "benchmark": bench.name,
        "headline_metric": bench.headline,
        **bench.score(results, len(tasks)),
        "health": metrics.health(results, len(tasks)),
        # Answerer tokens of the attempts kept; the judge helpers discard their usage, and a regenerated
        # row's failed attempts are not counted.
        "answerer_usage": sum_usage([r.get("usage") or {} for r in results]),
        "latency_s": latency_summary(results),
        "raw_dump_errors": raw.n_errors if raw else None,  # writes lost this invocation
        # Logical search calls, the preflight included; HTTP requests are this plus the retries below.
        # Both are per process: after a resume they count this invocation only.
        "n_retrieval_calls_this_run": getattr(retriever, "n_calls", None),
        "n_retrieval_retries_this_run": getattr(retriever, "n_retried", None),
        "n_pending": n_pending,
        # A run with rows still awaiting a grade, or missing outright, is not a final score. Re-invoke
        # until this is true before publishing anything.
        "complete": n_pending == 0 and len(results) == len(tasks),
        # Compaction triggers on the prompt length, so how it was counted belongs beside the score.
        # Counted rather than flagged: a run can be mostly exact with a few fallbacks.
        "token_counts": {"exact": llm.n_exact_counts, "estimated": llm.n_estimated_counts},
        # Settings asked for that the client never sent: the model's API or endpoint cannot take them,
        # or a profile's own `extra_body` replaced them.
        "params_not_sent": {"answerer": sorted(llm.dropped), "judge": sorted(judge.dropped)},
        "manifest": mf,
        "generated": datetime.now(UTC).isoformat(),
    }
    write_atomic(out_dir / "summary.json", summary)
    return summary
