"""DeepSearchQA: research questions, 584 of 900 asking for a set of items. Google, arXiv:2601.20975.

A set answer must hold every item and no extra one to be Fully Correct. Two things are specific to
this benchmark.

  * A brief, compiled before the agent starts. One extra model call turns the question into an
    explicit answer shape, entity type and numbered conditions, placed at the head of the agent's
    prompt, where a condition is harder to lose than at the far end of a long transcript.
  * The official autorater, called the way its notebook calls it: free text, no JSON mode, no
    `max_tokens`, and upstream's own parser, which rejects malformed verdicts and never repairs them
    into grades.

DEVIATION, with no upstream equivalent: the brief above, which has no off-switch. Unlike WideSearch
and DRACO there is no coverage checkpoint.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any

from harness import metrics
from harness.client import MODEL_REFUSALS, judge_text
from harness.spec import Bench, Task, read_parquet, rows_sha256

# The four rows whose gold is `None`. Ids are positional, so if these move, the file is not the
# 900-row set this pin describes.
EMPTY_SET_INDICES = [110, 132, 707, 892]
EMPTY_GOLD = {"", "none", "null", "n/a", "[]"}

# DeepSearchQA's names, plus "answer key". No generic "benchmark answers": it would block real
# queries ("LBMA benchmark gold price").
BANNED = r"deep[\s_-]?search[\s_-]?qa|DSQA-full|2601\.20975|answer\s*key"


def first_json(text: str) -> dict | None:
    """The brief's JSON, fenced or bare. The fallback takes the FIRST complete object, not the
    widest brace span, so two objects, or an object and trailing prose, still parse."""
    t = (text or "").strip()
    if "```" in t:
        t = t.split("```", 1)[1]
        if not t.startswith("{"):  # skip the fence's language tag and cut at the closing fence
            t = t.split("\n", 1)[-1].rsplit("```", 1)[0]
    with contextlib.suppress(Exception):
        return json.loads(t)
    dec = json.JSONDecoder()
    for i, ch in enumerate(t):
        if ch == "{":
            try:
                return dec.raw_decode(t, i)[0]
            except ValueError:
                continue
    return None


def parse_official_json(text: str) -> Any:
    """Upstream's extraction: what lies between the first ```json and the LAST ```, else the whole
    reply, stripped either way. Stdlib `json.loads`, no repair: a verdict that needs repair counts
    as a judge failure."""
    t = (text or "").strip()
    if "```json" in t:
        t = t.split("```json", 1)[1].rsplit("```", 1)[0].strip()
    try:
        return json.loads(t)
    except Exception:
        return None


def parse_official_verdict(v: Any) -> tuple[dict | None, str]:
    """Upstream's type checks, all of them. A verdict that fails one is UNGRADED with a named
    `invalid_reason`, never silently a wrong answer.

    Every field lives UNDER `Answer Correctness`, the only top-level key the grader prompt names.
    """
    if not isinstance(v, dict):
        return None, "unparseable"
    node = v.get("Answer Correctness")
    if not isinstance(node, dict):
        return None, "missing_answer_correctness"
    if not isinstance(node.get("Explanation"), str):
        return None, "missing_explanation"
    details = node.get("Correctness Details")
    if not isinstance(details, dict):
        return None, "missing_correctness_details"
    if not all(isinstance(k, str) for k in details):
        return None, "details_keys_not_str"
    if not all(isinstance(x, bool) for x in details.values()):
        return None, "details_values_not_bool"
    # Absent means none, as upstream; present, it must be a list of strings, so `null` is malformed.
    excessive = node.get("Excessive Answers", [])
    if not isinstance(excessive, list) or not all(isinstance(x, str) for x in excessive):
        return None, "excessive_malformed"
    return {"details": details, "excessive": excessive}, "ok"


def official_score(details: dict[str, bool], excessive: list[str]) -> dict:
    """Upstream's per-question scoring, exactly. That includes precision 0.0 (not 1.0) on a zero
    denominator, and an empty-set gold answered with no items scoring Fully Correct but F1 0.0."""
    tp = sum(1 for x in details.values() if x)
    fn = len(details) - tp
    fp = len(excessive)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    has_expected = bool(details)
    all_correct = (tp == len(details)) if has_expected else False
    return {
        "precision": precision,
        "recall": recall,
        "f1": metrics.f1(precision, recall),
        "fully_correct": (all_correct or not has_expected) and not excessive,
        "fully_incorrect": has_expected and tp == 0,
        "correct_with_extraneous": (all_correct or not has_expected) and bool(excessive),
        "n_excessive": fp,
    }


class DSQA(Bench):
    name = "dsqa"
    headline = "Fully Correct (assigned denominator)"
    dataset = {
        "url": "https://huggingface.co/api/datasets/google/deepsearchqa/parquet/deepsearchqa/eval/0.parquet",
        "file": "test.parquet",
        # Hub-generated parquet: no stable bytes, so the pin below digests the scoring fields.
        "rows": 900,
        "rows_sha256": "888086ed7f9c294c5e745d05240e6481b5a8537bb39e050adfe5419a0da3551a",
    }
    agent = {
        "max_turns": 25,
        "max_output_tokens": 16000,
        "thinking": True,
        "preserve_thinking": True,
        # Off here: the deliverable is a list of items, so a FOUND/NEXT/OPEN block reads to the
        # grader as more items, and one Excessive Answer forfeits Fully Correct.
        "state_tracker": False,
        "max_wall_s": 2400.0,
        "finalize_reserve_s": 180.0,
    }
    agent_prompts = {"finalize_system_prompt": "finalize_prompt.txt"}
    judge = {
        # Mandated by the benchmark. Its notebook sets nothing else, so Gemini's documented defaults go
        # out explicitly (temperature 1.0, dynamic thinking budget `-1`), not a router's own.
        "model": "openrouter/google/gemini-2.5-flash",
        "temperature": 1.0,
        "max_tokens": None,
        "system": None,
        "prompt": "grader_prompt.txt",
        "extra_body": {"reasoning": {"max_tokens": -1}},
    }
    banned_query = BANNED

    def __init__(self) -> None:
        super().__init__()
        self.briefs: dict[str, str] = {}
        self.llm = None

    def load(self, cache: Path) -> list[Task]:
        rows = read_parquet(self.data_path(cache))
        if len(rows) != self.dataset["rows"]:
            raise SystemExit(f"dsqa: {len(rows)} rows, expected {self.dataset['rows']}")
        tasks, empties = [], []
        for i, r in enumerate(rows):
            gold = str(r["answer"] or "").strip()
            if empty := gold.lower() in EMPTY_GOLD:
                empties.append(i)
                # Upstream's notebook sends "nan" (pandas reads the CSV's literal None as NaN); this
                # sends the file's own "None", not a parser artefact, and the pinned digest hashes it.
                gold = "None"
            extra = {
                "prompt_type": r["answer_type"],
                "category": r["problem_category"],
                "empty_set_gold": empty,
            }
            tasks.append(Task(str(i).zfill(4), r["problem"], gold, extra))
        if empties != EMPTY_SET_INDICES:
            raise SystemExit(
                f"dsqa: empty-gold rows at {empties}, expected {EMPTY_SET_INDICES}. Ids are "
                f"positional, so this file is not the 900-row set the pins describe."
            )
        got = rows_sha256(
            tasks,
            lambda t: [t.question, t.gold, t.extra["prompt_type"], t.extra["category"]],
        )
        if got != self.dataset["rows_sha256"]:
            raise SystemExit(
                f"dsqa: row digest {got} != pinned {self.dataset['rows_sha256']}. Upstream changed a "
                f"question or a gold; a run against these bytes is a different benchmark."
            )
        return tasks

    async def setup(self, retriever, llm, out_dir: Path | None = None) -> None:
        self.llm = llm  # kept for `prepare`, which makes the brief's model call

    def user_prompt(self, t: Task) -> str | None:
        # Built by `prepare`, which the runner awaits first: the brief costs a model call and this
        # hook is sync. No brief: the question goes in verbatim.
        return self.briefs.get(t.id)

    async def prepare(self, t: Task) -> None:
        """Compile the question's brief. One that does not parse, or names no answer shape, is
        dropped: a parse failure loses the brief, never the question."""
        # `.replace`, not `.format`: the prompt's JSON schema is written with literal braces.
        prompt = self.read("brief_prompt.txt").replace("{question}", t.question)
        reply = await self.llm.chat([{"role": "user", "content": prompt}])
        # A failed call is an outage, raised so the row is parked; a refusal just yields no brief.
        if reply.error and reply.error not in MODEL_REFUSALS:
            raise RuntimeError(f"brief call failed: {reply.error}")
        self.prepare_usage[t.id] = reply.usage or {}
        brief = first_json(reply.text or "")
        if not isinstance(brief, dict) or not brief.get("answer_shape"):
            return
        bits = [
            f"Answer shape: {brief['answer_shape']}",
            f"Entity type: {brief.get('entity_type') or 'entity'}",
        ]
        if as_of := brief.get("as_of"):
            bits.append(f"As of: {as_of}")
        # The model's JSON is untrusted in shape too: a malformed condition or register is skipped.
        conditions = brief.get("conditions")
        conds = "\n".join(
            f"  {c.get('id')}: {c.get('text')}"
            for c in (conditions if isinstance(conditions, list) else [])
            if isinstance(c, dict)
        )
        bits.append("Conditions the answer must satisfy:\n" + (conds or "  (none stated)"))
        if isinstance(reg := brief.get("expected_register"), list) and reg:
            bits.append(
                "Documents that would list all qualifying entities at once:\n"
                + "\n".join(f"  - {x}" for x in reg)
            )
        block = "\n".join(bits)
        rule = self.read("register_rule.txt") if brief["answer_shape"] in ("set", "count_and_set") else ""
        self.briefs[t.id] = f"<specification>\n{block}\n</specification>{rule}\n\n{t.question}"

    async def grade(self, t: Task, answer: str, judge) -> dict:
        # Template and fields stripped, as upstream renders them: its template ends at "Rating:".
        prompt = (
            self.read(self.judge["prompt"])
            .strip()
            .format(
                question=t.question.strip(),
                prompt_type=str(t.extra.get("prompt_type") or "").strip(),
                answer=str(t.gold).strip(),
                response=answer.strip(),
            )
        )
        text, n = await judge_text(judge, prompt, self.judge)
        if not text.strip():  # no reply at all is an outage, retried next run, not a verdict
            return {
                "grade": "UNGRADED",
                "graded": False,
                "judge_error": "no judge reply",
                "n_judge_attempts": n,
            }
        parsed, why = parse_official_verdict(parse_official_json(text))
        if parsed is None:
            # Final, not retried: the judge replied, and upstream's parser rejects its verdict.
            return {
                "grade": "UNGRADED",
                "graded": False,
                "invalid_reason": why,
                "n_judge_attempts": n,
            }
        s = official_score(parsed["details"], parsed["excessive"])
        return {
            "grade": "CORRECT" if s["fully_correct"] else "INCORRECT",
            "graded": True,
            "n_judge_attempts": n,
            **s,
        }

    def score(self, results: list[dict], n_assigned: int) -> dict:
        base = metrics.accuracy(results, n_assigned)
        evaluated = [r for r in results if r.get("graded")]
        return {
            "headline": base["accuracy"],
            **base,
            # Macro-averaged over the evaluated rows, as in the paper's section 3.1, with the same
            # quantity over the assigned denominator beside it.
            "f1": metrics.mean([r.get("f1", 0.0) for r in evaluated]),
            "f1_assigned": sum(r.get("f1", 0.0) for r in evaluated) / n_assigned if n_assigned else 0.0,
            "f1_assigned_ci95": metrics.bootstrap_mean_ci([r.get("f1", 0.0) for r in results], n_assigned),
            "fully_incorrect": metrics.mean([float(r.get("fully_incorrect", False)) for r in evaluated]),
            "correct_with_extraneous": metrics.mean(
                [float(r.get("correct_with_extraneous", False)) for r in evaluated]
            ),
            "n_evaluated": len(evaluated),
            "invalid_auto_rater": sum(1 for r in results if r.get("invalid_reason")),
        }


BENCH = DSQA()
