"""DRACO: deep-research reports graded on a rubric. Perplexity, arXiv:2602.11685, 100 tasks.

3,934 criteria across the 100 tasks, one judge call each, graded MET or UNMET against the report.
The score is the summed weight of the MET criteria over the total positive weight, clamped to [0, 1]:
`aggregate()` in the rubric library the paper grades with.

Three things specific to a report benchmark:
  * Reasoning off for the finalize turn (`finalize_thinking = False`). Reasoning and long-form
    writing share one completion budget, and the graded artefact is a long document; OpenAI's
    reasoning models and Anthropic, which cannot switch it off, are sent effort `low` and still
    reason, and OpenRouter keeps the model's default. Reasoning stays on for the search turns,
    where it is what makes the model use the retriever at all.
  * DEVIATION: ONE grading pass, where the paper's protocol averages five.
  * A coverage checkpoint on the agent's first voluntary stop (`gap_check_on_stop`): coverage of the
    requested deliverables is a whole axis of the rubric.

A criterion the judge could not grade leaves the whole row ungraded, so the runner parks it and
grades it again: a graded row has a verdict on every criterion.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from harness import metrics
from harness.client import judge_json
from harness.spec import Bench, Task

# The rubric's own section ids, matched verbatim against each criterion's `section`; every one of
# the 100 rubrics has all four.
AXES = (
    "factual-accuracy",
    "breadth-and-depth-of-analysis",
    "presentation-quality",
    "citation-quality",
)

# Upstream's `PerCriterionOutput`: `explanation` first, so the judge justifies before it decides.
VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "explanation": {"type": "string"},
        "criterion_status": {"type": "string", "enum": ["MET", "UNMET"]},
    },
    "required": ["explanation", "criterion_status"],
    "additionalProperties": False,
}

# DRACO's dataset paths, arXiv id and the start of its paper title. Never bare `draco`: it is also a
# constellation and a name.
BANNED = (
    r"perplexity[-\s]?ai/draco|draco\s+benchmark|draco\s+(?:dataset|rubric|eval)"
    r"|2602\.11685|deep\s+research\s+accuracy,?\s+completeness"
    r"|hf\.co/datasets/perplexity|huggingface.*draco"
)

# One judge call per criterion, ~39 per task, so the default eight tasks in flight would mean ~300
# calls at once; one verdict lost to rate limiting re-grades the whole row, so the fan-out is capped.
JUDGE_GATE = asyncio.Semaphore(16)


def clamp(x: float) -> float:
    return min(1.0, max(0.0, x))


class Draco(Bench):
    name = "draco"
    headline = "normalized score"
    dataset = {
        "url": "https://huggingface.co/datasets/perplexity-ai/draco/resolve/"
        "ce076749809027649ebd331bcb70f42bf720d387/test.jsonl",
        "file": "test.jsonl",
        "sha256": "e35bfe78cd827fa1d541b79fbc7bc7b91966d3227d8742c83e99d26d4ac4679a",
        "rows": 100,
        "criteria": 3934,
    }
    agent = {
        "max_turns": 25,
        "max_output_tokens": 16000,
        "thinking": True,
        "finalize_thinking": False,
        "preserve_thinking": True,
        "gap_check_on_stop": True,
        "min_answer_chars": 1500,  # only under --no-gap-check: the checkpoint forces the answer first
        "compaction_watermark": 0.78,
        "keep_last_rounds": 4,
        "max_wall_s": 1800.0,
        "finalize_reserve_s": 300.0,
        "ledger_max_tokens": 8000,
        "ledger_max_chars": 32000,
    }
    agent_prompts = {
        "force_answer_msg": "force_answer_prompt.txt",
        "gap_check_prompt": "gap_check_prompt.txt",
        "ledger_prompt": "ledger_prompt.txt",
    }
    judge = {
        # The paper's primary judge is Gemini-3-Pro. GPT-5.2 is the alternative its own appendix
        # reports, and it grades every system LOWER than the primary: the conservative swap.
        "model": "openai/gpt-5.2-2025-12-11",
        "official_model": "gemini-3-pro",
        # The paper's settings for this judge (Table 16): temperature 0 at reasoning effort none.
        "temperature": 0.0,
        "max_tokens": 2048,  # ours: the rubric library sets no output limit
        # `grade` puts grader_prompt.txt here: upstream sends it as the SYSTEM turn
        # (`DEFAULT_SYSTEM_PROMPT`, verbatim), one criterion per user turn.
        "system": None,
        "prompt": "grader_prompt.txt",
        # The paper's effort for this judge. Another effort would be another grader.
        "reasoning_effort": "none",
    }
    banned_query = BANNED

    def load(self, cache: Path) -> list[Task]:
        lines = self.data_path(cache).read_text(encoding="utf-8").splitlines()
        rows = [json.loads(ln) for ln in lines if ln.strip()]
        if len(rows) != self.dataset["rows"]:
            raise SystemExit(f"draco: {len(rows)} rows, expected {self.dataset['rows']}")
        tasks = []
        for r in rows:
            # `answer` is the rubric, JSON-encoded.
            crits = [
                {
                    "id": c["id"],
                    "requirement": c["requirement"],
                    "weight": int(c["weight"]),
                    "section": s["id"],
                    "section_title": s.get("title"),
                }
                for s in json.loads(r["answer"])["sections"]
                for c in s["criteria"]
            ]
            tasks.append(Task(str(r["id"]), r["problem"], crits, {"domain": r.get("domain")}))
        if (total := sum(len(t.gold) for t in tasks)) != self.dataset["criteria"]:
            raise SystemExit(f"draco: {total} criteria, expected {self.dataset['criteria']}")
        return tasks

    async def grade(self, t: Task, answer: str, judge) -> dict:
        profile = {**self.judge, "system": self.read(self.judge["prompt"])}

        async def grade_criterion(c: dict) -> tuple[dict, str | None, int]:
            kind = "negative" if c["weight"] < 0 else "positive"
            # Upstream `PerCriterionGrader`'s user turn, byte for byte.
            prompt = (
                f"<criterion_type>\n{kind}\n</criterion_type>\n\n"
                f"<criterion>\n{c['requirement']}\n</criterion>\n\n"
                f"<query>{t.question}</query>\n\n"
                f"<response>\n{answer}\n</response>"
            )
            async with JUDGE_GATE:
                v, n = await judge_json(judge, prompt, VERDICT_SCHEMA, "per_criterion_output", profile)
            # A backend that ignores `strict` may say "Met"; anything off the enum is a lost verdict.
            status = str((v or {}).get("criterion_status") or "").strip().upper()
            return c, status if status in ("MET", "UNMET") else None, n

        graded = await asyncio.gather(*(grade_criterion(c) for c in t.gold))
        verdicts = [(c, s) for c, s, _ in graded]
        # The most attempts any one criterion needed, so `n_judge_attempts` means what it does elsewhere.
        attempts = max((n for _, _, n in graded), default=1)
        # A lost verdict is not scored as UNMET, which would pass a negative criterion.
        if lost := sum(1 for _, s in verdicts if s is None):
            return {
                "grade": "UNGRADED",
                "graded": False,
                "judge_error": f"{lost} of {len(verdicts)} criteria ungraded",
                "n_judge_attempts": attempts,
            }
        raw = sum(c["weight"] for c, s in verdicts if s == "MET")
        pos_total = sum(max(0, c["weight"]) for c in t.gold)
        neg_total = sum(abs(c["weight"]) for c in t.gold if c["weight"] < 0)
        # Upstream's `aggregate()`; its all-negative branch never fires on the pinned 100 tasks.
        if pos_total > 0:
            normalized = clamp(raw / pos_total)
        elif neg_total > 0:
            normalized = clamp(1.0 + raw / neg_total)
        else:
            normalized = 0.0
        by_axis = {}
        for axis in AXES:
            sub = [(c, s) for c, s in verdicts if c["section"] == axis]
            pt = sum(max(0, c["weight"]) for c, _ in sub)
            by_axis[axis] = clamp(sum(c["weight"] for c, s in sub if s == "MET") / pt) if pt else None
        # Satisfied = a positive criterion MET, or a negative one UNMET.
        pass_rate = metrics.mean([float((c["weight"] > 0) == (s == "MET")) for c, s in verdicts])
        return {
            # A label for the record only: the headline is the mean `normalized_score`.
            "grade": "CORRECT" if normalized >= 1.0 else "INCORRECT",
            "graded": True,
            "normalized_score": normalized,
            "pass_rate": pass_rate,
            "by_axis": by_axis,
            "n_criteria": len(t.gold),
            "n_judge_attempts": attempts,
        }

    def score(self, results: list[dict], n_assigned: int) -> dict:
        # A missing task scores 0.0: the mean is over the assigned denominator.
        scores = [r.get("normalized_score", 0.0) for r in results]
        mean_score = sum(scores) / n_assigned if n_assigned else 0.0
        axes = {}
        for a in AXES:
            # Over the tasks scored on the axis, a different denominator from the headline's, so
            # each axis carries its own count.
            vals = [r["by_axis"][a] for r in results if (r.get("by_axis") or {}).get(a) is not None]
            axes[a] = {"score": metrics.mean(vals), "n_tasks": len(vals)} if vals else None
        return {
            "headline": mean_score,
            "headline_ci95": metrics.bootstrap_mean_ci(scores, n_assigned),
            "normalized_score": mean_score,
            "pass_rate_macro": (
                sum(r.get("pass_rate", 0.0) for r in results) / n_assigned if n_assigned else 0.0
            ),
            "by_axis": axes,
            "n_assigned": n_assigned,
        }


BENCH = Draco()
