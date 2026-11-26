"""FinanceAgent v2: financial research grounded in SEC filings. Vals AI, arXiv:2508.00828, 27 questions.

Two limits on what the score means:
  * These are the 27 questions of the PUBLIC split. Vals AI's leaderboard is scored on a private
    450-question test split, so this is not the leaderboard number.
  * Upstream gives the agent six tools (web search, EDGAR search, HTML parsing, stored-result
    retrieval, price history and a CALCULATOR). This harness gives one `search_web` and no
    calculator, on a benchmark whose answers are arithmetic over filing figures.

The headline is Vals AI's published metric (`vals.ai/benchmarks/fabv2`, "Grading"): Partial Credit,
the severity-weighted share of rubric criteria met, and zero when any `must_pass` criterion (its
"dealbreaker") fails. All-Pass, its secondary metric, is `all_criteria_rate`. Vals grades with a
three-model jury (GPT-5.4, Gemini-3.1-Pro, Claude Sonnet 4.6) under a prompt it does not publish,
and reports the mean of three runs; this grades one run, with one substitute judge and its own prompt.
"""

from __future__ import annotations

import json
from pathlib import Path

from harness import metrics
from harness.client import judge_json
from harness.spec import Bench, Task, read_csv

# One verdict per criterion, keyed by its 0-based `index` rather than list position, so a short or
# reordered reply still scores the right criteria.
RUBRIC_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "met": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": ["index", "met", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}

# Word-bounded: "rivals AI" and "intervals AI" are ordinary queries; "vals.ai" is the vendor's site.
BANNED = r"\bvals[-_.\s]?ai\b|finance[-_\s]?agent|2508\.00828|answer\s*key|rubric"


class FinanceAgent(Bench):
    name = "financeagent"
    headline = "Partial Credit"
    dataset = {
        # Pinned to a commit, not `main`: upstream has since edited eight criteria in five of these
        # rubrics (three corrected values, five `must_pass` flags removed).
        "url": "https://raw.githubusercontent.com/vals-ai/finance-agent-v2/"
        "bb460b524472ae0955abdf243bbbac06958dc8c9/data/public.csv",
        "file": "public_v2.csv",
        "sha256": "27b48c08a6099bc076b4194cac7cefe295082b9aedcbc67f4fedfa70468b427e",
        "rows": 27,
        "subset": "v2",
        # The date upstream's system prompt states, not the wall clock: a figure from a later fiscal
        # period is wrong here, even if it is more current.
        "as_of": "March 1, 2026",
    }
    agent = {
        "max_turns": 25,
        "max_output_tokens": 24000,
        "thinking": True,
        "preserve_thinking": True,
    }
    judge = {
        # A SUBSTITUTE with its own prompt, since Vals publishes neither its jury's prompt nor any
        # grading code. A dated snapshot, since the `gpt-4.1` alias can be repointed to a newer model.
        "model": "openai/gpt-4.1-2025-04-14",
        "official_model": "jury: gpt-5.4 + gemini-3.1-pro + claude-sonnet-4.6",
        "temperature": None,
        "max_tokens": 8192,
        "system": None,
        "prompt": "grader_prompt.txt",
    }
    banned_query = BANNED

    def __init__(self) -> None:
        super().__init__()
        # The date upstream states replaces the wall clock in the system prompt's `{today}`.
        self.today = self.dataset["as_of"]

    def load(self, cache: Path) -> list[Task]:
        rows = read_csv(self.data_path(cache))
        if len(rows) != self.dataset["rows"]:
            raise SystemExit(f"financeagent: {len(rows)} rows, expected {self.dataset['rows']}")
        tasks = []
        for i, r in enumerate(rows):
            crits = [
                {
                    "text": c["criteria"],
                    # Upstream's own `modifiers`: `severity` is 1, 2 or 3, and `must_pass` is a value
                    # of `category`, not a field of its own.
                    "severity": float((c.get("modifiers") or {}).get("severity", 1.0)),
                    "must_pass": (c.get("modifiers") or {}).get("category") == "must_pass",
                }
                for c in json.loads(r["Rubric"])
            ]
            tasks.append(Task(f"{i:03d}", r["Question"], crits, {"question_type": r.get("Question Type")}))
        return tasks

    async def grade(self, t: Task, answer: str, judge) -> dict:
        criteria = "\n".join(f"{i}. {c['text']}" for i, c in enumerate(t.gold))
        prompt = self.read(self.judge["prompt"]).format(
            question=t.question, criteria=criteria, response=answer
        )
        v, n = await judge_json(judge, prompt, RUBRIC_SCHEMA, "rubric_verdicts", self.judge)
        n_total = len(t.gold)
        if not v or not isinstance(v.get("verdicts"), list):
            # `n_criteria` even here, so `rubric_score_micro` counts a failed judge's criteria as unmet
            # instead of dropping them.
            return {
                "grade": "UNGRADED",
                "graded": False,
                "n_criteria": n_total,
                "n_judge_attempts": n,
            }
        # A missing or out-of-range verdict counts as NOT MET; a repeated index scores once.
        valid = [x for x in v["verdicts"] if isinstance(x.get("index"), int) and 0 <= x["index"] < n_total]
        met = {x["index"] for x in valid if x.get("met") is True}
        # A criterion judged both ways is a broken verdict, like an unparseable one: retried, never scored.
        if met & {x["index"] for x in valid if x.get("met") is not True}:
            return {
                "grade": "UNGRADED",
                "graded": False,
                "n_criteria": n_total,
                "n_judge_attempts": n,
                "judge_error": "contradictory verdicts for one criterion",
            }
        weight = sum(c["severity"] for c in t.gold)
        earned = sum(c["severity"] for i, c in enumerate(t.gold) if i in met)
        must_pass_met = all(i in met for i, c in enumerate(t.gold) if c["must_pass"])
        return {
            "grade": "CORRECT" if n_total and len(met) == n_total else "INCORRECT",
            "graded": True,
            "partial_credit": earned / weight if must_pass_met and weight else 0.0,
            "rubric_score": len(met) / n_total if n_total else 0.0,
            "rubric_score_severity_weighted": earned / weight if weight else 0.0,
            "verdicts": v["verdicts"],  # the judge's per-criterion reasons, so a grade can be audited
            "must_pass_met": must_pass_met,
            "n_met": len(met),
            "n_criteria": n_total,
            "n_judge_attempts": n,
        }

    def score(self, results: list[dict], n_assigned: int) -> dict:
        credit = [r.get("partial_credit", 0.0) for r in results]
        scores = [r.get("rubric_score", 0.0) for r in results]
        weighted = [r.get("rubric_score_severity_weighted", 0.0) for r in results]
        headline = sum(credit) / n_assigned if n_assigned else 0.0
        n_all_pass = sum(1 for r in results if r.get("grade") == "CORRECT")
        n_met = sum(r.get("n_met", 0) for r in results)
        n_crit = sum(r.get("n_criteria", 0) for r in results)
        return {
            "headline": headline,
            "headline_ci95": metrics.bootstrap_mean_ci(credit, n_assigned),
            "partial_credit": headline,
            # Diagnostics over the same denominator: the rubric with neither modifier, then each alone.
            "rubric_score_macro": sum(scores) / n_assigned if n_assigned else 0.0,
            "rubric_score_severity_weighted": sum(weighted) / n_assigned if n_assigned else 0.0,
            "must_pass_all_rate": (
                sum(1 for r in results if r.get("must_pass_met")) / n_assigned if n_assigned else 0.0
            ),
            # Micro, so a 14-criterion question outweighs a 3-criterion one, where the macro score
            # weighs them equally. Over the rows present: a missing row's rubric is unknown here.
            "rubric_score_micro": n_met / n_crit if n_crit else 0.0,
            # Vals' secondary metric, All-Pass: every criterion met.
            "all_criteria_rate": n_all_pass / n_assigned if n_assigned else 0.0,
            "all_criteria_ci95": list(metrics.wilson_ci(n_all_pass, n_assigned)),
            "n_assigned": n_assigned,
            "subset": self.dataset["subset"],
            "as_of": self.today,
        }


BENCH = FinanceAgent()
