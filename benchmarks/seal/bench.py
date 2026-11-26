"""SealQA — questions whose search results conflict. Virginia Tech, arXiv:2506.01062, 111 + 254 questions.

Runs two of its three official splits; the third, LongSeal, hands the model the documents. The two
are not interchangeable: `seal-0` is the 111 questions refined until frontier models with browsing
failed every attempt, and `seal-hard` the broader 254 that contain them. Published numbers are per split,
so report two boards and never pool them. `--subset` picks one; the task id carries the split, so
their task files cannot collide.
"""

from __future__ import annotations

from pathlib import Path

from harness import metrics
from harness.client import judge_text
from harness.spec import Bench, Task, fetch, read_parquet

# The task-id prefix of each split.
ID_PREFIX = {"seal-0": "s0", "seal-hard": "sh"}

# Matched against the agent's own queries, so it names only SealQA itself: bare `seal` or a generic
# `benchmark` would block the ordinary world-fact searches these questions need.
BANNED = r"sealqa|vtllms|2506\.01062"


class Seal(Bench):
    name = "seal"
    dataset = {
        "url": "https://huggingface.co/datasets/vtllms/sealqa/resolve/{rev}/{split}.parquet",
        # Upstream's "update 041126" snapshot (4 November 2026). The authors revise golds monthly, so a
        # score belongs to this revision: re-pin to compare with a later leaderboard.
        "revision": "0e75db526ad93dd039714897b7631afc03510e30",
        "splits": ["seal-0", "seal-hard"],
        "rows": {"seal-0": 111, "seal-hard": 254},
        "sha256": {
            "seal-0": "89c729bd0a13c56847bb30cbdce1e091f7b832bbe9929d3744357cedcf4e33be",
            "seal-hard": "b13fbacabac4b055dcabfae161df4dc661e31e915507324790779d107ab53e7e",
        },
    }
    subset = "seal-0"  # the default split; `--subset seal-hard` picks the other
    agent = {
        "max_turns": 25,
        "max_output_tokens": 16000,
        "thinking": True,
        "preserve_thinking": True,
    }
    # The official notebook's call: one user turn, no system message. It names the `gpt-4o-mini`
    # alias; this is its dated snapshot, so an alias move cannot change the grader.
    judge = {
        "model": "openai/gpt-4o-mini-2024-07-18",
        "temperature": 0.0,
        "max_tokens": 1024,
        "system": None,
        "prompt": "grader_prompt.txt",
    }
    banned_query = BANNED

    def load(self, cache: Path) -> list[Task]:
        d, split = self.dataset, self.subset
        tag, n_rows = ID_PREFIX[split], d["rows"][split]
        url = d["url"].format(rev=d["revision"], split=split)
        rows = read_parquet(fetch(url, cache / self.name / f"{split}.parquet", sha256=d["sha256"][split]))
        if len(rows) != n_rows:
            raise SystemExit(f"seal: {len(rows)} rows in {split}, expected {n_rows}")
        return [
            Task(
                f"{tag}-{i:04d}",
                r["question"],
                r["answer"],
                {
                    "freshness": r.get("freshness"),
                    "question_types": r.get("question_types"),
                    "subset": split,
                },
            )
            for i, r in enumerate(rows)
        ]

    async def grade(self, t: Task, answer: str, judge) -> dict:
        prompt = (
            self.read(self.judge["prompt"])
            .strip()
            .format(question=t.question, target=t.gold, predicted_answer=answer)
        )
        text, n = await judge_text(judge, prompt, self.judge)
        letter, rung = metrics.parse_abc(text)
        return {
            "grade": metrics.ABC_LABEL.get(letter, "UNGRADED"),
            "grade_raw": letter,
            "graded": letter is not None,
            # An unparseable reply is an outcome, not an outage, so it is final; a blank one is retried.
            **({"invalid_reason": "unparseable_verdict"} if letter is None and text.strip() else {}),
            "judge_parse": rung,
            "n_judge_attempts": n,
        }

    def score(self, results: list[dict], n_assigned: int) -> dict:
        # DEVIATION: over every ASSIGNED question, so an unscored row is a zero by construction: stricter than
        # upstream's `sum(g == 'A') / len(grade)`, which divides by whatever predictions it was given.
        n_correct = sum(1 for r in results if r.get("grade_raw") == "A")
        n_incorrect = sum(1 for r in results if r.get("grade_raw") == "B")
        lo, hi = metrics.wilson_ci(n_correct, n_assigned)
        return {
            "headline": n_correct / n_assigned if n_assigned else 0.0,
            "judge_parse_rungs": metrics.tally(results, "judge_parse"),
            "accuracy": n_correct / n_assigned if n_assigned else 0.0,
            "accuracy_ci95": [lo, hi],
            "subset": self.subset,
            "n_correct": n_correct,
            "n_incorrect": n_incorrect,
            # A residual over every assigned question, so ungraded and missing rows are in here too,
            # not only the judge's NOT_ATTEMPTED verdicts.
            "not_attempted": (n_assigned - n_correct - n_incorrect) / n_assigned if n_assigned else 0.0,
            "n_assigned": n_assigned,
        }


BENCH = Seal()
