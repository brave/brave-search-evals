"""FRAMES: multi-hop questions over 2 to 15 Wikipedia articles. Google, arXiv:2409.12941, 824 questions.

The paper's settings use no search engine (a naive prompt, BM25 over a Wikipedia dump, an oracle
holding the gold articles), and its grader model is retired. This harness searches the live web under a
substitute grader: report retrieval-augmented accuracy on the FRAMES question set.
"""

from __future__ import annotations

import re
from pathlib import Path

from harness import metrics
from harness.client import judge_text
from harness.spec import Bench, Task, read_parquet, rows_sha256

# The grader prompt asks for a `"Decision:"` line; judges decorate it, so the pattern eats leading markup
# and numbering: `**Decision:** TRUE`, `_Decision_: TRUE`, `## Decision: TRUE`, `1. Final Decision: TRUE`.
DECISION_RE = re.compile(
    r"^(?:[^\w\n]|_|\d+[.)])*(?:final\s+)?decision[\"'*_]*\s*:\s*(.+)$", re.MULTILINE | re.IGNORECASE
)
# The verdict word on a decision line, and a negation directly before it ("not true").
VERDICT_RE = re.compile(r"\b(true|false)\b", re.IGNORECASE)
NEGATION_RE = re.compile(r"\b(?:not|isn't|no)\b[\s\"'“”‘’(\[]*$", re.IGNORECASE)

# FRAMES by its dataset path and arXiv id, plus "answer key": bare `frames` is an ordinary word.
BANNED = r"frames[-_\s]?benchmark|google/frames|2409\.12941|answer\s*key"


class Frames(Bench):
    name = "frames"
    dataset = {
        "url": "https://huggingface.co/api/datasets/google/frames-benchmark/parquet/default/test/0.parquet",
        "file": "test.parquet",
        # No file `sha256`: the Hub generates this auto-converted parquet, so its bytes are not a
        # stable artefact. The digest below covers what decides a score: question and gold.
        "rows": 824,
        "rows_sha256": "300b0e4ceb243ca2524afee1e2b225d0371cff20a6bc5d2d3e32b1f2d90b6b36",
    }
    agent = {
        "max_turns": 25,
        "max_output_tokens": 32768,
        "thinking": True,
        "preserve_thinking": True,
        # Off: FRAMES answers are short values, so a tracker block in the reply is far likelier to be
        # mistaken for the answer than to be worth its context.
        "state_tracker": False,
    }
    judge = {
        # The paper's grader model is retired, so this is a SUBSTITUTE: no FRAMES number here is
        # comparable to a published one. The grader moves the score, hence a dated snapshot.
        "model": "openai/gpt-4.1-2025-04-14",
        "official_model": "gemini-pro-1.5-0514",
        # The paper gives the prompt but no call parameters: these three are our choice.
        "temperature": 0.0,
        "max_tokens": 2048,
        "system": "You are a helpful assistant.",
        "prompt": "grader_prompt.txt",
    }
    banned_query = BANNED

    def load(self, cache: Path) -> list[Task]:
        rows = read_parquet(self.data_path(cache))
        if len(rows) != self.dataset["rows"]:
            raise SystemExit(f"frames: {len(rows)} rows, expected {self.dataset['rows']}")
        if (got := rows_sha256(rows, lambda r: [r["Prompt"], r["Answer"]])) != self.dataset["rows_sha256"]:
            raise SystemExit(f"frames: row digest {got} != pinned {self.dataset['rows_sha256']}")
        return [
            Task(f"{i:04d}", r["Prompt"], r["Answer"], {"reasoning_types": r.get("reasoning_types")})
            for i, r in enumerate(rows)
        ]

    async def grade(self, t: Task, answer: str, judge) -> dict:
        # No `.strip()`: the template goes out as the file is, trailing newline included.
        prompt = self.read(self.judge["prompt"]).format(
            question=t.question, predicted_answer=answer, ground_truth_answer=t.gold
        )
        text, n = await judge_text(judge, prompt, self.judge)
        # The LAST decision line decides. One it cannot read, or that negates its verdict ("Decision:
        # not **true**"), leaves no verdict: reading it, or an earlier line, could score CORRECT.
        last = [m.group(1) for m in DECISION_RE.finditer(text)][-1:]
        line = re.sub(r"[*_]", "", last[0]) if last else ""
        v = VERDICT_RE.search(line)
        ok = v.group(1).lower() == "true" if v and not NEGATION_RE.search(line[: v.start()]) else None
        return {
            "grade": "CORRECT" if ok else ("INCORRECT" if ok is False else "UNGRADED"),
            "graded": ok is not None,
            # Final: the judge replied and its reply does not parse. A blank reply is retried.
            **({"invalid_reason": "unparseable_verdict"} if ok is None and text.strip() else {}),
            "n_judge_attempts": n,
        }

    def score(self, results: list[dict], n_assigned: int) -> dict:
        base = metrics.accuracy(results, n_assigned)
        buckets: dict[str, list[bool]] = {}
        for r in results:
            # A question has one or more "|"-separated reasoning types, and counts in each.
            for rt in str((r.get("extra") or {}).get("reasoning_types") or "?").split("|"):
                buckets.setdefault(rt.strip(), []).append(r.get("grade") == "CORRECT")
        return {
            "headline": base["accuracy"],
            **base,
            "accuracy_by_reasoning_type": metrics.by_bucket(buckets),
        }


BENCH = Frames()
