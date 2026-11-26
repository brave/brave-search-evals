"""HLE — Humanity's Last Exam, text-only, with search. CAIS and Scale AI, arXiv:2501.14249, 2,158 questions.

Two departures from the official setup, and one access note:
  * The official judge is `o3-mini-2025-01-31`, which is not the default because not every account
    can reach it; pass `--judge openai/o3-mini-2025-01-31` if yours can. A score graded by anything
    else is not comparable to the leaderboard, and the summary names the grader that ran.
  * The leaderboard runs HLE CLOSED-BOOK. This harness searches, so its scores are not comparable either.
  * `cais/hle` is gated: accept its terms and set `HF_TOKEN`. Its text-only rows must match a
    pinned digest of their ids, questions and golds.
"""

from __future__ import annotations

from pathlib import Path

from harness import metrics
from harness.client import judge_json
from harness.spec import CANARY_GUID, Bench, Task, read_parquet, rows_sha256

# Upstream's `ExtractedAnswer`, all five fields, strict. A regex over free text silently scores every
# unparseable verdict as "no", which reads as a weak answerer instead of as a broken judge.
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "extracted_final_answer": {"type": "string"},
        "reasoning": {"type": "string"},
        "correct": {"type": "string", "enum": ["yes", "no"]},
        "confidence": {"type": "integer"},
        "strict": {"type": "boolean"},
    },
    "required": [
        "extracted_final_answer",
        "reasoning",
        "correct",
        "confidence",
        "strict",
    ],
    "additionalProperties": False,
}

# `\bhle`: "Kohle dataset" is an ordinary query.
BANNED = (
    r"humanity.?s[-_\s]*last[-_\s]*exam|cais/hle|hle[-_]?verified|lastexam|2501\.14249"
    r"|\bhle\s+(?:answer|answers|dataset|benchmark|gold)"
)


class HLE(Bench):
    name = "hle"
    dataset = {
        # The gated set, at a pinned revision.
        "url": "https://huggingface.co/datasets/cais/hle/resolve/5a81a4c7271a2a2a312b9a690f0c2fde837e4c29"
        "/data/test-00000-of-00001.parquet",
        "file": "test.parquet",
        "token_env": "HF_TOKEN",
        "rows": 2158,  # text-only: 2,500 minus the 342 image rows, which are EXCLUDED, not failed
        # Of the [id, question, answer] rows sorted by id.
        "rows_sha256": "0ea5cb481855c6cb0bf9443365e162d2fb3be3438540a493c91704c55e0e8368",
    }
    agent = {
        "max_turns": 25,
        "max_output_tokens": 16000,
        "thinking": True,
        "preserve_thinking": True,
        "max_wall_s": 2700.0,
    }
    # The finalize turn swaps out the system prompt, and HLE's Explanation/Answer/Confidence format
    # with it; this re-attaches the format alone, since that turn has no search tool.
    agent_prompts = {"finalize_system_prompt": "finalize_prompt.txt"}
    judge = {
        # The default and the official judge are both reasoning models: upstream's
        # `max_completion_tokens=4096` is the output budget, sent as each API spells it.
        "model": "openai/gpt-5.4-2026-03-05",
        "official_model": "o3-mini-2025-01-31",
        "temperature": None,
        "max_tokens": 4096,
        "system": None,
        "prompt": "grader_prompt.txt",
    }
    banned_query = BANNED

    def load(self, cache: Path) -> list[Task]:
        rows = read_parquet(self.data_path(cache))
        if missing := {"id", "question", "answer", "answer_type", "category"} - set(rows[0]):
            raise SystemExit(f"hle: missing columns {sorted(missing)}")
        # Image rows are DROPPED, not scored wrong: the leaderboard's text-only tab has the same
        # denominator.
        rows = [r for r in rows if not r.get("image")]
        # The denominator is part of the score, so a different row count is a different benchmark.
        if len(rows) != self.dataset["rows"]:
            raise SystemExit(
                f"hle: {len(rows)} text-only rows, expected {self.dataset['rows']}. The gated set "
                f"has moved since the pin: re-pin `rows` and `rows_sha256`."
            )
        if not any(CANARY_GUID in str(r.get("canary", "")) for r in rows[:50]):
            raise SystemExit("hle: canary GUID absent from the first 50 rows — this is not HLE")
        want = self.dataset["rows_sha256"]
        by_id = sorted(rows, key=lambda r: str(r["id"]))
        if (got := rows_sha256(by_id, lambda r: [str(r["id"]), r["question"], r["answer"]])) != want:
            raise SystemExit(
                f"hle: row digest {got} != pinned {want}: the ids, questions or golds differ from the "
                f"pinned set's. The gated set has moved since the pin: re-pin `rows_sha256`."
            )
        return [
            Task(
                str(r["id"]),
                r["question"],
                r["answer"],
                {"answer_type": r.get("answer_type"), "category": r.get("category")},
            )
            for r in rows
        ]

    async def grade(self, t: Task, answer: str, judge) -> dict:
        # The whole reply goes to the judge: extracting the answer is its job (`extracted_final_answer`).
        # Multiple choice needs no branch: the options are inline and the format line elicits a letter.
        prompt = (
            self.read(self.judge["prompt"])
            .strip()
            .format(question=t.question, response=answer, correct_answer=t.gold)
        )
        verdict, n = await judge_json(judge, prompt, JUDGE_SCHEMA, "ExtractedAnswer", self.judge)
        if not verdict:
            return {"grade": "UNGRADED", "graded": False, "n_judge_attempts": n}
        # DEVIATION: exactly "yes" or "no". Upstream's `"yes" in correct` leans on its schema, which a backend
        # without strict structured output does not enforce.
        raw = str(verdict.get("correct", "")).strip().lower()
        ok = raw == "yes" if raw in ("yes", "no") else None
        return {
            "grade": "CORRECT" if ok else ("INCORRECT" if ok is False else "UNGRADED"),
            "graded": ok is not None,
            "extracted_answer": verdict.get("extracted_final_answer"),
            "confidence": verdict.get("confidence"),  # recorded as given: nothing scores it
            "n_judge_attempts": n,
        }

    def score(self, results: list[dict], n_assigned: int) -> dict:
        base = metrics.accuracy(results, n_assigned)
        buckets: dict[str, list[bool]] = {}
        for r in results:
            category = str((r.get("extra") or {}).get("category") or "?")
            buckets.setdefault(category, []).append(r.get("grade") == "CORRECT")
        return {
            "headline": base["accuracy"],
            **base,
            "accuracy_by_category": metrics.by_bucket(buckets),
        }


BENCH = HLE()
