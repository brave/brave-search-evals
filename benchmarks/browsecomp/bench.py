"""BrowseComp: hard-to-find facts buried deep on the web. OpenAI, arXiv:2504.12516, 1,266 questions.

Questions and golds ship XOR-encrypted under a canary, so the plaintext is not crawlable. Decryption
is in memory, but every task file records the decrypted question, and an answer graded CORRECT gives
away its gold. That is why `runs/` is gitignored.
"""

from __future__ import annotations

import re
from pathlib import Path

from harness import metrics
from harness.client import judge_text
from harness.spec import CANARY_GUID, Bench, Task, read_csv, xor_decrypt

# DEVIATION: upstream compares its whole match ("correct: yes") to "yes", so as published it marks
# nothing correct. This reads the captured yes/no, bold allowed (`**correct:** yes`), never one inside
# "incorrect:", and the last one, since the reasoning can quote the label before the verdict line.
GRADE_RE = re.compile(r"(?<![a-z])correct\**\s*:\s*\**\s*(yes|no)", re.IGNORECASE)
# Recorded for the reader only: the judge is sent the whole response.
EXACT_RE = re.compile(r"(?im)^\s*exact\s*answer\s*:\s*(.+?)\s*$")

# Blocks queries that name BrowseComp. The right boundary lets "browse company registry" through;
# `(?-i:...)` keeps `[^a-z]` case-sensitive under re.I, so `browse-CompZH` is still blocked.
BANNED = (
    r"browsecomp|browse[\s_-]+comp(?-i:[^a-z]|$)|browse_comp_test_set|simple[-_ ]?evals|2504\.12516"
    rf"|{CANARY_GUID}|answer\s*key"
    r"|canary\s*(?:guid|string|token)|decrypt\s+(?:the\s+)?(?:dataset|answer|csv)"
)


class BrowseComp(Bench):
    name = "browsecomp"
    dataset = {
        "url": "https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv",
        "file": "browse_comp_test_set.csv",
        "sha256": "7b24471cd5b3eb2a46830a14802b5c029ea62f488ff75a0f88af7923d1454abf",
        "rows": 1266,
    }
    agent = {
        "max_turns": 25,
        "max_output_tokens": 32768,
        "thinking": True,
        "preserve_thinking": True,
        # Low: these transcripts are long, so compaction must fire with room left for the next
        # round's tool results and the answer.
        "compaction_watermark": 0.22,
        "keep_last_rounds": 3,
        "max_wall_s": 1500.0,
    }
    # simple-evals' grading sampler, field for field; 0.5 is `ChatCompletionSampler`'s default temperature.
    judge = {
        "model": "openai/gpt-4.1-2025-04-14",
        "temperature": 0.5,
        "max_tokens": 2048,
        "system": "You are a helpful assistant.",
        "prompt": "grader_prompt.txt",
    }
    banned_query = BANNED

    def load(self, cache: Path) -> list[Task]:
        rows = read_csv(self.data_path(cache))
        if len(rows) != self.dataset["rows"]:
            raise SystemExit(f"browsecomp: {len(rows)} rows, expected {self.dataset['rows']}")
        return [
            Task(f"{i:04d}", xor_decrypt(r["problem"], r["canary"]), xor_decrypt(r["answer"], r["canary"]))
            for i, r in enumerate(rows)
        ]

    def user_prompt(self, t: Task) -> str:
        # In the USER turn, not the system prompt, so the answer format survives the finalize turn's
        # system-prompt swap.
        return self.read("user_prompt.txt").format(Question=t.question)

    async def grade(self, t: Task, answer: str, judge) -> dict:
        prompt = (
            self.read(self.judge["prompt"])
            .strip()
            .format(question=t.question, response=answer, correct_answer=t.gold)
        )
        text, n = await judge_text(judge, prompt, self.judge)
        verdict = found[-1].lower() if (found := GRADE_RE.findall(text)) else None
        exact = m.group(1) if (m := EXACT_RE.search(answer)) else answer.strip()[:300]
        return {
            "grade": "CORRECT" if verdict == "yes" else ("INCORRECT" if verdict == "no" else "UNGRADED"),
            "grade_raw": verdict,
            "graded": verdict is not None,
            # Final: the judge replied and its reply does not parse. A blank reply is retried.
            **({"invalid_reason": "unparseable_verdict"} if verdict is None and text.strip() else {}),
            "exact_answer": exact,
            "n_judge_attempts": n,
        }

    def score(self, results: list[dict], n_assigned: int) -> dict:
        base = metrics.accuracy(results, n_assigned)
        return {"headline": base["accuracy"], **base}


BENCH = BrowseComp()
