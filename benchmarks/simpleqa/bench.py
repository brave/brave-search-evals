"""SimpleQA — short factual questions, one right answer. OpenAI, arXiv:2411.04368, 4,326 questions.

Single-search: one retrieval call on the question verbatim, then one answer turn. These are
single-fact questions, so the question is already a strong query, and there is nothing for an agent
loop to decompose.

Not comparable to OpenAI's table: simple-evals runs this closed-book, and this harness adds
retrieval. Report it as retrieval-augmented factuality on the SimpleQA question set.
"""

from __future__ import annotations

from pathlib import Path

from harness import metrics
from harness.client import judge_text
from harness.spec import Bench, Task, read_csv


class SimpleQA(Bench):
    name = "simpleqa"
    mode = "single"
    headline = "SimpleQA F1"
    dataset = {
        "url": "https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv",
        "file": "simple_qa_test_set.csv",
        # The blob is UNVERSIONED, so row count and column names are not enough: a silent re-upload
        # with one changed answer has the same shape. The digest is the only identity it has.
        "sha256": "feee3f7e7db3617e94e8fcf1977b756ec420ef8568f4e0fcbbe0e92e9d5fc032",
        "rows": 4326,
    }
    # Reasoning shares the completion budget, so leave room for the final answer after it.
    agent = {"max_output_tokens": 8192, "thinking": True}
    # simple-evals' grading sampler, field for field; 0.5 is `ChatCompletionSampler`'s default temperature.
    judge = {
        "model": "openai/gpt-4.1-2025-04-14",
        "temperature": 0.5,
        "max_tokens": 2048,
        "system": "You are a helpful assistant.",
        "prompt": "grader_prompt.txt",
    }
    # No `banned_query`: single-search sends the question verbatim, so there is no agent query to screen.

    def load(self, cache: Path) -> list[Task]:
        rows = read_csv(self.data_path(cache))
        if len(rows) != self.dataset["rows"]:
            raise SystemExit(f"simpleqa: {len(rows)} rows, expected {self.dataset['rows']}")
        # Ids are row indices, so a re-upload that reordered rows would re-point every id at another
        # question; the digest above catches it.
        return [Task(f"{i:04d}", r["problem"], r["answer"]) for i, r in enumerate(rows)]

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
        labels = [r["grade_raw"] for r in results if r.get("graded") and r.get("grade_raw")]
        n_correct, n_incorrect = labels.count("A"), labels.count("B")
        # A harness failure or a missing row counts as WRONG, not as an abstention: an abstention is
        # the cheaper label under this F1, so the reverse would let a broken judge lift the score.
        n_incorrect += n_assigned - len(labels)
        f1 = metrics.simpleqa_f1(n_correct, n_incorrect, n_assigned)
        attempted = n_correct + n_incorrect
        return {
            "headline": f1,
            "f1": f1,
            # Resamples questions only: it does not cover judge or answerer sampling variance.
            "f1_ci95": metrics.bootstrap_f1_ci(labels, n_assigned),
            "n_unscored": n_assigned - len(labels),
            "correct": n_correct / n_assigned,
            "incorrect": n_incorrect / n_assigned,
            "not_attempted": (n_assigned - attempted) / n_assigned,
            "accuracy_given_attempted": n_correct / attempted if attempted else 0.0,
            "n_correct": n_correct,
            "n_assigned": n_assigned,
            "judge_parse_rungs": metrics.tally(results, "judge_parse"),
        }


BENCH = SimpleQA()
