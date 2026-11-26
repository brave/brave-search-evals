"""SimpleQA Verified: a cleaned-up subset of SimpleQA. Google DeepMind, arXiv:2509.07968, 1,000 questions.

The answer prompt is byte-identical to SimpleQA's; the GRADER is not. This benchmark's reference
grader has its own prompt, parser and call shape, so a difference between the two boards is a
difference in the question set AND in the grader.

Two things to read before the number:
  * The benchmark is no-tools BY DESIGN: its paper calls it "a more reliable benchmark for
    measuring parametric factuality, designed to be evaluated without any tools (i.e. search)". This
    harness adds retrieval, so this is retrieval-augmented factuality on its question set, never a
    SimpleQA Verified score, and never beside the paper's, Kaggle's or Epoch AI's tables.
  * Its 1,000 rows are drawn from SimpleQA's 4,326 (joined on `original_index`), some rewritten, so
    the two boards are not independent evidence, and some of their golds differ.
"""

from __future__ import annotations

import re
from pathlib import Path

from harness import metrics
from harness.client import judge_text
from harness.spec import Bench, Task, read_csv

# The rungs of `parse_verdict`, in the order it tries them. The bare letter is case-SENSITIVE, as
# the Kaggle starter's regex is: a lone "a" is not a verdict there either.
BARE_RE = re.compile(r"[ABC]")
# Not followed by a word on the same line: "Verdict: A response naming the wrong city..." has no letter.
LABELLED_RE = re.compile(r"\b(?:grade|verdict)\s*[:=]\s*\**\s*(?-i:([ABC]))\b(?![ \t]+\w)", re.IGNORECASE)
VERBAL_RE = re.compile(r"\bNOT[\s_-]+ATTEMPTED\b|\bINCORRECT\b|\bCORRECT\b", re.IGNORECASE)
# A label as the WHOLE line: `metrics.VERBAL_LINE` plus this parser's separators and prefixes, and
# the option letter a judge may copy from the prompt (`A: CORRECT`), captured to check against the label.
LABEL_LINE_RE = re.compile(
    r"^\W*(?:(?:final\s+)?(?:grade|verdict)\W*)?(?:(?-i:(?P<opt>[ABC]))\W+)?"
    r"(?P<label>NOT[\s_-]+ATTEMPTED|INCORRECT|CORRECT)\W*$",
    re.IGNORECASE,
)
VERBAL_LETTER = {"NOT_ATTEMPTED": "C", "INCORRECT": "B", "CORRECT": "A"}
# A letter alone on a line, in light markup only (`**B**`, `(A)`, `C.`): `C#` and `A+` are not verdicts.
# Case-SENSITIVE, like the bare letter.
LONE_LETTER_RE = re.compile(r"[\s*_>#(\[\"']*([ABC])[\s*_)\].:!\"']*")
ISOLATED_RE = re.compile(r"\b([ABC])\b")


def line_verdict(line: str) -> tuple[str, str] | None:
    """One line's verdict: a whole-line label, or a lone letter. Never a label in prose: in "isn't
    CORRECT" or "Correct answer: X, so INCORRECT", the first label named is wrong."""
    if m := LABEL_LINE_RE.match(line):
        # Collapse the same `[\s_-]+` the pattern accepts, or `NOT-ATTEMPTED` would match and then
        # fail the lookup, raising out of grading and costing the question.
        letter = VERBAL_LETTER[re.sub(r"[\s_-]+", "_", m.group("label").upper())]
        # An option letter that contradicts its label (`C: CORRECT`) leaves no verdict to trust.
        return (letter, "verbal_label") if m.group("opt") in (None, letter) else ("?", "contradiction")
    if m := LONE_LETTER_RE.fullmatch(line):  # the article "A" is never alone on a line
        return m.group(1), "leading_letter"
    return None


def parse_verdict(text: str) -> tuple[str | None, str]:
    """The verdict letter and the rung that read it, or (None, "unparseable").

    DEVIATION: the Kaggle starter's `re.search(r"(A|B|C)")` takes the first capital A, B or C anywhere, so it
    reads CORRECT as C, and it defaults an unreadable reply to C. Here an unreadable reply is None,
    scored WRONG: inventing a letter would turn a broken judge into a model result.
    """
    t = text.strip()
    if BARE_RE.fullmatch(t):
        return t, "bare_letter"
    if m := LABELLED_RE.search(t):
        return m.group(1), "labelled_letter"
    # BEFORE the isolated-letter rung: "A response naming the wrong city is INCORRECT." has exactly
    # one standalone letter, the English article, and that rung would read it as a CORRECT verdict.
    if VERBAL_RE.search(t):
        lines = [ln for ln in t.splitlines() if ln.strip()]
        # Lines that disagree (an echoed option list, or a label then a different letter) leave no
        # verdict to trust; otherwise the last verdict line is the one recorded.
        verdicts = [v for ln in lines if (v := line_verdict(ln))]
        if len({v[0] for v in verdicts}) == 1 and verdicts[-1][0] != "?":
            return verdicts[-1]
        return None, "unparseable"
    if len(letters := {m.group(1) for m in ISOLATED_RE.finditer(t)}) == 1:
        return letters.pop(), "isolated_letter"
    return None, "unparseable"


class SimpleQAVerified(Bench):
    name = "simpleqa_verified"
    mode = "single"
    headline = "SimpleQA-Verified F1"
    dataset = {
        # The revision must be a PATH segment, not `?revision=`. The CSV was corrected once (one row's
        # gold was for the wrong quantity), and older copies keep that error.
        "url": "https://huggingface.co/datasets/google/simpleqa-verified/resolve/"
        "0dc97e0d28d8233463e005cdc4475cc2a13ba2dc/simpleqa_verified.csv",
        "file": "simpleqa_verified.csv",
        "sha256": "b5db21155444763543fe31b67e7cf28ce2bb225742a5b889421c5f182e2f92f5",
        "rows": 1000,
    }
    # Reasoning shares the completion budget, so leave room for the final answer after it.
    agent = {"max_output_tokens": 8192, "thinking": True}
    # `system`, `temperature` and `max_tokens` are None on purpose: the Kaggle
    # starter notebook sends only `model` and `messages`, and SimpleQA's values would change the grader.
    judge = {
        "model": "openai/gpt-4.1-2025-04-14",
        "temperature": None,
        "max_tokens": None,
        "system": None,
        "prompt": "grader_prompt.txt",
    }
    # No `banned_query`: single-search sends the question verbatim, so there is no agent query to screen.

    def load(self, cache: Path) -> list[Task]:
        rows = read_csv(self.data_path(cache))
        if len(rows) != self.dataset["rows"]:
            raise SystemExit(f"simpleqa_verified: {len(rows)} rows, expected {self.dataset['rows']}")
        # The id is the original SimpleQA row index, but 56 questions were rewritten and 147 more golds
        # changed (whitespace aside): pair runs with SimpleQA on question and gold text, never on the id
        # alone.
        return [
            Task(
                f"{int(r['original_index']):04d}",
                r["problem"],
                r["answer"],
                {k: r.get(k) for k in ("topic", "answer_type", "multi_step", "requires_reasoning")},
            )
            for r in rows
        ]

    async def grade(self, t: Task, answer: str, judge) -> dict:
        # The gold goes in VERBATIM, "(acceptable range: ...)" suffix and all; 88 of the 1,000 carry
        # one. This grader's numeric rule cites that range, so stripping the suffix removes the rule.
        prompt = (
            self.read(self.judge["prompt"])
            .strip()
            .format(question=t.question, target=t.gold, predicted_answer=answer)
        )
        text, n = await judge_text(judge, prompt, self.judge)
        if not text.strip():  # no reply at all is an outage, retried next run, not a verdict
            return {
                "grade": "UNGRADED",
                "graded": False,
                "judge_error": "no judge reply",
                "n_judge_attempts": n,
            }
        letter, rung = parse_verdict(text)
        return {
            "grade": metrics.ABC_LABEL.get(letter, "UNGRADED"),
            "grade_raw": letter,
            "graded": letter is not None,
            # Final, not retried: the judge replied and its reply does not parse.
            **({"invalid_reason": "unparseable_verdict"} if letter is None else {}),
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
            "correct": n_correct / n_assigned,
            "accuracy_given_attempted": n_correct / attempted if attempted else 0.0,
            "not_attempted": (n_assigned - attempted) / n_assigned,
            "n_correct": n_correct,
            "n_assigned": n_assigned,
            "judge_parse_rungs": metrics.tally(results, "judge_parse"),
        }


BENCH = SimpleQAVerified()
