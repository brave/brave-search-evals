"""Scoring primitives shared across benchmarks.

One rule holds for every headline metric: the denominator is every assigned question. A missing task
file, a verdict that would not parse and a wrong answer all score zero. Reporting over "questions we
managed to grade" makes a harness failure look like a better model.
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Callable


def wilson_ci(correct: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval. Unlike the normal approximation, it stays inside [0, 1]."""
    z = 1.96
    if n <= 0:
        return (0.0, 0.0)
    p = correct / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def accuracy(results: list[dict], n_assigned: int) -> dict:
    """Accuracy over the ASSIGNED denominator, plus the diagnostic over graded rows only."""
    graded = [r for r in results if r.get("graded", True)]
    n_correct = sum(1 for r in graded if r.get("grade") == "CORRECT")
    lo, hi = wilson_ci(n_correct, n_assigned)
    return {
        "accuracy": n_correct / n_assigned if n_assigned else 0.0,
        "accuracy_ci95": [lo, hi],
        "correct": n_correct,
        "n_assigned": n_assigned,
        "n_graded": len(graded),
        "n_missing": max(0, n_assigned - len(results)),
        "n_ungraded": len(results) - len(graded),
        # Never the headline: it silently drops the rows the harness failed on.
        "accuracy_on_valid_judgments": n_correct / len(graded) if graded else 0.0,
    }


def simpleqa_f1(n_correct: int, n_incorrect: int, n: int) -> float:
    """The SimpleQA headline: harmonic mean of `correct` (over ALL questions) and
    `accuracy_given_attempted`. Algebraically 2c / (n + c + i)."""
    if not n:
        return 0.0
    # Step by step, as simple-evals computes it, so the float matches upstream's to the last bit.
    correct, incorrect = n_correct / n, n_incorrect / n
    attempted = correct + incorrect
    given_attempted = correct / attempted if attempted > 0 else 0.0
    return f1(given_attempted, correct)


def bootstrap_ci(pool: list, stat: Callable[[list], float], *, reps: int, seed: int) -> list[float]:
    """95% percentile bootstrap of `stat` over resamples of `pool`. Seeded, so it is reproducible."""
    if not pool:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(pool)
    draws = sorted(stat([pool[rng.randrange(n)] for _ in range(n)]) for _ in range(reps))
    return [draws[int(0.025 * reps)], draws[int(0.975 * reps) - 1]]


def bootstrap_f1_ci(
    labels: list[str], n_assigned: int, *, reps: int = 4000, seed: int = 12345
) -> list[float]:
    """Bootstrap interval for `simpleqa_f1`, resampling the A/B/C labels."""
    # Rows with no label resample as INCORRECT, as the point estimate counts them: padding with the
    # cheaper abstention would centre the interval above the number it is printed beside.
    pool = labels + ["B"] * max(0, n_assigned - len(labels))
    return bootstrap_ci(pool, lambda s: simpleqa_f1(s.count("A"), s.count("B"), len(s)), reps=reps, seed=seed)


def bootstrap_mean_ci(
    values: list[float], n_assigned: int, *, reps: int = 4000, seed: int = 12345
) -> list[float]:
    """Bootstrap interval for a headline that is a mean of per-task scores."""
    # Absent tasks resample as 0.0, because that is how they score.
    pool = values + [0.0] * max(0, n_assigned - len(values))
    return bootstrap_ci(pool, mean, reps=reps, seed=seed)


ABC_LABEL = {"A": "CORRECT", "B": "INCORRECT", "C": "NOT_ATTEMPTED"}
BARE_ABC = re.compile(r"^\s*([ABC])\s*$")
# Anchored to the WHOLE line, not searched inside it: `**GRADE: CORRECT**` matches, but a plain
# containment test reads "the answer is not correct" as CORRECT, the only label in it.
VERBAL_LINE = re.compile(r"^\W*(?:GRADE\W*)?(NOT[ _]ATTEMPTED|INCORRECT|CORRECT)\W*$", re.IGNORECASE)
VERBAL_LABEL = {"NOT ATTEMPTED": "C", "NOT_ATTEMPTED": "C", "INCORRECT": "B", "CORRECT": "A"}


def parse_abc(text: str) -> tuple[str | None, str]:
    """simple-evals' A/B/C verdict, as (letter or None, the rung that parsed it).

    Upstream is `re.search(r"(A|B|C)")`: on a judge that writes the word instead of the letter, it
    takes the first A/B/C character inside that word. Two of the three fixes lower a score, one
    raises it.

        judge wrote     upstream   here
        NOT ATTEMPTED   A          C
        INCORRECT       C          B
        CORRECT         C          A

    Each row records which rung parsed its verdict, so a reader can check whether the fallbacks fired.
    """
    t = (text or "").strip()
    if m := BARE_ABC.match(t):
        return m.group(1), "bare_letter"
    # The LAST non-empty line only. Scanning the whole reply lets a grader that reasons out loud
    # ("this is not INCORRECT, it is CORRECT") match the wrong label on first mention.
    last = next((ln for ln in reversed(t.splitlines()) if ln.strip()), "")
    if m := VERBAL_LINE.match(last):
        return VERBAL_LABEL[m.group(1).upper()], "verbal_label"
    # A judge that reasons first ends on its letter; upstream's first capital would be in the prose.
    if m := BARE_ABC.match(last):
        return m.group(1), "last_line_letter"
    if m := re.search(r"(A|B|C)", t):
        return m.group(1), "upstream_regex"
    # Upstream defaults to C (NOT_ATTEMPTED), which under the SimpleQA F1 is cheaper than a wrong
    # answer: a judge that answered nothing would raise the score. None is ungraded, hence WRONG.
    return None, "unparseable"


def health(results: list[dict], n_assigned: int) -> dict:
    """The counts that say whether a number is worth reading, published beside every headline."""
    return {
        "n_missing": max(0, n_assigned - len(results)),
        "n_ungraded": sum(1 for r in results if not r.get("graded", True)),
        # Of those, verdicts a benchmark rejected as final (`invalid_reason`); the others are re-asked,
        # then frozen at the attempt cap.
        "n_invalid_verdicts": sum(1 for r in results if r.get("invalid_reason")),
        # Empty answers the MODEL gave; a row whose generation failed has no `answer` at all.
        "n_empty_answer": sum(1 for r in results if "answer" in r and not (r["answer"] or "").strip()),
        # Rows whose first generation failed (an outage, a timeout, a crash) and were generated again.
        "n_regenerated": sum(1 for r in results if r.get("answer_attempts", 1) > 1),
        "n_agent_errors": sum(1 for r in results if r.get("error")),
        "n_search_calls": sum(r.get("n_search_calls", 0) for r in results),
        "n_search_errors": sum(r.get("n_search_errors", 0) for r in results),
        # Rows that needed more than one judge call, in one grading pass or across re-grades; a count
        # of rows, since a benchmark grading a column per call would report a clean grade as "retries".
        "n_rows_needing_judge_retry": sum(
            1 for r in results if r.get("grade_attempts", 1) > 1 or r.get("n_judge_attempts", 1) > 1
        ),
        # Tasks forced to answer from what they had (turn cap, wall clock, empty reply) rather than score
        # zero. Counted by `forced_by`: `stop_reason` under-counts them, because "truncated" and
        # "recovered" take precedence there.
        "n_forced_answers": sum(1 for r in results if r.get("forced_by")),
        "forced_by": tally(results, "forced_by"),
        "stop_reasons": tally(results, "stop_reason"),
        # Counts of the loop's interventions, by kind.
        "interventions": {
            k: sum(r.get(k, 0) for r in results)
            for k in (
                "n_plan_nudges",
                "n_policy_blocked",
                "n_gap_checks",
                "n_compactions",
                "n_ledger_folds",
            )
        },
    }


def tally(results: list[dict], key: str) -> dict[str, int]:
    """How often each value of `key` occurs, most frequent first."""
    out: dict[str, int] = {}
    for r in results:
        if v := r.get(key):
            out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def by_bucket(buckets: dict[str, list[bool]]) -> dict[str, dict]:
    """Accuracy per bucket. Each carries its own count, because this denominator is the rows of
    that bucket present on disk, not the headline's assigned one."""
    return {
        k: {"accuracy": mean([float(x) for x in v]), "n": len(v)} for k, v in sorted(buckets.items()) if v
    }
