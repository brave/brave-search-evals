"""Recompute the blog post's leak rates and before/after comparisons from tasks.jsonl.gz.

    uv run --with numpy python data/reproduce.py [--csv data/comparisons.csv]

For every benchmark and every pair of providers it tests whether one is ahead: first on all questions,
then on the questions where neither provider was returned a leaked page. Tests are paired, with Holm's
correction over the pairs of each benchmark. Seeds are fixed, so the output is the same on every run.
With --csv it also writes every comparison, one row each, as in comparisons.csv.

The other options recompute everything under a stricter definition of a leaked page, from pages.jsonl.gz:
--exclude-type ignores a type of page (for example vendor_page) and --exclude-evidence the pages listed on one
kind of evidence (for example evaluation_report); --require-answer-in-excerpt, --min-question-run
and --benchmark-named-counts apply to the pages that reproduce the benchmark's own material.
"""

import argparse
import collections
import csv
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

PROVIDERS = [
    "brave",
    "exa",
    "parallel-advanced",
    "parallel-fast",
    "perplexity",
    "keenable",
]
F1_BENCHMARKS = {
    "simpleqa",
    "simpleqa_verified",
}  # scored by F1 over correct / incorrect / not attempted
CONTINUOUS = {
    "draco",
    "dsqa",
    "financeagent",
    "widesearch",
}  # a score between 0 and 1 per question
# Monte Carlo draws per test; `p_value` mixes the seed with each comparison's name.
DRAWS, SEED = 100_000, 20261124
# Outcome codes on the F1 benchmarks; everywhere else the outcome is the question's 0-1 score.
GRADE = {"correct": 0, "incorrect": 1, "not_attempted": 2}
# The values of `type` and `evidence` in pages.jsonl.gz, for --exclude-type and --exclude-evidence.
TYPES = [
    "answer_key",
    "answer_table",
    "dataset_copy",
    "evaluation_log",
    "paper_or_article_quoting_item",
    "vendor_page",
]
EVIDENCE = [
    "answer_and_benchmark_named",
    "answer_table_address",
    "benchmark_named_and_answer",
    "dataset_path_three_judges",
    "evaluation_report",
    "item_record",
    "question_and_answer",
    "question_verbatim",
    "reference_table_file",
    "vendor_card",
    "vendor_domain_page",
]
# Page types that reproduce the benchmark's own material; the excerpt filters apply to these only.
BENCHMARK_MATERIAL = {
    "dataset_copy",
    "evaluation_log",
    "paper_or_article_quoting_item",
    "answer_key",
}


def f1(correct, incorrect, n):
    """SimpleQA's F1 in percent: harmonic mean of accuracy over all questions and over the attempted
    ones. Takes arrays of counts, one entry per draw."""
    acc = correct / n
    acc_attempted = np.divide(
        correct,
        correct + incorrect,
        out=np.zeros_like(correct, dtype=float),
        where=(correct + incorrect) > 0,
    )
    total = acc + acc_attempted
    return 100 * np.divide(
        2 * acc * acc_attempted,
        total,
        out=np.zeros_like(total, dtype=float),
        where=total > 0,
    )


def headline(benchmark, outcomes):
    """The benchmark's headline in percent: F1 on the SimpleQA pair, the mean score elsewhere."""
    x = np.asarray(outcomes)
    if benchmark in F1_BENCHMARKS:
        return float(f1(np.array([np.sum(x == 0)]), np.array([np.sum(x == 1)]), len(x))[0])
    return 100 * float(np.mean(x))


def permutation_f1(x, y, rng):
    """Paired permutation test on the F1 gap: a question's two outcomes are swapped with probability 1/2."""
    x, y = np.asarray(x), np.asarray(y)
    n, differ = len(x), x != y
    if not differ.any():
        return 1.0
    # "simpleqa" only selects the F1 headline: this test serves both F1 benchmarks.
    observed = abs(headline("simpleqa", x) - headline("simpleqa", y))
    dx, dy = x[differ], y[differ]
    x_c, x_i, y_c, y_i = (dx == 0) * 1, (dx == 1) * 1, (dy == 0) * 1, (dy == 1) * 1
    # Counts on the questions where both agree never move, so only the differing ones are resampled.
    a_c0, a_i0 = np.sum(x == 0) - x_c.sum(), np.sum(x == 1) - x_i.sum()
    b_c0, b_i0 = np.sum(y == 0) - y_c.sum(), np.sum(y == 1) - y_i.sum()
    hits = 0
    # In batches of 20,000 draws, to bound memory.
    for start in range(0, DRAWS, 20_000):
        swap = rng.random((min(20_000, DRAWS - start), len(dx))) < 0.5
        a = f1(
            a_c0 + np.where(swap, y_c, x_c).sum(1),
            a_i0 + np.where(swap, y_i, x_i).sum(1),
            n,
        )
        b = f1(
            b_c0 + np.where(swap, x_c, y_c).sum(1),
            b_i0 + np.where(swap, x_i, y_i).sum(1),
            n,
        )
        hits += int(np.sum(np.abs(a - b) >= observed - 1e-9))
    # +1: the observed labelling counts as a draw, so p is never 0. The tolerance counts float ties as hits.
    return (hits + 1) / (DRAWS + 1)


def sign_flip(x, y, rng):
    """Paired sign-flip test on the mean difference; exact when 16 or fewer questions differ."""
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    observed = abs(d.sum())
    if len(d) <= 16:
        sums = [abs((d * s).sum()) for s in itertools.product([-1, 1], repeat=len(d))]
        return float(np.mean(np.array(sums) >= observed - 1e-12))
    hits = 0
    # In batches of 20,000 draws, to bound memory.
    for start in range(0, DRAWS, 20_000):
        signs = rng.choice([-1.0, 1.0], size=(min(20_000, DRAWS - start), len(d)))
        hits += int(np.sum(np.abs(signs @ d) >= observed - 1e-12))
    # +1: the observed labelling counts as a draw, so p is never 0. The tolerance counts float ties as hits.
    return (hits + 1) / (DRAWS + 1)


def mcnemar(x, y):
    """Exact McNemar test for right/wrong outcomes."""
    wins, losses = (
        sum(a > b for a, b in zip(x, y, strict=True)),
        sum(a < b for a, b in zip(x, y, strict=True)),
    )
    n = wins + losses
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)


def p_value(benchmark, x, y, *seed_parts):
    """The paired test that fits the benchmark's metric. The seed comes from the comparison's name, so each
    p-value is reproducible on its own, whatever the order of the loop."""
    seed = int(hashlib.sha256("|".join(seed_parts).encode()).hexdigest()[:8], 16) ^ SEED
    rng = np.random.default_rng(seed)
    if benchmark in F1_BENCHMARKS:
        return permutation_f1(x, y, rng)
    return sign_flip(x, y, rng) if benchmark in CONTINUOUS else mcnemar(x, y)


def holm(ps):
    """Holm's step-down adjusted p-values, in the input order."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adjusted, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = running
    return adjusted


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", metavar="PATH", help="also write every comparison to this CSV file")
    parser.add_argument(
        "--exclude-type",
        action="append",
        default=[],
        metavar="TYPE",
        choices=TYPES,
        help="ignore pages of this type: " + ", ".join(TYPES),
    )
    parser.add_argument(
        "--exclude-evidence",
        action="append",
        default=[],
        metavar="NAME",
        choices=EVIDENCE,
        help="ignore pages listed on this evidence: " + ", ".join(EVIDENCE),
    )
    parser.add_argument(
        "--require-answer-in-excerpt",
        action="store_true",
        help="keep a page only if the reference answer is in its excerpt",
    )
    parser.add_argument(
        "--min-question-run",
        type=int,
        default=0,
        metavar="N",
        help="keep a page only if it quotes N words of the question in a row",
    )
    parser.add_argument(
        "--benchmark-named-counts",
        action="store_true",
        help="with --min-question-run: a page naming the benchmark also passes",
    )
    args = parser.parse_args()
    if args.benchmark_named_counts and not args.min_question_run:
        parser.error("--benchmark-named-counts needs --min-question-run")
    tasks = collections.defaultdict(dict)  # (benchmark, provider) -> task_id -> (outcome, leaked)
    with gzip.open(Path(__file__).parent / "tasks.jsonl.gz", "rt", encoding="utf-8") as f:
        for r in map(json.loads, f):
            # SimpleQA rows carry a three-way grade; every other row carries a 0-1 score.
            outcome = GRADE[r["grade"]] if "grade" in r else r["score"]
            tasks[(r["benchmark"], r["provider"])][r["task_id"]] = (
                outcome,
                r["leaked"],
            )
    if args.exclude_type or args.exclude_evidence or args.require_answer_in_excerpt or args.min_question_run:
        # Recompute which questions are leaked from the pages that pass the filters.
        leaked = set()
        with gzip.open(Path(__file__).parent / "pages.jsonl.gz", "rt", encoding="utf-8") as f:
            for r in map(json.loads, f):
                if r["type"] in args.exclude_type or r["evidence"] in args.exclude_evidence:
                    continue
                if r["type"] in BENCHMARK_MATERIAL:
                    if args.require_answer_in_excerpt and not r["answer_in_excerpt"]:
                        continue
                    named = args.benchmark_named_counts and r["benchmark_named"]
                    if (r["question_run"] or 0) < args.min_question_run and not named:
                        continue
                leaked.add((r["benchmark"], r["provider"], r["task_id"]))
        for (b, p), by_task in tasks.items():
            for i, (outcome, _) in by_task.items():
                by_task[i] = (outcome, (b, p, i) in leaked)
    benchmarks = sorted({b for b, _ in tasks})

    print("Questions for which the provider returned at least one leaked page (%)\n")
    print(f"{'':20}" + "".join(f"{p:>19}" for p in PROVIDERS))
    for b in benchmarks:
        rates = [100 * np.mean([leaked for _, leaked in tasks[(b, p)].values()]) for p in PROVIDERS]
        print(f"{b:20}" + "".join(f"{r:19.1f}" for r in rates))

    # subset -> provider -> [wins, losses]
    wins_losses = {name: collections.defaultdict(lambda: [0, 0]) for name in ("all", "pairwise_clean")}
    significant = {name: collections.Counter() for name in wins_losses}
    table = []  # one row per comparison, for --csv
    for b in benchmarks:
        rows = {name: [] for name in wins_losses}
        for p1, p2 in itertools.combinations(PROVIDERS, 2):
            t1, t2 = tasks[(b, p1)], tasks[(b, p2)]
            common = sorted(set(t1) & set(t2))
            clean = [i for i in common if not t1[i][1] and not t2[i][1]]
            for name, ids in (("all", common), ("pairwise_clean", clean)):
                x, y = [t1[i][0] for i in ids], [t2[i][0] for i in ids]
                scores = headline(b, x), headline(b, y)
                rows[name].append((p1, p2, len(ids), scores, p_value(b, x, y, b, p1, p2, name)))
        for name, pairs in rows.items():
            for (p1, p2, n, (s1, s2), raw), p in zip(pairs, holm([p for *_, p in pairs]), strict=True):
                gap = s1 - s2
                # "pairwise_clean" also seeds the tests, so it keeps its name; the CSV uses the README's.
                subset = "all" if name == "all" else "without_leaked"
                table.append(
                    (
                        b,
                        p1,
                        p2,
                        subset,
                        n,
                        f"{s1:.2f}",
                        f"{s2:.2f}",
                        f"{gap:.2f}",
                        f"{raw:.4g}",
                        f"{p:.4g}",
                        p < 0.05,
                    )
                )
                if p < 0.05:
                    winner, loser = (p1, p2) if gap > 0 else (p2, p1)
                    wins_losses[name][winner][0] += 1
                    wins_losses[name][loser][1] += 1
                    significant[name][b] += 1

    n_pairs = len(benchmarks) * math.comb(len(PROVIDERS), 2)
    for name, title in (
        ("all", "All questions"),
        ("pairwise_clean", "Without leaked questions"),
    ):
        total = sum(significant[name].values())
        quiet = sum(1 for b in benchmarks if not significant[name][b])
        print(
            f"\n{title}: {total} of {n_pairs} comparisons significant; "
            f"{quiet} of {len(benchmarks)} benchmarks with none"
        )
        for p in PROVIDERS:
            wins, losses = wins_losses[name][p]
            win, loss = ("win " if wins == 1 else "wins"), ("loss" if losses == 1 else "losses")
            print(f"  {p:20} {wins:2} {win} {losses:2} {loss}")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            out = csv.writer(f)
            out.writerow(
                [
                    "benchmark",
                    "provider_a",
                    "provider_b",
                    "set",
                    "questions",
                    "score_a",
                    "score_b",
                    "gap",
                    "p",
                    "p_holm",
                    "significant",
                ]
            )
            out.writerows(table)


if __name__ == "__main__":
    main()
