---
name: run-search-evals
description: Run a benchmark from this repository against a search API, resume a run, read its results, or compare two runs. Use when asked to evaluate a search API or an answering model with this harness.
---

# Running the search evals

Read `README.md` first. It lists the benchmarks, the search APIs (`--retriever`), the model and judge flags, and the
key each one needs. `python run.py --help` lists every flag.

## Before spending money

Runs cost money on three APIs: search, the answering model and the judge. The agentic benchmarks make tens of searches
and several long model calls per question, and nothing in the harness caps the bill.

1. Install: `uv sync --locked && source .venv/bin/activate`.
2. Check that the keys for the chosen search API, answerer and judge are set, without printing them.
3. Start small, with a tag:
   `python run.py <benchmark> --answerer <provider/model> --retriever <name> --limit 5 --tag smoke`
   `--limit` draws a seeded random sample, so the same five questions come back on a rerun.
4. Ask the user before a full run, and tell them how many questions it has. Being asked to look at results or to
   draft a command is not permission to run one.

## Running and resuming

- Give every run a `--tag`. Its files go to `runs/<benchmark>/<tag>/`.
- One process per run directory. Do not start a second one on the same tag while the first is running.
- Runs that stopped, or that exited non-zero with `complete: false`, are finished by running the same command with
  the same tag. Finished questions are kept. Failed ones are retried, up to five attempts, then scored as wrong.
- Runs never mix two configurations. If the harness refuses to resume because the manifest differs, use a new
  tag. Do not edit `manifest.json`.

## Reading the result

`summary.json` holds the headline metric with its interval, `complete`, and `health`: counts of everything that
went wrong, such as failed searches, empty answers and judge retries. It also counts the search calls and the
answerer's tokens. Each `<task id>.json` holds one question's outcome.

Report the score with its interval. If `complete` is false or `health` is not clean, say so next to the score.

## Comparing two runs

Two runs can be compared only if they share the benchmark, the answerer and its settings, the judge, and the
harness revision (`harness_sha256` in `manifest.json`). The search API should be the only difference.

Gaps of a few points on a few hundred questions are usually noise. Compare the two runs question by question before
naming a winner, and say so when the result is a tie.

## Rules

- Do not change the search APIs' presets to help or hurt them. If a preset looks wrong or out of date, say so.
- Use the benchmark's reference judge unless the user asks for another one (`--allow-nonreference-judge`).
- `runs/` holds questions, reference answers and page text. For BrowseComp, BrowseComp-Plus and HLE, don't publish
  or paste anything from it except `summary.json` and `manifest.json`.
- Datasets are downloaded from each benchmark's own source and checked against a pinned digest. HLE is gated: it
  needs `HF_TOKEN` and its terms accepted on Hugging Face.
