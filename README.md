<div align="center">

# brave-search-evals

The harness we used at Brave to compare search APIs on eleven public benchmarks,<br>
with the prompts and the data behind our results.

Read the post: [Every search API is the best… when the answers are known][post]

[Quick start](#quick-start) · [Search APIs](#search-apis) · [Models and judges](#models-and-judges)
· [Output](#output) · [Published results](#published-results) · [Data](#data)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/run-flow-dark.png">
  <img src="docs/img/run-flow-light.png" alt="How a run works: questions from 11 public benchmarks go to an answering model that has one tool, a search API; a judge model grades the answer; the run writes a score, its interval and a manifest. The search API is the only thing that changes between runs." width="100%">
</picture>

The harness gives a model the questions of a benchmark and one search API to answer them with. On
nine of the benchmarks the model works as an agent: search is its only tool, and it can search as
often as it needs before it answers. On SimpleQA and SimpleQA Verified, the harness searches once
with the question itself and hands the results to the model. All the search APIs go through the same
code, and we leave their settings at the defaults, apart from the few listed [below](#search-apis).
Any model can do the answering, and a judge model grades the answers.

One of the search APIs compared here is our own, the Brave Search API, and the harness uses it by
default.

Two things to know before you quote any scores:

- These are not leaderboard scores. The harness doesn't always follow the benchmarks' official
  procedures, and four benchmarks are graded by a [substitute judge](#the-judge).
- We score SealQA's two splits, seal-0 and seal-hard, separately. So the eleven benchmarks give
  twelve sets of results, which we call boards.

## Quick start

You need Python 3.11 or later, and API keys for a search API, for the model that answers and for the
judge. We recommend [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked && source .venv/bin/activate    # or, in any virtualenv: pip install -e .

export BRAVE_SEARCH_API_KEY=... OPENAI_API_KEY=...
# The frames line also needs ANTHROPIC_API_KEY and EXA_API_KEY; the seal line, OPENROUTER_API_KEY.
python run.py simpleqa --answerer openai/gpt-6-luna --limit 50
python run.py frames --answerer anthropic/claude-opus-5-5 --retriever exa --limit 20
python run.py browsecomp --answerer Qwen/Qwen3.6-27B --answerer-base-url http://localhost:8000/v1 --limit 20
python run.py seal --subset seal-hard --answerer openrouter/qwen/qwen3.6-27b --limit 20
```

The benchmarks are `simpleqa`, `simpleqa_verified`, `browsecomp`, `browsecomp_plus`, `seal`,
`widesearch`, `dsqa` (DeepSearchQA), `hle` (Humanity's Last Exam), `frames`, `draco` and
`financeagent`. `seal` runs seal-0 unless you pass `--subset seal-hard`. `python run.py --help`
lists all the flags.

Before your first run:

- Runs cost money. You pay for search, for the answering model and for the judge, and the agentic
  benchmarks make tens of searches and several long model calls per question. Start with `--limit`,
  which draws a seeded random sample of the questions.
- The datasets don't ship with the repository. The harness downloads them from each benchmark's own
  source into `.datasets/` and checks them against a pinned digest, and it stops if they don't
  match. HLE is gated: you have to accept its terms on Hugging Face and set `HF_TOKEN`.

## Search APIs

`--retriever` selects the search API. We send each API the queries (the model's, or the questions
themselves on SimpleQA and SimpleQA Verified), with whitespace collapsed and cut to the API's length
limit, along with the preset in the table below. We send
nothing else: no result count, no token budget, no date or domain filter. The APIs therefore return
different numbers of results, and we don't even them out.

| `--retriever` | API | Query sent as | Preset |
|---|---|---|---|
| `brave` (default) | Brave LLM Context | `q` | none |
| `brave-web` | Brave Web Search | `q` | none |
| `exa`, `exa-lite` | Exa `/search` | `query` | `type=auto` / `type=lite`, `contents.highlights=true` |
| `parallel-turbo`, `-fast`, `-basic`, `-advanced` | Parallel `/v1/search` | `objective`, and again as the only `search_queries` entry (cut to 200 characters) | that `mode` |
| `tavily`, `tavily-advanced` | Tavily `/search` | `query` | `search_depth=basic` / `advanced` |
| `perplexity`, `perplexity-fast` | Perplexity `/search` | `query` | none / `search_type=fast` |
| `keenable` | Keenable `/v1/search` | `query` | none |

Queries that are too long are cut at a word boundary. Brave accepts 600 characters and 75 words,
Tavily 1,500 characters and Parallel 5,000. When the model works as an agent, the task files record
the queries as they were sent.

Timeouts and retries are the same for all the APIs: up to four attempts, each with a 60-second
timeout. We only
retry transport failures and HTTP 408, 409, 425, 429, 500, 502, 503 and 504, with jittered
exponential backoff that waits at least as long as the API asks, up to 60 seconds. We never resend a
search because it returned too little.

The keys are read from `BRAVE_SEARCH_API_KEY` (or `BRAVE_API_KEY`), `EXA_API_KEY`,
`PARALLEL_API_KEY`, `TAVILY_API_KEY`, `PERPLEXITY_API_KEY` and `KEENABLE_API_KEY`.

`--concurrency-search` (default 16) caps the number of searches in flight across all tasks, and
`--search-rate` spaces them out if your key is rate-limited.

For each API, the code that builds the request and the code that parses the response sit side by
side in [`harness/retrieval.py`](harness/retrieval.py). If you think a preset is out of date or
unfair to an API, please open an issue or a pull request.

## Models and judges

### The answerer

`--answerer` takes an `openai/…` model (Responses API), an `anthropic/…` model (Messages API,
Claude 4.6 or later) or an `openrouter/…` model, and needs the matching key: `OPENAI_API_KEY`,
`ANTHROPIC_API_KEY` or `OPENROUTER_API_KEY`.

To use a model you serve yourself, point `--answerer-base-url` at an OpenAI-compatible server such
as vLLM or SGLang. Set `ANSWERER_API_KEY` if the server needs a key, and `CHAT_TEMPLATE_KWARGS=0` if
it rejects vLLM's `chat_template_kwargs`. The harness refuses to send a key over plain HTTP,
except to `localhost`: use `https`, or tunnel the server.

`--reasoning-effort` sets the reasoning effort, and `--sampling` the decoding settings as JSON
(`'{"temperature":1.0,"top_p":0.95}'`). Both are recorded in the manifest.

`--context-window` is the number of input tokens the model accepts. The harness uses it to decide
when to compact the conversation and how long prompts can be. The harness reads it from Anthropic's
API and from vLLM servers. For OpenAI and OpenRouter models, pass it yourself, or the harness
assumes 262,144. If the advertised window includes the output tokens, subtract the output limit and
leave some margin.

### The judge

Every benchmark has a reference judge, and the harness uses it unless you choose another. The
reference judges are OpenAI models (`OPENAI_API_KEY`), except for BrowseComp-Plus and DSQA, whose
judges we call through OpenRouter (`OPENROUTER_API_KEY`).

For HLE, FRAMES, DRACO and FinanceAgent, our default judge is itself a substitute for the one the
benchmark's authors used. The manifest marks these with `judge.official: false`.

You can choose another judge with `--judge provider/model`, or with `--judge-base-url` and
`JUDGE_API_KEY` for a model you serve. Other judges don't measure quite the same thing, so the
harness also requires `--allow-nonreference-judge`.

The answerer and judge flags can also be set through environment variables: `ANSWERER_MODEL`,
`JUDGE_MODEL` and the others that `--help` lists.

## Output

Runs are written to `runs/<benchmark>/<tag>/` (`--out` changes `runs`). The tag is `--tag` or, if
you don't give one, a UTC timestamp and the process id.

| File | Contents |
|---|---|
| `<task id>.json` | A finished task, written once. |
| `pending/<task id>.json` | A task waiting to be retried. |
| `manifest.json` | All the inputs that decide the score. |
| `summary.json` | The score, its interval, and counts of everything that went wrong. |
| `raw/` (with `--trace`) | All the raw API responses, one file per task. |

Failed tasks are retried when you run the same command again with the same `--tag` (if you gave
none, pass the run directory's name). Each run of the command makes one attempt per task. Tasks
whose grading failed are only graded again, on the stored answers. Tasks whose answers failed (a
model error, all the searches failing, a crash or a timeout) are answered again. After five failed
attempts at either step, the tasks count as wrong. As long as tasks are pending, the run reports
`complete: false` and exits with a non-zero status. Don't run two processes on the same run
directory at once.

Runs never mix two configurations. If you resume into a directory whose manifest is different, the
harness stops with an error. The manifest covers the prompts, the scaffold settings, the judge, the
dataset, the assigned questions, the subset, the models, the search API and its preset, both
concurrency settings, the search rate, the Python version and a digest of the harness source.

`summary.json` also counts the search calls and the answerer's tokens, and each task file has its
own counts. Judge tokens aren't counted.

With `--trace`, the task files also keep everything the model read and wrote. They get large, but
they let you check how the answers were graded. [docs/HARNESS.md](docs/HARNESS.md) describes the
files and the steps of a run in detail.

## Published results

The numbers in [our blog post][post] come from this harness, with no page filtering: the model saw
everything the search APIs returned.

GPT-6 Luna both answered and graded on all twelve boards
(`--judge openai/gpt-6-luna --allow-nonreference-judge`), so the scores can only be compared with
each other. The runs used an earlier revision of the harness, and search APIs and hosted models keep
changing, so you won't get exactly the same numbers if you run them again.

**Most of the significant differences between search APIs disappear once the leaked questions are
set aside.** We compared the six search API configurations two at a time on each of the twelve
boards, which makes 180 comparisons. On all questions, **39** of them are statistically significant,
and our API wins 7 and loses 7. On the questions where no search API returned a leaked page,
**5 remain, and our API wins all five**: none of its losses is left. It has the highest score on
three boards (DRACO, SimpleQA and SimpleQA Verified), and on the other nine no search API is
significantly ahead of it. The post's [statistical appendix][appendix] repeats the analysis under
eight ways of testing significance, and **under each one our API still has no significant loss**.

### Why there is no leaderboard

Scores depend on the model that answers, on the judge, on each API's settings and on the day of the
run, and most of the differences we measured between search APIs aren't statistically significant.
And since one of the APIs is our own, we'd rather you ran the comparison yourself, with the model
and the settings you use.

## Data

[`data/`](data/) has what the numbers in the post are computed from:

- the leaked pages we found for each question and search API, with their type, the evidence in the
  returned excerpt, the verdicts of the models that checked them, and which search APIs' indexes
  held them;
- the score of every question for each of the six search API configurations we ran;
- the comparisons between search APIs, and the script that recomputes them;
- the prompts we gave those models.

For BrowseComp, BrowseComp-Plus and HLE, we publish ids, hosts, URLs and verdicts, with no question
or answer text. Where a URL could quote a question or an answer, we redacted that part. For the
other benchmarks, the data includes the search queries: the questions themselves on SimpleQA and
SimpleQA Verified, and the answering model's own queries elsewhere.

[data/README.md](data/README.md) describes all the files and fields. The harness doesn't read this
folder.

## Layout

```
run.py                    the command line
harness/agent.py          the search loop: compaction, nudges, forced answer
harness/retrieval.py      the search APIs, one class per preset
harness/client.py         the model clients, for the answerer and the judges
harness/runner.py         task pool, write-once task files, manifest-checked resume
harness/spec.py           what a benchmark declares, and the dataset pin-and-verify path
harness/metrics.py        the scoring primitives
benchmarks/<name>/        prompts, dataset pin, scaffold settings, judge profile, metric
data/                     the leaked pages and per-question scores behind the published results
tests/                    tests of the harness's guards: `uv run pytest`
docs/HARNESS.md           how a run works
.agents/skills/           instructions for coding agents that run the evals
```

Each `benchmarks/<name>/bench.py` declares everything about its benchmark: the dataset's source and
digest, the prompts, the judge with the exact parameters it is called with, and the metric.

To add a search API, subclass `Retriever` in `harness/retrieval.py` (`name`, `endpoint`,
`key_envs`), implement `request()` and `parse()`, and list the class in `REGISTRY`.

To add a benchmark, add `benchmarks/<name>/bench.py` exporting `BENCH`, an instance of a `Bench`
subclass (see `harness/spec.py`).

## Security

Please report security problems privately, as described in [SECURITY.md](SECURITY.md).

## Licence

The code is under the MIT licence. The prompt text and grading logic we took from the benchmarks
and from other harnesses keep their own licences, which [NOTICE](NOTICE) lists file by file.

We don't redistribute the datasets, and they keep their own terms. Run directories contain
questions, reference answers and page text in the clear, so for BrowseComp, BrowseComp-Plus and HLE,
please don't publish anything from `runs/` except `summary.json` and `manifest.json`. What you may
store and publish from the search APIs' results depends on their terms.

[post]: https://brave.com/blog/search-api-benchmarks/
[appendix]: https://brave.com/static-assets/files/search-api-benchmarks-data-companion.html
