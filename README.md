# brave-search-evals

The harness and prompts Brave used to compare search APIs on eleven public benchmarks, together
with the data behind the published results.

Each benchmark puts questions to a model and lets it search the Web through one search API. On nine
benchmarks the model works as an agent: it has a single search tool and researches each question
over several turns. On SimpleQA and SimpleQA Verified the harness runs one search on the question
and hands the results to the model. Every search API goes through the same code path at its own
defaults, any model can answer, and each benchmark is graded by its default judge.

Brave wrote this harness, and Brave's API is its default search API.

Two things to know before quoting a number:

- SealQA's two search splits, seal-0 and seal-hard, are scored separately, so the eleven benchmarks
  make twelve boards.
- **These are not leaderboard scores.** The harness departs from each benchmark's own procedure in
  places, and four boards are graded by a [substitute judge](#the-judge).

## Quick start

You need Python 3.11 or later and API keys for a search API, the answering model and the judge.
[uv](https://docs.astral.sh/uv/) is recommended.

```bash
uv sync --locked && source .venv/bin/activate    # or, in any virtualenv: pip install -e .

export BRAVE_SEARCH_API_KEY=... OPENAI_API_KEY=...
# The frames line also needs ANTHROPIC_API_KEY and EXA_API_KEY; the seal line, OPENROUTER_API_KEY.
python run.py simpleqa --answerer openai/gpt-6-luna --limit 50
python run.py frames --answerer anthropic/claude-opus-5-5 --retriever exa --limit 20
python run.py browsecomp --answerer Qwen/Qwen3.6-27B --answerer-base-url http://localhost:8000/v1
python run.py seal --subset seal-hard --answerer openrouter/qwen/qwen3.6-27b
```

The benchmarks, by their `run.py` names: `simpleqa`, `simpleqa_verified`, `browsecomp`,
`browsecomp_plus`, `seal`, `widesearch`, `dsqa` (DeepSearchQA), `hle` (Humanity's Last Exam),
`frames`, `draco` and `financeagent`. `python run.py --help` lists every flag.

Before a first run:

- **Every run spends money on three APIs**: search, the answerer and the judge. An agentic
  benchmark issues tens of searches and several long model calls per question, so start with
  `--limit`. It draws a seeded random sample, not the first N questions.
- **Run from a checkout.** `run.py` is not part of the installed package.
- **`uv sync --locked` installs the library versions in `uv.lock`.** `pip install -e .` resolves
  its own, and a run's manifest records only the Python version.
- **Datasets are not redistributed.** Each loader downloads from the benchmark's own source into
  `.datasets/` and verifies a pinned digest; a mismatch stops the run. HLE is gated: accept its
  terms on Hugging Face and set `HF_TOKEN`.

## Search APIs

`--retriever` picks the search API. A call sends the agent's query, with whitespace collapsed and
cut to the API's length limit, plus the fixed preset in the table. Nothing else is sent: no result
count, no token budget, no date or domain filter. Each API therefore returns its own default number
of results, and the harness does not equalise them.

| `--retriever` | API | Query sent as | Preset |
|---|---|---|---|
| `brave` (default) | Brave LLM Context | `q` | none |
| `brave-fast` | Brave LLM Context | `q` | `mode=fast` |
| `brave-web` | Brave Web Search | `q` | `extra_snippets=false`, `text_decorations=false` |
| `brave-web-long` | Brave Web Search | `q` | `extra_snippets=true`, `snippet_mode=Long`, `text_decorations=false` |
| `exa`, `exa-lite` | Exa `/search` | `query` | `type=auto` / `type=lite`, `contents.highlights=true` |
| `parallel-turbo`, `-fast`, `-basic`, `-advanced` | Parallel `/v1/search` | `objective`, and again as the only `search_queries` entry (cut to 200 characters) | that `mode` |
| `tavily`, `tavily-advanced` | Tavily `/search` | `query` | `search_depth=basic` / `advanced` |
| `perplexity`, `perplexity-fast` | Perplexity `/search` | `query` | none / `search_type=fast` |
| `keenable` | Keenable `/v1/search` | `query` | none |

- **Query length.** Brave accepts 600 characters and 75 words, Tavily 1,500 characters and
  Parallel 5,000. A longer query is cut at a word boundary. Agent-mode task files record the query
  as it was sent.
- **Timeouts and retries are the same for every API.** Each attempt gets 60 seconds, and there are
  up to four. Only a transport failure or HTTP 408, 409, 425, 429, 500, 502, 503 or 504 is retried,
  with jittered exponential backoff of at least the wait the API asks for, capped at 60 seconds. A
  search that succeeds but returns little is never re-issued.
- **Keys.** `BRAVE_SEARCH_API_KEY` (or `BRAVE_API_KEY`), `EXA_API_KEY`, `PARALLEL_API_KEY`,
  `TAVILY_API_KEY`, `PERPLEXITY_API_KEY`, `KEENABLE_API_KEY`.
- **Rate.** `--concurrency-search` (default 16) caps the search calls in flight across all tasks,
  and `--search-rate` paces call starts for a rate-limited key.

Every request builder and response parser is in [`harness/retrieval.py`](harness/retrieval.py),
side by side. If a preset there is out of date, or unfair to an API, please open an issue or a pull
request.

## Models and judges

### The answerer

`--answerer` takes `openai/…` (Responses API), `anthropic/…` (Messages API, Claude 4.6 or later) or
`openrouter/…`, with `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or `OPENROUTER_API_KEY`.

With `--answerer-base-url` it can be any model served by an OpenAI-compatible server such as vLLM
or SGLang. Set `ANSWERER_API_KEY` if the server needs a key, and `CHAT_TEMPLATE_KWARGS=0` if it
rejects vLLM's `chat_template_kwargs`.

- `--reasoning-effort` sets the reasoning effort, and `--sampling` the decoding profile as JSON
  (`'{"temperature":1.0,"top_p":0.95}'`). Both are recorded in the manifest.
- `--context-window` is the model's maximum number of input tokens. It sizes context compaction and
  the prompt cap. OpenAI and OpenRouter do not report a window, so pass it for them (the default is
  262,144). If the advertised window also counts output, subtract the output limit and leave some
  margin.

### The judge

By default each benchmark is graded by its reference judge. These are OpenAI models
(`OPENAI_API_KEY`), except on BrowseComp-Plus and DSQA, whose judges are called through OpenRouter
(`OPENROUTER_API_KEY`).

On four boards (HLE, FRAMES, DRACO and FinanceAgent) the default is itself a substitute for the
published judge, and the manifest records it as `judge.official: false`.

Any other judge, set with `--judge provider/model` or with `--judge-base-url` and `JUDGE_API_KEY`
for a served model, measures something different under the same name. The harness therefore
requires `--allow-nonreference-judge` to use one.

The answerer and judge flags can also be set through environment variables (`ANSWERER_MODEL`,
`JUDGE_MODEL` and the others that `--help` names).

## Output

Each run writes to `runs/<benchmark>/<tag>/`, where `<tag>` is `--tag` or, without it, a UTC
timestamp followed by the process id.

| File | Contents |
|---|---|
| `<task id>.json` | One finished task. A task file that exists is done. |
| `pending/<task id>.json` | A task waiting for a retry. |
| `manifest.json` | Every input that decides the score. |
| `summary.json` | The score, its interval, and counts of everything that went wrong. |
| `raw/` (with `--trace`) | Every raw API response, one file per task. |

**Failures are retried on the next invocation.** If the judge failed, only the grade is retried,
against the stored answer. If generation failed (a model error, every search failing, a crash or a
timeout), the answer is generated again. After five attempts the task scores as wrong. A run with
tasks still pending reports `complete: false` and exits non-zero. Run the same command again with
the same `--tag` to finish it.

**A run never mixes two configurations.** Resuming into a directory whose manifest differs stops
with an error. The manifest covers the prompts, the scaffold settings, the judge, the dataset, the
assigned questions, the subset, the models, the search API and its preset, both concurrency
settings, the search rate, the Python version and a digest of the harness source.

`--trace` also stores, in each task file, everything the model read and wrote. The files are large,
and they are what makes a grade auditable. [docs/HARNESS.md](docs/HARNESS.md) describes the files
and how a run proceeds.

## Published results

Blog post: _link to be added_

The numbers in Brave's blog post were produced by this harness with no page filtering: every page a
search API returned reached the model.

- **Model and judge.** The published runs used GPT-6 Luna as the answerer and as the judge on every
  board (`--judge openai/gpt-6-luna --allow-nonreference-judge`). Their scores can be compared with
  each other, not with a leaderboard.
- **Harness revision.** They used an earlier revision of this harness, so their manifests carry a
  different `harness_sha256`.
- **Reruns.** Search APIs and hosted models change over time. Running the benchmarks again gives a
  new measurement, not a reproduction.

## Data

[`data/`](data/) holds what the blog post's numbers are computed from:

- the leaked pages, per question and search API, each with its type, the evidence found in the
  returned excerpt, and the judges' and readers' verdicts;
- the score of every question for every search API;
- the table of comparisons between search APIs, and a script that recomputes it;
- the prompts given to the judges and readers.

For BrowseComp, BrowseComp-Plus and HLE the data carries ids, hosts, URLs with free text redacted,
and verdicts, and never question or answer text. Question text appears only as the search query of
SimpleQA and SimpleQA Verified, whose single search is the question itself.

[data/README.md](data/README.md) describes every file and field. The harness does not read this
folder.

## Layout

```
run.py                    the command line
harness/agent.py          the search loop: compaction, nudges, forced answer
harness/retrieval.py      the search APIs, one class each
harness/client.py         the model clients, for the answerer and the judges
harness/runner.py         task pool, write-once task files, manifest-checked resume
harness/spec.py           what a benchmark declares, and the dataset pin-and-verify path
harness/metrics.py        the scoring primitives
benchmarks/<name>/        prompts, dataset pin, scaffold settings, judge profile, metric
data/                     the leaked pages and per-question scores behind the published results
docs/HARNESS.md           how a run works
```

Each `benchmarks/<name>/bench.py` is the whole declaration of its benchmark: where the dataset
comes from and its digest, the prompts, the judge and the exact parameters it is called with, and
the metric.

**To add a search API**, subclass `Retriever` in `harness/retrieval.py` (`name`, `endpoint`,
`key_envs`), implement `request()` and `parse()`, and list the class in `REGISTRY`.

**To add a benchmark**, add `benchmarks/<name>/bench.py` exporting `BENCH`, an instance of a
`Bench` subclass (see `harness/spec.py`).

## Security

Please report security problems as [SECURITY.md](SECURITY.md) describes, not in a public issue.

## Licence

The code is MIT-licensed. Prompt text and grading logic reproduced from the benchmarks and from
other harnesses keep their own licences; [NOTICE](NOTICE) lists each file.

Datasets are not redistributed and keep their own terms. A run directory holds questions, reference
answers and retrieved page text in plain form. For BrowseComp, BrowseComp-Plus and HLE, publish
nothing from `runs/` beyond `summary.json` and `manifest.json`. Each search API's terms govern
what you may store and publish from its results.
