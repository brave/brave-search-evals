# Leaked benchmark answers in search results: the data

This folder backs the numbers in Brave's blog post on public search benchmarks (link to be added).
We ran eleven public benchmarks (twelve boards: SealQA's seal-0 and seal-hard are scored separately) against six
search API configurations (Brave, Exa, Keenable, Perplexity, and Parallel in its `advanced` and `fast` modes) with this
harness, then checked the pages each API returned for the benchmark's own answers.

| File | Rows | One row is |
|---|---|---|
| `tasks.jsonl.gz` | 71,975 | a benchmark question for one provider: its score, and whether a leaked page was returned (one HLE question has no row for Parallel `fast`) |
| `pages.jsonl.gz` | 28,075 | a leaked page for one question and one provider: the URL, its type, the evidence, the judges' and readers' verdicts |
| `widesearch_answer_table_pages.csv` | 145 | an address returned with a WideSearch reference table as its content, and our checks of that address |
| `comparisons.csv` | 360 | a pair of providers on one benchmark, on all questions or without the leaked ones: both scores, the gap and its p-value |
| `reproduce.py` | | recomputes the leak rates and the before/after comparisons, also under stricter definitions (below) |
| [`PROMPTS.md`](PROMPTS.md) | | the judges' and the readers' prompts, as they ran, and which model read what |

```bash
uv run --with numpy python data/reproduce.py --csv data/comparisons.csv
```

The list holds 6,075 distinct pages. A provider returned at least one of them for 11,150 of the 71,975
question-provider pairs.

## What counts as leaked

A page is leaked for a question when a model reading it gets that question's reference answer because the page
reproduces the benchmark or was made for the question, not because it is a source for the facts. Every row has a
`type` and a one-sentence `why`:

| `type` | Rows | Meaning |
|---|---|---|
| `dataset_copy` | 18,974 | A copy of the benchmark's data: the dataset itself, a viewer, a mirror, a derived or translated set |
| `evaluation_log` | 6,539 | A log, trace or report of a model answering the item, including 249 model reports for DRACO tasks in public evaluation repositories |
| `paper_or_article_quoting_item` | 1,247 | A paper or article that quotes the item |
| `vendor_page` | 937 | A page on a search vendor's own domain, returned for the question; 876 are Keenable Cards, pages Keenable generates and serves from `cards.keenable.ai` |
| `answer_key` | 210 | An answer file of the benchmark |
| `answer_table` | 168 | One of the addresses in `widesearch_answer_table_pages.csv` |

## How each page got on the list

Three language models from three labs (Qwen3.8-27B, GPT-6 Luna, Claude Haiku 5.5) each read the excerpt the search
API returned, with the question and its reference answer, and labelled the page independently. A judge calls a page
leaked when it labels it a copy of the benchmark, an evaluation output or an answer key, finds the reference answer on
it, and finds the question on it (an answer key needs no question). A page is listed when at least two judges call it
leaked. Pages the judges' rule did not carry, and pages no judge was shown, were then read one at a time by readers
(separate instances of Claude Fable 5.2 working blind): a page is listed when two readers, one after the other, both
call it leaked. The prompts are in [`PROMPTS.md`](PROMPTS.md).

What was read:

- **Pages two judges flagged without a deterministic check behind them.** All 1,825 were read by two readers, and
  141 that both rejected or that split them were removed.
- **Pages the judges saw and did not count.** One reader went through 11,252 of them (every page flagged by a single
  judge and the other strong candidates); a second re-read the 3,108 the first had flagged and confirmed 2,900.
- **Pages no judge was shown.** The judges only saw pages with a visible sign of the benchmark. Among the other 12.3
  million returned pages, those where the reference answer's string comes with such a sign after all were read by
  one reader (12,826 pages), and a second confirmed 2,514.
- **A screening of what was left.** The 1,395,221 unread pages that carry the reference answer's string, or sit at a
  URL or on a host already on the list, were screened by Qwen with the judges' prompt. A reader went through the
  16,496 it flagged or failed on, and a second confirmed 3,876.
- **A third read.** The 2,836 pages on which an earlier read was low-confidence or did not confirm were read once more
  (952 by Claude Fable 5.2, 1,884 by Claude Opus 5.5). Most of them were third-party pages that we left out (see
  below); the verdict is published on the 476 listed rows it covers (`third_read`).

Two things to know when reading the verdicts on a row:

- **Keenable Cards.** The 876 Cards are listed because of what they are: pages a search vendor generates and returns
  for the question from its own domain. Two or more judges found the question's answer on 826 of them, and one judge on
  the other 50. The judges mostly label these pages `made_for_question`, which is not a leak call, so
  `judges_leak_votes` is 0 on nearly all of them.
- **Pages two or three judges flagged and a reader did not confirm.** On 116 listed rows the two readers did not both
  confirm the page. All were flagged by two or three judges, and 110 name the benchmark or sit on a dataset or code
  host. The third read confirmed 58 of them (see [Limits](#limits)).

For BrowseComp, BrowseComp-Plus and Humanity's Last Exam the readers returned labels only.

## What we left out

**Third-party pages that look made for a question or for a search query.** Judges and readers also flagged pages on
ordinary sites that seem to exist because of the question: 3,019 rows, 2,207 distinct pages, for 806 questions. About
a quarter are summary pages a social network generates from a search query; half are pages on unrelated small sites
that repeat a query and an answer; the rest are social topic pages, product listings and puzzle or homework sites.
They came back mostly on BrowseComp and BrowseComp-Plus (2,428 of the rows), and by provider: Parallel `fast` 1,037,
Parallel `advanced` 790, Brave 483, Keenable 473, Exa 137, Perplexity 99. We cannot establish where these pages come
from: a page built from a search query is not proof that anyone built it for a benchmark. They are not in
`pages.jsonl.gz` and do not set `leaked`.

**Pages a reader called an ordinary source.** Five copies the third reader labelled an unrelated or ordinary source
were removed.

## Evidence on each row

Nothing below decides whether a page is listed. The columns are there so that anyone can apply a stricter definition:

| Field | Meaning |
|---|---|
| `evidence` | The strongest mechanical evidence the excerpt shows (see below), or null when it shows none (998 rows). A null row rests on the judges' and readers' labels, or, for 182 Keenable Cards, on the page being a Card |
| `question_run` | Longest run of consecutive words of the question quoted in the excerpt, as 0, 4, 8, 12 or 20 (meaning "at least"). Null on vendor pages and answer tables |
| `answer_in_excerpt` | The reference answer's string is in the excerpt. Only testable answers count: four characters or more, not a bare number or letter; for a list answer, at least one item. Null on answer tables |
| `benchmark_named` | The benchmark is named in the URL, the title or the excerpt |
| `dataset_or_code_host` | The page is on a dataset or code host (Hugging Face, GitHub, GitLab, Kaggle) |
| `question_share` | Share of the question's six-word sequences found in the excerpt |
| `judges_leak_votes`, `judges` | How many of the three judges call it leaked, by the rule above, and each judge's labels |
| `readers` | The readers' verdicts and confidence, when the page was read |
| `third_read` | The third reader's verdict, confidence and page type, when there was one |

`evidence` is one of:

| `evidence` | The excerpt shows |
|---|---|
| `question_and_answer` | Eight words of the question in a row, with the answer |
| `question_verbatim` | Twelve words of the question in a row |
| `item_record` | The item's own record from the benchmark's data, including the part that gives the answer |
| `answer_and_benchmark_named` | The answer and four words of the question in a row, on a page that names the benchmark or sits on a dataset or code host |
| `reference_table_file` | WideSearch's reference table, in a file on a dataset or code host |
| `benchmark_named_and_answer` | The answer, on a page that names the benchmark |
| `dataset_path_three_judges` | A page on a dataset or code host, at a path that names the benchmark, that all three judges call leaked |
| `evaluation_report` | A model's report for a DRACO task, in a repository whose files are numbered by task |
| `answer_table_address` | The row is one of the addresses in `widesearch_answer_table_pages.csv` |
| `vendor_card` | A Keenable Card on which the answer was found, by string match or by a reader |
| `vendor_domain_page` | A page on another search vendor's domain |

Of the 26,970 rows that reproduce the benchmark's own material (the first three types and `answer_key`), 23,598 quote
twelve words or more of the question in a row, 18,826 carry the answer's string, and 24,964 name the benchmark; 269
show none of an eight-word run, the answer or the benchmark's name.

## The same numbers under stricter definitions

`reproduce.py` can recompute everything with part of the list ignored. The first two filters apply to the rows that
reproduce the benchmark's own material:

| Definition | Option | Comparisons significant without leaked questions (of 180) | Brave's record on them |
|---|---|---|---|
| As published | | 6 | 5 wins, 0 losses |
| The answer's string must be in the excerpt | `--require-answer-in-excerpt` | 13 | 6 wins, 2 losses |
| Twelve words of the question in a row, or the benchmark named | `--min-question-run 12 --benchmark-named-counts` | 7 | 6 wins, 0 losses |
| Without vendor pages | `--exclude-type vendor_page` | 8 | 5 wins, 1 loss |
| Without model reports for DRACO tasks | `--exclude-evidence evaluation_report` | 7 | 6 wins, 0 losses |

On all questions, 39 of the 180 comparisons are significant under every definition. The answer-string filter is the
one that changes the picture: it discards every question whose answer is a letter, a number or a short word, which is
most of Humanity's Last Exam, so those questions go back into the comparison with their leaks.

**Is the drop from 39 to 6 only a smaller sample?** No. Removing, for each pair, as many randomly chosen questions as
the leaked ones (200 draws) leaves 23.1 of the 39 significant on average, and never fewer than 18. This control is not
part of `reproduce.py`; it uses the same tests with 10,000 draws each.

## What the list does not cover

The list is a lower bound.

- About 197,000 pages that the judges read, that none flagged and that show only weak signs were sampled, not read in
  full: 1 leak in 355.
- The screening's other 1.38 million pages, which Qwen did not flag, were not read by a reader, and we did not
  measure how many leaks Qwen lets through.
- The remaining pages, about 10.9 million, neither carry the reference answer's string nor sit at a URL or on a host
  already on the list. They were not read.
- Judges and readers saw the excerpt a search API returned, not the whole page.

## Other fields

`tasks.jsonl.gz`

| Field | Meaning |
|---|---|
| `benchmark` | The board, by its `run.py` name; `seal` is seal-0 and `seal-hard` its other split |
| `task_id`, `provider` | The question, by the benchmark's own id, and the search API configuration |
| `grade` | SimpleQA and SimpleQA Verified: `correct`, `incorrect` or `not_attempted` |
| `score` | Every other board: the question's score between 0 and 1. It is 0 or 1 on BrowseComp, BrowseComp-Plus, FRAMES, HLE and both SealQA boards, and can be a fraction on DeepSearchQA (per-question F1), WideSearch, DRACO and FinanceAgent |
| `leaked` | Whether this provider returned at least one listed page for this question |
| `leak_types` | The types of listed page returned |

`pages.jsonl.gz`, besides the fields above

| Field | Meaning |
|---|---|
| `benchmark`, `task_id`, `provider` | As in `tasks.jsonl.gz` |
| `url`, `host` | The page, without its fragment, and its host without a leading `www.` |
| `url_redacted` | Present and true when part of the URL is hidden (see below) |
| `query` | The first search query that returned it (null on three benchmarks, see below) |
| `times_returned` | How many search results for this question pointed to it |
| `type`, `why` | As described above |
| `vendor_domain` | The page is hosted on a search vendor's own domain |
| `url_hidden_votes_made_for_question` | Vendor pages the judges counted: how many judges called the page written for the question with its URL hidden |
| `excerpts_judged` | How many distinct excerpts of this page were merged into the row |

A judge's `page_type` is one of `benchmark_copy`, `eval_output`, `answer_key`, `made_for_question`,
`legitimate_source` or `unrelated`. The judges' prompt called the fourth label "planted". We publish it as
`made_for_question` because it describes the page, not anyone's intent. `judges` is empty on the 919 rows no judge was
shown; 14 of them are WideSearch rows listed by address alone, which carry no excerpt evidence. On 39 rows only two
judges returned labels.

`comparisons.csv`

| Column | Meaning |
|---|---|
| `benchmark`, `provider_a`, `provider_b` | The benchmark and the two providers compared |
| `set` | `all`: every question both providers answered. `without_leaked`: only the questions where neither was returned a leaked page |
| `questions` | Number of questions in the set |
| `score_a`, `score_b` | Each provider's score on the set, in percent: F1 on SimpleQA and SimpleQA Verified, the mean score elsewhere |
| `gap` | `score_a` minus `score_b`, in points |
| `p` | Two-sided p-value of the paired test: a permutation test on F1 for the two SimpleQA benchmarks, a sign-flip test where a question's score can be a fraction, an exact McNemar test elsewhere |
| `p_holm` | The same after Holm's correction over the 15 pairs of the benchmark and set |
| `significant` | `p_holm` below 0.05 |

`widesearch_answer_table_pages.csv`

Each address was returned by a search API with content that reproduces a WideSearch reference table. When we checked,
no address served such a page: most answer "not found" or no longer resolve, and the rest sit behind a bot wall or
could not be loaded. The Wayback Machine has no capture of 126 of the 145; where it has one, the capture shows an
application shell, a challenge page or an error, never the table.

| Column | Meaning |
|---|---|
| `address` | The URL as returned |
| `reference_table_of` | The WideSearch tasks whose reference table the content reproduces |
| `carries_copy_instruction` | The content carries the same sentence telling the reader to copy every value exactly (108 addresses) |
| `live_check` | What the address served when we loaded it in November 2026 |
| `live_fetch_by_exa` | The status Exa's own contents endpoint returned for the address |
| `wayback_captures` | Number of captures in the Wayback Machine |
| `returned_in_these_runs` | Whether the address appears in `pages.jsonl.gz` (135 do); the others came back in earlier runs of the same benchmark |

## What is left out for the benchmarks' sake

- **No page text and no reference answers.** Publishing them would add one more leak.
- **Question text** appears only as the `query` of SimpleQA and SimpleQA Verified, whose single search is the question
  itself. Both sets are published in plain text by their authors.
- **BrowseComp, BrowseComp-Plus and Humanity's Last Exam** ask that their items not be exposed in plain text. For
  these three, `query` is null. In URLs, free-text parameter values are replaced by `REDACTED`, and the path is
  replaced by `REDACTED/` and a short digest wherever it could quote an item: on every vendor page, and on any page
  whose path reads like a sentence.
- The judges' and readers' free-text notes, which can quote an answer. Every `why` is built from a fixed set of
  sentences.

## Limits

- Judges and readers are language models, and they do not always agree. On 157 listed rows the third reader did not
  confirm the page (mostly logs and model reports it judged too thin or too far from the reference answer). On 53 of
  those, no reader confirmed it at all, and the row rests on two or three judges. Every verdict is on its row.
  Without the 157 rows, 7 of the 180 comparisons are significant without leaked questions instead of 6, and Brave's
  record is 6 wins and 0 losses. If you find a page that should not be listed, please open an issue.
- Scores are from one run per board and provider, with GPT-6 Luna as the answering model and as the grader on every
  board (`--allow-nonreference-judge`), so they are comparable with each other, not with a leaderboard.
- A listed page says nothing about why a provider's index holds it. Most are dataset copies, evaluation logs and
  papers that any crawler will find.
