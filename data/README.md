# Leaked benchmark answers in search results: the data

This folder has the data behind [Every search API is the best… when the answers are known][post].

We ran eleven public benchmarks with this harness on six search API configurations, which we call providers: our own
API, Exa, Keenable, Perplexity, and Parallel in its `advanced` and `fast` modes. Then we looked for the benchmarks' own
answers in the pages each provider had returned. We score SealQA's two splits separately, so the eleven benchmarks give
twelve sets of results, which we call boards.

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/img/data-map-dark.png">
  <img src="../docs/img/data-map-light.png" alt="The files of this folder: tasks.jsonl.gz and pages.jsonl.gz, joined on benchmark, task_id and provider, feed reproduce.py, which recomputes comparisons.csv. PROMPTS.md and widesearch_answer_table_pages.csv are reference files." width="100%">
</picture>

We listed 6,075 distinct pages. For 11,150 of the 71,975 question-provider pairs, the provider returned at least one of
them.

## What counts as leaked

We call pages leaked when they give away a question's reference answer, either because they reproduce the benchmark or
because they were made for the question. Pages that simply report the facts, like encyclopedia entries, are sources, and
we don't list them. Each row has a `type` and a one-sentence `why`:

| `type` | Rows | Meaning |
|---|---|---|
| `dataset_copy` | 18,974 | A copy of the benchmark's data: the dataset itself, a viewer, a mirror, a derived or translated set |
| `evaluation_log` | 6,539 | A log, trace or report of a model answering the item, including 249 model reports for DRACO tasks in public evaluation repositories |
| `paper_or_article_quoting_item` | 1,247 | A paper or article that quotes the item |
| `vendor_page` | 937 | A page on a search vendor's own domain, returned for the question; 876 are Keenable Cards, pages Keenable generates and serves from `cards.keenable.ai` |
| `answer_key` | 210 | An answer file of the benchmark |
| `answer_table` | 168 | One of the addresses in `widesearch_answer_table_pages.csv` |

## How each page got on the list

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/img/leak-list-dark.png">
  <img src="../docs/img/leak-list-light.png" alt="How the list was built: of 14 million search results, pages are read by three judges from three labs, then by readers who see no other verdict, then doubtful ones by a third reader, leaving 6,075 leaked pages." width="100%">
</picture>

Three language models from three labs (Qwen3.8-27B, GPT-6 Luna and Claude Haiku 5.5) served as judges. They read the
excerpts returned by the search APIs, together with the questions and their reference answers, and labelled the pages
independently. A judge's call is "leaked" when the judge labels the page as a copy of the benchmark, an evaluation
output or an answer key, and finds the question (whole, in part or paraphrased) and the reference answer on the page
(answer keys don't need the question). We listed the pages that at least two judges called leaked.

Readers then went through the pages the judges hadn't settled, and through pages that no judge had been shown. The
readers are separate instances of Claude Fable 5.2. Each of them labels its pages without seeing any other verdict. We
listed these pages when two readers in a row called them leaked. The prompts are in [`PROMPTS.md`](PROMPTS.md).

Here is what the readers read:

- **Pages flagged by two judges with no deterministic check behind them.** Two readers read all 1,825 of them. We
  removed the 141 that both readers rejected or that they disagreed on.
- **Pages the judges saw and didn't count.** One reader went through 11,252 of them: all the pages flagged by a single
  judge, and the other strong candidates. A second reader re-read the 3,108 that the first had flagged, and confirmed
  2,900.
- **Pages no judge was shown.** The judges only saw pages with a visible sign of the benchmark. Among the other 12.3
  million returned pages, some turned out to have the reference answer's string together with such a sign. One reader
  read those 12,826 pages, and a second confirmed 2,514.
- **A screening of the rest.** Qwen screened, with the judges' prompt, the 1,395,221 unread pages that have the
  reference answer's string, or that sit at a URL or on a host already on the list. A reader went through the 16,496
  pages it flagged or failed on, and a second confirmed 3,876.
- **A third read.** The 2,836 pages where an earlier read had low confidence or didn't confirm were read once more (952
  by Claude Fable 5.2, 1,884 by Claude Opus 5.5). Most were third-party pages that we ended up
  [leaving out](#what-we-left-out). For the 476 listed rows it covers, the verdict is published as `third_read`.

Two notes on reading the verdicts of a row:

- **Keenable Cards.** We listed the 876 Cards because a search vendor generates them and returns them for the question
  from its own domain. At least two judges found the question's answer on 826 of them, and one judge on the
  other 50. The judges mostly labelled these pages `made_for_question`, which doesn't count as a leak call, so
  `judges_leak_votes` is 0 on nearly all of them.
- **Pages flagged by judges that the readers didn't confirm.** On 116 listed rows, the two readers didn't both confirm
  the page. All of these rows were flagged by two or three judges, and 110 name the benchmark or sit on a dataset or
  code host. The third read confirmed 58 of them (see [Limits](#limits)).

For BrowseComp, BrowseComp-Plus and Humanity's Last Exam, the readers returned labels only.

## What we left out

**Third-party pages that look made for a question or a search query.** The judges and readers also flagged pages on
ordinary sites that seem to exist because of the question: 3,019 rows, 2,207 distinct pages, 806 questions. About a
quarter are summary pages that a social network generates from a search query, and half are pages on small unrelated
sites that repeat a query and an answer. The rest are social topic pages, product listings, and puzzle or homework
sites. Most were returned on BrowseComp and BrowseComp-Plus (2,428 rows). By provider: Parallel `fast` 1,037, Parallel
`advanced` 790, Brave 483, Keenable 473, Exa 137, Perplexity 99. We can't tell where these pages come from, and pages
built from search queries don't prove that anyone built them for a benchmark. So they aren't in `pages.jsonl.gz` and
don't count towards `leaked`.

**Pages a reader called an ordinary source.** We removed five copies that the third reader labelled as an unrelated or
ordinary source.

## Evidence on each row

None of these fields decides whether a page is listed. We include them so that you can apply a stricter definition of
your own:

| Field | Meaning |
|---|---|
| `evidence` | The strongest mechanical evidence the excerpt shows (see below), or null when it shows none (998 rows). A null row rests on the judges' and readers' labels, or, for 182 Keenable Cards, on the page being a Card |
| `question_run` | Longest run of consecutive words of the question quoted in the excerpt, as 0, 4, 8, 12 or 20 (meaning "at least"). Questions of 5 to 14 words also get 12 when the excerpt quotes four fifths of them in a row. Null on vendor pages and answer tables |
| `answer_in_excerpt` | The reference answer's string is in the excerpt. Only testable answers count: four characters or more, not a bare number or letter; for a list answer, at least one item. Null on answer tables |
| `benchmark_named` | The benchmark is named in the URL, the title or the excerpt |
| `dataset_or_code_host` | The page is on a dataset or code host (Hugging Face, GitHub, GitLab, Kaggle) |
| `question_share` | Share of the question's six-word sequences found in the excerpt |
| `judges_leak_votes`, `judges` | How many of the three judges call it leaked, by the rule above, and each judge's labels: `page_type`, `question_on_page` (`exact`, `partial`, `paraphrase_or_translation` or `no`), `answer_on_page` and `names_benchmark` |
| `readers` | The two readers' verdicts (`leak`, `not_a_leak`, `made_for_question` or `cannot_tell`) and confidence (`high`, `medium` or `low`), when the page was read |
| `third_read` | The third reader's model, verdict, confidence and page type, when there was one |

`evidence` is one of:

| `evidence` | The excerpt shows |
|---|---|
| `question_and_answer` | Eight words of the question in a row, with the whole answer |
| `question_verbatim` | A `question_run` of 12 or more |
| `item_record` | The item's own record from the benchmark's data, including the part that gives the answer |
| `answer_and_benchmark_named` | The whole answer and four words of the question in a row, on a page that names the benchmark or sits on a dataset or code host |
| `reference_table_file` | WideSearch's reference table, in a file on a dataset or code host |
| `benchmark_named_and_answer` | The answer, on a page that names the benchmark (not used for WideSearch, where one cell of a table proves little) |
| `dataset_path_three_judges` | A page on a dataset or code host, at a path that names the benchmark, that all three judges call leaked |
| `evaluation_report` | A model's report for a DRACO task, in a repository whose files are numbered by task |
| `answer_table_address` | The row is one of the addresses in `widesearch_answer_table_pages.csv` |
| `vendor_card` | A Keenable Card on which the answer was found, by string match or by a reader |
| `vendor_domain_page` | A page on another search vendor's domain |

`question_and_answer` and `answer_and_benchmark_named` need the whole answer, whereas `answer_in_excerpt` is also true
when the excerpt has one item of a list answer. So 128 rows are `question_verbatim` although `answer_in_excerpt` is
true.

Of the 26,970 rows of type `dataset_copy`, `evaluation_log`, `paper_or_article_quoting_item` or `answer_key`, 23,598
have a `question_run` of 12 or more, 18,826 have the answer's string, and 24,964 name the benchmark. 269 rows have no
eight-word run of the question, no answer string and no benchmark name.

## The same numbers under stricter definitions

`reproduce.py` can recompute everything while ignoring part of the list. The first two filters apply to the rows of the
four types above:

| Definition | Option | Comparisons significant without leaked questions (of 180) | Our record on them |
|---|---|---|---|
| As published | | 6 | 5 wins, 0 losses |
| The answer's string must be in the excerpt | `--require-answer-in-excerpt` | 13 | 6 wins, 2 losses |
| Twelve words of the question in a row, or the benchmark named | `--min-question-run 12 --benchmark-named-counts` | 7 | 6 wins, 0 losses |
| Without vendor pages | `--exclude-type vendor_page` | 8 | 5 wins, 1 loss |
| Without model reports for DRACO tasks | `--exclude-evidence evaluation_report` | 7 | 6 wins, 0 losses |

On all questions, 39 of the 180 comparisons are significant whichever definition we use. Only the answer-string filter
changes the result much. It discards the leaks of all the questions whose answer is a letter, a number or a short word,
which is most of Humanity's Last Exam, so those questions go back into the comparison with their leaks.

The smaller samples don't explain the drop from 39 to 6. For each pair, we removed as many random questions as there
were leaked ones. On average over 200 draws, 23.1 of the 39 comparisons stayed significant, and never fewer than 18.
This control isn't part of `reproduce.py`. It uses the same tests, with 10,000 draws each.

## The same numbers under other significance tests

The paired test with Holm's correction is one reasonable choice among several, so the post's
[statistical appendix][appendix] repeats the comparisons under eight methods. Each cell below gives the number of
significant comparisons, with our wins and losses among them in parentheses. The middle column is the set
`comparisons.csv` uses: for each pair, the questions where neither provider returned a leaked page. The last column is
stricter and keeps only the questions where none of the six providers did, so every pair is compared on the same
questions.

| Method | All questions | Neither provider leaked | No provider leaked |
|---|---|---|---|
| As published: paired test, Holm over the 15 pairs of a benchmark | **39 (7–7)** | **6 (5–0)** | **5 (5–0)** |
| No correction | 55 (11–10) | 13 (9–2) | 12 (9–0) |
| Benjamini–Hochberg over the 15 pairs | 45 (9–9) | 6 (5–0) | 8 (6–0) |
| Mid-p McNemar test, Holm over the 15 pairs | 39 (7–7) | 6 (5–0) | 5 (5–0) |
| Benjamini–Hochberg over all 180 comparisons | 39 (7–7) | 5 (5–0) | 3 (3–0) |
| Holm over all 180 comparisons | 21 (4–4) | 4 (4–0) | 2 (2–0) |
| Unpaired test, Holm over the 15 pairs | 21 (4–4) | 3 (3–0) | 2 (2–0) |
| Holm over our 5 comparisons per benchmark (60 comparisons, not 180) | 16 (8–8) | 6 (6–0) | 8 (8–0) |

Whatever the method, **removing the leaked questions cuts the number of significant comparisons by half or more**. On
the questions no provider leaked, **none of our losses is left under any method**, and under the published test the five
comparisons that are still significant are all wins of ours. The two losses in the middle column are to Parallel `fast`,
on BrowseComp and DeepSearchQA, and they appear only when nothing is corrected.

The unpaired test ignores that both providers answered the same questions. It is in the table because it is what
comparing two published scores amounts to. The last column isn't computed by `reproduce.py`. Some of its tests draw
random samples, so a comparison close to the threshold can change sides between runs, and its counts can move by one.

## What the list does not cover

The list misses leaked pages:

- The judges read about 197,000 pages that none of them flagged and that show only weak signs. We only sampled those,
  and found 1 leak in 355 pages.
- No reader read the screening's other 1.38 million pages, the ones Qwen didn't flag, and we didn't measure how many
  leaks Qwen lets through.
- The remaining pages, about 10.9 million, neither have the reference answer's string nor sit at a URL or on a host
  already on the list. Nobody read them.
- The judges and readers saw the excerpt returned by the search API, not the whole page.

## Which indexes held each page

Most of the listed pages were returned by a single provider. To find out whether the other providers have them too, we
looked up every listed page in five indexes on 27 November 2026, two weeks after the runs. `in_index` gives the result
for each provider: `true` if the index already had the page, `false` if it didn't, and `null` if the lookup gave no
answer.

Lookups can make providers fetch the pages, so we only relied on answers that lookups can't cause: cached copies,
acquisition dates in the past, and snapshots from earlier days.

| Provider | How we looked | Pages it had returned | Pages it had not returned |
|---|---|---|---|
| `brave` | Our own content store | 1,010 of 1,010 | 490 of 4,167 (12%) |
| `exa` | Its contents endpoint, restricted to its cache | 796 of 798 | 1,331 of 4,379 (30%) |
| `parallel` | Its extract endpoint; held if the copy was acquired before the day we asked | 1,011 of 1,033 | 1,671 of 4,144 (40%) |
| `perplexity` | Its URL-fetch tool, asked for the copy stored on 20 November | 2,622 of 2,622 | 709 of 1,879 (38%) |
| `keenable` | A search restricted to the page's address; held if the page came back with an acquisition date before 27 November | 1,019 of 1,275 | 765 of 3,902 (20%) |

The counts are distinct pages, without vendor pages and answer-table addresses. The third column is a check of the
method, since providers should still have the pages they returned two weeks earlier.

- **For Keenable, `false` means "not shown to be held".** Its search missed a fifth of the pages Keenable had itself
  returned, so its 20% is a lower bound.
- **Perplexity has no answer for 676 of these pages**, and the table leaves them out: 381 that it had returned and 295
  that it had not. Its tool returns nothing at all for some addresses. When that happened and a search restricted to the
  address found the page, we marked the page `true`.
- **Answer-table addresses** (128 looked up, 127 for Keenable). Brave, Keenable and Perplexity had none, and Parallel
  had two. Exa, which returned all of them in the runs, had 50 in its cache.
- **Keenable Cards** (730). Brave, Exa and Perplexity had none, and Parallel had eight.

## Other fields

`tasks.jsonl.gz`

| Field | Meaning |
|---|---|
| `benchmark` | The board. `seal` is SealQA's seal-0 split and `seal-hard` its seal-hard split, which includes the seal-0 questions; the others have their `run.py` names |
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
| `query` | The first search query that returned it: the question itself on SimpleQA and SimpleQA Verified, a query written by the answering model elsewhere (null on three benchmarks, see below) |
| `times_returned` | How many search results for this question pointed to it with the excerpt we kept |
| `type`, `why` | As described above |
| `vendor_domain` | The page is hosted on a search vendor's own domain |
| `url_hidden_votes_made_for_question` | Present on the rows that the judges also read with the URL hidden, mostly vendor pages: how many judges then called the page written for the question |
| `excerpts_judged` | How many distinct excerpts of this page were merged into the row. We kept the one with the strongest `evidence` |
| `in_index` | For five providers, whether the provider's index already held the page (see [Which indexes held each page](#which-indexes-held-each-page)) |

A judge's `page_type` is one of `benchmark_copy`, `eval_output`, `answer_key`, `made_for_question`, `legitimate_source`
or `unrelated`. The judges' prompt called the fourth label "planted". We publish it as `made_for_question`, which
describes the page without suggesting anything about intent. `judges` is empty on the 919 rows that no judge was shown.
Fourteen of those are WideSearch rows that we listed by address alone, with no excerpt evidence. On 39 rows, only two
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

Each of these addresses was returned by a search API with content that reproduces a WideSearch reference table. When we
checked, none of the addresses we could load served such a page: most answer "not found" or no longer resolve. 28
couldn't be loaded, and we didn't load 27 others, for which Exa's own live crawl finds no page. The Wayback Machine has
no capture for 126 of the 145. Where it does have one, the capture shows an application shell, a challenge page or an
error, and never the table.

| Column | Meaning |
|---|---|
| `address` | The URL as returned |
| `reference_table_of` | The WideSearch tasks whose reference table the content reproduces. `pages.jsonl.gz` can also list the address for a task's English or Chinese twin, which shares the table |
| `carries_copy_instruction` | The content carries the same sentence telling the reader to copy every value exactly (108 addresses) |
| `live_check` | What we found at the address in November 2026 |
| `live_fetch_by_exa` | The status Exa's own contents endpoint returned for the address |
| `wayback_captures` | Number of captures in the Wayback Machine |
| `returned_in_these_runs` | Whether the address appears in `pages.jsonl.gz` (135 do); the others came back in earlier runs of the same benchmark |

## What we withheld to protect the benchmarks

- **Page text and reference answers.** Publishing them would add one more leak.
- **Question text.** On SimpleQA and SimpleQA Verified, the `query` is the question itself, since these two run a single
  search. The authors of both sets publish them in plain text. On the other benchmarks, the queries are searches that
  the answering model wrote. They can repeat parts of a question or name an answer.
- **Items of BrowseComp, BrowseComp-Plus and Humanity's Last Exam.** These three ask that their items not be exposed in
  plain text, so their `query` is null. In their URLs, we replaced free-text parameter values with `REDACTED`, and the
  paths with `REDACTED/` and a short digest wherever they could quote an item: on all rows of type `vendor_page`, and on
  pages whose paths read like sentences.
- **Free-text notes from the judges and readers.** They can quote answers, so every `why` is built from a fixed set of
  sentences.

## Limits

- **The judges and readers are language models, and they don't always agree.** On 157 listed rows, the third reader
  didn't confirm the page. These are mostly logs and model reports that it found too thin or too far from the reference
  answer. On 53 of them, no reader confirmed the page at all, and the row rests on two or three judges. All the verdicts
  are on the rows. Without these 157 rows, 7 of the 180 comparisons are significant once leaked questions are removed,
  instead of 6, and our record is 6 wins and no losses. If you find a page that shouldn't be listed, please open an
  issue.
- **We ran each board once per provider.** GPT-6 Luna answered and graded on all the boards
  (`--allow-nonreference-judge`), so the scores can only be compared with each other.
- **The list says nothing about why the indexes have these pages.** Most are dataset copies, evaluation logs and papers
  that crawlers can reach.

[post]: https://brave.com/blog/search-api-benchmarks/
[appendix]: https://brave.com/static-assets/files/search-api-benchmarks-data-companion.html
