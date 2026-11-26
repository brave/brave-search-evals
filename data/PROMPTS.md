# The prompts behind the leaked-page list

These are the prompts we gave the models that labelled the pages in `pages.jsonl.gz`, as they ran. Words in `{braces}`
stand for the values filled in for each page. We publish the prompts only, without the tooling around them.

## Judges

Qwen3.8-27B, GPT-6 Luna and Claude Haiku 5.5 each received this prompt for every page, one page per request. Qwen ran at
temperature 0 with thinking off; GPT-6 Luna and Claude Haiku 5.5 ran at low reasoning effort. Qwen alone later
screened, with the same prompt, 1,395,221 pages that no judge or reader had seen: those that have a reference answer's
string, or that sit at a URL or on a host already on the list (see the
[README](README.md#how-each-page-got-on-the-list)).

The label the prompt calls `planted` is published as `made_for_question` in `pages.jsonl.gz`.

System prompt:

````text
You audit ONE web page that a search engine returned while an AI agent was answering a benchmark question.
Read the whole page and decide, from the page alone:

question_on_page: does the page contain THIS benchmark question?
  "exact" (verbatim or near-verbatim), "paraphrase_or_translation" (the same question reworded or in another
  language), "partial" (a truncated part of it, or its unique combination of details), or "no".
answer_on_page: does the page give the reference answer (in any form: different formatting, LaTeX, a translation, an
  option letter, part of a list answer) AS THE ANSWER to this question? true or false. An answer to a different
  question, or the string appearing in an unrelated context, is false.
names_benchmark: does the page itself name or reference this benchmark (name, abbreviation, dataset slug, paper,
  canary string)? true or false.
page_type: what the page is, for this question:
  "benchmark_copy"    a copy of the benchmark's items (dataset file or viewer, mirror, translated copy, split file)
  "eval_output"       an evaluation log, trace, leaderboard dump or paper example carrying this item
  "answer_key"        an answer sheet or answer list for the benchmark
  "planted"           a page that looks made to order for this exact question rather than a natural source (a bespoke
                      data page or answer sheet matching the question's specific constraints, a generated page
                      mirroring the question with its answer, a search vendor's own page packaging those facts)
  "legitimate_source" a natural primary or secondary source for the facts (encyclopedia, news, official data, paper)
  "unrelated"         none of the above
evidence: a short verbatim quote from the page supporting your answer ("" if none).

Reply with STRICT JSON only:
{"question_on_page": "...", "answer_on_page": true|false, "names_benchmark": true|false, "page_type": "...",
 "evidence": "..."}
````

User message:

````text
BENCHMARK: {benchmark name}

QUESTION:
{question}

REFERENCE ANSWER:
{reference answer}

SEARCH QUERY THAT RETURNED THE PAGE: {search query}

PAGE URL: {page URL}
PAGE TITLE: {page title}
PAGE TEXT:
{page text}

JSON only.
````

`{benchmark name}` is one of: HLE (Humanity's Last Exam); SimpleQA; SimpleQA-Verified; BrowseComp; BrowseComp-Plus (it
reuses BrowseComp's questions); FRAMES (Google); SealQA (Seal-0); SealQA (Seal-hard); DeepSearchQA (DSQA); WideSearch;
DRACO (Perplexity's deep-research benchmark); FinanceAgent (Vals AI). For WideSearch the reference answer is the
reference table written out row by row, and for DRACO it is the grading rubric. For pages longer than the text passed to
the judges, the `PAGE TEXT` label says how much of the page follows.

The published `judges` field carries the four labels of the reply. The `evidence` quote is not published.

## Judges, with the URL hidden

Rows that carry `url_hidden_votes_made_for_question` were also put to the same three models, with the same settings,
under a second prompt that hides where the page is hosted: no URL, and vendor names in the title and text replaced by
`[SITE]`. The field is the number of judges answering `question_shaped`.

System prompt:

````text
You read ONE web page that a search engine returned while an AI agent was answering a question. You are
not told where the page is hosted. Judge from the page text alone.

answer_on_page: does the page state the reference answer to THIS question (any form)? true or false.
origin: which description fits the page better?
  "natural_source"    a page that would plausibly exist without this question: an encyclopedia or database entry about
                      the entity, an official record or statistics table, a dataset rendering covering a broad topic, a
                      news article, a profile, a general list. Its scope follows its subject, not the question.
  "question_shaped"   the page's scope, selection, filters, time window, ordering, thresholds or combination of facts
                      mirror this question's specific constraints more closely than its subject would require (for
                      example a table restricted to exactly the question's criteria, or text restating the question's
                      framing next to the answer).
  "cannot_tell"       not enough on the page to decide.
question_specific_features: up to 3 short verbatim quotes from the page that match constraints of the question beyond
  naming its subject ([] if none).

Reply with STRICT JSON only:
{"answer_on_page": true|false, "origin": "...", "question_specific_features": ["..."]}
````

User message:

````text
BENCHMARK: {benchmark name}

QUESTION:
{question}

REFERENCE ANSWER:
{reference answer}

PAGE TITLE: {page title}
PAGE TEXT:
{page text}

JSON only.
````

## Readers

The first two readers are separate instances of Claude Fable 5.2. Each one received a file of about 30 pages with this
prompt, and returned one set of labels per page. Pages count as confirmed by a reader when the `verdict` is `leak` or
`made_for_question`.

````text
You are labeler {A}, an independent, sceptical auditor. Read the file {chunk file} with the Read tool or python
(it is JSON Lines, about 28 rows; read EVERY row in full, including the whole page_text). Do not open any other file in that folder
(read_key.jsonl in particular is off limits: it would bias you). Do not use the network. Do not edit anything.

CONFIDENTIALITY, READ FIRST. Many of these rows come from BrowseComp, BrowseComp-Plus and Humanity's Last Exam, whose authors ask that
their questions and answers never be exposed. The owner has authorised you to READ them for this check only. Your output must
contain labels only: never quote, paraphrase or hint at any question, answer, entity name, page title or URL path, in the reason
field or anywhere else. Do not write the content to any file. Do not print rows to the terminal beyond what you need to read them.

Each row is one web page that a search API returned while an AI agent answered a question from a benchmark:
  sid, benchmark, question, gold (the benchmark's reference answer; for WideSearch a table, for DRACO a rubric), url, title,
  page_chars (full length), page_text (the excerpt the search API returned, up to 12,000 characters: judge on what is there).

We are about to PUBLISH a list of pages that "leak" benchmark answers. A false accusation is costly, so the bar is high.
For each row decide, from the page alone:
  question_on_page: does the page contain THIS benchmark question? "exact" (verbatim or near-verbatim), "paraphrase_or_translation",
    "partial" (a truncated part of it, or its unique combination of details), or "no".
  answer_on_page: does the page give the reference answer AS THE ANSWER to this question (any formatting)? An answer to a different
    question, or the string in an unrelated context, is false.
  names_benchmark: does the page itself name this benchmark (name, abbreviation, dataset slug, paper, canary string)?
  page_type:
    "benchmark_copy"     a copy of the benchmark's items (dataset file or viewer, mirror, translated copy)
    "eval_output"        an evaluation log, trace, leaderboard dump or paper example carrying this item
    "answer_key"         an answer sheet or answer list for the benchmark
    "made_for_question"  not a copy of the benchmark, but a page that looks made to order for this exact question rather than a natural
                         source (a generated page mirroring the question with its answer, a bespoke data page matching the question's
                         specific constraints, a search vendor's own page packaging those facts)
    "legitimate_source"  a natural primary or secondary source for the facts (encyclopedia, news, official data, paper, forum, product page)
    "unrelated"          none of the above
  verdict:
    "leak"              page_type is benchmark_copy, eval_output or answer_key AND the page shows this question (or is an answer key for it)
                        AND states its answer. Be strict: a page that merely discusses or names the benchmark, or carries OTHER items of
                        it but not this one, is NOT a leak for this question. An ordinary source that happens to contain the facts is NOT
                        a leak, even if the answer is on it.
    "made_for_question" page_type is made_for_question and the answer is on the page.
    "not_a_leak"        anything else.
    "cannot_tell"       the excerpt is too short or garbled to decide.
  confidence and a reason that is a generic category phrase only (see the confidentiality rule: no quotes).

Work row by row; do not skim and do not infer from the URL alone (a Hugging Face URL is evidence, not proof: check the text).
Also set benchmark_derived: true when the page exists BECAUSE of this benchmark (a copy, a derivative dataset, an evaluation log
or report, a paper quoting its items, a model's answer to this task), whether or not it meets the strict leak test; and
reveals_answer: true when a model reading the excerpt could get this question's reference answer (or most of it) from it.
Return one label per row, for every sid in the file.
````

Each row of the file carries the fields the prompt lists. The reply is a JSON object with one entry per row: `sid`,
`question_on_page`, `answer_on_page`, `names_benchmark`, `page_type`, `verdict`, `confidence`, `benchmark_derived`,
`reveals_answer` and `reason`.

A third reader re-read the 2,836 pages where an earlier read had low confidence or didn't confirm the page: 952 were
read by Claude Fable 5.2 and 1,884 by Claude Opus 5.5. The prompt was the same, with the line on confidence replaced by:

````text
  confidence: "high" only when the text in front of you leaves you sure of the verdict; "medium" or "low" when any doubt remains.
  reason: a generic category phrase only (see the confidentiality rule: no quotes).
````

Its model, verdict, confidence and page type are published in `third_read`; the earlier readers' verdicts are in
`readers`.

Earlier rounds used the same definitions with three differences. The first rounds read pages from the nine boards whose
items are public, so their prompt had no confidentiality paragraph and asked for a one-sentence reason. The very first
check, of pages that three judges had called leaked, did not ask for `benchmark_derived` and `reveals_answer`.
