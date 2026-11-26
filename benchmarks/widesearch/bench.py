"""WideSearch: fill a whole table from the web. ByteDance, arXiv:2508.07999, 200 tasks.

`--subset en` or `--subset zh` picks one language's 100.

The metric is row F1, and a row counts only if EVERY cell in it is right. The whole-table success
rate is also reported, but it is near zero for every system the paper measures, so it separates
nothing.

Denominators are the FULL predicted and gold row counts, not the join: a missing row costs recall
and an invented row costs precision.

Grading is upstream's evaluator, step for step; each departure that can change a score is marked
DEVIATION.

DEVIATION: a coverage checkpoint fires once per task, on the agent's first voluntary stop. It asks
which cells are still missing or single-sourced and to search for them now. Upstream's one injection
goes the other way: a "stop calling tools and answer" message at its step cap.
`--no-gap-check` turns it off.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from harness import metrics
from harness.client import judge_text
from harness.spec import Bench, Task, fetch

# Upstream's patterns, verbatim: the table fence, a run of `|` lines, and the first number in a cell.
MD_BLOCK_RE = re.compile(r"```markdown(.*?)```", re.DOTALL)
PIPE_ROWS_RE = re.compile(r"((?:\|.*\n?)+)")
NUM_RE = re.compile(r"[-+]?\d*\.\d+%?|[-+]?\d+\.?\d*%?")
# Upstream's pattern. It requires a scheme, so a cell of bare domains yields no hosts at all:
# two such cells match whatever domains they name.
URL_RE = re.compile(r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+")

# Pinned to a dataset revision, not `main`, so an upstream re-upload cannot change these files.
REPO = "https://huggingface.co/datasets/ByteDance-Seed/WideSearch/resolve/6531a7e5b497d44c8912407e0cb3dc95bd98cc09"

# WideSearch's name, arXiv id and task-id form (`ws_en_001`), plus "answer key".
BANNED = r"widesearch|2508\.07999|\bws_(?:en|zh)_\d{3}\b|answer\s*key"


def norm_column(s: str) -> str:
    """A header, lowercased, with all whitespace and any BOM removed. DEVIATION: upstream removes
    only literal spaces and strips the ends, leaving an inner tab or NBSP, or any BOM, to the
    judge's alignment."""
    return re.sub(r"\s+", "", str(s).replace("\ufeff", "")).lower()


# The cell preprocessors and metrics that upstream's `eval_pipeline` names.
# Every metric takes (response, target, criterion); only `number_near` reads the criterion.


def extract_number(s: str) -> str:
    """The first number in the cell, commas removed, else `NULL`. A trailing `%` stays:
    `number_near` reads it as /100, so a gold `59.60%` must not become `59.60`."""
    found = NUM_RE.findall(str(s).replace(",", ""))
    return found[0] if found else "NULL"


def norm_str(s: str) -> str:
    """Lowercase, minus literal spaces and asterisks, so markdown bold and spacing are ignored. Only
    literal spaces: a tab or an NBSP still counts."""
    return str(s).lower().strip().replace(" ", "").replace("*", "")


def norm_date(s: str) -> str:
    """`YYYY-MM-DD` when the cell parses as a date, else the cell unchanged."""
    import dateparser  # lazy: slow to import

    d = dateparser.parse(str(s), settings={"PREFER_DAY_OF_MONTH": "first"})
    return d.strftime("%Y-%m-%d") if d else str(s)


def exact_match(response: str, target: str, criterion: Any = None) -> float:
    """Equal, ignoring case."""
    return float(str(response).lower() == str(target).lower())


def url_match(response: str, target: str, criterion: Any = None) -> float:
    """The SET of hostnames in each cell must agree, whatever the paths. Hosts compare raw, so
    `www.example.com` and `example.com` differ."""

    def hosts(v: str) -> set[str]:
        return {urlparse(u).netloc for u in URL_RE.findall(str(v))}

    return float(hosts(response) == hosts(target))


def in_match(response: str, target: str, criterion: Any = None) -> float:
    """The response is a substring of the target, case-sensitive: upstream's direction."""
    return float(str(response) in str(target))


def number_near(response: str, target: str, criterion: Any = None) -> float:
    """Within a RELATIVE tolerance. A `%` in a cell means /100 on that side, so `5%` equals `0.05`.
    The whole cell must parse: `about 5` does not match `5`."""
    tol = float(criterion or 0)

    def val(v: str) -> float | None:
        s = str(v)
        try:
            return float(s.replace("%", "")) / 100.0 if "%" in s else float(s)
        except (ValueError, TypeError):
            return None

    a, b = val(response), val(target)
    if a is None or b is None:
        # Two identical unparseable cells still match, so a column of "N/A" is scoreable.
        return float(a is None and b is None and str(response) == str(target))
    return float(abs(a - b) <= abs(b) * tol)


def date_near(response: str, target: str, criterion: Any = None) -> float:
    """Within 31 days, as the tasks ask for month-level dates. Two cells that both fail to parse
    as dates match."""
    import dateparser  # lazy: slow to import

    def parse(v: str):
        try:
            return dateparser.parse(str(v), settings={"PREFER_DAY_OF_MONTH": "first"})
        except Exception:
            return None

    a, b = parse(response), parse(target)
    if a is None or b is None:
        return float(a is None and b is None)
    return float(abs((a - b).days) <= 31)


PREPROCESS = {
    "extract_number": extract_number,
    "norm_str": norm_str,
    "norm_date": norm_date,
}
METRICS = {
    "exact_match": exact_match,
    "url_match": url_match,
    "in_match": in_match,
    "number_near": number_near,
    "date_near": date_near,
}


def last_json(text: str) -> dict | None:
    """Upstream's `parse_markdown_json`: the LAST ```json fence holding an object. DEVIATION: with
    no such fence, it also accepts a reply that is one JSON object, bare or in a plain ``` fence."""
    text = text or ""
    if blocks := re.findall(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL):
        with contextlib.suppress(ValueError):
            if isinstance(obj := json.loads(blocks[-1]), dict):
                return obj
        return None
    with contextlib.suppress(ValueError):
        if isinstance(obj := json.loads(text.strip().removeprefix("```").removesuffix("```")), dict):
            return obj
    return None


def extract_table(text: str):
    """Upstream's `WideSearchResponse.extract_dataframe`: the reply's first table, or None. No
    leniency is added, so a table upstream rejects scores zero here too."""
    import pandas as pd  # lazy: slow to import

    text = text or ""
    if blocks := MD_BLOCK_RE.findall(text):
        block = blocks[0]
    else:
        # No ```markdown fence: the first run of `|` lines, between the first pipe and the last.
        pipes = [m.start() for m in re.finditer(r"\|", text)]
        if len(pipes) < 4:
            return None
        start = text.rfind("\n", 0, pipes[0]) + 1
        end = text.find("\n", pipes[-1])
        span = text[start : end if end != -1 else None]
        block = PIPE_ROWS_RE.search(span).group(1)  # always matches: the span holds every pipe
    lines = block.strip().split("\n")
    lines[0] = lines[0].replace(" ", "").lower()  # header row only
    rows = [
        "|".join(p.strip() for p in ln.split("|"))
        for ln in (x.strip() for x in lines)
        if "|" in ln and not set(ln) <= set("|-: ")
    ]
    try:
        # Upstream's call with its defaults: "N/A" reads as NaN, like a blank gold cell, and a
        # table it cannot parse scores zero.
        df = pd.read_csv(io.StringIO("\n".join(rows)), sep="|")
    except Exception:
        return None
    return df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed")]]


class WideSearch(Bench):
    name = "widesearch"
    headline = "row F1 (Avg@1)"
    dataset = {
        "url": f"{REPO}/widesearch.jsonl",
        "file": "widesearch.jsonl",
        "sha256": "bba28ec51dce28fa617f82617d88fcd6bdd4cd4d7f0a4d70db07d7fa8a90bdf4",
        "gold_url": f"{REPO}/widesearch_gold/",
        # The gold TABLES are what the F1 is computed against, so they are pinned too: one digest
        # over the scored split's gold CSVs, name and bytes, in instance-id order.
        "gold_sha256": {
            "all": "60916f75c76a7d79e108e4d869385a27a5beb04266e35f22fcff4a6b51249e79",
            "en": "6e292f6908d2386ffff798635563e8502f540ba782fb33b27318e68f066a55cd",
            "zh": "e96041544a452955b31c755414b5ed76b9c19410a5a157036085852fd8f2ff23",
        },
        "rows": 200,
        "splits": ["en", "zh"],
    }
    subset = None  # both languages
    agent = {
        "max_turns": 60,
        "max_output_tokens": 32000,
        "thinking": True,
        "preserve_thinking": True,
        # Off: the deliverable is one table, and a tracker block in the reply could pass for part of it.
        "state_tracker": False,
        "gap_check_on_stop": True,
        # A row scores the minimum over its cells, so sampling noise compounds across a table: the
        # finalize turn samples at a lower temperature.
        "finalize_temperature": 0.6,
        "min_answer_chars": 600,  # only under --no-gap-check: the checkpoint forces the answer first
        "max_wall_s": 2100.0,
        "finalize_reserve_s": 240.0,
        "ledger_max_tokens": 24000,
        "ledger_max_chars": 96000,
    }
    agent_prompts = {
        "finalize_system_prompt": "finalize_prompt.txt",
        "ledger_prompt": "ledger_prompt.txt",
        "gap_check_prompt": "gap_check_prompt.txt",
    }
    judge = {
        # Pinned snapshot: the cell judge is part of the metric. No temperature: upstream's config
        # holds one outside the request arguments, so it is never sent.
        "model": "openai/gpt-4.1-2025-04-14",
        "temperature": None,
        "max_tokens": 10240,
        "system": None,
        # No `response_format`: JSON mode suppresses the per-item analysis the prompt demands.
        "prompt": "judge_column_prompt.txt",
    }
    banned_query = BANNED

    def load(self, cache: Path) -> list[Task]:
        path = self.data_path(cache)
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(rows) != self.dataset["rows"]:
            raise SystemExit(f"widesearch: {len(rows)} rows, expected {self.dataset['rows']}")
        if self.subset:
            rows = [r for r in rows if r["language"] == self.subset]
        tasks, h = [], hashlib.sha256()
        for r in sorted(rows, key=lambda x: x["instance_id"]):
            iid = r["instance_id"]
            gold = fetch(
                self.dataset["gold_url"] + f"{iid}.csv",
                cache / self.name / "gold" / f"{iid}.csv",
            )
            h.update(gold.name.encode())
            h.update(gold.read_bytes())
            spec = json.loads(r["evaluation"])
            if not set(spec["unique_columns"]).issubset(spec["required"]):
                raise SystemExit(f"widesearch: {iid} names a join key that is not a required column")
            tasks.append(Task(iid, r["query"], str(gold), {"evaluation": spec}))
        want = self.dataset["gold_sha256"][self.subset or "all"]
        if (got := h.hexdigest()) != want:
            raise SystemExit(
                f"widesearch: gold digest {got} != pinned {want}: a cached gold CSV is not the pinned "
                f"file; delete {cache / self.name / 'gold'} and re-run."
            )
        return tasks

    async def grade(self, t: Task, answer: str, judge) -> dict:
        """Upstream's `evaluate_single_query`, step for step and in its order."""
        import pandas as pd  # lazy: slow to import

        ev = t.extra["evaluation"]
        required, unique, pipeline = ev["required"], ev["unique_columns"], ev["eval_pipeline"]
        zero = {"grade": "INCORRECT", "graded": True, "f1_row": 0.0, "f1_item": 0.0, "success": 0.0}

        if (pred := extract_table(answer)) is None:
            return {**zero, "parse_error": True}
        gold = pd.read_csv(t.gold)
        gold.columns = [norm_column(c) for c in gold.columns]
        pred.columns = [norm_column(c) for c in pred.columns]
        gold = gold[required]
        n_judge = 0  # the most attempts any one judge call needed
        if set(pred.columns) != set(required):
            mapping, n = await self.align(judge, list(pred.columns), required)
            n_judge = max(n_judge, n)
            pred = pred.rename(columns=mapping)
        # Two headers aligned onto one name is a mismatch: upstream raises on the duplicate column, which
        # also scores zero.
        if set(pred.columns) != set(required) or pred.columns.duplicated().any():
            return {**zero, "column_mismatch": True, "n_judge_attempts": max(1, n_judge)}
        pred = pred[required]
        for c in required:
            # Cells compare as strings, so an int column meeting a float one is cast first: 3 != 3.0.
            if {gold[c].dtype.kind, pred[c].dtype.kind} == {"i", "f"}:
                gold[c], pred[c] = gold[c].astype(float), pred[c].astype(float)
            gold[c], pred[c] = gold[c].astype(str), pred[c].astype(str)
        gold = gold.drop_duplicates(subset=unique)
        pred = pred.drop_duplicates(subset=unique)
        for c in unique:
            if {"llm_judge", "exact_match"} & set(pipeline[c]["metric"]):
                mapping, n = await self.align(judge, pred[c].tolist(), gold[c].tolist())
                n_judge = max(n_judge, n)
                pred[c] = pred[c].map(lambda v, m=mapping: m.get(v, v))
        for c, spec in pipeline.items():
            for name in spec.get("preprocess") or []:
                gold[c], pred[c] = gold[c].map(PREPROCESS[name]), pred[c].map(PREPROCESS[name])

        inner = pd.merge(gold, pred, on=unique, how="inner", suffixes=("_gold", "_pred"))
        per_col: dict[str, list[float]] = {}
        for col in required:
            if col in unique:
                per_col[col] = [1.0] * len(inner)  # key columns match by construction
                continue
            spec = pipeline[col]
            g, p = inner[f"{col}_gold"].tolist(), inner[f"{col}_pred"].tolist()
            scores = [1.0] * len(inner)
            for name in spec["metric"]:
                if name == "llm_judge":
                    got, n = await self.judge_column(judge, spec.get("criterion"), p, g)
                    n_judge = max(n_judge, n)
                    if got is None:
                        return {
                            "grade": "UNGRADED",
                            "graded": False,
                            "judge_error": f"column {col!r}: the judge reply did not parse",
                            "n_judge_attempts": n_judge,
                        }
                else:
                    got = [METRICS[name](a, b, spec.get("criterion")) for a, b in zip(p, g, strict=True)]
                scores = [min(a, b) for a, b in zip(scores, got, strict=True)]
            per_col[col] = scores

        # One wrong cell zeroes the row. DEVIATION: a gold row counts once, via its best match, or several
        # predicted rows mapped to one gold key would push recall past 1; extras still cost precision.
        rows = [min(per_col[c][i] for c in required) for i in range(len(inner))]
        items = [sum(per_col[c][i] for c in required) for i in range(len(inner))]
        best: dict[tuple, int] = {}
        for i, key in enumerate(inner[unique].itertuples(index=False)):
            if key not in best or (rows[i], items[i]) > (rows[best[key]], items[best[key]]):
                best[key] = i
        tp_row = sum(rows[i] for i in best.values())
        tp_item = sum(items[i] for i in best.values())
        n_pred, n_gold = len(pred), len(gold)
        p_row = tp_row / n_pred if n_pred else 0.0
        r_row = tp_row / n_gold if n_gold else 0.0
        p_item = tp_item / (n_pred * len(required)) if n_pred else 0.0
        r_item = tp_item / (n_gold * len(required)) if n_gold else 0.0
        f_row, f_item = metrics.f1(p_row, r_row), metrics.f1(p_item, r_item)
        # Upstream's whole-table flag. DEVIATION: its identical-tables shortcut is left out: it never
        # fires, because upstream adds a column per aligned key before comparing shapes.
        success = float(f_row == 1.0 and f_item == 1.0)
        return {
            "grade": "CORRECT" if success else "INCORRECT",
            "graded": True,
            "f1_row": f_row,
            "f1_item": f_item,
            "success": success,
            "precision_row": p_row,
            "recall_row": r_row,
            "n_pred_rows": n_pred,
            "n_gold_rows": n_gold,
            "n_judge_attempts": max(1, n_judge),
        }

    async def align(self, judge, response: list, reference: list) -> tuple[dict, int]:
        """Upstream's `primary_key_preprocess`: the grader maps response strings onto the
        reference's. A reply that does not parse maps nothing, as upstream."""
        prompt = self.read("align_prompt.txt").format(response=response, reference=reference)
        text, n = await judge_text(judge, prompt, self.judge)
        if not text.strip():
            # DEVIATION: no reply is an outage, so the task is re-graded later; upstream aligns nothing.
            raise RuntimeError("the alignment call got no reply")
        return last_json(text) or {}, n

    async def judge_column(self, judge, criterion, pred: list[str], gold: list[str]):
        """Upstream's `llm_judge_column`: one call grades a whole column. Returns (scores, attempts).

        DEVIATION: an unparseable reply returns None, leaving the task ungraded (retried, then zero),
        not upstream's zeros: truncation is likeliest on the biggest tables, and zeros blame the model.
        """
        if not pred:
            return [], 0  # no joined rows: a `{}` call scores nothing, and a prose reply would park the task
        payload = {
            f"idx_{i}": {"response": p, "target": t} for i, (p, t) in enumerate(zip(pred, gold, strict=True))
        }
        # `str(payload)`, not JSON: the dict is rendered exactly as upstream renders it.
        prompt = self.read(self.judge["prompt"]).format(criterion=criterion, response=str(payload))
        text, n = await judge_text(judge, prompt, self.judge)
        if (scores := last_json(text)) is None:
            return None, n

        def cell(i: int) -> float:
            # DEVIATION: only a number in [0, 1] counts: `min(1.0, nan)` is 1.0, so a NaN would pass the row.
            try:
                f = float(scores.get(f"idx_{i}"))
            except (TypeError, ValueError):
                return 0.0
            return f if 0.0 <= f <= 1.0 else 0.0

        return [cell(i) for i in range(len(pred))], n

    def score(self, results: list[dict], n_assigned: int) -> dict:
        # Absent tasks score zero, so every mean is over the assigned denominator.
        def avg(k: str) -> float:
            return sum(r.get(k, 0.0) for r in results) / n_assigned if n_assigned else 0.0

        n_success = sum(1 for r in results if r.get("success") == 1.0)
        lo, hi = metrics.wilson_ci(n_success, n_assigned)
        return {
            "headline": avg("f1_row"),
            # A bootstrap over tasks: the headline is a mean of per-task F1, not a binomial rate.
            "headline_ci95": metrics.bootstrap_mean_ci([r.get("f1_row", 0.0) for r in results], n_assigned),
            "f1_by_row": avg("f1_row"),
            "f1_by_item": avg("f1_item"),
            "success_rate": avg("success"),
            "success_ci95": [lo, hi],
            "n_assigned": n_assigned,
            "n_parse_errors": sum(1 for r in results if r.get("parse_error")),
            "n_column_mismatch": sum(1 for r in results if r.get("column_mismatch")),
            # Tasks the judge left ungraded, which score zero; likeliest on the largest tables.
            "n_judge_errors": sum(1 for r in results if not r.get("graded") and r.get("judge_error")),
        }


BENCH = WideSearch()
