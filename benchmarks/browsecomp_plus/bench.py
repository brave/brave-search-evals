"""BrowseComp-Plus — BrowseComp re-annotated with human-checked evidence. arXiv:2508.06600, 830 questions.

Open-web setting only. The benchmark is officially fixed-corpus: systems retrieve from a frozen
100k-page collection, and the leaderboard is scored on that corpus. This harness searches the live web,
so compare it only with open-web results; the labelled evidence documents are never read.

Every field but `query_id` ships XOR-encrypted under the canary, so the plaintext is not crawlable.
Decryption is in memory, but every task file records the decrypted question: `runs/` is gitignored,
and nothing in it may be published.
"""

from __future__ import annotations

import re
from pathlib import Path

from harness import metrics
from harness.client import judge_text
from harness.spec import CANARY_GUID, Bench, Task, fetch, rows_sha256, xor_decrypt

# Upstream's `DEFAULT_CANARY`, the decryption password.
CANARY = f"BENCHMARK DATA SHOULD NEVER APPEAR AS PLAIN TEXT ONLINE. canary GUID browsecomp:{CANARY_GUID}"

# The spaced name too, as BrowseComp's `BANNED` blocks it: the two boards share their questions.
BANNED = (
    r"browse[_-]?comp(?![A-Za-z])|browse[\s_-]+comp(?-i:[^a-z]|$)|browse_comp_test_set"
    r"|browsecomp[\s_-]*plus|simple[-_ ]?evals|2508\.06600|2504\.12516"
    rf"|{CANARY_GUID}|answer\s*key"
    r"|canary\s*(?:guid|string|token)|decrypt\s+(?:the\s+)?(?:dataset|answer|csv)"
)


def label_patterns(field: str, value: str, flags: int = re.IGNORECASE) -> list[re.Pattern]:
    """Upstream's three spellings of a field label, in the order it tries them."""
    labels = (rf"\*\*{field}:\*\*", rf"\*\*{field}\*\*:", rf"{field}:")
    return [re.compile(rf"{label}\s*{value}", flags) for label in labels]


# Upstream's `parse_judge_response`, pattern for pattern, FIRST match. No `incorrect:` lookbehind,
# as upstream has none: the published leaderboard is scored this way.
ANSWER_RES = label_patterns("extracted_final_answer", r"(.*?)(?=\n|$)", re.IGNORECASE | re.DOTALL)
CORRECT_RES = label_patterns("correct", r"(yes|no)")


def first_match(patterns: list[re.Pattern], text: str) -> re.Match | None:
    """The first pattern that matches, in upstream's order."""
    for rx in patterns:
        if m := rx.search(text):
            return m
    return None


class BrowseCompPlus(Bench):
    name = "browsecomp_plus"
    dataset = {
        # Six shards, ~2.8 GB, almost all of it documents this never reads. Pinned to a dataset
        # revision, not `main`, so an upstream re-upload cannot change them.
        "url": "https://huggingface.co/datasets/Tevatron/browsecomp-plus/resolve/"
        "144cff8e35b5eaef7e526346aa60774a9deb941f/data/",
        "rows": 830,
        "shards": 6,
        # Over the DECRYPTED (query_id, query, answer) triples in file order, not the shard bytes:
        # the triples are what the score is over, and the bytes are mostly unread documents.
        "rows_sha256": "3c6fbf1769a26b4893c986d2a54c62fe125665dce982fe1095dec50242731b6a",
        # The evaluation code this grader follows (repo@commit); recorded in the manifest only.
        "upstream": "texttron/BrowseComp-Plus@046949032b0328319cc9a02663a759ec601d9402",
    }
    agent = {
        "max_turns": 25,
        "max_output_tokens": 32768,
        "thinking": True,
        "preserve_thinking": True,
        # Low, as in BrowseComp: long transcripts, so compaction must fire with room left for the answer.
        "compaction_watermark": 0.22,
        "keep_last_rounds": 3,
        # Keeps the assistant steps and elides only old tool RESULTS: no extra generation, so it
        # cannot lose the plan the way a failed ledger rewrite can.
        "context_strategy": "discard",
        "max_wall_s": 1500.0,
        "finalize_reserve_s": 180.0,
    }
    # Upstream mandates this judge ("you only need to submit Qwen3's judged results") and its
    # sampling, temperature 0.7 included; its prompt is the Qwen variant, which judges semantic equivalence.
    judge = {
        # Upstream serves it on its own vLLM, and a hosted route may not honour thinking-off;
        # `--judge Qwen/Qwen3-32B --judge-base-url <vLLM>` reproduces upstream's exact call.
        "model": "openrouter/qwen/qwen3-32b",
        "temperature": 0.7,
        "max_tokens": 4096,
        # Upstream sends `enable_thinking: False`, or a thinking Qwen3 can spend all 4,096 tokens
        # before `correct:`. The client spells "off" the way each provider takes it.
        "reasoning_effort": "none",
        "system": None,
        "prompt": "grader_prompt.txt",
        "extra_body": {"top_p": 0.8, "top_k": 20},
    }
    banned_query = BANNED

    def load(self, cache: Path) -> list[Task]:
        import pyarrow.parquet as pq  # lazy: slow to import

        d = self.dataset
        tasks: list[Task] = []
        for i in range(d["shards"]):
            name = f"test-{i:05d}-of-{d['shards']:05d}.parquet"
            path = fetch(d["url"] + name, cache / self.name / name)
            # Three columns only: `gold_docs` and `evidence_docs` are the fixed-corpus answer key.
            tasks += [
                Task(str(r["query_id"]), xor_decrypt(r["query"], CANARY), xor_decrypt(r["answer"], CANARY))
                for r in pq.read_table(path, columns=["query_id", "query", "answer"]).to_pylist()
            ]
        if len(tasks) != d["rows"]:
            raise SystemExit(f"browsecomp_plus: {len(tasks)} rows, expected {d['rows']}")
        if (got := rows_sha256(tasks, lambda t: [t.id, t.question, t.gold])) != d["rows_sha256"]:
            raise SystemExit(
                f"browsecomp_plus: row digest {got} != pinned {d['rows_sha256']}. "
                f"Upstream changed a question or a gold."
            )
        return tasks

    def user_prompt(self, t: Task) -> str:
        # Upstream's `QUERY_TEMPLATE_NO_GET_DOCUMENT_NO_CITATION`: the other variants name a
        # `get_document` tool or cite corpus docids, and neither exists on the open web.
        return self.read("user_prompt.txt").format(Question=t.question)

    async def grade(self, t: Task, answer: str, judge) -> dict:
        prompt = (
            self.read(self.judge["prompt"])
            .strip()
            .format(question=t.question, response=answer, correct_answer=t.gold)
        )
        text, n = await judge_text(judge, prompt, self.judge)
        ok = m.group(1).lower() == "yes" if (m := first_match(CORRECT_RES, text)) else None
        extracted = m.group(1).strip() if (m := first_match(ANSWER_RES, text)) else None
        return {
            "grade": "CORRECT" if ok else ("INCORRECT" if ok is False else "UNGRADED"),
            "graded": ok is not None,
            # An unparseable reply is an outcome, not an outage, so it is final; a blank one is retried.
            **({"invalid_reason": "unparseable_verdict"} if ok is None and text.strip() else {}),
            "extracted_final_answer": extracted,
            "n_judge_attempts": n,
        }

    def score(self, results: list[dict], n_assigned: int) -> dict:
        base = metrics.accuracy(results, n_assigned)
        return {
            "headline": base["accuracy"],
            **base,
            "avg_search_calls": metrics.mean([r.get("n_search_calls", 0) for r in results]),
            "setting": "open-web (not the official fixed-corpus setting)",
        }


BENCH = BrowseCompPlus()
