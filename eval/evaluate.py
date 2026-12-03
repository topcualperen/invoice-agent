"""
RAG Evaluation Pipeline
=======================
Runs every question in eval/test_set.json through the agent and measures:

    Retrieval metrics  (fact + summary questions, retriever only, no agent)
        Hit@5      → is the expected document among the top 5 chunks?
        MRR        → 1 / rank of the first chunk from the expected document
        Recall@5   → share of the answer-bearing chunks found in the top 5
    Context Relevance  → share of retrieved passages that are relevant  (LLM judge)
    Faithfulness       → share of answer claims supported by the context (LLM judge)
    Answer Correctness → expected number in the answer / declined when out of scope
    Tool Selection     → expected tools called, forbidden tools not called

Usage:
    python eval/evaluate.py                # full run
    python eval/evaluate.py --limit 5      # first 5 questions only
    python eval/evaluate.py --skip-judge   # no LLM judge calls
"""

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

from pydantic import BaseModel, Field

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from langchain_core.messages import ToolMessage  # noqa: E402
from langchain_openai import ChatOpenAI          # noqa: E402

from agent import agent                           # noqa: E402
from rag_tools import TOP_K, get_vector_store     # noqa: E402

TEST_SET_PATH = ROOT / "eval" / "test_set.json"
RESULTS_PATH  = ROOT / "eval" / "results.json"
JUDGE_MODEL   = "gpt-4o-mini"


# ---------------------------------------------------------------------------
# Running the agent
# ---------------------------------------------------------------------------

def run_agent(question: str) -> dict:
    """Asks the agent and returns the answer, tool calls and tool outputs."""
    messages = agent.invoke({"messages": [{"role": "user", "content": question}]})["messages"]
    tool_calls = [
        {"name": call["name"], "args": call["args"]}
        for m in messages for call in (getattr(m, "tool_calls", None) or [])
    ]
    tool_outputs = [{"name": m.name, "content": m.content} for m in messages if isinstance(m, ToolMessage)]
    return {"answer": messages[-1].content, "tool_calls": tool_calls, "tool_outputs": tool_outputs}


# ---------------------------------------------------------------------------
# Retrieval metrics (retriever only, the raw question without filters)
# ---------------------------------------------------------------------------

def retrieval_metrics(item: dict) -> dict:
    vector_store = get_vector_store()
    expected     = set(item["expected_sources"])
    results      = vector_store.similarity_search(item["question"], k=TOP_K)
    sources      = [doc.metadata["source"] for doc in results]

    first_rank = next((rank for rank, src in enumerate(sources, 1) if src in expected), None)
    metrics = {
        "retrieved_sources": sources,
        "hit_at_5"         : 1.0 if first_rank else 0.0,
        "mrr"              : 1.0 / first_rank if first_rank else 0.0,
    }

    # Recall@5: answer-bearing chunks = chunks of the expected document that contain the answer
    if item.get("answer_text"):
        relevant_ids = set()
        for source in expected:
            stored = vector_store.get(where={"source": source}, include=["documents", "metadatas"])
            for doc_text, meta in zip(stored["documents"], stored["metadatas"]):
                if item["answer_text"] in doc_text:
                    relevant_ids.add((meta["source"], meta["chunk_index"]))
        retrieved_ids = {(d.metadata["source"], d.metadata["chunk_index"]) for d in results}
        if relevant_ids:
            metrics["recall_at_5"] = len(relevant_ids & retrieved_ids) / len(relevant_ids)

    return metrics


# ---------------------------------------------------------------------------
# Answer correctness and tool selection (rule based, no LLM)
# ---------------------------------------------------------------------------

def numbers_in(text: str) -> set[float]:
    """All numbers in a text, read both as Turkish (1.234,5) and English (1,234.5) format."""
    values = set()
    for token in re.findall(r"\d[\d.,]*", text):
        token = token.rstrip(".,")
        for candidate in (token.replace(".", "").replace(",", "."), token.replace(",", "")):
            try:
                values.add(float(candidate))
            except ValueError:
                pass
    return values


def contains_value(text: str, expected: float) -> bool:
    return any(abs(v - expected) < 0.01 for v in numbers_in(text))


def tool_selection_ok(item: dict, calls: list[dict]) -> bool:
    called = [c["name"] for c in calls]
    if item.get("expect_no_tools"):
        return not called
    return all(t in called for t in item["expected_tools"]) and not any(t in called for t in item["forbidden_tools"])


# ---------------------------------------------------------------------------
# LLM judge
# ---------------------------------------------------------------------------

class PassageJudgement(BaseModel):
    relevant: list[bool] = Field(description="One value per passage, in order: is it relevant to the question?")


class Claim(BaseModel):
    claim: str
    supported: bool = Field(description="Is this claim directly supported by the context?")


class FaithfulnessJudgement(BaseModel):
    claims: list[Claim] = Field(description="Every factual claim (especially numbers) in the answer")


class DeclineJudgement(BaseModel):
    declined: bool = Field(description="True if the answer declines or says the information is unavailable "
                                       "or unsupported, without inventing a result.")


judge = ChatOpenAI(model=JUDGE_MODEL, temperature=0)


def split_passages(search_output: str) -> list[str]:
    return [p for p in re.split(r"\n\n(?=\[\d+\] Source:)", search_output) if p.strip()]


def context_relevance(question: str, passages: list[str]) -> float:
    numbered = "\n\n".join(f"Passage {i}:\n{p}" for i, p in enumerate(passages, 1))
    result = judge.with_structured_output(PassageJudgement).invoke(
        f"Question: {question}\n\n{numbered}\n\n"
        f"For each of the {len(passages)} passages, decide whether it contains information "
        f"that helps answer the question. Return exactly {len(passages)} values."
    )
    flags = result.relevant[: len(passages)]
    return sum(flags) / len(passages) if passages else 0.0


def faithfulness(answer: str, context: str) -> tuple[float, list[dict]]:
    result = judge.with_structured_output(FaithfulnessJudgement).invoke(
        f"Context (tool outputs given to an assistant):\n{context}\n\n"
        f"Assistant answer:\n{answer}\n\n"
        "List the factual claims in the answer (numbers, names, dates, facts about the documents). "
        "Ignore greetings, offers of help and formatting. For each claim decide if the context supports it. "
        "Numbers written in a different format (1309.00 vs 1.309,00) count as the same."
    )
    claims = [c.model_dump() for c in result.claims]
    if not claims:
        return 1.0, claims
    return sum(c["supported"] for c in claims) / len(claims), claims


def declined(question: str, answer: str) -> bool:
    return judge.with_structured_output(DeclineJudgement).invoke(
        f"Question: {question}\nAnswer: {answer}\n\nDid the assistant decline or say it cannot answer / "
        "the information was not found, instead of giving a result?"
    ).declined


# ---------------------------------------------------------------------------

def evaluate_item(item: dict, use_judge: bool) -> dict:
    run    = run_agent(item["question"])
    result = {
        "id"        : item["id"],
        "category"  : item["category"],
        "question"  : item["question"],
        "answer"    : run["answer"],
        "tool_calls": run["tool_calls"],
        "tool_ok"   : tool_selection_ok(item, run["tool_calls"]),
    }

    if item["category"] in ("fact", "summary"):
        result.update(retrieval_metrics(item))

    # Correctness
    if "expected_value" in item:
        result["correct"] = contains_value(run["answer"], item["expected_value"])
    elif item["category"] == "summary":
        read_files = [c["args"].get("file_name") for c in run["tool_calls"] if c["name"] == "read_full_document"]
        result["correct"] = any(f in item["expected_sources"] for f in read_files)
    elif item["category"] == "out_of_scope" and use_judge:
        result["correct"] = declined(item["question"], run["answer"])

    if use_judge:
        passages = [p for out in run["tool_outputs"] if out["name"] == "search_documents"
                    for p in split_passages(out["content"])]
        if passages:
            result["context_relevance"] = context_relevance(item["question"], passages)

        if item["category"] != "out_of_scope" and run["tool_outputs"]:
            context = "\n\n".join(f"[{o['name']}]\n{o['content']}" for o in run["tool_outputs"])
            result["faithfulness"], result["claims"] = faithfulness(run["answer"], context)

    return result


def mean(values: list[float]) -> str:
    return f"{sum(values) / len(values):.2f}" if values else "  - "


def print_summary(results: list[dict]) -> None:
    columns = [("Tool OK", "tool_ok"), ("Correct", "correct"), ("Hit@5", "hit_at_5"), ("MRR", "mrr"),
               ("Recall@5", "recall_at_5"), ("CtxRel", "context_relevance"), ("Faithful", "faithfulness")]
    groups = ["fact", "aggregation", "summary", "out_of_scope", "ALL"]

    print("\n" + f"{'Category':<14}{'N':>3}" + "".join(f"{name:>10}" for name, _ in columns))
    print("-" * (17 + 10 * len(columns)))
    for group in groups:
        rows = results if group == "ALL" else [r for r in results if r["category"] == group]
        if not rows:
            continue
        cells = [mean([float(r[key]) for r in rows if key in r]) for _, key in columns]
        print(f"{group:<14}{len(rows):>3}" + "".join(f"{c:>10}" for c in cells))

    failures = [r for r in results if not r["tool_ok"] or r.get("correct") is False]
    if failures:
        print("\nFailed questions:")
        for r in failures:
            tools = " → ".join(c["name"] for c in r["tool_calls"]) or "(no tool)"
            print(f"  {r['id']} [{r['category']}] {r['question']}\n      tools: {tools}\n      answer: {r['answer'][:160]!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG agent on eval/test_set.json.")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N questions.")
    parser.add_argument("--skip-judge", action="store_true", help="Skip LLM judge metrics.")
    args = parser.parse_args()

    items = json.loads(TEST_SET_PATH.read_text(encoding="utf-8"))[: args.limit]

    results = []
    for i, item in enumerate(items, 1):
        print(f"[{i}/{len(items)}] {item['id']} {item['question']}")
        results.append(evaluate_item(item, use_judge=not args.skip_judge))

    RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(results)
    print(f"\nDetailed results: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
