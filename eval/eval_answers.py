"""End-to-end answer benchmark on FinanceBench with an LLM judge. Resumable.
Usage: python eval/eval_answers.py [--limit 10] [--name ...]"""
import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "generation"))
from answer import clean_citations, generate, retrieve  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("eval")

JUDGE_PROMPT = """You grade answers to financial questions.
Question: {question}
Reference answer: {gold}
Candidate answer: {answer}

Reply with exactly one word:
CORRECT   - the candidate gives the same key facts/numbers as the reference (small rounding differences are fine)
INCORRECT - the candidate is wrong, contradicts the reference, or misses the key number
REFUSED   - the candidate says it does not know or cannot answer"""


def judge(q: dict, answer: str, model: str) -> str:
    if "i don't know" in answer.lower().replace("’", "'"):
        return "REFUSED"  # checked in code: 100% reliable, no LLM needed
    resp = Groq(max_retries=5).chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(
            question=q["question"], gold=q["answer"], answer=answer)}],
        temperature=0,
    )
    word = resp.choices[0].message.content.strip().upper()
    for label in ("INCORRECT", "CORRECT"):  # INCORRECT first: it contains CORRECT
        if label in word:
            return label
    return "UNPARSED"


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/financebench_subset.jsonl")
    ap.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--collection", default="bge_small_1500")
    ap.add_argument("--llm", default="openai/gpt-oss-120b")
    ap.add_argument("--judge", default="openai/gpt-oss-20b")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--name", default="baseline_bge_small_1500_k6")
    args = ap.parse_args()

    qs = [json.loads(l) for l in open(args.questions, encoding="utf-8")][: args.limit]
    out = Path(f"eval/results/answers_{args.name}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if out.exists() else set()
    log.info("%d questions, %d already done", len(qs), len(done))

    model = SentenceTransformer(args.embed_model)
    client = QdrantClient(path="data/qdrant")
    for i, q in enumerate(qs, 1):
        if q["financebench_id"] in done:
            continue
        chunks = retrieve(q["question"], args.k, model, client, args.collection)
        answer, cited = clean_citations(generate(q["question"], chunks, args.llm))
        verdict = judge(q, answer, args.judge)
        row = {
            "id": q["financebench_id"], "type": q["question_type"], "question": q["question"],
            "gold": q["answer"], "answer": answer, "verdict": verdict,
            "cited": [f"{chunks[n-1]['doc_id']} p{chunks[n-1]['page']}" for n in cited if 1 <= n <= len(chunks)],
            "invalid_citations": sum(1 for n in cited if not 1 <= n <= len(chunks)),
        }
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        log.info("[%d/%d] %s", i, len(qs), verdict)
        time.sleep(20)  # stay under the free tier's 8,000 tokens/minute

    rows = [json.loads(l) for l in open(out, encoding="utf-8")]
    n = len(rows)
    summary = {"name": args.name, "n": n}
    for label in ("CORRECT", "INCORRECT", "REFUSED"):
        summary[label.lower()] = round(sum(r["verdict"] == label for r in rows) / n, 3)
    summary["invalid_citations"] = sum(r["invalid_citations"] for r in rows)
    with open("eval/results/answers_summary.csv", "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=summary.keys())
        if f.tell() == 0:
            w.writeheader()
        w.writerow(summary)
    log.info("%s", summary)


if __name__ == "__main__":
    main()