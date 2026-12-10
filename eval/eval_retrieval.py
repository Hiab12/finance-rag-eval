"""Retrieval benchmark on FinanceBench: is the evidence page in the top-k?
Usage: python eval/eval_retrieval.py [--collection ...] [--name ...]"""
import argparse
import csv
import json
import logging
import time
from pathlib import Path

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
KS = [1, 3, 5, 10, 20]
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("eval")


def gold_pages(q: dict) -> set[tuple[str, int]]:
    # FinanceBench pages are 0-based, ours are 1-based (checked by hand on 3M p.47 -> 48)
    return {(q["doc_name"], e["evidence_page_num"] + 1) for e in q["evidence"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/financebench_subset.jsonl")
    ap.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--collection", default="bge_small_1500")
    ap.add_argument("--name", default="baseline_bge_small_1500")
    args = ap.parse_args()

    qs = [json.loads(l) for l in open(args.questions, encoding="utf-8")]
    model = SentenceTransformer(args.embed_model)
    client = QdrantClient(path="data/qdrant")
    out_dir = Path("eval/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, t0 = [], time.time()
    for q in qs:
        vec = model.encode(QUERY_PREFIX + q["question"], normalize_embeddings=True)
        hits = client.query_points(args.collection, query=vec.tolist(), limit=max(KS)).points
        found = [(h.payload["doc_id"], h.payload["page"]) for h in hits]
        gold = gold_pages(q)
        rank = next((i + 1 for i, f in enumerate(found) if f in gold), None)
        rows.append({
            "id": q["financebench_id"],
            "type": q["question_type"],
            "question": q["question"],
            "gold": "; ".join(f"{d} p{p}" for d, p in sorted(gold)),
            "rank": rank or "",
            "doc_hit@5": int(any(d == q["doc_name"] for d, _ in found[:5])),
            "top1": f"{found[0][0]} p{found[0][1]}",
        })

    n = len(rows)
    summary = {"name": args.name, "n": n}
    for k in KS:
        summary[f"hit@{k}"] = round(sum(1 for r in rows if r["rank"] and r["rank"] <= k) / n, 3)
    summary["mrr"] = round(sum(1 / r["rank"] for r in rows if r["rank"]) / n, 3)
    summary["doc_hit@5"] = round(sum(r["doc_hit@5"] for r in rows) / n, 3)
    summary["seconds"] = round(time.time() - t0, 1)

    with open(out_dir / f"retrieval_{args.name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    summary_file = out_dir / "retrieval_summary.csv"
    new = not summary_file.exists()
    with open(summary_file, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=summary.keys())
        if new:
            w.writeheader()
        w.writerow(summary)
    log.info("%s", summary)


if __name__ == "__main__":
    main()