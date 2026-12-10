"""Embed every chunk and store it in a local Qdrant collection.
Resumable: if stopped, rerun and it continues where it left off."""
import argparse
import json
import logging
import time

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

MAX_CHARS = 2000  # the model reads at most 512 tokens (about 2,000 chars)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("index")


def doc_title(doc_id: str) -> str:
    return doc_id.replace("_", " ")  # 3M_2022_10K -> 3M 2022 10K


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="data/chunks/chunks_size1500_ov200.jsonl")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--collection", default="bge_small_1500")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--fresh", action="store_true", help="delete and rebuild from zero")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.chunks, encoding="utf-8")]
    log.info("%d chunks loaded", len(rows))

    model = SentenceTransformer(args.model)
    model.max_seq_length = 512
    dim = model.get_sentence_embedding_dimension()
    client = QdrantClient(path="data/qdrant")

    if args.fresh and client.collection_exists(args.collection):
        client.delete_collection(args.collection)
    if not client.collection_exists(args.collection):
        client.create_collection(
            args.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )

    # Point ids are row numbers, written in order, so the count tells us where to resume.
    start = client.count(args.collection, exact=True).count
    start -= start % args.batch  # redo the last partial batch to be safe
    log.info("resuming at chunk %d of %d", start, len(rows))

    t0 = time.time()
    for i in range(start, len(rows), args.batch):
        batch = rows[i : i + args.batch]
        texts = [f"{doc_title(r['doc_id'])}\n{r['text'][:MAX_CHARS]}" for r in batch]
        vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        client.upsert(
            args.collection,
            points=[
                models.PointStruct(id=i + j, vector=v.tolist(), payload=r)
                for j, (r, v) in enumerate(zip(batch, vecs))
            ],
        )
        done = i + len(batch)
        if (done // args.batch) % 20 == 0 or done == len(rows):
            log.info("%d/%d chunks (%.0fs)", done, len(rows), time.time() - t0)

    log.info("done: %d points", client.count(args.collection, exact=True).count)


if __name__ == "__main__":
    main()