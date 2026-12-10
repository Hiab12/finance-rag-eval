"""Search the Qdrant index: python src/retrieval/search.py "your question" """
import argparse

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

# bge models work best when the query (not the documents) gets this prefix
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--collection", default="bge_small_1500")
    args = ap.parse_args()

    model = SentenceTransformer(args.model)
    client = QdrantClient(path="data/qdrant")
    vec = model.encode(QUERY_PREFIX + args.query, normalize_embeddings=True)
    hits = client.query_points(args.collection, query=vec.tolist(), limit=args.k).points

    for rank, h in enumerate(hits, 1):
        p = h.payload
        print(f"\n#{rank}  score {h.score:.3f}  {p['doc_id']}  page {p['page']}")
        print(p["text"][:400].replace("\n", " "), "...")


if __name__ == "__main__":
    main()