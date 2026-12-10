"""Answer a question from the 10-K index, citing sources.
Usage: python src/generation/answer.py "your question" """
import argparse
import re

from dotenv import load_dotenv
from groq import Groq
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
SYSTEM = """You are a financial analyst answering questions about company 10-K filings.
Rules:
- Use ONLY the numbered sources provided. Do not use outside knowledge.
- Cite every fact with its source number in plain square brackets, e.g. [2] or [1][3].
- Copy numbers exactly as written in the sources, with their units (e.g. millions).
- If the sources do not contain the answer, reply exactly: "I don't know based on the provided documents."
- Be concise: a short answer first, then one or two supporting sentences."""

# Matches [3], 【3】 and 【3†L45-L48】 (gpt-oss style)
CITATION = re.compile(r"[\[【](\d+)(?:†[^\]】]*)?[\]】]")


def retrieve(query: str, k: int, model, client, collection: str) -> list[dict]:
    vec = model.encode(QUERY_PREFIX + query, normalize_embeddings=True)
    hits = client.query_points(collection, query=vec.tolist(), limit=k).points
    return [h.payload for h in hits]


def build_prompt(query: str, chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        title = c["doc_id"].replace("_", " ")
        parts.append(f"[{i}] ({title}, page {c['page']})\n{c['text']}")
    return "Sources:\n\n" + "\n\n".join(parts) + f"\n\nQuestion: {query}"


def generate(query: str, chunks: list[dict], llm: str) -> str:
    resp = Groq(max_retries=10).chat.completions.create(
        model=llm,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": build_prompt(query, chunks)},
        ],
        temperature=0,
    )
    return resp.choices[0].message.content


def clean_citations(answer: str) -> tuple[str, list[int]]:
    """Rewrite every citation as [n] and return the cited numbers."""
    cleaned = CITATION.sub(lambda m: f"[{m.group(1)}]", answer)
    cited = sorted({int(n) for n in CITATION.findall(answer)})
    return cleaned, cited


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--collection", default="bge_small_1500")
    ap.add_argument("--llm", default="openai/gpt-oss-120b")
    args = ap.parse_args()

    model = SentenceTransformer(args.embed_model)
    client = QdrantClient(path="data/qdrant")
    chunks = retrieve(args.query, args.k, model, client, args.collection)
    answer, cited = clean_citations(generate(args.query, chunks, args.llm))

    print("\nANSWER:\n" + answer)
    print("\nSOURCES CITED:")
    for n in cited:
        if 1 <= n <= len(chunks):
            c = chunks[n - 1]
            print(f"  [{n}] {c['doc_id']}, page {c['page']}")
        else:
            print(f"  [{n}] INVALID citation (no such source)")


if __name__ == "__main__":
    main()