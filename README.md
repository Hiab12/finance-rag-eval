# finance-rag-eval

Retrieval-Augmented Generation over SEC 10-K annual reports, with a rigorous evaluation layer.

> 🚧 Work in progress. Results table, architecture diagram and demo GIF coming soon.

## Why this project
Most RAG demos stop at "chat with your PDFs". This one measures answer quality on a public benchmark
([FinanceBench](https://github.com/patronus-ai/financebench)) plus a hand-built test set, and compares
configurations (chunking, embeddings, hybrid search, reranking) against a baseline.

## Corpus
- 31 SEC 10-K filings, one per company, 9 sectors, 5,424 pages (`data/manifest.csv` lists source, licence and sha256).
- 77 FinanceBench questions answerable from these filings (CC BY-NC 4.0, downloaded at runtime, not redistributed).

## Quick start
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python scripts/download_corpus.py
```
Expected: `Docs OK: 31/31 | pages: 5424 | FinanceBench questions: 77`

## Roadmap
- [x] Corpus selection and download
- [ ] PDF ingestion and table-aware chunking
- [ ] Embeddings, vector store, baseline retrieval
- [ ] Answer generation with page citations
- [ ] Evaluation: FinanceBench + RAGAS, baseline results
- [ ] Hybrid search and reranking vs baseline
- [ ] FastAPI backend, Streamlit UI, Docker
- [ ] Tests, CI, demo

## Repo structure
```
configs/   experiment configs (chunk size, embedding model, retriever)
data/      manifest.csv (committed), raw/ PDFs (gitignored)
eval/      questions, evaluation scripts, results
scripts/   download_corpus.py
src/rag/   ingest, chunking, retrieval, generation
api/       FastAPI backend
ui/        Streamlit app
tests/     unit tests
```

## Licence
Code: MIT. The 10-K filings are public SEC documents; FinanceBench questions are CC BY-NC 4.0 and are downloaded at runtime, never committed.
