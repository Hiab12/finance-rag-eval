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

## Pipeline (current baseline)
| Step | Choice | Why |
|---|---|---|
| Parsing | `pymupdf4llm` → Markdown, one record per page | Keeps tables as Markdown and page numbers for citations; parsed in parallel (7 workers, ~52 min) |
| Chunking | ~1,500 chars, 200 overlap; tables kept whole | A split table loses its headers; chunks never cross pages, so every citation is one exact page |
| Result | 21,464 chunks (3,144 tables), avg 991 chars | |
| Embeddings | `BAAI/bge-small-en-v1.5` (384 dims, local CPU) | Free and strong for its size; report name prepended to each chunk so "3M revenue" doesn't match PepsiCo |
| Vector store | Qdrant (local mode) | Same API as the Docker server; supports hybrid search later |
| Generation | `openai/gpt-oss-120b` via Groq, temperature 0 | Open-weight model, free tier; numbered sources, answers cite pages, "I don't know" when unsupported |

Example:
```
> python src/generation/answer.py "What was 3M's total revenue in 2022?"
3M's total revenue (net sales) for 2022 was $34,229 million [3][6].
  [3] 3M_2022_10K, page 60
  [6] 3M_2022_10K, page 48
```

Known weakness (to be measured in evaluation): pure vector search ranks exact-figure pages low
(the 3M income statement came 6th), which motivates hybrid search and reranking.

## Quick start
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python scripts/download_corpus.py            # 31 10-Ks + FinanceBench questions
python src/ingest/parse_pdfs.py              # PDF -> Markdown per page
python src/ingest/chunk.py                   # page -> chunks
python src/retrieval/build_index.py          # embed into Qdrant (resumable)
echo GROQ_API_KEY=your_key > .env            # free key from console.groq.com
python src/generation/answer.py "your question"
```

## Roadmap
- [x] Corpus selection and download
- [x] PDF ingestion and table-aware chunking
- [x] Embeddings, vector store, baseline retrieval
- [x] Answer generation with page citations
- [ ] Evaluation: FinanceBench + RAGAS, baseline results
- [ ] Hybrid search and reranking vs baseline
- [ ] FastAPI backend, Streamlit UI, Docker
- [ ] Tests, CI, demo

## Repo structure
```
data/             manifest.csv (committed); raw/, processed/, chunks/, qdrant/ (gitignored)
scripts/          download_corpus.py
src/ingest/       parse_pdfs.py, chunk.py
src/retrieval/    build_index.py, search.py
src/generation/   answer.py
eval/             questions, evaluation scripts, results (milestone 5)
```

## Licence
Code: MIT. The 10-K filings are public SEC documents; FinanceBench questions are CC BY-NC 4.0 and are downloaded at runtime, never committed.