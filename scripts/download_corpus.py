"""Download the FinanceBench corpus (10-K PDFs) and build a manifest + eval subset.

Usage (from the repo root):
    python scripts/download_corpus.py                 # core: 1 10-K per company (31 docs)
    python scripts/download_corpus.py --mode all-10k  # every 10-K used by a question (64 docs)
    python scripts/download_corpus.py --mode all      # every doc incl. 10-Q, 8-K, earnings (84 docs)

Outputs:
    data/raw/<doc_name>.pdf           the PDFs (gitignored)
    data/manifest.csv                 one row per doc: source, licence, pages, sha256 (committed)
    eval/financebench_subset.jsonl    FinanceBench questions answerable from the selected docs (gitignored, CC BY-NC 4.0)

Design notes:
    - PDFs come from the FinanceBench GitHub mirror first (stable), company IR link as fallback.
    - Re-running is idempotent: valid PDFs already on disk are skipped.
    - Every file is checked: %PDF header + opened with pypdf to count pages.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

RAW_BASE = "https://raw.githubusercontent.com/patronus-ai/financebench/main"
QUESTIONS_URL = f"{RAW_BASE}/data/financebench_open_source.jsonl"
DOCS_URL = f"{RAW_BASE}/data/financebench_document_information.jsonl"
PDF_URL = RAW_BASE + "/pdfs/{doc_name}.pdf"
USER_AGENT = "rag-finance-portfolio/0.1 (educational project)"
DOC_LICENCE = "Public SEC filing (EDGAR); mirrored by FinanceBench"
QA_LICENCE = "CC BY-NC 4.0 (PatronusAI/FinanceBench)"

log = logging.getLogger("download_corpus")


def fetch(url: str, retries: int = 3, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:  # network errors, HTTP errors
            log.warning("attempt %d/%d failed for %s: %s", attempt, retries, url, exc)
            time.sleep(2 * attempt)
    raise RuntimeError(f"could not download {url}")


def read_jsonl(raw: bytes) -> list[dict]:
    return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]


def select_docs(questions: list[dict], docs: dict[str, dict], mode: str) -> list[str]:
    """Return the doc_names to download for the chosen mode."""
    used = Counter(q["doc_name"] for q in questions)
    if mode == "all":
        return sorted(used)
    tenk = Counter({d: n for d, n in used.items() if docs[d]["doc_type"] == "10k"})
    if mode == "all-10k":
        return sorted(tenk)
    # core: for each company keep the 10-K with the most questions (ties -> latest year)
    best: dict[str, tuple[int, int, str]] = {}
    for d, n in tenk.items():
        company = docs[d]["company"]
        key = (n, int(docs[d]["doc_period"]), d)
        if company not in best or key > best[company]:
            best[company] = key
    return sorted(v[2] for v in best.values())


def pdf_pages(path: Path) -> int:
    with path.open("rb") as fh:
        if fh.read(5) != b"%PDF-":
            raise ValueError("missing %PDF header")
    return len(PdfReader(str(path)).pages)


def download_pdf(doc_name: str, fallback_url: str, dest: Path) -> str:
    """Download one PDF, return the URL that worked."""
    for url in (PDF_URL.format(doc_name=doc_name), fallback_url):
        if not url:
            continue
        try:
            dest.write_bytes(fetch(url))
            pdf_pages(dest)  # raises if not a readable PDF
            return url
        except Exception as exc:
            log.warning("%s: %s failed (%s)", doc_name, url, exc)
            dest.unlink(missing_ok=True)
    raise RuntimeError(f"{doc_name}: no working source")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["core", "all-10k", "all"], default="core")
    parser.add_argument("--root", type=Path, default=Path("."), help="repo root (default: current dir)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    raw_dir = args.root / "data" / "raw"
    eval_dir = args.root / "eval"
    raw_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    log.info("fetching FinanceBench metadata")
    questions = read_jsonl(fetch(QUESTIONS_URL))
    docs = {d["doc_name"]: d for d in read_jsonl(fetch(DOCS_URL))}
    selected = select_docs(questions, docs, args.mode)
    log.info("mode=%s -> %d documents", args.mode, len(selected))

    rows, failed = [], []
    for i, name in enumerate(selected, 1):
        meta = docs[name]
        dest = raw_dir / f"{name}.pdf"
        try:
            if dest.exists():
                pages = pdf_pages(dest)
                source = "cached"
            else:
                source = download_pdf(name, meta.get("doc_link", ""), dest)
                pages = pdf_pages(dest)
        except Exception as exc:
            log.error("[%d/%d] %s FAILED: %s", i, len(selected), name, exc)
            failed.append(name)
            continue
        sha = hashlib.sha256(dest.read_bytes()).hexdigest()
        log.info("[%d/%d] %s ok (%d pages)", i, len(selected), name, pages)
        rows.append({
            "doc_name": name,
            "company": meta["company"],
            "sector": meta.get("gics_sector", ""),
            "doc_type": meta["doc_type"],
            "fiscal_year": meta["doc_period"],
            "pages": pages,
            "n_financebench_questions": sum(q["doc_name"] == name for q in questions),
            "source_url": source if source != "cached" else PDF_URL.format(doc_name=name),
            "original_url": meta.get("doc_link", ""),
            "licence": DOC_LICENCE,
            "sha256": sha,
        })

    manifest = args.root / "data" / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["doc_name"])
        writer.writeheader()
        writer.writerows(rows)

    ok_docs = {r["doc_name"] for r in rows}
    subset = [q for q in questions if q["doc_name"] in ok_docs]
    with (eval_dir / "financebench_subset.jsonl").open("w", encoding="utf-8") as fh:
        for q in subset:
            fh.write(json.dumps({**q, "licence": QA_LICENCE}, ensure_ascii=False) + "\n")

    total_pages = sum(r["pages"] for r in rows)
    print(f"\nDocs OK: {len(rows)}/{len(selected)} | pages: {total_pages} | FinanceBench questions: {len(subset)}")
    print(f"Manifest: {manifest}")
    if failed:
        print("FAILED:", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
