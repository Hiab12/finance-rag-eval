"""Convert every PDF in data/raw to Markdown, one JSON line per page.
Reports are parsed in parallel, one per CPU core."""
import argparse
import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pymupdf4llm

RAW = Path("data/raw")
OUT = Path("data/processed")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("parse")


def parse_one(pdf_path: str) -> tuple[str, int, float]:
    pdf = Path(pdf_path)
    t0 = time.time()
    pages = pymupdf4llm.to_markdown(str(pdf), page_chunks=True, show_progress=False)
    out = OUT / f"{pdf.stem}.jsonl"
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for i, p in enumerate(pages):
            row = {"doc_id": pdf.stem, "page": i + 1, "text": p["text"]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(out)  # only a finished file gets the .jsonl name
    return pdf.stem, len(pages), time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only parse the first N PDFs")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(RAW.glob("*.pdf"))[: args.limit]
    todo = [p for p in pdfs if not (OUT / f"{p.stem}.jsonl").exists()]
    log.info("%d PDFs, %d already parsed, %d to do, %d workers",
             len(pdfs), len(pdfs) - len(todo), len(todo), args.workers)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(parse_one, str(p)): p.stem for p in todo}
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                stem, n_pages, secs = fut.result()
                log.info("[%d/%d] %s: %d pages in %.0fs", n, len(todo), stem, n_pages, secs)
            except Exception as e:
                log.error("[%d/%d] %s failed: %s", n, len(todo), futures[fut], e)
    log.info("done in %.1f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()