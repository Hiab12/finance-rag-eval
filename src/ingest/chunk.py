"""Split parsed pages (data/processed) into retrieval chunks (data/chunks).
Text is packed into ~size chars with overlap; tables are kept whole."""
import argparse
import json
import logging
from collections import Counter
from pathlib import Path

IN = Path("data/processed")
OUT = Path("data/chunks")
MIN_CHARS = 50  # drop page numbers and other scraps
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("chunk")


def split_blocks(md: str) -> list[tuple[str, str]]:
    """Group lines into ('table', ...) blocks and ('text', paragraph) blocks."""
    blocks, buf, kind = [], [], None
    for line in md.splitlines():
        k = "table" if line.lstrip().startswith("|") else "text"
        if k == "text" and not line.strip():  # blank line
            if kind == "text" and buf:
                blocks.append(("text", "\n".join(buf)))
                buf, kind = [], None
            continue
        if k != kind and buf:
            blocks.append((kind, "\n".join(buf)))
            buf = []
        kind = k
        buf.append(line)
    if buf:
        blocks.append((kind, "\n".join(buf)))
    return blocks


def pack_text(paras: list[str], size: int, overlap: int) -> list[str]:
    """Merge paragraphs into chunks of about `size` chars, with `overlap` chars carried over."""
    out, cur = [], ""
    for p in paras:
        while len(p) > size:  # one very long paragraph
            if cur:
                out.append(cur)
                cur = ""
            out.append(p[:size])
            p = p[size - overlap:]
        if cur and len(cur) + 2 + len(p) > size:
            out.append(cur)
            tail = cur[-overlap:] if overlap else ""
            cur = f"{tail}\n\n{p}" if tail else p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        out.append(cur)
    return out


def split_table(table: str, max_chars: int) -> list[str]:
    """Keep a table whole; if huge, split by rows and repeat the header rows."""
    lines = table.splitlines()
    if len(table) <= max_chars or len(lines) < 4:
        return [table]
    header, rows = lines[:2], lines[2:]
    parts, cur = [], []
    for r in rows:
        if cur and len("\n".join(header + cur + [r])) > max_chars:
            parts.append("\n".join(header + cur))
            cur = []
        cur.append(r)
    if cur:
        parts.append("\n".join(header + cur))
    return parts


def chunk_page(text: str, size: int, overlap: int, max_table: int) -> list[tuple[str, str]]:
    out, paras, heading = [], [], ""
    for kind, block in split_blocks(text):
        if kind == "text":
            paras.append(block)
            if len(block) < 200:
                heading = block  # short text right before a table is usually its title
        else:
            out += [("text", c) for c in pack_text(paras, size, overlap)]
            paras = []
            for part in split_table(block, max_table):
                out.append(("table", f"{heading}\n\n{part}" if heading else part))
    out += [("text", c) for c in pack_text(paras, size, overlap)]
    return [(k, c.strip()) for k, c in out if len(c.strip()) >= MIN_CHARS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=1500, help="target chars per text chunk (~350 tokens)")
    ap.add_argument("--overlap", type=int, default=200)
    ap.add_argument("--max-table", type=int, default=4000)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"chunks_size{args.size}_ov{args.overlap}.jsonl"
    kinds, lengths = Counter(), []
    with out_path.open("w", encoding="utf-8") as f:
        for path in sorted(IN.glob("*.jsonl")):
            company, year, _ = path.stem.rsplit("_", 2)
            for line in path.open(encoding="utf-8"):
                page = json.loads(line)
                for i, (kind, text) in enumerate(chunk_page(page["text"], args.size, args.overlap, args.max_table)):
                    row = {
                        "chunk_id": f"{page['doc_id']}_p{page['page']}_c{i}",
                        "doc_id": page["doc_id"],
                        "company": company,
                        "year": int(year),
                        "page": page["page"],
                        "type": kind,
                        "text": text,
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    kinds[kind] += 1
                    lengths.append(len(text))
    log.info("wrote %s", out_path)
    log.info("chunks: %d (text %d, table %d) | avg %d chars | max %d chars",
             len(lengths), kinds["text"], kinds["table"], sum(lengths) // len(lengths), max(lengths))


if __name__ == "__main__":
    main()