"""Look at one FinanceBench question and check how its evidence page is numbered."""
import json
from pathlib import Path

qs = [json.loads(l) for l in open("eval/financebench_subset.jsonl", encoding="utf-8")]
print(f"{len(qs)} questions. Fields: {list(qs[0].keys())}")
types = {}
for q in qs:
    types[q.get("question_type")] = types.get(q.get("question_type"), 0) + 1
print("question types:", types)

q = qs[0]
ev = q["evidence"][0]
print("\nQUESTION:", q["question"])
print("ANSWER:  ", q["answer"])
print("DOC:     ", q["doc_name"], "| evidence page num:", ev["evidence_page_num"])
print("EVIDENCE:", ev["evidence_text"][:300].replace("\n", " "))

pages = {json.loads(l)["page"]: json.loads(l)["text"]
         for l in open(Path("data/processed") / f"{q['doc_name']}.jsonl", encoding="utf-8")}
n = ev["evidence_page_num"]
for p in (n, n + 1):
    print(f"\n--- our page {p} (first 300 chars) ---")
    print(pages.get(p, "(missing)")[:300].replace("\n", " "))