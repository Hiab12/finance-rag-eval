import csv

rows = list(csv.DictReader(open("eval/results/retrieval_baseline_bge_small_1500.csv", encoding="utf-8")))
misses = [r for r in rows if r["rank"] == ""]
print(f"{len(misses)} misses out of {len(rows)}\n")
for i, r in enumerate(misses[:10], 1):
    print(f"#{i} QUESTION: {r['question']}")
    print(f"   CORRECT PAGE: {r['gold']}")
    print(f"   SEARCH GAVE:  {r['top1']}\n")