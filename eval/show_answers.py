import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "eval/results/answers_test5.jsonl"
for i, r in enumerate(map(json.loads, open(path, encoding="utf-8")), 1):
    print(f"#{i} [{r['verdict']}] {r['question'][:150]}")
    print(f"   REFERENCE: {r['gold'][:300]}")
    print(f"   OUR ANSWER: {r['answer'][:400]}")
    print(f"   CITED: {r['cited']}\n")