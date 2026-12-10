from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
docs = [
    "3M's total revenue in 2022 was $34.2 billion.",
    "PepsiCo paid dividends to shareholders.",
    "The weather in Paris is rainy today.",
]
query = "How much did 3M sell in 2022?"

d = model.encode(docs, normalize_embeddings=True)
q = model.encode(query, normalize_embeddings=True)
print("vector size:", len(q))
for text, score in zip(docs, d @ q):
    print(f"{score:.3f}  {text}")