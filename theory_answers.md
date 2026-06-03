# FAISS Semantic Search - Theory Answers

## Q1. What is the difference between IndexFlatL2 and IndexFlatIP in FAISS? When would you use each?

### IndexFlatL2

- Uses Euclidean (L2) distance.
- Smaller distance means vectors are more similar.
- Measures the straight-line distance between vectors.

Example:

```python
index = faiss.IndexFlatL2(384)
```

Use when:

- Distance-based similarity is required.
- Working with normalized embeddings to approximate cosine similarity.

---

### IndexFlatIP

- Uses Inner Product (dot product).
- Larger score means vectors are more similar.

Example:

```python
index = faiss.IndexFlatIP(384)
```

Use when:

- Embeddings are normalized.
- You want true cosine-similarity ranking using inner product.

---

### Summary

| Index Type | Metric | Better Score |
|------------|---------|--------------|
| IndexFlatL2 | Euclidean Distance | Smaller |
| IndexFlatIP | Inner Product | Larger |

---

## Q2. Why do we normalize embeddings before adding them to FAISS when we want cosine similarity?

Cosine similarity measures the angle between vectors rather than their magnitude.

Normalization converts every vector to unit length:

```python
faiss.normalize_L2(embeddings)
```

Benefits:

- Removes the effect of vector length.
- Makes similarity depend only on semantic direction.
- Allows FAISS distance calculations to behave similarly to cosine similarity.

Without normalization:

- Longer vectors may appear more important.
- Search quality may decrease.

---

## Q3. FAISS uses ANN (Approximate Nearest Neighbour) search. What does "approximate" mean and why is it acceptable?

Approximate means FAISS may not always return the mathematically exact nearest vector.

Instead it returns vectors that are extremely close to the best match while being much faster.

Why acceptable:

- Modern datasets contain millions or billions of vectors.
- Exact search can be computationally expensive.
- Approximate search provides near-identical results with significantly lower latency.

Benefits:

- Faster search.
- Lower memory usage.
- Scales to very large datasets.
- Suitable for production RAG systems.

Examples:

- ChatGPT-style retrieval systems.
- Search engines.
- Recommendation systems.
- Vector databases.
