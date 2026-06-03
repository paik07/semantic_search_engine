from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

# Knowledge Base
knowledge_base = [
    "To reset your password, click on the Forgot Password link.",
    "Billing invoices can be downloaded from the billing section.",
    "You can update your account details from profile settings.",
    "If you cannot log in, verify your email and password.",
    "Two-factor authentication improves account security.",
    "Subscription plans can be upgraded anytime.",
    "Payment failures may occur due to insufficient balance.",
    "You can cancel your subscription from account settings.",
    "Contact customer support for unresolved issues.",
    "Login sessions expire after a period of inactivity."
]

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate embeddings
embeddings = model.encode(knowledge_base)

# Convert to NumPy float32
embeddings = np.array(embeddings).astype("float32")

# Normalize embeddings
faiss.normalize_L2(embeddings)

# Create FAISS index
index = faiss.IndexFlatL2(384)

# Add embeddings to index
index.add(embeddings)

print("Embedding Shape:", embeddings.shape)
print("Vectors Stored:", index.ntotal)

# Test Queries
print("\nSemantic Search Ready!")
print("Type 'exit' to quit.\n")

while True:

    query = input("Enter Query: ")

    if query.lower() == "exit":
        print("Goodbye!")
        break

    query_embedding = model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")

    faiss.normalize_L2(query_embedding)

    distances, indices = index.search(query_embedding, k=3)

    print("\nTop 3 Matches:\n")

    for rank, idx in enumerate(indices[0], start=1):
        print(
            f"{rank} | Score: {distances[0][rank-1]:.4f} | "
            f"{knowledge_base[idx]}"
        )

    print("\n" + "-" * 60)
