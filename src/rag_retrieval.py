
from pathlib import Path
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import re

# 1. Load external documents
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "external_documents.csv"

documents = pd.read_csv(DATA_PATH)

documents["publication_date"] = pd.to_datetime(
    documents["publication_date"]
)

documents["text"] = (
    documents["title"].fillna("") + ". " +
    documents["content"].fillna("")
)

print(f"Loaded {len(documents)} documents.")

# 2. Load embedding model
print("Loading embedding model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# 3. Generate document embeddings
document_embeddings = model.encode(
    documents["text"].tolist(),
    normalize_embeddings=True,
    show_progress_bar=True
)

document_embeddings = np.asarray(
    document_embeddings, dtype=np.float32
)

print("Embedding shape:", document_embeddings.shape)


# 4. Define retrieval function
def retrieve_documents(
    query, decision_date, top_k=5, sku=None
):

    decision_date = pd.Timestamp(decision_date)

    # Temporal filtering
    eligible_mask = (
        documents["publication_date"] <= decision_date
    )

    # SKU-based filtering
    if sku is not None:

        pattern = rf"\b{re.escape(sku)}\b"

        sku_mask = documents["text"].str.contains(
            pattern,
            case=False,
            regex=True,
            na=False
        )

        eligible_mask = eligible_mask & sku_mask

    # Identify eligible documents
    eligible_indices = np.flatnonzero(
        eligible_mask.to_numpy()
    )

    if len(eligible_indices) == 0:
        print("No eligible documents found.")
        return pd.DataFrame()

    eligible_embeddings = document_embeddings[
        eligible_indices
    ]

    # Build FAISS index using eligible documents only
    dimension = eligible_embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(eligible_embeddings)

    # Generate query embedding
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding, dtype=np.float32
    )

    # Retrieve top-k documents
    k = min(top_k, len(eligible_indices))

    scores, positions = index.search(
        query_embedding, k
    )

    original_indices = eligible_indices[positions[0]]

    results = documents.iloc[
        original_indices
    ].copy()

    results["similarity_score"] = scores[0]

    return results[
        [
            "document_id",
            "publication_date",
            "source_type",
            "title",
            "content",
            "similarity_score"
        ]
    ].reset_index(drop=True)


# 5. Test retrieval
if __name__ == "__main__":

    query = (
        "What external events indicate cannibalisation "
        "or obsolescence risk for Smartphone A24 "
        "following the introduction of A25?"
    )

    decision_date = "2024-06-30"

    results = retrieve_documents(
        query=query,
        decision_date=decision_date,
        top_k=5,
        sku="A24"
    )

    print("\nQuery:", query)
    print("Decision date:", decision_date)

    print("\nRetrieved documents:\n")

    for _, row in results.iterrows():

        print("Document ID:", row["document_id"])
        print("Date:", row["publication_date"])
        print("Title:", row["title"])
        print("Content:", row["content"])
        print(
            "Similarity:",
            round(row["similarity_score"], 4)
        )
        print("-" * 60)
