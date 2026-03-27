import os
import pickle
from typing import List, Dict

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# -----------------------------
# Config
# -----------------------------
DEFAULT_INDEX_DIR = "data/faiss_index"
EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")


# -----------------------------
# Build FAISS Index
# -----------------------------
def build_faiss_index(
    chunks: List[Dict],
    index_dir: str = DEFAULT_INDEX_DIR,
):
    """
    Builds and saves a FAISS index + metadata.

    Supports:
    - build_faiss_index(chunks)
    - build_faiss_index(chunks, "data/faiss_index")
    """

    if not chunks:
        raise ValueError("No chunks provided to build FAISS index.")

    os.makedirs(index_dir, exist_ok=True)

    texts = [c["text"] for c in chunks]
    embeddings = EMBED_MODEL.encode(texts, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    # Save index
    faiss.write_index(index, os.path.join(index_dir, "index.faiss"))

    # Save metadata
    with open(os.path.join(index_dir, "metadata.pkl"), "wb") as f:
        pickle.dump(chunks, f)

    return index


# -----------------------------
# Load FAISS Index
# -----------------------------
def load_faiss_index(index_dir: str = DEFAULT_INDEX_DIR):
    """
    Loads FAISS index + metadata.
    """

    index_path = os.path.join(index_dir, "index.faiss")
    meta_path = os.path.join(index_dir, "metadata.pkl")

    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        raise FileNotFoundError("FAISS index not found. Please build it first.")

    index = faiss.read_index(index_path)

    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)

    return index, metadata
