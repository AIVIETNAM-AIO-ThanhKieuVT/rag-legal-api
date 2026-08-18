"""
Build FAISS index from a JSONL document file.

Each line in the input file must be a JSON object with at least a "text" field.
Optionally include a "source" field (e.g., law article reference).

Usage:
    python scripts/build_index.py --input data/raw_laws.jsonl

Output:
    data/faiss_index   — binary FAISS index
    data/documents.jsonl — cleaned document store
"""

import argparse
import json
import logging
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

EMBEDDER = "bkai-foundation-models/vietnamese-bi-encoder"
EMBED_DIM = 768
BATCH_SIZE = 64


def build_index(input_path: str, output_dir: str = "data") -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    logger.info("Loading documents from %s", input_path)
    docs = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))

    logger.info("Loaded %d documents. Encoding...", len(docs))
    model = SentenceTransformer(EMBEDDER)

    texts = [d["text"] for d in docs]
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    embeddings = np.array(embeddings, dtype=np.float32)

    logger.info("Building FAISS index (IndexFlatIP)...")
    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(embeddings)

    faiss.write_index(index, str(out / "faiss_index"))
    logger.info("FAISS index saved to %s/faiss_index", output_dir)

    with open(out / "documents.jsonl", "w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    logger.info("Document store saved to %s/documents.jsonl", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to raw JSONL documents")
    parser.add_argument("--output_dir", default="data", help="Output directory")
    args = parser.parse_args()
    build_index(args.input, args.output_dir)
