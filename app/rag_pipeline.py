import json
import logging
from pathlib import Path

import faiss
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.config import settings
from app.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Hybrid RAG pipeline: dense FAISS retrieval + BM25 lexical search,
    then answer generation with a causal LM (Qwen2.5).
    """

    def __init__(self):
        self.embedder = None
        self.tokenizer = None
        self.llm = None
        self.faiss_index = None
        self.documents: list[dict] = []
        self.bm25 = None
        self._loaded = False

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def load(self) -> None:
        logger.info("Loading embedder: %s", settings.embedder_model_name)
        self.embedder = SentenceTransformer(settings.embedder_model_name)

        logger.info("Loading LLM: %s", settings.llm_model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(settings.llm_model_name)
        self.llm = AutoModelForCausalLM.from_pretrained(
            settings.llm_model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
        )
        self.llm.eval()

        self._load_index()
        self._build_bm25()
        self._loaded = True
        logger.info("RAG pipeline ready.")

    def _load_index(self) -> None:
        index_path = Path(settings.faiss_index_path)
        docs_path = Path(settings.documents_path)

        if not index_path.exists() or not docs_path.exists():
            logger.warning(
                "FAISS index or documents not found. "
                "Run scripts/build_index.py first."
            )
            return

        self.faiss_index = faiss.read_index(str(index_path))
        with open(docs_path, encoding="utf-8") as f:
            self.documents = [json.loads(line) for line in f]
        logger.info("Loaded %d documents into FAISS index.", len(self.documents))

    def _build_bm25(self) -> None:
        if not self.documents:
            return
        tokenized = [doc["text"].lower().split() for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def _dense_retrieve(self, query: str, top_k: int) -> list[int]:
        embedding = self.embedder.encode([query], normalize_embeddings=True)
        embedding = np.array(embedding, dtype=np.float32)
        _, indices = self.faiss_index.search(embedding, top_k)
        return indices[0].tolist()

    def _bm25_retrieve(self, query: str, top_k: int) -> list[int]:
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)
        ranked = np.argsort(scores)[::-1][:top_k]
        return ranked.tolist()

    def _hybrid_retrieve(self, query: str, top_k_final: int) -> list[dict]:
        dense_ids = self._dense_retrieve(query, settings.top_k_dense)
        bm25_ids = self._bm25_retrieve(query, settings.top_k_bm25)

        # Union, deduplicated — dense results ranked first
        seen = set()
        merged = []
        for idx in dense_ids + bm25_ids:
            if idx not in seen and 0 <= idx < len(self.documents):
                seen.add(idx)
                merged.append(self.documents[idx])
        return merged[:top_k_final]

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _build_prompt(self, question: str, chunks: list[dict]) -> str:
        context = "\n\n".join(
            f"[Đoạn {i+1}] {c['text']}" for i, c in enumerate(chunks)
        )
        return (
            "Bạn là trợ lý pháp lý AI. Dựa vào các đoạn văn bản pháp luật sau, "
            "hãy trả lời câu hỏi một cách chính xác và ngắn gọn.\n\n"
            f"Tài liệu tham khảo:\n{context}\n\n"
            f"Câu hỏi: {question}\n\n"
            "Câu trả lời:"
        )

    def _generate(self, prompt: str) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.llm.device)
        with torch.no_grad():
            output_ids = self.llm.generate(
                **inputs,
                max_new_tokens=settings.max_new_tokens,
                temperature=settings.temperature,
                do_sample=settings.temperature > 0,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = output_ids[0][inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def answer(self, question: str, top_k: int = 3) -> tuple[str, list[RetrievedChunk]]:
        if not self._loaded:
            raise RuntimeError("Pipeline not loaded. Call load() first.")

        chunks = self._hybrid_retrieve(question, top_k)
        if not chunks:
            return "Không tìm thấy tài liệu liên quan.", []

        prompt = self._build_prompt(question, chunks)
        answer_text = self._generate(prompt)

        retrieved = [
            RetrievedChunk(
                text=c["text"][:300],
                source=c.get("source", "unknown"),
                score=c.get("score", 0.0),
            )
            for c in chunks
        ]
        return answer_text, retrieved

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def index_loaded(self) -> bool:
        return self.faiss_index is not None


# Singleton — shared across requests
pipeline = RAGPipeline()
