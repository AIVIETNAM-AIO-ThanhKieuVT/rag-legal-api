from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Model
    llm_model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    embedder_model_name: str = "bkai-foundation-models/vietnamese-bi-encoder"
    embedding_dim: int = 768

    # Retrieval
    faiss_index_path: str = "data/faiss_index"
    documents_path: str = "data/documents.jsonl"
    top_k_dense: int = 5
    top_k_bm25: int = 5
    top_k_final: int = 3

    # Generation
    max_new_tokens: int = 512
    temperature: float = 0.1

    # API
    app_title: str = "Legal Q&A RAG API"
    app_version: str = "1.0.0"

    class Config:
        env_file = ".env"


settings = Settings()
