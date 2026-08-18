# RAG Legal Q&A API

A production-ready REST API for Vietnamese legal question answering, built with **FastAPI**, **FAISS**, **BM25**, and **Qwen2.5-3B-Instruct**.

## Architecture

```
User question
     │
     ▼
 Hybrid Retriever
 ├── Dense: FAISS + Vietnamese-SBERT (768-dim embeddings)
 └── BM25:  lexical keyword matching
     │
     ▼
 Top-K law passages
     │
     ▼
 Qwen2.5-3B-Instruct  →  grounded answer
```

## Project Structure

```
rag-legal-api/
├── app/
│   ├── main.py          # FastAPI app, routes
│   ├── rag_pipeline.py  # Hybrid retrieval + generation logic
│   ├── schemas.py       # Pydantic request/response models
│   └── config.py        # Settings (overridable via .env)
├── scripts/
│   └── build_index.py   # One-time FAISS index builder
├── data/                # FAISS index + document store (after build_index)
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare your documents

Create a JSONL file where each line is:
```json
{"text": "Điều 5. Doanh nghiệp có quyền...", "source": "Luật Doanh Nghiệp 2020, Điều 5"}
```

### 3. Build the FAISS index

```bash
python scripts/build_index.py --input data/raw_laws.jsonl
```

### 4. Run the API

```bash
uvicorn app.main:app --reload
```

API docs available at: http://localhost:8000/docs

### 5. Run with Docker

```bash
# Build index first, then:
docker-compose up --build
```

## API Endpoints

### `POST /ask`

```json
{
  "question": "Điều kiện để được cấp phép kinh doanh là gì?",
  "top_k": 3
}
```

Response:
```json
{
  "question": "...",
  "answer": "Theo Điều 5, Luật Doanh Nghiệp 2020...",
  "retrieved_chunks": [
    {"text": "...", "source": "Luật Doanh Nghiệp 2020, Điều 5", "score": 0.91}
  ],
  "model_used": "Qwen/Qwen2.5-3B-Instruct"
}
```

### `GET /health`

```json
{"status": "ok", "model_loaded": true, "index_loaded": true}
```

## Tech Stack

| Component | Tool |
|-----------|------|
| API Framework | FastAPI |
| Dense Retrieval | FAISS + Vietnamese-SBERT |
| Lexical Retrieval | BM25 (rank-bm25) |
| LLM | Qwen2.5-3B-Instruct (HuggingFace) |
| Containerisation | Docker + Docker Compose |
