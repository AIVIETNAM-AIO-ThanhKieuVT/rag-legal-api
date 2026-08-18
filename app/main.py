import logging

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.rag_pipeline import pipeline
from app.schemas import AnswerResponse, HealthResponse, QuestionRequest

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the RAG pipeline once when the server starts."""
    logger.info("Starting up — loading RAG pipeline...")
    pipeline.load()
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title=settings.app_title,
    version=settings.app_version,
    description=(
        "Hybrid RAG API for Vietnamese legal question answering. "
        "Combines dense FAISS retrieval with BM25 lexical search, "
        "then generates grounded answers using Qwen2.5-3B-Instruct."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """Check whether the model and index are loaded and ready."""
    return HealthResponse(
        status="ok" if pipeline.is_loaded else "loading",
        model_loaded=pipeline.is_loaded,
        index_loaded=pipeline.index_loaded,
    )


@app.post("/ask", response_model=AnswerResponse, tags=["Q&A"])
def ask(request: QuestionRequest):
    """
    Answer a legal question using hybrid RAG.

    - Retrieves the top-k most relevant law passages (dense + BM25).
    - Generates a grounded answer using Qwen2.5-3B-Instruct.
    """
    if not pipeline.is_loaded:
        raise HTTPException(status_code=503, detail="Model is still loading, please retry shortly.")

    try:
        answer_text, chunks = pipeline.answer(request.question, top_k=request.top_k)
    except Exception as exc:
        logger.exception("Inference error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return AnswerResponse(
        question=request.question,
        answer=answer_text,
        retrieved_chunks=chunks,
        model_used=settings.llm_model_name,
    )
