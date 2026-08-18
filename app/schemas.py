from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=5, example="Điều kiện để được cấp phép kinh doanh là gì?")
    top_k: int = Field(default=3, ge=1, le=10)


class RetrievedChunk(BaseModel):
    text: str
    source: str
    score: float


class AnswerResponse(BaseModel):
    question: str
    answer: str
    retrieved_chunks: list[RetrievedChunk]
    model_used: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    index_loaded: bool
