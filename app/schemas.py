from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["О чем говорится в документе?"])


class Source(BaseModel):
    page: int | None
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


class HealthResponse(BaseModel):
    status: str
    pdf_path: str
    chunks_count: int
