from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.rag import create_rag_service
from app.schemas import AskRequest, AskResponse, HealthResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag = await run_in_threadpool(create_rag_service, settings)
    yield


app = FastAPI(
    title="PDF RAG API",
    description="Question answering API over Ispolzovanie_metoda.pdf",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        pdf_path=str(settings.pdf_path),
        chunks_count=app.state.rag.chunks_count,
    )


@app.post("/ask", response_model=AskResponse)
async def ask(payload: AskRequest) -> AskResponse:
    try:
        return await run_in_threadpool(app.state.rag.ask, payload.question)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
