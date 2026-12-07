from __future__ import annotations

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .config import load_settings
from .pipeline import PolicyQAPipeline
from .schemas import AskRequest, AskResponse, ErrorResponse

settings = load_settings()
pipeline = PolicyQAPipeline(
    policies_dir=settings.policies_dir,
    min_relevance_score=settings.min_relevance_score,
)

app = FastAPI(title="Policy RAG Assistant", version="1.0.0")


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_, __):
    return JSONResponse(
        status_code=422,
        content=ErrorResponse(
            error="question missing, empty, or too long"
        ).model_dump(),
    )


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    raw_question = request.question if isinstance(request.question, str) else ""
    normalized = raw_question.strip()
    if not normalized or len(normalized) > 1000:
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                error="question missing, empty, or too long"
            ).model_dump(),
        )

    try:
        response = pipeline.ask(raw_question)
        return response
    except Exception:
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(error="internal server error").model_dump(),
        )
