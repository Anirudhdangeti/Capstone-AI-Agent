"""Optional FastAPI backend exposing the Literature Survey Agent as an HTTP API."""

from __future__ import annotations

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse

from src.agent.workflow import run_literature_survey

app = FastAPI(
    title="Capstone Literature Survey Agent API",
    version="1.0.0",
    description="Ingests academic PDFs or a ZIP archive and synthesizes an IEEE-cited literature survey.",
)


@app.get("/health")
def health() -> dict[str, str]:
    """Simple liveness probe."""
    return {"status": "ok"}


@app.post("/api/generate-survey")
async def generate_survey(
    capstone_theme: str = Form(...),
    provider: str | None = Form(default=None),
    model_override: str | None = Form(default=None),
    files: list[UploadFile] = File(...),
) -> JSONResponse:
    """Run the LangGraph Literature Survey Agent on uploaded PDFs or a ZIP archive."""
    raw_files: list[tuple[str, bytes]] = []
    for upload in files:
        content = await upload.read()
        raw_files.append((upload.filename or "uploaded.pdf", content))

    result = run_literature_survey(
        files=raw_files,
        capstone_theme=capstone_theme,
        provider=provider,
        model_override=model_override,
    )
    status_code = 422 if result.status == "failed" else 200
    return JSONResponse(status_code=status_code, content=result.model_dump())
