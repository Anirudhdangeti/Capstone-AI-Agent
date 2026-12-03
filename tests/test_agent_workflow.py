"""End-to-end LangGraph workflow tests with mocked LLM and safe-failure scenarios."""

from __future__ import annotations

from src.agent.llm_factory import LLMExecutionError, invoke_structured_with_retry
from src.agent.workflow import run_literature_survey
from src.config import DEFAULT_MODELS, Settings
from src.models import ExtractedPaperProfile
from tests.conftest import FakeStructuredChatModel, make_blank_or_scanned_pdf_bytes, make_zip_bytes


def test_end_to_end_survey_from_zip(sample_three_papers):
    zip_bytes = make_zip_bytes({name: data for name, data in sample_three_papers})
    output = run_literature_survey(
        files=[("capstone_papers.zip", zip_bytes)],
        capstone_theme="Lightweight Edge-AI Intrusion Detection for Resource-Constrained IoT Networks",
        llm=FakeStructuredChatModel(),
    )

    assert output.status == "success"
    assert output.error_message is None
    assert len(output.extracted_papers) == 3
    assert output.synthesis_matrix is not None
    assert "| [1] |" in output.comparative_matrix_markdown
    assert "## 4. Unresolved Research Gaps and Future Directions" in output.full_markdown
    assert "## References (IEEE Format)" in output.full_markdown
    assert "[1]" in output.ieee_references_markdown
    assert output.citation_graph is not None
    assert output.citation_graph.has_shared_citations is True


def test_partial_success_when_one_scanned_pdf_skipped(sample_three_papers):
    files = [*sample_three_papers, ("unreadable_scan.pdf", make_blank_or_scanned_pdf_bytes())]
    output = run_literature_survey(
        files=files,
        capstone_theme="Lightweight Edge-AI Intrusion Detection for Resource-Constrained IoT Networks",
        llm=FakeStructuredChatModel(),
    )

    assert output.status == "partial_success"
    assert len(output.warnings) == 1
    assert output.warnings[0].code == "SCANNED_OR_EMPTY_TEXT"
    assert len(output.extracted_papers) == 3


def test_safe_failure_on_missing_api_key(sample_three_papers, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    output = run_literature_survey(
        files=sample_three_papers,
        capstone_theme="Lightweight Edge-AI Intrusion Detection for IoT",
        provider="openai",
        api_key="",
        llm=None,
    )

    assert output.status == "failed"
    assert output.error_message is not None
    assert "missing api key" in output.error_message.lower()


def test_safe_failure_on_invalid_theme(sample_three_papers):
    output = run_literature_survey(
        files=sample_three_papers,
        capstone_theme="IoT",
        llm=FakeStructuredChatModel(),
    )

    assert output.status == "failed"
    assert output.error_message is not None
    assert "at least 8 characters" in output.error_message.lower()


def test_default_gemini_model_and_cross_provider_override():
    assert DEFAULT_MODELS["gemini"] == "gemini-3.5-flash-lite"
    cfg = Settings(llm_provider="gemini", llm_model="gemini-3.5-flash-lite")
    assert cfg.get_model_name("gemini") == "gemini-3.5-flash-lite"
    assert cfg.get_model_name("openai") == "gpt-4o-mini"


def test_invoke_structured_fails_fast_on_404_not_found():
    class _NotFoundLLM:
        calls = 0

        def with_structured_output(self, _schema):
            parent = self

            class _Runner:
                def invoke(self, _messages):
                    parent.calls += 1
                    raise RuntimeError("404 NOT_FOUND: model models/gemini-2.5-flash is no longer available")

            return _Runner()

    llm = _NotFoundLLM()
    try:
        invoke_structured_with_retry(
            llm=llm,
            schema=ExtractedPaperProfile,
            system_prompt="sys",
            user_prompt="user",
            max_attempts=3,
            base_delay_sec=0.01,
        )
        assert False, "Expected LLMExecutionError"
    except LLMExecutionError as exc:
        assert llm.calls == 1
        assert "gemini-3.5-flash-lite" in str(exc)
