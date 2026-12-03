"""Stateful LangGraph agent pipeline for multi-paper literature survey generation."""

from __future__ import annotations

import json
from typing import Any, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from src.agent.llm_factory import ConfigurationError, build_chat_model, invoke_structured_with_retry
from src.agent.prompts import (
    EXTRACTION_SYSTEM_PROMPT,
    MATRIX_SYSTEM_PROMPT,
    SURVEY_SYSTEM_PROMPT,
    build_extraction_user_prompt,
    build_matrix_user_prompt,
    build_survey_user_prompt,
)
from src.config import Settings, get_settings
from src.graph.citation_graph import analyze_and_build_citation_graph
from src.models import (
    CitationGraphAnalysis,
    ExtractedPaperProfile,
    IngestionWarning,
    LiteratureSurveyOutput,
    ParsedPaper,
    SurveyNarrativeDraft,
    SynthesisMatrix,
)
from src.parsers.pdf_parser import ingest_uploaded_inputs
from src.parsers.vector_store import PaperChunkIndex


class SurveyAgentState(TypedDict, total=False):
    """State passed between nodes in the LangGraph workflow."""

    raw_files: list[tuple[str, bytes]]
    capstone_theme: str
    provider: str
    model_override: str
    api_key: str
    parsed_papers: list[ParsedPaper]
    warnings: list[IngestionWarning]
    extracted_papers: list[ExtractedPaperProfile]
    citation_graph: CitationGraphAnalysis
    synthesis_matrix: SynthesisMatrix
    narrative_draft: SurveyNarrativeDraft
    fatal_error: str | None
    final_output: LiteratureSurveyOutput


def _escape_md_cell(text: str) -> str:
    return " ".join(text.replace("|", "\\|").splitlines()).strip()


def render_synthesis_matrix_markdown(matrix: SynthesisMatrix) -> str:
    """Deterministically render a clean GitHub-flavored Markdown comparison table."""
    extra_cols = [dim.name for dim in matrix.derived_dimensions]
    headers = [
        "Ref",
        "Paper",
        "Objectives",
        "Methodology",
        "Datasets",
        "Key Findings",
        "Limitations",
        *extra_cols,
    ]
    lines = [
        "| " + " | ".join(_escape_md_cell(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in matrix.rows:
        cells = [
            row.citation_label,
            row.short_title,
            row.objectives,
            row.methodology,
            row.datasets,
            row.key_findings,
            row.limitations,
            *(row.extra_dimensions.get(col, "—") for col in extra_cols),
        ]
        lines.append("| " + " | ".join(_escape_md_cell(c) for c in cells) + " |")
    return "\n".join(lines)


def _select_high_signal_text(paper: ParsedPaper, max_chars: int) -> str:
    """Combine intro/abstract + FAISS-retrieved technical chunks within token budget."""
    if len(paper.full_text) <= max_chars:
        return paper.full_text

    parts = [f"### Opening & Abstract\n{paper.abstract_or_intro}"]
    if paper.chunks:
        index = PaperChunkIndex(paper.chunks)
        queries = [
            "research objective problem statement contribution",
            "methodology architecture algorithm model pipeline",
            "dataset benchmark experimental setup evaluation metrics accuracy",
            "limitations future work conclusion discussion",
        ]
        seen: set[str] = set()
        retrieved_blocks: list[str] = []
        for q in queries:
            for chunk in index.search(q, top_k=2):
                if chunk not in seen:
                    seen.add(chunk)
                    retrieved_blocks.append(chunk)
        parts.append("### Retrieved Technical Sections\n" + "\n\n---\n\n".join(retrieved_blocks))

    combined = "\n\n".join(parts)
    return combined[:max_chars]


def _assemble_full_markdown(
    capstone_theme: str,
    draft: SurveyNarrativeDraft,
    matrix_md: str,
    citation_graph: CitationGraphAnalysis,
    warnings: list[IngestionWarning],
) -> tuple[str, str, str]:
    """Assemble the complete Markdown chapter plus standalone sections."""
    refs_md = "\n".join(draft.ieee_references)

    foundational_lines = []
    if citation_graph.foundational_papers:
        foundational_lines.append("### Foundational & Most-Referenced Literature")
        foundational_lines.append(citation_graph.summary_note)
        foundational_lines.append("")
        for fp in citation_graph.foundational_papers[:6]:
            tag = "Shared foundational" if fp.is_shared else "Cited reference"
            yr = f" ({fp.year})" if fp.year else ""
            foundational_lines.append(
                f"- **{fp.label}**{yr} — cited by {fp.citation_count} paper(s) [{', '.join(fp.cited_by_papers)}] *({tag})*"
            )
    foundational_section = "\n".join(foundational_lines)

    narrative_md = "\n\n".join(
        [
            f"# {draft.chapter_title}",
            f"> **Capstone Project Theme:** {capstone_theme}",
            "## 1. Introduction and Scope",
            draft.introduction_and_scope,
            "## 2. Thematic Literature Synthesis",
            draft.thematic_synthesis_narrative,
            "## 3. Comparative Synthesis Analysis",
            draft.comparative_discussion,
            foundational_section,
        ]
    ).strip()

    gaps_md = "\n\n".join(
        [
            "## 4. Unresolved Research Gaps and Future Directions",
            draft.research_gaps_and_future_directions,
            "## 5. Chapter Summary",
            draft.conclusion,
        ]
    ).strip()

    warning_block = ""
    if warnings:
        notes = "\n".join(f"- **{w.filename}** (`{w.code}`): {w.message}" for w in warnings)
        warning_block = f"\n\n---\n\n### Ingestion Notes\n{notes}"

    full_md = "\n\n".join(
        [
            narrative_md,
            "### Comparative Synthesis Matrix",
            matrix_md,
            gaps_md,
            "## References (IEEE Format)",
            refs_md,
        ]
    ) + warning_block

    return narrative_md, gaps_md, full_md


class LiteratureSurveyAgent:
    """Compiled LangGraph agent orchestrating ingestion, graph analysis, synthesis, and drafting."""

    def __init__(self, llm: BaseChatModel | None = None, settings: Settings | None = None) -> None:
        self._injected_llm = llm
        self.settings = settings or get_settings()
        self.graph = self._build_graph()

    def _get_llm(self, state: SurveyAgentState) -> BaseChatModel:
        if self._injected_llm is not None:
            return self._injected_llm
        return build_chat_model(
            provider=state.get("provider") or self.settings.llm_provider,
            model=state.get("model_override") or None,
            api_key=state.get("api_key"),
            settings=self.settings,
        )

    def _route_on_error(self, state: SurveyAgentState) -> str:
        return "fail" if state.get("fatal_error") else "continue"

    def _node_ingest_pdfs(self, state: SurveyAgentState) -> dict[str, Any]:
        theme = (state.get("capstone_theme") or "").strip()
        if len(theme) < 8:
            return {
                "fatal_error": "Please enter a descriptive Capstone Project Problem Theme (at least 8 characters)."
            }

        result = ingest_uploaded_inputs(state.get("raw_files", []), settings=self.settings)
        if result.fatal_error:
            return {
                "parsed_papers": result.papers,
                "warnings": result.warnings,
                "fatal_error": result.fatal_error,
            }
        return {
            "parsed_papers": result.papers,
            "warnings": result.warnings,
            "fatal_error": None,
        }

    def _node_extract_structured_data(self, state: SurveyAgentState) -> dict[str, Any]:
        try:
            llm = self._get_llm(state)
        except ConfigurationError as exc:
            return {"fatal_error": str(exc)}

        papers = state.get("parsed_papers", [])
        theme = state["capstone_theme"]
        profiles: list[ExtractedPaperProfile] = []

        for paper in papers:
            condensed = _select_high_signal_text(paper, self.settings.max_paper_chars_for_llm)
            prompt = build_extraction_user_prompt(
                paper_id=paper.paper_id,
                filename=paper.filename,
                title_hint=paper.title,
                authors_hint=paper.authors,
                year_hint=paper.year,
                capstone_theme=theme,
                condensed_paper_text=condensed,
            )
            try:
                profile = invoke_structured_with_retry(
                    llm=llm,
                    schema=ExtractedPaperProfile,
                    system_prompt=EXTRACTION_SYSTEM_PROMPT,
                    user_prompt=prompt,
                )
                profile.paper_id = paper.paper_id
                profile.filename = paper.filename
                profiles.append(profile)
            except Exception as exc:
                return {
                    "fatal_error": (
                        f"Failed to extract structured insights from '{paper.filename}': {exc}"
                    )
                }

        return {"extracted_papers": profiles}

    def _node_build_citation_graph(self, state: SurveyAgentState) -> dict[str, Any]:
        papers = state.get("parsed_papers", [])
        graph_analysis = analyze_and_build_citation_graph(papers)
        return {"citation_graph": graph_analysis}

    def _node_build_synthesis_matrix(self, state: SurveyAgentState) -> dict[str, Any]:
        try:
            llm = self._get_llm(state)
        except ConfigurationError as exc:
            return {"fatal_error": str(exc)}

        profiles = state.get("extracted_papers", [])
        papers_json = json.dumps([p.model_dump() for p in profiles], indent=2)
        prompt = build_matrix_user_prompt(state["capstone_theme"], papers_json)

        try:
            matrix = invoke_structured_with_retry(
                llm=llm,
                schema=SynthesisMatrix,
                system_prompt=MATRIX_SYSTEM_PROMPT,
                user_prompt=prompt,
            )
            for idx, row in enumerate(matrix.rows, start=1):
                if not row.citation_label.startswith("["):
                    row.citation_label = f"[{idx}]"
            matrix.markdown_table = render_synthesis_matrix_markdown(matrix)
            return {"synthesis_matrix": matrix}
        except Exception as exc:
            return {"fatal_error": f"Failed to construct comparative synthesis matrix: {exc}"}

    def _node_draft_survey_and_ieee_refs(self, state: SurveyAgentState) -> dict[str, Any]:
        try:
            llm = self._get_llm(state)
        except ConfigurationError as exc:
            return {"fatal_error": str(exc)}

        profiles = state.get("extracted_papers", [])
        matrix = state["synthesis_matrix"]
        cgraph = state["citation_graph"]

        papers_json = json.dumps([p.model_dump() for p in profiles], indent=2)
        ordered_seed = "\n".join(
            f"[{idx}] ({p.paper_id} - {p.filename}): {p.ieee_citation}"
            for idx, p in enumerate(profiles, start=1)
        )
        foundational_text = cgraph.summary_note
        if cgraph.foundational_papers:
            top_fp = "; ".join(
                f"{fp.label} (cited by {', '.join(fp.cited_by_papers)})"
                for fp in cgraph.foundational_papers[:5]
            )
            foundational_text = f"{cgraph.summary_note} Top referenced works: {top_fp}"

        prompt = build_survey_user_prompt(
            capstone_theme=state["capstone_theme"],
            papers_json=papers_json,
            matrix_markdown=matrix.markdown_table,
            citation_graph_summary=foundational_text,
            ordered_ieee_seed=ordered_seed,
        )

        try:
            draft = invoke_structured_with_retry(
                llm=llm,
                schema=SurveyNarrativeDraft,
                system_prompt=SURVEY_SYSTEM_PROMPT,
                user_prompt=prompt,
            )
            if not draft.ieee_references:
                draft.ieee_references = [
                    f"[{idx}] {p.ieee_citation}" for idx, p in enumerate(profiles, start=1)
                ]
            return {"narrative_draft": draft}
        except Exception as exc:
            return {"fatal_error": f"Failed to draft literature survey narrative: {exc}"}

    def _node_validate_and_assemble_output(self, state: SurveyAgentState) -> dict[str, Any]:
        warnings = state.get("warnings", [])
        profiles = state.get("extracted_papers", [])
        matrix = state["synthesis_matrix"]
        cgraph = state["citation_graph"]
        draft = state["narrative_draft"]

        narrative_md, gaps_md, full_md = _assemble_full_markdown(
            capstone_theme=state["capstone_theme"],
            draft=draft,
            matrix_md=matrix.markdown_table,
            citation_graph=cgraph,
            warnings=warnings,
        )
        refs_md = "\n".join(draft.ieee_references)
        status = "partial_success" if warnings else "success"

        output = LiteratureSurveyOutput(
            status=status,
            capstone_theme=state["capstone_theme"],
            warnings=warnings,
            extracted_papers=profiles,
            synthesis_matrix=matrix,
            citation_graph=cgraph,
            narrative_markdown=narrative_md,
            comparative_matrix_markdown=matrix.markdown_table,
            research_gaps_markdown=gaps_md,
            ieee_references_markdown=refs_md,
            full_markdown=full_md,
        )
        return {"final_output": output}

    def _node_handle_safe_failure(self, state: SurveyAgentState) -> dict[str, Any]:
        output = LiteratureSurveyOutput(
            status="failed",
            capstone_theme=state.get("capstone_theme", ""),
            warnings=state.get("warnings", []),
            error_message=state.get("fatal_error") or "Unknown pipeline failure.",
        )
        return {"final_output": output}

    def _build_graph(self):
        builder = StateGraph(SurveyAgentState)
        builder.add_node("ingest_pdfs", self._node_ingest_pdfs)
        builder.add_node("extract_structured_data", self._node_extract_structured_data)
        builder.add_node("build_citation_graph", self._node_build_citation_graph)
        builder.add_node("build_synthesis_matrix", self._node_build_synthesis_matrix)
        builder.add_node("draft_survey_and_ieee_refs", self._node_draft_survey_and_ieee_refs)
        builder.add_node("validate_and_assemble_output", self._node_validate_and_assemble_output)
        builder.add_node("handle_safe_failure", self._node_handle_safe_failure)

        builder.add_edge(START, "ingest_pdfs")
        builder.add_conditional_edges(
            "ingest_pdfs",
            self._route_on_error,
            {"fail": "handle_safe_failure", "continue": "extract_structured_data"},
        )
        builder.add_conditional_edges(
            "extract_structured_data",
            self._route_on_error,
            {"fail": "handle_safe_failure", "continue": "build_citation_graph"},
        )
        builder.add_edge("build_citation_graph", "build_synthesis_matrix")
        builder.add_conditional_edges(
            "build_synthesis_matrix",
            self._route_on_error,
            {"fail": "handle_safe_failure", "continue": "draft_survey_and_ieee_refs"},
        )
        builder.add_conditional_edges(
            "draft_survey_and_ieee_refs",
            self._route_on_error,
            {"fail": "handle_safe_failure", "continue": "validate_and_assemble_output"},
        )
        builder.add_edge("validate_and_assemble_output", END)
        builder.add_edge("handle_safe_failure", END)
        return builder.compile()

    def run(
        self,
        files: list[tuple[str, bytes]],
        capstone_theme: str,
        provider: str | None = None,
        model_override: str | None = None,
        api_key: str | None = None,
    ) -> LiteratureSurveyOutput:
        """Execute the full LangGraph pipeline and return a LiteratureSurveyOutput."""
        initial_state: SurveyAgentState = {
            "raw_files": files,
            "capstone_theme": capstone_theme,
            "provider": provider or self.settings.llm_provider,
            "model_override": model_override or self.settings.llm_model,
            "api_key": api_key or "",
        }
        final_state = self.graph.invoke(initial_state)
        return final_state["final_output"]


def run_literature_survey(
    files: list[tuple[str, bytes]],
    capstone_theme: str,
    provider: str | None = None,
    model_override: str | None = None,
    api_key: str | None = None,
    llm: BaseChatModel | None = None,
) -> LiteratureSurveyOutput:
    """Convenience entry point to run the LiteratureSurveyAgent once."""
    agent = LiteratureSurveyAgent(llm=llm)
    return agent.run(
        files=files,
        capstone_theme=capstone_theme,
        provider=provider,
        model_override=model_override,
        api_key=api_key,
    )
