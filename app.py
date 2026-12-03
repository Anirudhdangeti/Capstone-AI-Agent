"""Streamlit web interface for the Literature Survey AI Agent."""

from __future__ import annotations

import plotly.io as pio
import streamlit as st
import streamlit.components.v1 as components

from src.agent.workflow import run_literature_survey
from src.config import DEFAULT_MODELS, PROVIDER_ENV_KEYS, get_settings
from src.models import LiteratureSurveyOutput

st.set_page_config(
    page_title="LitSurvey AI | Capstone Literature Survey Agent",
    page_icon="📚",
    layout="wide",
)

SAMPLE_THEMES = [
    "Lightweight Edge-AI Intrusion Detection for Resource-Constrained IoT Networks",
    "Multimodal Retrieval-Augmented Generation for Clinical Decision Support",
    "Federated Learning with Differential Privacy for Smart Grid Load Forecasting",
]


def _render_sidebar(settings):
    with st.sidebar:
        st.header("Agent Configuration")
        providers = list(DEFAULT_MODELS.keys())
        default_idx = providers.index(settings.llm_provider) if settings.llm_provider in providers else 0
        provider = st.selectbox("LLM Provider", options=providers, index=default_idx)

        default_model = DEFAULT_MODELS[provider]
        initial_model = settings.llm_model if provider == settings.llm_provider else ""
        model_override = st.text_input(
            "Model Name (optional)",
            value=initial_model,
            placeholder=default_model,
            help=f"Leave blank to use default ({default_model}).",
        )
        st.caption(f"Default for `{provider}`: `{default_model}`")

        env_key = settings.get_api_key(provider)
        api_key = st.text_input(
            f"{provider.upper()} API Key",
            value="",
            type="password",
            placeholder="Loaded from .env" if env_key else f"Enter {PROVIDER_ENV_KEYS[provider]}",
        )
        if env_key and not api_key:
            st.success(f"`{PROVIDER_ENV_KEYS[provider]}` detected from environment.")
        elif not env_key and not api_key:
            st.info(f"Provide `{PROVIDER_ENV_KEYS[provider]}` to run live synthesis.")

        st.divider()
        st.subheader("Pipeline Guardrails")
        st.caption(
            f"- Accepts **3–{settings.max_papers} PDFs** or a **`.zip` archive**\n"
            f"- Safe minimum: **{settings.min_papers} readable papers**\n"
            f"- Max file size: **{settings.max_file_size_mb} MB** per PDF\n"
            "- Automatically skips scanned/corrupted files safely"
        )

    return provider, model_override, api_key


def _render_results(result: LiteratureSurveyOutput) -> None:
    if result.warnings:
        with st.expander(f"Ingestion & Validation Warnings ({len(result.warnings)})", expanded=True):
            for warn in result.warnings:
                st.warning(f"**{warn.filename}** (`{warn.code}`): {warn.message}")

    if result.status == "failed":
        st.error(result.error_message or "The pipeline stopped safely due to an input or configuration error.")
        return

    cgraph = result.citation_graph
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Papers Synthesized", len(result.extracted_papers))
    col2.metric("Unique References", cgraph.total_unique_references if cgraph else 0)
    col3.metric("Shared Foundational", cgraph.shared_reference_count if cgraph else 0)
    col4.metric("Citation Edges", cgraph.total_edges if cgraph else 0)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Survey Narrative & Gaps",
            "Comparative Synthesis Matrix",
            "Citation Relationship Graph",
            "IEEE References & Export",
        ]
    )

    with tab1:
        st.markdown(result.narrative_markdown)
        st.divider()
        st.markdown(result.research_gaps_markdown)

    with tab2:
        st.subheader("Comparative Synthesis Matrix")
        if result.synthesis_matrix and result.synthesis_matrix.rows:
            table_rows = []
            for r in result.synthesis_matrix.rows:
                row_dict = {
                    "Ref": r.citation_label,
                    "Paper": r.short_title,
                    "Objectives": r.objectives,
                    "Methodology": r.methodology,
                    "Datasets": r.datasets,
                    "Key Findings": r.key_findings,
                    "Limitations": r.limitations,
                    **r.extra_dimensions,
                }
                table_rows.append(row_dict)
            st.dataframe(table_rows, use_container_width=True, hide_index=True)
            with st.expander("View Markdown Table Source"):
                st.code(result.comparative_matrix_markdown, language="markdown")
        else:
            st.markdown(result.comparative_matrix_markdown)

    with tab3:
        st.subheader("Visual Citation Relationship Graph (Extra Credit)")
        if cgraph:
            st.info(cgraph.summary_note)
            viz_mode = st.radio(
                "Visualization Renderer",
                options=["Interactive Network (PyVis)", "Static/Zoomable Graph (Plotly)"],
                horizontal=True,
            )
            if viz_mode == "Interactive Network (PyVis)" and cgraph.pyvis_html:
                components.html(cgraph.pyvis_html, height=590, scrolling=True)
            elif cgraph.plotly_json:
                fig = pio.from_json(cgraph.plotly_json)
                st.plotly_chart(fig, use_container_width=True)

            if cgraph.pyvis_html:
                st.download_button(
                    label="Download Interactive Citation Graph (.html)",
                    data=cgraph.pyvis_html.encode("utf-8"),
                    file_name="citation_relationship_graph.html",
                    mime="text/html",
                )

            if cgraph.foundational_papers:
                st.markdown("#### Most-Referenced / Foundational Works")
                fp_rows = [
                    {
                        "Reference": fp.label,
                        "Year": fp.year or "—",
                        "Citations in Set": fp.citation_count,
                        "Cited By": ", ".join(fp.cited_by_papers),
                        "Type": "Shared Foundational" if fp.is_shared else "Single-Paper Ref",
                    }
                    for fp in cgraph.foundational_papers
                ]
                st.dataframe(fp_rows, use_container_width=True, hide_index=True)

    with tab4:
        st.subheader("Formatted IEEE References")
        st.markdown(result.ieee_references_markdown)
        st.divider()
        st.download_button(
            label="Download Complete Literature Survey (.md)",
            data=result.full_markdown.encode("utf-8"),
            file_name="literature_survey_chapter.md",
            mime="text/markdown",
            type="primary",
        )
        with st.expander("Preview Complete Markdown Chapter"):
            st.code(result.full_markdown, language="markdown")


def main() -> None:
    settings = get_settings()
    provider, model_override, api_key = _render_sidebar(settings)

    st.title("📚 Capstone Literature Survey AI Agent")
    st.markdown(
        "Upload **3–5 academic PDFs** (or a **`.zip` archive**) and your **Capstone Project Problem Theme** "
        "to generate a cohesive literature survey chapter, comparative synthesis matrix, IEEE bibliography, "
        "and an interactive citation relationship graph."
    )

    preset = st.selectbox(
        "Optional: Load a sample capstone theme",
        options=["(Custom theme)", *SAMPLE_THEMES],
        index=0,
    )
    default_theme = "" if preset == "(Custom theme)" else preset
    capstone_theme = st.text_area(
        "Capstone Project Problem Theme",
        value=default_theme,
        placeholder="e.g., Lightweight Transformer Architectures for Real-Time Edge Anomaly Detection in Industrial IoT",
        height=80,
    )

    upload_mode = st.radio(
        "Paper Input Format",
        options=["Upload Multiple PDFs (3–5 files)", "Upload a .zip Archive"],
        horizontal=True,
    )

    raw_files: list[tuple[str, bytes]] = []
    if upload_mode == "Upload Multiple PDFs (3–5 files)":
        uploaded_pdfs = st.file_uploader(
            "Select 3–5 academic research paper PDFs",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if uploaded_pdfs:
            raw_files = [(f.name, f.getvalue()) for f in uploaded_pdfs]
    else:
        uploaded_zip = st.file_uploader(
            "Select a .zip archive containing 3–5 research paper PDFs",
            type=["zip"],
            accept_multiple_files=False,
        )
        if uploaded_zip is not None:
            raw_files = [(uploaded_zip.name, uploaded_zip.getvalue())]

    if st.button("Generate Literature Survey", type="primary", use_container_width=True):
        if not raw_files:
            st.warning("Please upload at least 2–5 PDFs or a `.zip` archive before running the agent.")
            return

        with st.spinner("Running LangGraph agent: ingesting PDFs, extracting insights, building citation graph, and drafting survey..."):
            result = run_literature_survey(
                files=raw_files,
                capstone_theme=capstone_theme,
                provider=provider,
                model_override=model_override,
                api_key=api_key,
            )
        st.session_state["last_survey_result"] = result

    if "last_survey_result" in st.session_state:
        st.divider()
        _render_results(st.session_state["last_survey_result"])


if __name__ == "__main__":
    main()
