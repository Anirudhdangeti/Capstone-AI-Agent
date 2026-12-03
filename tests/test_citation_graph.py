"""Unit tests for citation relationship graph construction and zero-overlap handling."""

from __future__ import annotations

from src.graph.citation_graph import analyze_and_build_citation_graph
from src.parsers.pdf_parser import ingest_uploaded_inputs
from tests.conftest import make_pdf_bytes


def test_citation_graph_identifies_shared_foundational_papers(sample_three_papers):
    ingestion = ingest_uploaded_inputs(sample_three_papers)
    assert ingestion.fatal_error is None

    analysis = analyze_and_build_citation_graph(ingestion.papers)

    assert analysis.total_uploaded_papers == 3
    assert analysis.has_shared_citations is True
    assert analysis.shared_reference_count >= 2
    top_fp = analysis.foundational_papers[0]
    assert top_fp.citation_count == 3
    assert "attention is all you need" in top_fp.label.lower()
    assert "<html" in analysis.pyvis_html.lower()
    assert '"data"' in analysis.plotly_json


def test_citation_graph_handles_zero_overlapping_citations_safely():
    p1 = make_pdf_bytes(
        title="Paper Alpha on Solar Forecasting",
        authors="A. One",
        body="Solar irradiance forecasting using LSTM networks on regional weather stations. " * 6,
        references=['[1] X. Sun, "Solar Irradiance Basics," Energy J., 2018.'],
    )
    p2 = make_pdf_bytes(
        title="Paper Beta on Autonomous Drones",
        authors="B. Two",
        body="Visual SLAM navigation for indoor micro aerial vehicles with stereo cameras. " * 6,
        references=['[1] Y. Sky, "Drone SLAM Control," Robotics Letters, 2021.'],
    )
    ingestion = ingest_uploaded_inputs([("alpha.pdf", p1), ("beta.pdf", p2)])
    assert ingestion.fatal_error is None

    analysis = analyze_and_build_citation_graph(ingestion.papers)

    assert analysis.has_shared_citations is False
    assert analysis.shared_reference_count == 0
    assert "no overlapping citations" in analysis.summary_note.lower()
    assert "<html" in analysis.pyvis_html.lower()
    assert len(analysis.foundational_papers) == 2
