"""Shared fixtures: synthetic PyMuPDF academic papers, archives, and mocked LLM."""

from __future__ import annotations

import io
import zipfile
from typing import Any, Type

import pymupdf
import pytest
from pydantic import BaseModel

from src.models import (
    ExtractedPaperProfile,
    SurveyNarrativeDraft,
    SynthesisMatrix,
    SynthesisMatrixDimension,
    SynthesisMatrixRow,
)


def make_pdf_bytes(title: str, authors: str, body: str, references: list[str]) -> bytes:
    """Create a realistic multi-section academic PDF in memory using PyMuPDF."""
    doc = pymupdf.open()
    page = doc.new_page()
    ref_block = "\n".join(references)
    full_text = (
        f"{title}\n"
        f"{authors}\n\n"
        f"Abstract\n"
        f"{body}\n\n"
        f"1. Introduction & Methodology\n"
        f"{body}\n\n"
        f"References\n"
        f"{ref_block}\n"
    )
    rect = pymupdf.Rect(40, 40, 555, 800)
    page.insert_textbox(rect, full_text, fontsize=9.5)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def make_blank_or_scanned_pdf_bytes() -> bytes:
    """Create a PDF with a drawn rectangle (simulating an image scan) and zero extractable text."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.draw_rect(pymupdf.Rect(50, 50, 500, 700), color=(0, 0, 0), fill=(0.9, 0.9, 0.9))
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    """Package filename->bytes pairs into an in-memory ZIP archive."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


class _FakeStructuredRunnable:
    def __init__(self, schema: Type[BaseModel]) -> None:
        self.schema = schema

    def invoke(self, messages: Any) -> BaseModel:
        user_msg = messages[-1].content if messages else ""
        if self.schema is ExtractedPaperProfile:
            paper_id = "P1"
            filename = "paper.pdf"
            for line in user_msg.splitlines():
                if line.startswith("- paper_id:"):
                    paper_id = line.split(":", 1)[1].strip()
                elif line.startswith("- filename:"):
                    filename = line.split(":", 1)[1].strip()
            return ExtractedPaperProfile(
                paper_id=paper_id,
                filename=filename,
                title=f"Edge Intrusion Detection Architecture ({paper_id})",
                authors=["A. Sharma", "B. Patel"],
                year="2024",
                venue="IEEE Internet of Things Journal",
                research_objectives="Detect botnet anomalies on microcontroller-class IoT gateways.",
                methodology="Quantized 1D-CNN with lightweight attention blocks.",
                datasets_used="CIC-IoT2023 and TON_IoT",
                evaluation_metrics_and_findings="97.4% F1-score with 1.8 ms inference latency on Cortex-M7.",
                limitations="Evaluated primarily on synthetic lab traffic; lacks cross-vendor drift tests.",
                technical_dimensions={"Model Paradigm": "Quantized CNN", "Latency": "1.8 ms"},
                ieee_citation=f'A. Sharma and B. Patel, "Edge Intrusion Detection Architecture ({paper_id})," IEEE IoT J., 2024.',
            )

        if self.schema is SynthesisMatrix:
            return SynthesisMatrix(
                derived_dimensions=[
                    SynthesisMatrixDimension(name="Model Paradigm", description="Core ML/DL family"),
                    SynthesisMatrixDimension(name="Edge Readiness", description="Deployability on constrained hardware"),
                ],
                rows=[
                    SynthesisMatrixRow(
                        paper_id="P1",
                        citation_label="[1]",
                        short_title="Edge IDS (P1)",
                        objectives="Detect IoT botnets at gateway",
                        methodology="Quantized 1D-CNN",
                        datasets="CIC-IoT2023",
                        key_findings="97.4% F1, 1.8 ms latency",
                        limitations="Lab traffic only",
                        extra_dimensions={"Model Paradigm": "CNN", "Edge Readiness": "High"},
                    ),
                    SynthesisMatrixRow(
                        paper_id="P2",
                        citation_label="[2]",
                        short_title="Edge IDS (P2)",
                        objectives="Detect zero-day IoT anomalies",
                        methodology="TinyTransformer + Pruning",
                        datasets="TON_IoT",
                        key_findings="96.8% F1, 3.4 ms latency",
                        limitations="High memory overhead during training",
                        extra_dimensions={"Model Paradigm": "Transformer", "Edge Readiness": "Medium"},
                    ),
                    SynthesisMatrixRow(
                        paper_id="P3",
                        citation_label="[3]",
                        short_title="Edge IDS (P3)",
                        objectives="Privacy-preserving IoT IDS",
                        methodology="Federated Graph Neural Network",
                        datasets="Bot-IoT",
                        key_findings="95.9% F1 across 10 nodes",
                        limitations="Communication overhead under packet loss",
                        extra_dimensions={"Model Paradigm": "Federated GNN", "Edge Readiness": "Medium"},
                    ),
                ],
            )

        if self.schema is SurveyNarrativeDraft:
            return SurveyNarrativeDraft(
                chapter_title="Literature Survey: Lightweight Edge-AI Intrusion Detection for IoT",
                introduction_and_scope="Edge IoT deployments demand sub-5ms intrusion detection under tight RAM budgets [1], [2].",
                thematic_synthesis_narrative=(
                    "Recent studies converge on compact neural architectures, contrasting quantized CNNs [1] "
                    "against pruned Transformers [2] and federated GNNs [3]. All three build upon foundational "
                    "attention and IoT traffic benchmarks."
                ),
                comparative_discussion=(
                    "While quantized CNNs deliver the lowest inference latency [1], federated GNNs improve "
                    "cross-device privacy at the cost of synchronization overhead [3]."
                ),
                research_gaps_and_future_directions=(
                    "1. Concept drift under real-world non-stationary IoT traffic remains unresolved [1], [2].\n"
                    "2. Standardized energy-per-inference benchmarking on MCU hardware is missing [2], [3]."
                ),
                conclusion="Closing the drift-resilience and energy-benchmarking gap directly motivates this capstone.",
                ieee_references=[
                    '[1] A. Sharma and B. Patel, "Edge Intrusion Detection Architecture (P1)," IEEE IoT J., 2024.',
                    '[2] C. Lee and D. Kim, "TinyTransformer for IoT Security (P2)," IEEE Access, 2024.',
                    '[3] E. Garcia, "Federated GNN Intrusion Detection (P3)," IEEE Trans. Netw. Sci., 2023.',
                ],
            )

        raise ValueError(f"Unexpected schema in FakeLLM: {self.schema}")


class FakeStructuredChatModel:
    """Minimal mock replacing a LangChain BaseChatModel during unit/integration tests."""

    def with_structured_output(self, schema: Type[BaseModel]) -> _FakeStructuredRunnable:
        return _FakeStructuredRunnable(schema)


@pytest.fixture
def sample_three_papers() -> list[tuple[str, bytes]]:
    """Three valid academic PDFs sharing two foundational references."""
    shared_ref_1 = '[1] A. Vaswani et al., "Attention Is All You Need," Advances in Neural Information Processing Systems, 2017. doi:10.5555/3295222.3295349'
    shared_ref_2 = '[2] N. Koroniotis, N. Moustafa, E. Sitnikova, and B. Turnbull, "Towards the development of realistic botnet dataset in the Internet of Things for network forensic analytics: Bot-IoT dataset," Future Generation Computer Systems, 2019.'

    p1 = make_pdf_bytes(
        title="Quantized 1D-CNN for Real-Time IoT Intrusion Detection",
        authors="A. Sharma, B. Patel",
        body=(
            "This paper addresses real-time intrusion detection on resource-constrained IoT gateways. "
            "We propose a quantized 1D convolutional network trained on CIC-IoT2023 and TON_IoT datasets, "
            "achieving 97.4% F1-score with 1.8 ms inference latency on ARM Cortex-M7. Limitations include "
            "lack of long-term concept drift evaluation in heterogeneous field deployments."
        ),
        references=[
            shared_ref_1,
            shared_ref_2,
            '[3] M. Tan and Q. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," ICML, 2019.',
        ],
    )
    p2 = make_pdf_bytes(
        title="Pruned TinyTransformer for Edge Botnet Classification",
        authors="C. Lee, D. Kim",
        body=(
            "We investigate structural pruning of Transformer encoders for edge intrusion detection. "
            "Evaluated on TON_IoT, the pruned model achieves 96.8% F1-score and 3.4 ms latency, "
            "while suffering from high training memory requirements and sensitivity to unseen packet bursts."
        ),
        references=[
            shared_ref_1,
            shared_ref_2,
            '[3] J. Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers," NAACL, 2019.',
        ],
    )
    p3 = make_pdf_bytes(
        title="Federated Graph Neural Networks for Decentralized IoT Security",
        authors="E. Garcia, R. Nair",
        body=(
            "To preserve device data privacy across smart home gateways, we propose a federated GNN. "
            "Benchmarked on Bot-IoT across 10 simulated edge clients, our system achieves 95.9% F1-score "
            "but incurs communication overhead when gateway links experience packet loss."
        ),
        references=[
            shared_ref_1,
            '[2] T. Kipf and M. Welling, "Semi-Supervised Classification with Graph Convolutional Networks," ICLR, 2017.',
        ],
    )
    return [("paper1_cnn.pdf", p1), ("paper2_transformer.pdf", p2), ("paper3_fgnn.pdf", p3)]
