"""Unit tests for safe PDF and ZIP archive ingestion."""

from __future__ import annotations

from src.parsers.pdf_parser import ingest_uploaded_inputs
from src.parsers.vector_store import PaperChunkIndex
from tests.conftest import make_blank_or_scanned_pdf_bytes, make_pdf_bytes, make_zip_bytes


def test_ingest_valid_zip_ignores_macosx_and_non_pdfs(sample_three_papers):
    zip_entries = {name: data for name, data in sample_three_papers}
    zip_entries["__MACOSX/._paper1_cnn.pdf"] = b"junk"
    zip_entries["notes.txt"] = b"readme notes"
    zip_bytes = make_zip_bytes(zip_entries)

    result = ingest_uploaded_inputs([("papers.zip", zip_bytes)])

    assert result.fatal_error is None
    assert len(result.papers) == 3
    assert any(w.code == "NON_PDF_SKIPPED" for w in result.warnings)


def test_ingest_corrupted_zip_fails_safely():
    result = ingest_uploaded_inputs([("broken.zip", b"not-a-valid-zip-archive")])

    assert result.fatal_error is not None
    assert "not a valid" in result.fatal_error.lower()
    assert result.papers == []


def test_ingest_skips_scanned_pdf_and_continues_when_enough_valid(sample_three_papers):
    scanned = make_blank_or_scanned_pdf_bytes()
    files = [*sample_three_papers, ("scanned_doc.pdf", scanned)]

    result = ingest_uploaded_inputs(files)

    assert result.fatal_error is None
    assert len(result.papers) == 3
    assert any(w.code == "SCANNED_OR_EMPTY_TEXT" and w.filename == "scanned_doc.pdf" for w in result.warnings)


def test_ingest_aborts_safely_when_too_few_readable_pdfs():
    valid_one = make_pdf_bytes(
        title="Single Readable Paper on Edge AI",
        authors="A. Author",
        body="Sufficient academic text discussing edge AI intrusion detection architectures and evaluation metrics " * 6,
        references=['[1] J. Doe, "Reference Work," IEEE, 2022.'],
    )
    scanned = make_blank_or_scanned_pdf_bytes()
    corrupted = b"%PDF-1.4-corrupted-truncated-bytes"

    result = ingest_uploaded_inputs(
        [
            ("valid.pdf", valid_one),
            ("scanned.pdf", scanned),
            ("corrupt.pdf", corrupted),
        ]
    )

    assert result.fatal_error is not None
    assert "at least 2 valid papers are required" in result.fatal_error.lower()
    codes = {w.code for w in result.warnings}
    assert "SCANNED_OR_EMPTY_TEXT" in codes
    assert "CORRUPTED_PDF" in codes


def test_paper_chunk_index_retrieves_relevant_section():
    chunks = [
        "Section 1 discusses literature motivation and IoT edge constraints.",
        "Section 3 evaluates our Quantized CNN on CIC-IoT2023 achieving 97.4% F1-score.",
        "Section 5 concludes with future hardware deployment plans.",
    ]
    index = PaperChunkIndex(chunks)
    hits = index.search("dataset CIC-IoT2023 F1-score evaluation metrics", top_k=1)
    assert len(hits) == 1
    assert "CIC-IoT2023" in hits[0]


def test_ingest_warns_on_duplicate_pdf_content(sample_three_papers):
    first_name, first_bytes = sample_three_papers[0]
    second_name, second_bytes = sample_three_papers[1]
    result = ingest_uploaded_inputs(
        [(first_name, first_bytes), ("copy_of_first.pdf", first_bytes), (second_name, second_bytes)]
    )
    assert result.fatal_error is None
    assert len(result.papers) == 3
    assert any(w.code == "DUPLICATE_FILE" and w.filename == "copy_of_first.pdf" for w in result.warnings)
