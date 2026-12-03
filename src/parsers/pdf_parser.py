"""Safe academic PDF and ZIP archive ingestion powered by PyMuPDF."""

from __future__ import annotations

import hashlib
import io
import os
import re
import zipfile
from typing import Iterable

import pymupdf

from src.config import Settings, get_settings
from src.models import (
    IngestionResult,
    IngestionWarning,
    ParsedPaper,
    ParsedReference,
)

_REF_HEADING_RE = re.compile(
    r"(?:^|\n)\s*(?:\d+\.?\s+)?(references|bibliography|literature\s+cited|works\s+cited)\s*(?:\n|$)",
    re.IGNORECASE,
)
_NUMBERED_REF_SPLIT_RE = re.compile(r"(?m)(?=^\s*(?:\[\d{1,3}\]|\d{1,3}\.)\s+)")
_DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(19\d{2}|20[0-3]\d)\b")
_QUOTED_TITLE_RE = re.compile(r"[\"“]([^\"”]{10,220})[\"”]")


def _clean_text(text: str) -> str:
    """Normalize PDF-extracted whitespace while keeping paragraph breaks."""
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"-\n([a-z])", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _chunk_text(text: str, chunk_size: int = 1600, overlap: int = 200) -> list[str]:
    """Split text into overlapping chunks for retrieval and bounded LLM prompts."""
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            boundary = text.rfind("\n", start + chunk_size // 2, end)
            if boundary == -1:
                boundary = text.rfind(". ", start + chunk_size // 2, end)
            if boundary != -1:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break
        start = max(end - overlap, start + 1)
    return chunks


def _guess_title_and_authors(doc: pymupdf.Document, first_page_text: str, filename: str) -> tuple[str, list[str]]:
    """Infer paper title and authors from PDF metadata or first-page layout."""
    meta = doc.metadata or {}
    meta_title = (meta.get("title") or "").strip()
    meta_author = (meta.get("author") or "").strip()

    bad_titles = {"untitled", "microsoft word", "latex", "arxiv", "pdf", "document"}
    lines = [ln.strip() for ln in first_page_text.splitlines() if ln.strip()]

    title = meta_title if len(meta_title) >= 8 and meta_title.lower() not in bad_titles else ""
    if not title:
        candidate_lines: list[str] = []
        for line in lines[:12]:
            lower = line.lower()
            if lower.startswith(("arxiv:", "preprint", "published", "proceedings", "ieee", "acm", "abstract")):
                continue
            if len(line) < 6 or re.fullmatch(r"[\d\W]+", line):
                continue
            candidate_lines.append(line)
            if len(" ".join(candidate_lines)) >= 35 or len(candidate_lines) >= 2:
                break
        title = " ".join(candidate_lines).strip() or os.path.splitext(os.path.basename(filename))[0]

    authors: list[str] = []
    if meta_author:
        authors = [a.strip() for a in re.split(r"[,;]| and ", meta_author) if a.strip()]
    if not authors and len(lines) >= 2:
        for line in lines[1:8]:
            if "@" in line or "university" in line.lower() or "department" in line.lower():
                continue
            if "abstract" in line.lower():
                break
            if 3 <= len(line) <= 120 and "," in line and not line.endswith("."):
                authors = [a.strip() for a in re.split(r",| and ", line) if 2 <= len(a.strip()) <= 50]
                if authors:
                    break

    return title[:240], authors[:10]


def _normalize_reference_entry(raw_ref: str) -> ParsedReference:
    """Extract normalized title, year, DOI, and matching key from a reference string."""
    cleaned = re.sub(r"\s+", " ", raw_ref).strip()
    cleaned_no_idx = re.sub(r"^(?:\[\d{1,3}\]|\d{1,3}\.)\s*", "", cleaned).strip()

    doi_match = _DOI_RE.search(cleaned_no_idx)
    doi = doi_match.group(0).rstrip(".,;)") if doi_match else ""

    years = _YEAR_RE.findall(cleaned_no_idx)
    year = years[-1] if years else ""

    quoted_match = _QUOTED_TITLE_RE.search(cleaned_no_idx)
    if quoted_match:
        title_guess = quoted_match.group(1).strip().rstrip(".,")
    else:
        # Fallback: take longest non-trivial comma/period-separated segment after author list
        segments = [seg.strip() for seg in re.split(r"\.\s+", cleaned_no_idx) if len(seg.strip()) >= 12]
        if len(segments) >= 2:
            title_guess = segments[1][:180]
        elif segments:
            title_guess = segments[0][:180]
        else:
            title_guess = cleaned_no_idx[:180]

    authors_guess = cleaned_no_idx.split(",")[0][:80] if "," in cleaned_no_idx else ""

    norm_source = title_guess or cleaned_no_idx
    norm_key = re.sub(r"[^a-z0-9\s]", " ", norm_source.lower())
    norm_key = re.sub(r"\s+", " ", norm_key).strip()
    if year and year not in norm_key:
        norm_key = f"{norm_key} {year}".strip()

    return ParsedReference(
        raw_text=cleaned,
        title_guess=title_guess,
        authors_guess=authors_guess,
        year=year,
        doi=doi.lower(),
        normalized_key=norm_key[:160],
    )


def parse_references_from_text(full_text: str) -> list[ParsedReference]:
    """Locate the bibliography section and parse individual academic references."""
    matches = list(_REF_HEADING_RE.finditer(full_text))
    if not matches:
        return []

    ref_section = full_text[matches[-1].end() :].strip()
    if len(ref_section) < 20:
        return []

    # Trim common post-reference appendix headings if present
    appendix_match = re.search(r"\n\s*(?:appendix|acknowledg?ments?|author\s+biographies)\b", ref_section, re.IGNORECASE)
    if appendix_match and appendix_match.start() > 100:
        ref_section = ref_section[: appendix_match.start()]

    numbered_parts = [p.strip() for p in _NUMBERED_REF_SPLIT_RE.split(ref_section) if p.strip()]
    if len(numbered_parts) >= 2:
        raw_entries = numbered_parts
    else:
        # Fallback for unnumbered paragraph-separated references
        raw_entries = [p.strip() for p in re.split(r"\n\s*\n", ref_section) if len(p.strip()) >= 25]

    parsed: list[ParsedReference] = []
    for entry in raw_entries[:120]:
        single_line = re.sub(r"\s+", " ", entry).strip()
        if len(single_line) < 20:
            continue
        parsed.append(_normalize_reference_entry(single_line))
    return parsed


def parse_single_pdf(
    filename: str,
    file_bytes: bytes,
    paper_id: str,
    settings: Settings | None = None,
) -> tuple[ParsedPaper | None, IngestionWarning | None]:
    """Parse one PDF safely, detecting corrupted, empty, or scanned/image-only files."""
    cfg = settings or get_settings()
    max_bytes = cfg.max_file_size_mb * 1024 * 1024

    if not file_bytes:
        return None, IngestionWarning(
            filename=filename,
            code="EMPTY_FILE",
            message=f"'{filename}' is empty (0 bytes) and was skipped.",
        )

    if len(file_bytes) > max_bytes:
        return None, IngestionWarning(
            filename=filename,
            code="FILE_TOO_LARGE",
            message=f"'{filename}' exceeds the {cfg.max_file_size_mb} MB per-file limit and was skipped.",
        )

    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        return None, IngestionWarning(
            filename=filename,
            code="CORRUPTED_PDF",
            message=f"'{filename}' could not be opened as a valid PDF ({exc}).",
        )

    try:
        if doc.is_encrypted:
            return None, IngestionWarning(
                filename=filename,
                code="ENCRYPTED_PDF",
                message=f"'{filename}' is password-protected/encrypted and cannot be read.",
            )

        page_count = doc.page_count
        if page_count == 0:
            return None, IngestionWarning(
                filename=filename,
                code="ZERO_PAGES",
                message=f"'{filename}' contains 0 pages and was skipped.",
            )

        page_texts: list[str] = []
        image_count = 0
        for page in doc:
            page_texts.append(page.get_text("text") or "")
            image_count += len(page.get_images(full=False))

        first_page_clean = _clean_text(page_texts[0])
        full_text = _clean_text("\n\n".join(page_texts))

        if len(full_text) < cfg.min_extractable_chars:
            reason = (
                "appears to be a scanned/image-only PDF without an OCR text layer"
                if image_count > 0
                else "contains almost no extractable text"
            )
            return None, IngestionWarning(
                filename=filename,
                code="SCANNED_OR_EMPTY_TEXT",
                message=(
                    f"'{filename}' {reason} ({len(full_text)} extracted characters < "
                    f"{cfg.min_extractable_chars} minimum) and was safely skipped."
                ),
            )

        title, authors = _guess_title_and_authors(doc, first_page_clean, filename)
        years = _YEAR_RE.findall(first_page_clean[:2000])
        year = years[0] if years else "n.d."

        parsed_refs = parse_references_from_text(full_text)
        chunks = _chunk_text(full_text)

        paper = ParsedPaper(
            paper_id=paper_id,
            filename=os.path.basename(filename),
            title=title,
            authors=authors,
            year=year,
            page_count=page_count,
            char_count=len(full_text),
            full_text=full_text,
            abstract_or_intro=full_text[:3500],
            references_raw=[ref.raw_text for ref in parsed_refs],
            parsed_references=parsed_refs,
            chunks=chunks,
        )
        return paper, None
    finally:
        doc.close()


def _extract_pdfs_from_zip(
    zip_filename: str,
    zip_bytes: bytes,
    settings: Settings,
) -> tuple[list[tuple[str, bytes]], list[IngestionWarning], str | None]:
    """Safely unpack PDF files from a ZIP archive with traversal & size guards."""
    warnings: list[IngestionWarning] = []
    extracted_pdfs: list[tuple[str, bytes]] = []
    max_total_uncompressed = settings.max_file_size_mb * settings.max_papers * 2 * 1024 * 1024

    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            total_uncompressed = 0
            for info in zf.infolist():
                if info.is_dir():
                    continue
                member_name = info.filename
                basename = os.path.basename(member_name)
                if not basename or member_name.startswith("__MACOSX") or basename.startswith("._"):
                    continue
                if ".." in member_name.replace("\\", "/").split("/"):
                    warnings.append(
                        IngestionWarning(
                            filename=member_name,
                            code="UNSAFE_ZIP_PATH",
                            message=f"Skipped unsafe archive entry '{member_name}'.",
                        )
                    )
                    continue
                if not basename.lower().endswith(".pdf"):
                    warnings.append(
                        IngestionWarning(
                            filename=basename,
                            code="NON_PDF_SKIPPED",
                            message=f"Ignored non-PDF file '{basename}' inside '{zip_filename}'.",
                        )
                    )
                    continue

                total_uncompressed += info.file_size
                if total_uncompressed > max_total_uncompressed:
                    return (
                        [],
                        warnings,
                        f"Archive '{zip_filename}' exceeds the maximum safe uncompressed size limit.",
                    )

                extracted_pdfs.append((basename, zf.read(info.filename)))
    except zipfile.BadZipFile:
        return (
            [],
            warnings,
            f"'{zip_filename}' is not a valid or intact ZIP archive. Please upload a valid .zip or PDF files.",
        )
    except Exception as exc:
        return [], warnings, f"Failed to read ZIP archive '{zip_filename}': {exc}"

    if not extracted_pdfs:
        return [], warnings, f"ZIP archive '{zip_filename}' did not contain any PDF files."

    return extracted_pdfs, warnings, None


def ingest_uploaded_inputs(
    files: Iterable[tuple[str, bytes]],
    settings: Settings | None = None,
) -> IngestionResult:
    """Ingest uploaded PDFs or a ZIP archive into validated ParsedPaper objects."""
    cfg = settings or get_settings()
    file_list = list(files)
    if not file_list:
        return IngestionResult(fatal_error="No files were provided. Upload a .zip archive or 3–5 PDF papers.")

    warnings: list[IngestionWarning] = []
    candidate_pdfs: list[tuple[str, bytes]] = []

    for fname, content in file_list:
        lower = fname.lower().strip()
        if lower.endswith(".zip"):
            zip_pdfs, zip_warnings, zip_fatal = _extract_pdfs_from_zip(fname, content, cfg)
            warnings.extend(zip_warnings)
            if zip_fatal:
                return IngestionResult(warnings=warnings, fatal_error=zip_fatal)
            candidate_pdfs.extend(zip_pdfs)
        elif lower.endswith(".pdf"):
            candidate_pdfs.append((os.path.basename(fname), content))
        else:
            warnings.append(
                IngestionWarning(
                    filename=fname,
                    code="UNSUPPORTED_FILE_TYPE",
                    message=f"Skipped unsupported file '{fname}'. Only .pdf and .zip files are accepted.",
                )
            )

    if not candidate_pdfs:
        return IngestionResult(
            warnings=warnings,
            fatal_error="No valid PDF files were found in the upload.",
        )

    if len(candidate_pdfs) > cfg.max_papers:
        warnings.append(
            IngestionWarning(
                filename="batch",
                code="MAX_PAPERS_TRIMMED",
                message=(
                    f"Received {len(candidate_pdfs)} PDFs; processing the first {cfg.max_papers} "
                    f"papers per configured limit."
                ),
            )
        )
        candidate_pdfs = candidate_pdfs[: cfg.max_papers]

    parsed_papers: list[ParsedPaper] = []
    seen_hashes: dict[str, str] = {}
    for idx, (pdf_name, pdf_bytes) in enumerate(candidate_pdfs, start=1):
        digest = hashlib.sha256(pdf_bytes).hexdigest()
        if digest in seen_hashes:
            warnings.append(
                IngestionWarning(
                    filename=pdf_name,
                    code="DUPLICATE_FILE",
                    message=(
                        f"'{pdf_name}' has identical content to '{seen_hashes[digest]}'. "
                        "Comparative synthesis and citation graphs work best with distinct papers."
                    ),
                )
            )
        else:
            seen_hashes[digest] = pdf_name

        paper, warn = parse_single_pdf(
            filename=pdf_name,
            file_bytes=pdf_bytes,
            paper_id=f"P{idx}",
            settings=cfg,
        )
        if warn:
            warnings.append(warn)
        if paper:
            parsed_papers.append(paper)

    if len(parsed_papers) < cfg.min_papers:
        return IngestionResult(
            papers=parsed_papers,
            warnings=warnings,
            fatal_error=(
                f"Only {len(parsed_papers)} readable academic PDF(s) remained after validation, "
                f"but at least {cfg.min_papers} valid papers are required to synthesize a comparative literature survey."
            ),
        )

    return IngestionResult(papers=parsed_papers, warnings=warnings)
