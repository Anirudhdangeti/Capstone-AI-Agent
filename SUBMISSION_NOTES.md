# Submission Notes: Capstone Literature Survey AI Agent

## 1. How It Works

The system implements a stateful **LangGraph** multi-step agent (`src/agent/workflow.py`) backed by **PyMuPDF**, **FAISS**, **NetworkX / RapidFuzz / PyVis**, and **Streamlit**:

1. **Safe Ingestion (`ingest_pdfs`)**: Unpacks `.zip` archives or reads 3–5 uploaded PDFs using `PyMuPDF` (`fitz`). Enforces per-file size limits (`25 MB`), skips macOS junk/non-PDFs, detects encrypted or scanned/image-only PDFs with insufficient extractable text, and parses bibliographic references.
2. **Structured Extraction (`extract_structured_data`)**: For long papers, a deterministic `FAISS` chunk index (`src/parsers/vector_store.py`) retrieves high-signal passages covering objectives, methodologies, datasets, metrics, and limitations. A Pydantic-validated LLM call extracts an `ExtractedPaperProfile` and an IEEE citation string for each paper.
3. **Citation Relationship Graph (`build_citation_graph` — Extra Credit)**: Normalizes parsed references (DOI exact match + `RapidFuzz` token-sort fuzzy matching + publication year guard) into a directed `NetworkX` graph, detects inter-paper citations, ranks foundational works cited by multiple uploaded papers, and renders an interactive `PyVis` HTML network + `Plotly` fallback.
4. **Comparative Synthesis Matrix (`build_synthesis_matrix`)**: Derives 2–3 shared technical dimensions tailored to the capstone theme (in addition to Objectives, Methodology, Datasets, Key Findings, and Limitations) and deterministically renders a clean Markdown table.
5. **Thematic Narrative & IEEE References (`draft_survey_and_ieee_refs`)**: Synthesizes cross-paper trends, comparative trade-offs, foundational literature connections, unresolved research gaps tied to the capstone theme, and ordered `[1]..[N]` IEEE references into a downloadable `.md` chapter.

---

## 2. How It Was Tested

Automated verification is implemented in `tests/` using `pytest`, in-memory synthetic academic PDFs generated via `PyMuPDF`, and a deterministic `FakeStructuredChatModel` mock:

- **`tests/test_pdf_parser.py`**: Verifies `.zip` unpacking (ignoring `__MACOSX` and `.txt` files), corrupted archive handling, skipping scanned/image-only PDFs while preserving valid papers, and safe aborting when fewer than 2 readable PDFs remain.
- **`tests/test_citation_graph.py`**: Verifies foundational reference clustering across 3 papers (detecting shared citations such as *Vaswani et al., 2017* and *Koroniotis et al., 2019*) and zero-overlap handling when uploaded papers share no references.
- **`tests/test_agent_workflow.py`**: Verifies end-to-end execution from `.zip` to full Markdown + synthesis matrix + IEEE citations + citation graph, `partial_success` reporting when one scanned PDF is skipped in a 4-PDF batch, and safe failure on missing API keys or under-specified themes.

### Documented Safe-Failure Case
**Scenario:** A student uploads a batch containing 1 valid text PDF, 1 scanned/image-only PDF (drawn graphic with no OCR text layer), and 1 corrupted/truncated PDF (`%PDF-1.4-corrupted...`), OR uploads a corrupted `.zip` file.  
**Observed Behavior:** Rather than raising an unhandled `fitz.FileDataError` or `zipfile.BadZipFile` traceback or hallucinating a survey from empty text:
- `parse_single_pdf` flags the scanned file with `SCANNED_OR_EMPTY_TEXT` and the corrupted file with `CORRUPTED_PDF` inside `IngestionWarning` objects.
- Because only 1 valid paper remains (`< MIN_PAPERS = 2`), the LangGraph conditional edge routes directly to `handle_safe_failure`, returning `LiteratureSurveyOutput(status="failed")` with a clear explanation listing every skipped file and why the run stopped safely.
- Similarly, if a 4-paper upload has 3 valid PDFs + 1 scanned PDF, the agent completes with `status="partial_success"` and displays a warning banner identifying the skipped scanned PDF.

---

## 3. 2–3 Minute Demo Video Walkthrough Script

1. **0:00–0:30 — Problem & UI Overview:** Show the Streamlit interface (`app.py`), explain the problem (students copy-pasting isolated summaries instead of thematic synthesis), and point out the LLM provider/guardrails sidebar.
2. **0:30–1:15 — Live Happy-Path Run:** Enter a Capstone Project Problem Theme, upload a `.zip` or 3–5 academic PDFs, and click **Generate Literature Survey**.
3. **1:15–2:00 — Inspect Outputs:**
   - Tab 1: Show the cohesive thematic narrative (with `[1]`, `[2]` inline IEEE citations) and the **Unresolved Research Gaps** section tied to the capstone theme.
   - Tab 2: Show the **Comparative Synthesis Matrix** comparing papers across shared technical dimensions.
   - Tab 3 (Extra Credit): Interact with the **PyVis Citation Relationship Graph**, zooming into the amber foundational nodes cited by multiple uploaded papers, and show the ranked foundational works table.
   - Tab 4: Download `literature_survey_chapter.md`.
4. **2:00–2:35 — Safe Failure Demo:** Upload a batch containing a scanned/corrupted file (or invalid `.zip`) and show the clean warning/error banner with zero crashes.
