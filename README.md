# Capstone Literature Survey AI Agent

An AI agent built with **LangGraph**, **PyMuPDF**, **FAISS**, **NetworkX/PyVis**, and **Streamlit** (plus an optional **FastAPI** backend) that transforms 3–5 academic PDFs (or a `.zip` archive) and a capstone project problem theme into a cohesive **Markdown Literature Survey Chapter**, a **Comparative Synthesis Matrix**, **IEEE References**, and an interactive **Visual Citation Relationship Graph**.

---

## Key Features

- **Multi-Paper & ZIP Ingestion (`PyMuPDF`)**: Accepts 3–5 uploaded PDFs or a `.zip` archive, extracts clean text, metadata, and bibliography entries, and safely filters out macOS metadata, corrupted PDFs, or scanned/image-only PDFs without crashing.
- **FAISS Grounding for Long Papers**: Builds a deterministic in-memory `FAISS` chunk index (`PaperChunkIndex`) to retrieve high-signal sections (objectives, methodology, datasets, evaluation metrics, limitations) when papers exceed prompt budgets.
- **Comparative Synthesis Matrix**: Automatically derives shared domain-specific technical dimensions alongside core dimensions (Objectives, Methodology, Datasets, Key Findings, Limitations) and renders a clean Markdown table + interactive data view.
- **Cohesive Thematic Narrative & Gap Analysis**: Produces publication-grade prose with inline IEEE numeric citations (`[1]`, `[2]`, ...) and concrete unresolved research gaps tailored to the student's capstone theme.
- **Extra Credit — Visual Citation Relationship Graph**: Extracts and fuzzy-matches references (`RapidFuzz` + DOI matching) into a `NetworkX` directed graph rendered with `PyVis` (and `Plotly`), highlighting foundational papers most cited across the uploaded set.
- **Provider Flexibility**: Supports **Google Gemini**, **OpenAI**, and **Groq** via `.env` or sidebar configuration.

---

## Agent Architecture (LangGraph)

```mermaid
flowchart TD
    A["Input: 3-5 PDFs or .zip + Capstone Theme"] --> B["ingest_pdfs (PyMuPDF + Zip Guard)"]
    B -->|Fatal error: <2 valid PDFs / bad zip| X["handle_safe_failure"]
    B -->|Valid papers| C["extract_structured_data (FAISS + Structured LLM)"]
    C -->|Missing key / LLM error| X
    C --> D["build_citation_graph (NetworkX + RapidFuzz + PyVis)"]
    D --> E["build_synthesis_matrix (Comparative Dimensions + Table)"]
    E -->|Matrix error| X
    E --> F["draft_survey_and_ieee_refs (Thematic Narrative + Gaps + IEEE)"]
    F -->|Draft error| X
    F --> G["validate_and_assemble_output (.md + Interactive Graph)"]
    G --> H["End: LiteratureSurveyOutput"]
    X --> H
```

---

## Project Structure

```text
├── app.py                     # Streamlit web application
├── api.py                     # Optional FastAPI backend (/api/generate-survey)
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variable template
├── README.md                  # Setup, architecture, and deployment guide
├── SUBMISSION_NOTES.md        # Architecture summary, testing, safe-failure case & demo script
├── src/
│   ├── config.py              # Settings, provider defaults, and safety thresholds
│   ├── models.py              # Pydantic v2 schemas for all pipeline stages
│   ├── parsers/
│   │   ├── pdf_parser.py      # PyMuPDF + ZIP safe ingestion & reference extraction
│   │   └── vector_store.py    # FAISS chunk retriever for long papers
│   ├── graph/
│   │   └── citation_graph.py  # NetworkX + RapidFuzz + PyVis/Plotly citation graph
│   └── agent/
│       ├── llm_factory.py     # Gemini/OpenAI/Groq factory + retry + JSON fallback
│       ├── prompts.py         # Structured academic prompts
│       └── workflow.py        # Stateful LangGraph pipeline
└── tests/
    ├── conftest.py            # Synthetic PyMuPDF fixtures & mocked structured LLM
    ├── test_pdf_parser.py     # Ingestion & safe-failure tests
    ├── test_citation_graph.py # Foundational citation ranking & zero-overlap tests
    └── test_agent_workflow.py # End-to-end LangGraph workflow tests
```

---

## Local Setup & Running

### 1. Clone and create a virtual environment
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure API keys
```bash
cp .env.example .env
```
Edit `.env` and set `LLM_PROVIDER` (`gemini`, `openai`, or `groq`) and the corresponding API key (`GOOGLE_API_KEY`, `OPENAI_API_KEY`, or `GROQ_API_KEY`). *(You can also paste the key directly in the Streamlit sidebar at runtime.)*

### 3. Run the Streamlit App
```bash
streamlit run app.py
```

### 4. (Optional) Run the FastAPI Backend
```bash
uvicorn api:app --reload --port 8000
```
Test health check at `http://localhost:8000/health` and interactive docs at `http://localhost:8000/docs`.

### 5. Run Automated Tests
```bash
pytest -v
```

---

## Free Live Deployment Options

### Option A: Streamlit Community Cloud (Fastest)
1. Push this repository to a **public GitHub repository**.
2. Go to [share.streamlit.io](https://share.streamlit.io/), click **New app**, select your repo, branch (`main`), and main file (`app.py`).
3. Add your API key under **Advanced settings -> Secrets** (e.g. `GOOGLE_API_KEY = "..."` or `LLM_PROVIDER = "gemini"`), or let evaluators enter their own key in the sidebar.
4. Click **Deploy** to get a public live demo URL.

### Option B: Hugging Face Spaces (Streamlit SDK)
1. Create a new Space on Hugging Face with **SDK = Streamlit**.
2. Push this repository (`app.py`, `src/`, `requirements.txt`).
3. Add `GOOGLE_API_KEY` / `OPENAI_API_KEY` / `GROQ_API_KEY` under **Settings -> Variables and secrets**.
