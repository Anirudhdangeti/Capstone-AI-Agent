# Capstone Literature Survey AI Agent

## About
Capstone Literature Survey AI Agent is an AI-powered application that helps engineering students prepare literature surveys from multiple research papers.

Users can upload 3–5 research papers in PDF format or as a ZIP file and enter their capstone project topic. The agent analyzes the papers, compares their research approaches, identifies possible research gaps, and generates a structured literature survey with IEEE-style references.

## Features
- Upload multiple research papers or a ZIP archive.
- Extract research objectives, methodologies, datasets, findings, and limitations.
- Compare papers using a synthesis matrix.
- Generate a cohesive literature survey in Markdown.
- Identify potential research gaps.
- Generate IEEE-style references.
- Visualize citation relationships through an interactive graph.
- Supports Google Gemini, OpenAI, and Groq.

## Tech Stack
- Python
- LangGraph
- Streamlit
- PyMuPDF
- FAISS
- NetworkX
- PyVis
- FastAPI (optional)

## How It Works
1. Upload 3–5 research papers.
2. Enter your capstone project topic.
3. The agent extracts and analyzes information from each paper.
4. It compares the papers and identifies common research gaps.
5. It generates the literature survey, comparison matrix, IEEE references, and citation graph.

## Installation

**1. Clone the repository**
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Capstone-Literature-Survey-AI-Agent
```

**2. Create a virtual environment**
```bash
python -m venv .venv
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Configure API keys**

Create a `.env` file and add your API key.

```env
LLM_PROVIDER=gemini
GOOGLE_API_KEY=your_api_key
```

**5. Run the application**
```bash
streamlit run app.py
```

## Testing
Run the automated tests using:

```bash
pytest -v
```

## Project Structure
```text
├── app.py
├── api.py
├── requirements.txt
├── README.md
├── .env.example
├── SUBMISSION_NOTES.md
├── src/
│   ├── agent/
│   ├── graph/
│   └── parsers/
└── tests/
```

## Future Improvements
- Support for scanned PDFs using OCR.
- Integration with academic research databases.
- Improved citation verification.
- Support for DOCX and PDF exports.

## Note
The generated literature survey and identified research gaps should be reviewed and verified before academic submission. The agent uses the uploaded papers as its primary source and does not guarantee that identified gaps are globally novel.

---

**Developed using Python, LangGraph, and Streamlit.**
