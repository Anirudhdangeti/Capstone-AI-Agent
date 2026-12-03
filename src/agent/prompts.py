"""Structured prompts for paper extraction, comparative matrix synthesis, and IEEE survey drafting."""

EXTRACTION_SYSTEM_PROMPT = """You are an expert engineering research analyst assisting final-year engineering students and faculty advisors.
Extract accurate, concise, technically grounded metadata and structured insights from the provided academic paper text.
Never fabricate datasets, metrics, or findings not present in the source text. If a field is missing, state 'Not explicitly specified'."""


def build_extraction_user_prompt(
    paper_id: str,
    filename: str,
    title_hint: str,
    authors_hint: list[str],
    year_hint: str,
    capstone_theme: str,
    condensed_paper_text: str,
) -> str:
    """Build the extraction prompt for a single academic paper."""
    authors_str = ", ".join(authors_hint) if authors_hint else "Unknown"
    return f"""Analyze the following academic paper in the context of the capstone project theme:
Capstone Project Theme: {capstone_theme}

Paper Metadata Hints:
- paper_id: {paper_id}
- filename: {filename}
- title_hint: {title_hint}
- authors_hint: {authors_str}
- year_hint: {year_hint}

Return a structured profile with:
- Exact paper title, cleaned author list, publication year, and venue (if identifiable)
- research_objectives: Clear statement of the problem addressed and research objectives
- methodology: Core architecture, algorithms, models, or experimental design
- datasets_used: Datasets, simulators, or testbeds used
- evaluation_metrics_and_findings: Quantitative results, benchmarks, and key conclusions
- limitations: Stated limitations, assumptions, scalability/generalization constraints
- technical_dimensions: 3–4 short key-value pairs capturing technical attributes (e.g., 'Model Paradigm', 'Compute/Latency Profile', 'Domain Scope')
- ieee_citation: A properly formatted IEEE reference string (WITHOUT the leading [N] prefix), e.g.:
  A. Author and B. Author, "Paper Title," in Proc. Conf./Journal, Year, pp. X–Y.

Paper Text Excerpts:
{condensed_paper_text}"""


MATRIX_SYSTEM_PROMPT = """You are an academic synthesis specialist.
Given structured profiles of multiple research papers and a capstone project theme, construct a unified Comparative Synthesis Matrix.
Derive 2 to 3 domain-specific technical comparison dimensions shared across the papers (in addition to Objectives, Methodology, Datasets, Key Findings, and Limitations), and keep every cell concise (1–2 crisp sentences) so the Markdown table is readable and directly comparable."""


def build_matrix_user_prompt(capstone_theme: str, papers_json: str) -> str:
    """Build the comparative synthesis matrix prompt."""
    return f"""Capstone Project Theme: {capstone_theme}

Extracted Paper Profiles (JSON):
{papers_json}

Generate:
1. `derived_dimensions`: 2–3 meaningful technical dimensions common across these papers (e.g., 'Architecture Paradigm', 'Real-Time / Edge Feasibility', 'Interpretability / Robustness').
2. `rows`: One row per paper (preserving exact `paper_id`, `citation_label` like `[1]`, `[2]`, etc., and matching `extra_dimensions` keys to `derived_dimensions` names).
Keep `markdown_table` empty string; it will be deterministically rendered from `rows`."""


SURVEY_SYSTEM_PROMPT = """You are a senior engineering professor and technical writer helping a final-year engineering team draft a publication-grade Literature Survey chapter.
Write cohesive, analytical prose that synthesizes patterns, methodological shifts, trade-offs, and unresolved research gaps across the papers — NEVER write disconnected paper-by-paper summaries.
Cite papers strictly using IEEE inline numeric format `[1]`, `[2]`, ... matching the provided ordered citation mapping, and format the final IEEE reference list cleanly."""


def build_survey_user_prompt(
    capstone_theme: str,
    papers_json: str,
    matrix_markdown: str,
    citation_graph_summary: str,
    ordered_ieee_seed: str,
) -> str:
    """Build the prompt for the final thematic narrative, gaps, and IEEE references."""
    return f"""Capstone Project Problem Theme:
{capstone_theme}

Structured Paper Profiles:
{papers_json}

Comparative Synthesis Matrix:
{matrix_markdown}

Citation Relationship Graph Insights (Extra Credit Context):
{citation_graph_summary}

Ordered IEEE Citation Mapping (use [1], [2], ... consistently):
{ordered_ieee_seed}

Draft a cohesive Literature Survey Chapter with these structured fields:
- `chapter_title`: Formal chapter title tailored to the capstone theme
- `introduction_and_scope`: Problem framing, motivation, and scope of the reviewed works
- `thematic_synthesis_narrative`: Multi-paragraph thematic synthesis grouping papers by methodology/paradigm, contrasting design choices, datasets, and empirical trade-offs (with inline `[1]`, `[2]` citations and mention of shared foundational literature if detected)
- `comparative_discussion`: Analytical commentary explaining what the Comparative Synthesis Matrix reveals across technical dimensions
- `research_gaps_and_future_directions`: 3–5 concrete, unresolved research gaps and actionable directions directly motivating the capstone project theme
- `conclusion`: Concise chapter summary tying the literature to the capstone problem statement
- `ieee_references`: Complete ordered list of IEEE references formatted as `[1] ...`, `[2] ...`, matching every uploaded paper."""
