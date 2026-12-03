"""NetworkX, RapidFuzz, PyVis, and Plotly citation relationship graph builder."""

from __future__ import annotations

import math
import re
from typing import Sequence

import networkx as nx
import plotly.graph_objects as go
from pyvis.network import Network
from rapidfuzz import fuzz

from src.models import (
    CitationGraphAnalysis,
    FoundationalPaperSummary,
    ParsedPaper,
    ParsedReference,
)


def _norm_title(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _shorten(text: str, limit: int = 58) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _references_match(ref_a: ParsedReference, ref_b: ParsedReference, threshold: float = 84.0) -> bool:
    """Return True if two parsed references refer to the same foundational work."""
    if ref_a.doi and ref_b.doi and ref_a.doi == ref_b.doi:
        return True

    if ref_a.year and ref_b.year and ref_a.year != ref_b.year:
        return False

    key_a = ref_a.normalized_key or _norm_title(ref_a.raw_text)
    key_b = ref_b.normalized_key or _norm_title(ref_b.raw_text)
    if not key_a or not key_b:
        return False

    if fuzz.token_sort_ratio(key_a, key_b) >= threshold:
        return True

    if ref_a.title_guess and ref_b.title_guess:
        t_a = _norm_title(ref_a.title_guess)
        t_b = _norm_title(ref_b.title_guess)
        if len(t_a) >= 15 and len(t_b) >= 15 and fuzz.token_sort_ratio(t_a, t_b) >= threshold:
            return True

    return False


def _matches_uploaded_paper(ref: ParsedReference, paper: ParsedPaper) -> bool:
    """Check if a reference points to another uploaded paper in the batch."""
    paper_title_norm = _norm_title(paper.title)
    if len(paper_title_norm) < 12:
        return False
    ref_title_norm = _norm_title(ref.title_guess or ref.raw_text)
    return fuzz.partial_ratio(paper_title_norm, ref_title_norm) >= 88.0


def _build_pyvis_html(graph: nx.DiGraph) -> str:
    """Render an interactive PyVis HTML network visualization."""
    net = Network(height="540px", width="100%", directed=True, bgcolor="#0F172A", font_color="#F8FAFC")
    net.barnes_hut(gravity=-3200, central_gravity=0.35, spring_length=145, spring_strength=0.05)

    for node_id, attrs in graph.nodes(data=True):
        ntype = attrs.get("node_type", "single_reference")
        label = attrs.get("short_label", node_id)
        title = attrs.get("tooltip", label)
        in_deg = attrs.get("citation_count", 0)

        if ntype == "uploaded_paper":
            color = {"background": "#38BDF8", "border": "#0284C7"}
            size = 28
            shape = "box"
        elif ntype == "foundational_reference":
            color = {"background": "#F59E0B", "border": "#D97706"}
            size = 22 + min(in_deg * 6, 24)
            shape = "dot"
        else:
            color = {"background": "#64748B", "border": "#475569"}
            size = 12
            shape = "dot"

        net.add_node(node_id, label=label, title=title, color=color, size=size, shape=shape)

    for src, dst in graph.edges():
        dst_type = graph.nodes[dst].get("node_type", "single_reference")
        edge_color = "#FBBF24" if dst_type == "foundational_reference" else "#475569"
        width = 2.4 if dst_type == "foundational_reference" else 1.0
        net.add_edge(src, dst, color=edge_color, width=width, arrows="to")

    html = net.generate_html(notebook=False)
    legend_banner = (
        '<div style="font-family:Inter,Arial,sans-serif;padding:8px 12px;'
        'background:#1E293B;color:#E2E8F0;font-size:13px;border-bottom:1px solid #334155;">'
        '<strong>Legend:</strong> '
        '<span style="color:#38BDF8;">&#9632; Uploaded Paper</span> &nbsp;|&nbsp; '
        '<span style="color:#F59E0B;">&#9679; Foundational Shared Reference (&ge;2 citations)</span> &nbsp;|&nbsp; '
        '<span style="color:#94A3B8;">&#9679; Single-Paper Reference</span>'
        "</div>"
    )
    return html.replace("<body>", f"<body>{legend_banner}", 1)


def _build_plotly_json(graph: nx.DiGraph) -> str:
    """Create a clean Plotly fallback/exportable citation graph figure."""
    if graph.number_of_nodes() == 0:
        fig = go.Figure()
        fig.update_layout(title="No citations available to visualize")
        return fig.to_json()

    k_param = 1.6 / math.sqrt(max(graph.number_of_nodes(), 1))
    pos = nx.spring_layout(graph, seed=42, k=k_param)

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for src, dst in graph.edges():
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=1.0, color="rgba(148, 163, 184, 0.45)"),
        hoverinfo="none",
        mode="lines",
        showlegend=False,
    )

    groups = {
        "uploaded_paper": ("Uploaded Papers", "#0284C7", 20, "square"),
        "foundational_reference": ("Foundational Shared References", "#F59E0B", 18, "circle"),
        "single_reference": ("Other Cited References", "#64748B", 9, "circle"),
    }

    node_traces = []
    for ntype, (name, color, base_size, symbol) in groups.items():
        xs, ys, texts, hovers, sizes = [], [], [], [], []
        for node_id, attrs in graph.nodes(data=True):
            if attrs.get("node_type") != ntype:
                continue
            x, y = pos[node_id]
            xs.append(x)
            ys.append(y)
            texts.append(attrs.get("short_label", node_id) if ntype != "single_reference" else "")
            hovers.append(attrs.get("tooltip", node_id))
            c_count = attrs.get("citation_count", 0)
            sizes.append(base_size + (min(c_count * 4, 16) if ntype == "foundational_reference" else 0))

        if xs:
            node_traces.append(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="markers+text" if ntype != "single_reference" else "markers",
                    name=name,
                    text=texts,
                    textposition="top center",
                    hovertext=hovers,
                    hoverinfo="text",
                    marker=dict(size=sizes, color=color, symbol=symbol, line=dict(width=1.2, color="#0F172A")),
                )
            )

    fig = go.Figure(data=[edge_trace, *node_traces])
    fig.update_layout(
        title="Citation Relationship Graph",
        showlegend=True,
        hovermode="closest",
        margin=dict(b=20, l=20, r=20, t=45),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=480,
    )
    return fig.to_json()


def analyze_and_build_citation_graph(
    papers: Sequence[ParsedPaper],
    max_single_refs_per_paper_in_viz: int = 8,
) -> CitationGraphAnalysis:
    """Cluster references across papers, rank foundational works, and build visualizations."""
    if not papers:
        return CitationGraphAnalysis(summary_note="No papers were available for citation graph analysis.")

    graph = nx.DiGraph()
    for paper in papers:
        graph.add_node(
            paper.paper_id,
            node_type="uploaded_paper",
            short_label=f"{paper.paper_id}: {_shorten(paper.title, 34)}",
            tooltip=f"<b>[{paper.paper_id}] {paper.title}</b><br>File: {paper.filename}<br>Year: {paper.year}",
            citation_count=0,
        )

    # Clusters of canonical reference nodes: (canonical_id, representative_ref, citing_paper_ids)
    clusters: list[dict] = []
    inter_paper_links: list[tuple[str, str]] = []

    for paper in papers:
        seen_clusters_for_paper: set[str] = set()
        for ref in paper.parsed_references:
            # Check if this reference points directly to another uploaded paper
            matched_uploaded = next(
                (other for other in papers if other.paper_id != paper.paper_id and _matches_uploaded_paper(ref, other)),
                None,
            )
            if matched_uploaded is not None:
                link = (paper.paper_id, matched_uploaded.paper_id)
                if link not in inter_paper_links:
                    inter_paper_links.append(link)
                    graph.add_edge(paper.paper_id, matched_uploaded.paper_id)
                continue

            matched_cluster = None
            for cluster in clusters:
                if _references_match(ref, cluster["rep"]):
                    matched_cluster = cluster
                    break

            if matched_cluster is None:
                cid = f"REF_{len(clusters) + 1}"
                matched_cluster = {
                    "id": cid,
                    "rep": ref,
                    "citers": [],
                }
                clusters.append(matched_cluster)

            if paper.paper_id not in seen_clusters_for_paper:
                matched_cluster["citers"].append(paper.paper_id)
                seen_clusters_for_paper.add(matched_cluster["id"])

    shared_clusters = [c for c in clusters if len(c["citers"]) >= 2]
    single_clusters = [c for c in clusters if len(c["citers"]) == 1]
    has_shared = len(shared_clusters) > 0 or len(inter_paper_links) > 0

    # Keep all shared references + bounded single references per paper for visual clarity
    per_paper_single_counts: dict[str, int] = {p.paper_id: 0 for p in papers}
    selected_clusters = list(shared_clusters)
    for cluster in single_clusters:
        citer = cluster["citers"][0]
        if per_paper_single_counts[citer] < max_single_refs_per_paper_in_viz:
            selected_clusters.append(cluster)
            per_paper_single_counts[citer] += 1

    for cluster in selected_clusters:
        ref: ParsedReference = cluster["rep"]
        citers: list[str] = cluster["citers"]
        is_shared = len(citers) >= 2
        label_source = ref.title_guess or ref.raw_text
        year_suffix = f" ({ref.year})" if ref.year else ""
        short_label = f"{_shorten(label_source, 42)}{year_suffix}"
        tooltip = (
            f"<b>{label_source}</b><br>"
            f"Cited by: {', '.join(citers)} ({len(citers)} paper(s))<br>"
            f"Year: {ref.year or 'N/A'}"
            + (f"<br>DOI: {ref.doi}" if ref.doi else "")
        )
        graph.add_node(
            cluster["id"],
            node_type="foundational_reference" if is_shared else "single_reference",
            short_label=short_label,
            tooltip=tooltip,
            citation_count=len(citers),
        )
        for citer in citers:
            graph.add_edge(citer, cluster["id"])

    # Rank foundational references (prefer shared first, then highest citation count)
    ranked_clusters = sorted(
        clusters,
        key=lambda c: (len(c["citers"]), bool(c["rep"].year), len(c["rep"].title_guess)),
        reverse=True,
    )

    foundational_summaries: list[FoundationalPaperSummary] = []
    for cluster in ranked_clusters[:12]:
        ref = cluster["rep"]
        citers = cluster["citers"]
        if not has_shared and len(foundational_summaries) >= 6:
            break
        if has_shared and len(citers) < 2 and len(foundational_summaries) >= 5:
            break
        foundational_summaries.append(
            FoundationalPaperSummary(
                node_id=cluster["id"],
                label=ref.title_guess or _shorten(ref.raw_text, 90),
                citation_count=len(citers),
                cited_by_papers=list(citers),
                year=ref.year,
                doi=ref.doi,
                is_shared=len(citers) >= 2,
            )
        )

    total_edges = sum(len(c["citers"]) for c in clusters) + len(inter_paper_links)
    if not clusters and not inter_paper_links:
        summary_note = (
            "No formal References/Bibliography sections could be parsed from the uploaded PDFs. "
            "Showing uploaded paper nodes only."
        )
    elif has_shared:
        summary_note = (
            f"Detected {len(shared_clusters)} shared foundational reference(s) and "
            f"{len(inter_paper_links)} direct inter-paper citation(s) across {len(papers)} uploaded papers."
        )
    else:
        summary_note = (
            "No overlapping citations were detected across the uploaded paper set. "
            "Displaying each paper's individual reference neighborhood safely."
        )

    return CitationGraphAnalysis(
        total_uploaded_papers=len(papers),
        total_unique_references=len(clusters),
        total_edges=total_edges,
        shared_reference_count=len(shared_clusters),
        has_shared_citations=has_shared,
        foundational_papers=foundational_summaries,
        inter_paper_links=inter_paper_links,
        pyvis_html=_build_pyvis_html(graph),
        plotly_json=_build_plotly_json(graph),
        summary_note=summary_note,
    )
