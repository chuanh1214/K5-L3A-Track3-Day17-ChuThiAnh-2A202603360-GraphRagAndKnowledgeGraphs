"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g if g is not None else graph()

    question_text = canon(question)
    matched = []

    for node_id, data in g.nodes(data=True):
        if not node_id.startswith(("sym:", "ent:")):
            continue

        label = canon(_label(g, node_id))

        if not label:
            continue

        if len(label.split()) == 1 and len(label) < 4:
            continue

        pattern = rf"(?<!\w){re.escape(label)}(?!\w)"

        if re.search(pattern, question_text):
            matched.append((node_id, len(label)))

    matched.sort(key=lambda item: -item[1])

    result = [node_id for node_id, _ in matched]

    if k_pages > 0:
        chunks = get_retriever().search(question, k_pages)

        for chunk in chunks:
            page_id = f"page:{chunk['slug']}"

            if page_id in g:
                result.append(page_id)

    return list(dict.fromkeys(result))


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    seed_nodes = set(start) & set(g.nodes)
    visited = set(seed_nodes)

    queue = deque(
        (node, 0)
        for node in dict.fromkeys(start)
        if node in seed_nodes
    )

    traversed = []
    seen_edges = set()

    while queue:
        node, depth = queue.popleft()

        if depth >= hops:
            continue

        if node not in seed_nodes and g.degree(node) > HUB_DEGREE:
            continue

        edges = (
            list(g.out_edges(node, keys=True, data=True))
            + list(g.in_edges(node, keys=True, data=True))
        )

        for u, v, key, data in edges:
            if data.get("relation") in SKIP_RELATIONS:
                continue

            edge_id = (u, v, key)

            if edge_id not in seen_edges:
                seen_edges.add(edge_id)
                traversed.append((u, v, data))

            neighbor = v if u == node else u

            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, depth + 1))

    return visited, traversed


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(
    g,
    question: str,
    nodes: set[str],
    edges: list[tuple]
) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used)."""

    query_tokens = tokenize(question)

    facts = [
        (u, v, data)
        for u, v, data in edges
        if data.get("layer") == "llm"
        or data.get("relation") in {
            "RELATED", "LINKS_TO", "MENTIONS"
        }
    ]

    facts.sort(
        key=lambda edge: _edge_score(
            edge[2], set(query_tokens), g, edge[0], edge[1]
        ),
        reverse=True
    )

    facts = facts[:MAX_FACTS]

    fact_lines = []
    page_counts = {}
    used_pages = []

    for u, v, data in facts:
        relation = data["relation"]
        source = data.get("source", "")
        evidence = data.get("evidence", "")

        line = f"{_label(g, u)} -[{relation}]-> {_label(g, v)}"

        if source:
            line += f" [{source}]"

            if f"page:{source}" in g:
                page_counts[source] = page_counts.get(source, 0) + 1
                used_pages.append(source)

        if evidence:
            line += f' "{evidence}"'

        fact_lines.append(line)

    reached_pages = {
        node.removeprefix("page:")
        for node in nodes
        if node.startswith("page:")
    }

    ranked_pages = sorted(
        reached_pages,
        key=lambda slug: (-page_counts.get(slug, 0), slug)
    )[:MAX_PAGES]

    passage_lines = []

    if ranked_pages:
        retriever = get_retriever()
        scores = retriever.bm25.scores(query_tokens)

        for slug in ranked_pages:
            candidates = [
                i for i, chunk in enumerate(retriever.chunks)
                if chunk["slug"] == slug
            ]

            if not candidates:
                continue

            best_idx = max(
                candidates,
                key=lambda i: scores[i]
            )

            chunk = retriever.chunks[best_idx]

            passage_lines.append(
                f"[{slug}] {chunk['text']}"
            )

            used_pages.append(slug)

    context = (
        "Graph facts:\n"
        + "\n".join(fact_lines)
        + "\n\nDocument passages:\n"
        + "\n\n".join(passage_lines)
    )

    return context, list(dict.fromkeys(used_pages))


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
