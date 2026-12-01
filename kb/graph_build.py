"""Part 5 — Build a knowledge graph in three layers.

  (a) deterministic  free, exact, from crawl metadata (no LLM):
        Page -IN_SECTION-> Section        Page -NEXT-> Page        Page -LINKS_TO-> Page
        Page -MENTIONS-> Symbol           Symbol -MEMBER_OF-> Object (Chart.load -> Chart)
  (b) llm            ontology-constrained triple extraction, one call per page (strong model):
        only ENTITY_TYPES and RELATIONS below are accepted; every triple must carry an evidence
        quote that really occurs in the page (cheap anti-hallucination check)
  (c) derived        computed from (a)+(b): Entity -MENTIONED_IN-> Page, Page -RELATED-> Page
  (stretch) similar  Entity -SIMILAR_TO-> Entity of the same type that co-occur on the same pages

    python -m kb.graph_build --no-llm      # layer (a) only, instant
    python -m kb.graph_build               # all layers (~110 strong calls, cached)

Outputs: out/graph.json (node-link), out/graph.graphml (Gephi/yEd), out/triples.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict

import networkx as nx

from . import config, llm
from .crawl import load_pages
from threading import Lock

TRIPLE_STATS_FILE = config.OUT / "triple_stats.jsonl"
STATS_LOCK = Lock()

ENTITY_TYPES = ["Feature", "Method", "Option", "Event", "Library", "Mode", "Component", "Value"]
RELATIONS = {
    "REQUIRES": "X needs Y to work (dependency, prerequisite, call order)",
    "CONFIGURED_BY": "X is controlled or enabled by option/method Y",
    "DEFAULT_IS": "the default value or behaviour of X is Y",
    "ALTERNATIVE_TO": "Y can be used instead of X",
    "REPLACED_BY": "X was removed or deprecated and Y replaces it",
    "INCOMPATIBLE_WITH": "X does not work together with Y, or is ignored while Y is active",
    "IGNORES": "X does not take Y into account",
    "PART_OF": "X is a sub-feature or component of Y",
}
TRIPLE_FILE = config.OUT / "triples.jsonl"

EXTRACT_SYSTEM = f"""You extract a knowledge graph from one page of the Graph Nexus JavaScript SDK docs.
Allowed entity types: {", ".join(ENTITY_TYPES)}.
Allowed relations (use ONLY these):
{chr(10).join(f"- {r}: {d}" for r, d in RELATIONS.items())}
Reply with a JSON array and nothing else. Each item:
{{"head": "...", "head_type": "...", "relation": "...", "tail": "...", "tail_type": "...",
  "evidence": "<verbatim quote from the page, at most 25 words>"}}
Rules: at most 12 triples, most important first. Use canonical names: API calls as written in the
docs without parentheses (chart.layout, GraphNexus.mode), options by name (selfLinks), features by
their page name (map mode, 3D view, PDF export). Skip anything not stated on the page."""


# -------------------------------------------------------------------- helpers
def canon(name: str) -> str:
    """Normalise an entity name to a node id: 'Chart.layout()' -> 'chart.layout'."""
    name = re.sub(r"[`'\"]", "", name).strip()
    name = re.sub(r"\(.*?\)$", "", name).strip()
    return re.sub(r"\s+", " ", name).lower()


def evidence_ok(evidence: str, page_text: str, min_overlap: float = 0.7) -> bool:
    """True if the quote really comes from the page: exact substring (whitespace/case-insensitive)
    or at least `min_overlap` of its words appear in the page."""
    norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
    ev, page = norm(evidence), norm(page_text)
    if len(ev) < 8:
        return False
    if ev in page:
        return True
    words = re.findall(r"[a-z0-9.]+", ev)
    page_words = set(re.findall(r"[a-z0-9.]+", page))
    return bool(words) and sum(w in page_words for w in words) / len(words) >= min_overlap


# ------------------------------------------------------------------ (a) layer
def deterministic_layer(g: nx.MultiDiGraph, pages: list[dict]) -> None:
    """Add Page, Section, Symbol and Object nodes and the five deterministic edge types.

    Node ids: "page:<slug>", "section:<name>", "sym:<Chart.load>", "obj:<Chart>".
    Node attributes: type (Page/Section/Symbol/Object), label; pages also get title and section.
    Edge attributes: relation, layer="deterministic", source=<page slug or "api">.
    Only add NEXT / LINKS_TO edges to pages that exist in `pages`.
    """

    known_slugs = {page["slug"] for page in pages}

    for page in pages:
        slug = page["slug"]
        section = page["section"]

        page_id = f"page:{slug}"
        section_id = f"section:{section}"

        g.add_node(
            page_id,
            type="Page",
            label=page["title"],
            title=page["title"],
            section=section
        )

        g.add_node(
            section_id,
            type="Section",
            label=section
        )

        g.add_edge(
            page_id,
            section_id,
            relation="IN_SECTION",
            layer="deterministic",
            source=slug
        )

        next_slug = page.get("next")

        if next_slug in known_slugs:
            g.add_edge(
                page_id,
                f"page:{next_slug}",
                relation="NEXT",
                layer="deterministic",
                source=slug
            )

        for link in page.get("links", []):
            if link in known_slugs:
                g.add_edge(
                    page_id,
                    f"page:{link}",
                    relation="LINKS_TO",
                    layer="deterministic",
                    source=slug
                )


        for symbol in page.get("symbols", []):
            symbol_name = symbol
            symbol_id = f"sym:{symbol_name}"

            g.add_node(
                symbol_id,
                type="Symbol",
                label=symbol_name
            )

            g.add_edge(
                page_id,
                symbol_id,
                relation="MENTIONS",
                layer="deterministic",
                source=slug
            )

            if "." in symbol_name:
                object_name = symbol_name.split(".", 1)[0]
                object_id = f"obj:{object_name}"

                g.add_node(
                    object_id,
                    type="Object",
                    label=object_name
                )

                if not g.has_edge(
                    symbol_id,
                    object_id,
                    key="MEMBER_OF"
                ):
                    g.add_edge(
                        symbol_id,
                        object_id,
                        key="MEMBER_OF",
                        relation="MEMBER_OF",
                        layer="deterministic",
                        source="api"
                    )


# ------------------------------------------------------------------ (b) layer
def extract_triples(page: dict) -> list[dict]:
    prompt = (
        f"Title: {page['title']}\n"
        f"Slug: {page['slug']}\n\n"
        f"{page['markdown']}"
    )

    text = llm.chat(
        prompt=prompt,
        system=EXTRACT_SYSTEM,
        tier="strong"
    )

    candidates = llm.parse_json(text, default=[])

    stats = {
        "slug": page["slug"],
        "total_candidates": 0,
        "rejected_ontology": 0,
        "rejected_evidence": 0,
        "kept": 0,
        "discarded_limit": 0,
        "invalid_response": not isinstance(candidates, list)
    }

    if not isinstance(candidates, list):
        candidates = []

    stats["total_candidates"] = len(candidates)

    triples = []

    required_fields = (
        "head",
        "head_type",
        "relation",
        "tail",
        "tail_type",
        "evidence"
    )

    for item in candidates:
        if not isinstance(item, dict):
            stats["rejected_ontology"] += 1
            continue

        if not all(
            isinstance(item.get(field), str)
            for field in required_fields
        ):
            stats["rejected_ontology"] += 1
            continue

        triple = {
            field: item[field].strip()
            for field in required_fields
        }

        if (
            not triple["head"]
            or not triple["tail"]
            or triple["relation"] not in RELATIONS
        ):
            stats["rejected_ontology"] += 1
            continue

        if triple["head_type"] not in ENTITY_TYPES:
            triple["head_type"] = "Feature"

        if triple["tail_type"] not in ENTITY_TYPES:
            triple["tail_type"] = "Feature"

        if not evidence_ok(
            triple["evidence"],
            page["markdown"]
        ):
            stats["rejected_evidence"] += 1
            continue

        if len(triples) >= 12:
            stats["discarded_limit"] += 1
            continue

        triple["source"] = page["slug"]
        triples.append(triple)

    stats["kept"] = len(triples)

    # Offline stub tests must not contaminate real experiment statistics.
    if os.getenv("LLM_PROVIDER", config.LLM_PROVIDER).lower() == "stub":
        return triples

    with STATS_LOCK:
        TRIPLE_STATS_FILE.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with TRIPLE_STATS_FILE.open(
            "a",
            encoding="utf-8"
        ) as f:
            f.write(
                json.dumps(stats, ensure_ascii=False) + "\n"
            )

    return triples

def llm_layer(g: nx.MultiDiGraph, pages: list[dict]) -> list[dict]:
    cached: dict[str, list] = {}
    if TRIPLE_FILE.exists():
        for line in TRIPLE_FILE.read_text().splitlines():
            row = json.loads(line)
            cached.setdefault(row["source"], []).append(row)
        done = set(json.loads((config.OUT / "triples_done.json").read_text())) \
            if (config.OUT / "triples_done.json").exists() else set(cached)
    else:
        done = set()
    todo = [p for p in pages if p["slug"] not in done]
    if todo:
        print(f"  extracting triples from {len(todo)} pages with {config.WORKERS} workers ...")
        with TRIPLE_FILE.open("a") as f:
            for page, triples in zip(todo, llm.imap(extract_triples, todo)):
                cached[page["slug"]] = triples
                done.add(page["slug"])
                for t in triples:
                    f.write(json.dumps(t, ensure_ascii=False) + "\n")
        (config.OUT / "triples_done.json").write_text(json.dumps(sorted(done)))
    symbols = {canon(d["label"]): n for n, d in g.nodes(data=True) if d.get("type") == "Symbol"}
    triples = [t for p in pages for t in cached.get(p["slug"], [])]
    for t in triples:
        ids = []
        for name, typ in ((t["head"], t["head_type"]), (t["tail"], t["tail_type"])):
            key = canon(name)
            node = symbols.get(key) or f"ent:{key}"     # reuse the API symbol node when names match
            if node not in g:
                g.add_node(node, type=typ, label=name)
            ids.append(node)
        g.add_edge(ids[0], ids[1], relation=t["relation"], layer="llm", source=t["source"], evidence=t["evidence"])
    return triples


# ------------------------------------------------------------------ (c) layer
def derived_layer(g: nx.MultiDiGraph, min_shared: int = 2) -> None:
    """Add computed edges:
      * Entity -MENTIONED_IN-> Page for every llm-layer edge (both endpoints -> page:<source>),
        once per (entity, page) pair.
      * Page -RELATED-> Page (both directions) when two pages share >= min_shared Symbol/Entity
        neighbours; attribute weight = number shared.
    Use layer="derived".
    """
    mentioned_pairs = set()

    for u, v, data in list(g.edges(data=True)):
        if data.get("layer") != "llm":
            continue

        source = data.get("source")

        if not source:
            continue

        page_id = f"page:{source}"

        if page_id not in g:
            continue

        mentioned_pairs.add((u, page_id))
        mentioned_pairs.add((v, page_id))

    for entity_id, page_id in sorted(mentioned_pairs):
        g.add_edge(
            entity_id,
            page_id,
            key="MENTIONED_IN",
            relation="MENTIONED_IN",
            layer="derived",
            source=page_id.removeprefix("page:")
        )

    page_entities = defaultdict(set)

    pages = sorted(
        node for node, data in g.nodes(data=True)
        if data.get("type") == "Page"
    )

    for page_id in pages:
        for _, target, data in g.out_edges(page_id, data=True):
            if data.get("relation") == "MENTIONS":
                page_entities[page_id].add(target)

        for source, _, data in g.in_edges(page_id, data=True):
            if data.get("relation") == "MENTIONED_IN":
                page_entities[page_id].add(source)

    for i, page_a in enumerate(pages):
        for page_b in pages[i + 1:]:
            shared = page_entities[page_a] & page_entities[page_b]
            weight = len(shared)

            if weight >= min_shared:
                g.add_edge(
                    page_a,
                    page_b,
                    key="RELATED",
                    relation="RELATED",
                    layer="derived",
                    source="derived",
                    weight=weight
                )

                g.add_edge(
                    page_b,
                    page_a,
                    key="RELATED",
                    relation="RELATED",
                    layer="derived",
                    source="derived",
                    weight=weight
                )


# --------------------------------------------------------- stretch: similar layer
def similar_layer(g: nx.MultiDiGraph, min_jaccard: float = 0.5, min_pages: int = 3) -> int:
    """Stretch goal (not graded by tests): Entity -SIMILAR_TO-> Entity, both directions.

    Two Symbol/Entity nodes of the SAME type are similar when they appear on overlapping sets of
    pages: Jaccard(pages(a), pages(b)) >= min_jaccard, and each appears on >= min_pages pages.
    pages(x) = sources of MENTIONS edges into x  ∪  targets of MENTIONED_IN edges out of x.
    Edge attributes: relation="SIMILAR_TO", layer="similar", weight=round(jaccard, 2), source="similar".
    Returns the number of similar pairs (each pair adds two edges).
    Only runs with `python -m kb.graph_build --similar`, so the default graph stays unchanged.
    """
    # Part 5 — TODO: (stretch) Jaccard of the page sets of same-type concepts
    raise NotImplementedError("TODO(Part 5): (stretch) Jaccard of the page sets of same-type concepts")


# ------------------------------------------------------------------- build
def build(use_llm: bool = True, limit: int | None = None,
          similar: bool = False) -> tuple[nx.MultiDiGraph, dict]:
    pages = load_pages()[:limit] if limit else load_pages()
    g = nx.MultiDiGraph()
    llm.reset_usage()
    deterministic_layer(g, pages)
    if use_llm:
        llm_layer(g, pages)
    derived_layer(g)
    if similar:
        similar_layer(g)
    u = llm.reset_usage()
    save(g)
    stats = {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
             "node_types": dict(Counter(d.get("type") for _, d in g.nodes(data=True)).most_common()),
             "relations": dict(Counter(d["relation"] for *_, d in g.edges(data=True)).most_common()),
             "calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "llm_seconds": round(u.seconds, 1), "cost_usd": round(u.cost_usd(), 4)}
    if use_llm and not limit:
        from .compile_wiki import _save_index_cost
        if not u.calls:                     # every triple came from out/triples.jsonl: keep the cost that
            prev = _load_index_costs().get("graph", {})          # was paid when they were extracted
            stats.update({k: prev[k] for k in ("calls", "input_tokens", "output_tokens", "llm_seconds", "cost_usd")
                          if k in prev})
        _save_index_cost("graph", stats)
    if limit:
        print(f"  WARNING: out/graph.json now holds only {len(pages)} pages (smoke test, cost not recorded). "
              "Run `python -m kb.graph_build` without --limit before graph_rag or the benchmark.")
    return g, stats


def _load_index_costs() -> dict:
    path = config.OUT / "index_costs.json"
    return json.loads(path.read_text()) if path.exists() else {}


# node-link JSON names the edge endpoints "source"/"target" by default, which would overwrite the
# edge attribute source=<page slug> on save and drop it on load. Store the endpoints under other keys.
_ENDPOINTS = {"source": "from", "target": "to"}


def save(g: nx.MultiDiGraph) -> None:
    data = nx.node_link_data(g, edges="edges", **_ENDPOINTS)
    (config.OUT / "graph.json").write_text(json.dumps(data, ensure_ascii=False))
    flat = nx.MultiDiGraph()
    for n, d in g.nodes(data=True):
        flat.add_node(n, **{k: str(v) for k, v in d.items()})
    for u, v, d in g.edges(data=True):
        flat.add_edge(u, v, **{k: str(v_) for k, v_ in d.items()})
    nx.write_graphml(flat, config.OUT / "graph.graphml")


def load() -> nx.MultiDiGraph:
    path = config.OUT / "graph.json"
    if not path.exists():
        raise SystemExit("out/graph.json missing: run `python -m kb.graph_build` first")
    data = json.loads(path.read_text())
    if data["edges"] and "from" not in data["edges"][0]:
        raise SystemExit("out/graph.json uses the old format, which lost each edge's source page: rerun "
                         "`python -m kb.graph_build` (extracted triples are cached, so no new LLM calls)")
    return nx.node_link_graph(data, directed=True, multigraph=True, edges="edges", **_ENDPOINTS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="deterministic + derived layers only")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--similar", action="store_true", help="stretch: add SIMILAR_TO edges")
    args = ap.parse_args()
    _, stats = build(use_llm=not args.no_llm, limit=args.limit, similar=args.similar)
    print(json.dumps(stats, indent=2))
