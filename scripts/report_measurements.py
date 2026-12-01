"""Collect reproducible report evidence without modifying the evaluation set."""
from __future__ import annotations

import json
import argparse
import math
import os
import random
import sys
import threading
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["LLM_PROVIDER"] = "openai"
settings_parser = argparse.ArgumentParser(add_help=False)
settings_parser.add_argument("--model")
settings, _ = settings_parser.parse_known_args()
if settings.model:
    os.environ.update({"MODEL_STRONG": settings.model, "MODEL_FAST": settings.model})

from kb import benchmark, config, graph_rag, llm
from kb.chunking import build_chunks
from kb.crawl import load_pages
from kb.flat_rag import generate
from kb.retriever import Retriever


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="Build graph/wiki before benchmarking")
    parser.add_argument("--model", help="Use this OpenRouter model for both generator and judge")
    args = parser.parse_args()
    if config.LLM_PROVIDER == "stub":
        raise RuntimeError("Real-model measurements cannot use stub")
    if args.build:
        from kb import graph_build, compile_wiki
        print("Building full graph", flush=True)
        print(json.dumps(graph_build.build()[1]), flush=True)
        print("Building wiki", flush=True)
        print(json.dumps(compile_wiki.build()), flush=True)
    questions = benchmark.load_questions()
    trace_file = config.OUT / "agentic_traces.jsonl"
    lock = threading.Lock()
    original_systems = benchmark._systems

    def systems():
        table = original_systems()
        agentic = table["agentic"]

        def traced(question):
            result = agentic(question)
            with lock, trace_file.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"question": question, **result}, ensure_ascii=False) + "\n")
            return result

        table["agentic"] = traced
        return table

    benchmark._systems = systems
    benchmark.run(list(systems()))
    print(benchmark.report(), flush=True)
    latest = {}
    for line in benchmark.RESULTS.read_text().splitlines():
        row = json.loads(line)
        latest[row["system"], row["id"]] = row
    counts = Counter(s for s, _ in latest)
    if any(counts[s] != len(questions) for s in systems()):
        raise RuntimeError(f"Incomplete benchmark: {counts}")

    evidence = {"provider": config.LLM_PROVIDER, "strong": config.MODEL_STRONG,
                "fast": config.MODEL_FAST, "price": config.PRICE,
                "rows": dict(counts)}
    pages = load_pages()
    evidence["sections"] = dict(Counter(p["section"] for p in pages))
    evidence["chunking"] = {}
    for strategy in ("fixed", "heading"):
        retriever = Retriever(build_chunks(strategy), use_embeddings=False)
        evidence["chunking"][strategy] = {
            "chunks": len(retriever.chunks),
            "questions": [{"id": q["id"], "gold": q["gold_pages"],
                           "pages": list(dict.fromkeys(c["slug"] for c in retriever.search(q["question"], 6))),
                           "recall": benchmark.page_recall(
                               [c["slug"] for c in retriever.search(q["question"], 6)], q["gold_pages"])}
                          for q in questions]}
    g = graph_rag.graph()
    evidence["graph"] = {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
                         "node_types": dict(Counter(d.get("type") for _, d in g.nodes(data=True))),
                         "layers": dict(Counter(d.get("layer") for _, _, d in g.edges(data=True))),
                         "relations": dict(Counter(d.get("relation") for _, _, d in g.edges(data=True)))}
    stats_path = config.OUT / "triple_stats.jsonl"
    stats = {r["slug"]: r for r in map(json.loads, stats_path.read_text().splitlines())}
    evidence["triple_stats"] = {
        name: sum(r.get(name, 0) for r in stats.values())
        for name in ("total_candidates", "rejected_ontology", "rejected_evidence", "kept", "discarded_limit")}
    q = next(q for q in questions if q["id"] == "q11")
    evidence["q11_ablation"] = {}
    original_hub = graph_rag.HUB_DEGREE
    try:
        for name, threshold in (("cutoff40", 40), ("no_cutoff", 10**9)):
            graph_rag.HUB_DEGREE = threshold
            seeds = graph_rag.seeds(q["question"], g)
            nodes, edges = graph_rag.expand(g, seeds)
            context, used = graph_rag.textualize(g, q["question"], nodes, edges)
            answer = generate(q["question"], context)
            evidence["q11_ablation"][name] = {
                "nodes": len(nodes), "edges": len(edges), "used_pages": used,
                "reached_pages": sorted(n[5:] for n in nodes if n.startswith("page:")),
                "context_tokens": llm.approx_tokens(context), "answer": answer,
                "verdict": benchmark.judge(q, answer)}
    finally:
        graph_rag.HUB_DEGREE = original_hub

    rng = random.Random(17)
    evidence["bootstrap"] = {}
    for system in ("agentic", "wiki", "graph", "hybrid"):
        differences = [latest[system, q["id"]]["score"] - latest["flat", q["id"]]["score"]
                       for q in questions]
        samples = sorted(sum(rng.choice(differences) for _ in questions) / len(questions)
                         for _ in range(1000))
        evidence["bootstrap"][system] = {
            "difference": sum(differences) / len(differences),
            "ci95": [samples[24], samples[974]], "resamples": 1000, "seed": 17}
    costs = json.loads((config.OUT / "index_costs.json").read_text())
    flat_cost = sum(latest["flat", q["id"]]["cost_usd"] for q in questions) / len(questions)
    evidence["break_even"] = {}
    for system in ("wiki", "graph"):
        cost = sum(latest[system, q["id"]]["cost_usd"] for q in questions) / len(questions)
        savings = flat_cost - cost
        evidence["break_even"][system] = {
            "index_cost": costs[system]["cost_usd"], "saving_per_question": savings,
            "questions": math.ceil(costs[system]["cost_usd"] / savings) if savings > 0 else None}
    path = config.OUT / "report_evidence.json"
    path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Evidence written to {path}", flush=True)


if __name__ == "__main__":
    main()
