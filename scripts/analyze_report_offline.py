"""Analyze saved evidence using only the standard library; never calls an API."""
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def paired_bootstrap(differences, seed=17, repetitions=1000):
    rng = random.Random(seed)
    n = len(differences)
    if not n:
        return None
    samples = sorted(sum(rng.choice(differences) for _ in range(n)) / n
                     for _ in range(repetitions))

    def quantile(p):
        position = (len(samples) - 1) * p
        low = math.floor(position)
        high = math.ceil(position)
        return samples[low] + (samples[high] - samples[low]) * (position - low)

    return {"n_pairs": n, "mean_difference": sum(differences) / n,
            "ci95": [quantile(0.025), quantile(0.975)],
            "seed": seed, "repetitions": repetitions}


def main():
    evidence = json.loads((ROOT / "REPORT_EVIDENCE.json").read_text(encoding="utf-8"))
    chunking = evidence["chunking"]
    fixed = {r["id"]: r["recall"] for r in chunking["fixed"]}
    heading = {r["id"]: r["recall"] for r in chunking["heading"]}
    ids = sorted(i for i in fixed.keys() & heading.keys()
                 if fixed[i] is not None and heading[i] is not None)
    costs = evidence["historical_index_costs"]
    wiki_cost = costs["wiki"]["cost_usd"]
    result = {
        "mode": "offline; no API calls",
        "retrieval_recall_bootstrap_heading_minus_fixed": paired_bootstrap(
            [heading[i] - fixed[i] for i in ids]),
        "wiki_break_even_sensitivity": {
            "index_cost_usd": wiki_cost,
            "status": "Hypothetical query savings, not measured break-even",
            "rows": [{"assumed_saving_usd_per_question": saving,
                      "break_even_questions": math.ceil(wiki_cost / saving)}
                     for saving in (0.0001, 0.0005, 0.001, 0.005, 0.01)]},
        "graph_break_even": {"status": "Unavailable: full index and query costs missing"},
    }
    latest = {}
    path = ROOT / "out" / "bench_results.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            latest[row["system"], row["id"]] = row
    valid = {key: row for key, row in latest.items()
             if not row.get("error") and row.get("answer", "").strip()
             and row.get("score") in (0, 0.5, 1)}
    result["saved_valid_benchmark_rows"] = len(valid)
    result["accuracy_bootstrap"] = {}
    for system in ("agentic", "wiki", "graph", "hybrid"):
        common = sorted(qid for s, qid in valid if s == system and ("flat", qid) in valid)
        differences = [valid[system, qid]["score"] - valid["flat", qid]["score"]
                       for qid in common]
        result["accuracy_bootstrap"][system] = (
            paired_bootstrap(differences) if len(common) >= 2 else
            {"status": "Unavailable: fewer than two valid paired answers", "n_pairs": len(common)})
    review = []
    for qid in ("q01", "q06", "q11", "q14", "q24"):
        row = valid.get(("flat", qid))
        review.append({"id": qid, "system": "flat",
                       "status": "Needs independent review" if row else "No valid saved answer/judge score",
                       "answer": row["answer"] if row else None,
                       "judge_score": row["score"] if row else None,
                       "reviewer_score": None})
    result["judge_review"] = {"status": "Not completed; no invented reviewer scores",
                              "agreement": None, "cases": review}
    target = ROOT / "OFFLINE_ANALYSIS.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
