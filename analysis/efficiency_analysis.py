import json
import csv
from pathlib import Path
from statistics import mean

PATHS = {
    "Baseline": Path("phase1_search_o1_per_query.jsonl"),
    "D": Path(
        "run_output/phase2_test_D/qald10_quest_test/"
        "generation_deep_research_search_o1_novelty/"
        "evaluation_results_per_query_metrics.jsonl"
    ),
    "E": Path(
        "run_output/phase2_test_E/qald10_quest_test/"
        "generation_deep_research_search_o1_novelty/"
        "evaluation_results_per_query_metrics.jsonl"
    ),
    "F": Path(
        "run_output/phase2_test_F/qald10_quest_test/"
        "generation_deep_research_search_o1_novelty/"
        "evaluation_results_per_query_metrics.jsonl"
    ),
}


def get_search_steps(row):
    return [
        step for step in row.get("reasoning_path", [])
        if step.get("search_query")
    ]


def get_doc_ids(step):
    return set(str(pid) for pid in step.get("doc_ids", []))


def analyze_question(row):
    steps = get_search_steps(row)
    seen_docs = set()
    novelty_after_first = []

    for index, step in enumerate(steps):
        current = get_doc_ids(step)

        if current:
            novelty = len(current - seen_docs) / len(current)
            if index > 0:
                novelty_after_first.append(novelty)

        seen_docs.update(current)

    return {
        "qid": row["qid"],
        "searches": len(steps),
        "novelty_values": novelty_after_first,
        "activations": sum(
            bool(s.get("stagnation_detected", False))
            for s in steps
        ),
        "attempts": sum(
            bool(s.get("reformulation_attempted", False))
            for s in steps
        ),
        "applied": sum(
            bool(s.get("reformulation_applied", False))
            for s in steps
        ),
        "extra_input_tokens": sum(
            int(s.get("reformulation_input_tokens") or 0)
            for s in steps
        ),
        "extra_output_tokens": sum(
            int(s.get("reformulation_output_tokens") or 0)
            for s in steps
        ),
    }


results = []
all_qid_sets = []

for method, path in PATHS.items():
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    assert len(rows) == 1258
    qids = [r["qid"] for r in rows]
    assert len(set(qids)) == 1258
    all_qid_sets.append(set(qids))

    questions = [analyze_question(r) for r in rows]
    n = len(questions)

    searches = sum(q["searches"] for q in questions)
    novelty_values = [
        v for q in questions for v in q["novelty_values"]
    ]

    input_tokens = sum(q["extra_input_tokens"] for q in questions)
    output_tokens = sum(q["extra_output_tokens"] for q in questions)

    results.append({
        "method": method,
        "questions": n,
        "total_searches": searches,
        "avg_searches": searches / n,
        "avg_document_novelty": (
            mean(novelty_values) if novelty_values else None
        ),
        "novelty_observations": len(novelty_values),
        "stagnation_activations": sum(
            q["activations"] for q in questions
        ),
        "reformulation_attempts": sum(
            q["attempts"] for q in questions
        ),
        "reformulations_applied": sum(
            q["applied"] for q in questions
        ),
        "extra_input_tokens": input_tokens,
        "extra_output_tokens": output_tokens,
        "total_extra_tokens": input_tokens + output_tokens,
        "extra_tokens_per_question": (
            (input_tokens + output_tokens) / n
        ),
    })

assert all(s == all_qid_sets[0] for s in all_qid_sets)

print("\nPHASE 2 — RETRIEVAL EFFICIENCY (TEST)")
print("Questions per method: 1258\n")

for r in results:
    print(f"===== {r['method']} =====")
    print("Total searches:", r["total_searches"])
    print("Avg searches/question:", round(r["avg_searches"], 3))
    print("Avg document novelty (excluding first):",
          None if r["avg_document_novelty"] is None
          else round(r["avg_document_novelty"], 4))
    print("Novelty observations:", r["novelty_observations"])
    print("Stagnation activations:", r["stagnation_activations"])
    print("Reformulation attempts:", r["reformulation_attempts"])
    print("Reformulations applied:", r["reformulations_applied"])
    print("Extra input tokens:", r["extra_input_tokens"])
    print("Extra output tokens:", r["extra_output_tokens"])
    print("Total extra tokens:", r["total_extra_tokens"])
    print("Extra tokens/question:",
          round(r["extra_tokens_per_question"], 2))
    print()

output = Path("phase2_efficiency_results.csv")

with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    writer.writeheader()
    writer.writerows(results)

print("Saved:", output)
