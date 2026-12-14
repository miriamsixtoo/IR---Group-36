import csv
import json

import numpy as np

N_PERMUTATIONS = 50000
ALPHA = 0.05
SEED = 42

PATHS = {
    "Baseline": "phase1_search_o1_per_query.jsonl",
    "D": (
        "run_output/phase2_test_D/qald10_quest_test/"
        "generation_deep_research_search_o1_novelty/"
        "evaluation_results_per_query_metrics.jsonl"
    ),
    "E": (
        "run_output/phase2_test_E/qald10_quest_test/"
        "generation_deep_research_search_o1_novelty/"
        "evaluation_results_per_query_metrics.jsonl"
    ),
    "F": (
        "run_output/phase2_test_F/qald10_quest_test/"
        "generation_deep_research_search_o1_novelty/"
        "evaluation_results_per_query_metrics.jsonl"
    ),
}


def load_search_counts(path):
    counts = {}

    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            row = json.loads(line)
            qid = row["qid"]

            if qid in counts:
                raise ValueError(f"Duplicate QID: {qid}")

            counts[qid] = sum(
                1
                for step in row.get("reasoning_path", [])
                if step.get("search_query")
            )

    return counts


def paired_permutation_test(differences, rng):
    """Two-sided Monte Carlo paired sign-flip permutation test."""
    differences = np.asarray(differences, dtype=np.float64)
    observed = abs(differences.mean())
    extreme = 0

    batch_size = 256
    remaining = N_PERMUTATIONS

    while remaining > 0:
        n = min(batch_size, remaining)

        signs = rng.choice(
            np.array([-1.0, 1.0]),
            size=(n, len(differences))
        )

        permuted_means = np.abs(
            (signs * differences).mean(axis=1)
        )

        extreme += np.count_nonzero(
            permuted_means >= observed - 1e-12
        )
        remaining -= n

    return (extreme + 1) / (N_PERMUTATIONS + 1)


def holm_adjust(p_values):
    """Holm step-down adjusted p-values."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = [0.0] * m

    running_max = 0.0

    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * p_values[index])
        running_max = max(running_max, value)
        adjusted[index] = running_max

    return adjusted


data = {
    name: load_search_counts(path)
    for name, path in PATHS.items()
}

qids = sorted(data["Baseline"])

if len(qids) != 1258:
    raise ValueError(f"Expected 1258 questions, found {len(qids)}")

for name, counts in data.items():
    if set(counts) != set(qids):
        raise ValueError(f"QID mismatch for {name}")

baseline = np.array(
    [data["Baseline"][qid] for qid in qids],
    dtype=np.float64
)

results = []
rng = np.random.default_rng(SEED)

for name in ("D", "E", "F"):
    strategy = np.array(
        [data[name][qid] for qid in qids],
        dtype=np.float64
    )

    differences = strategy - baseline
    p_value = paired_permutation_test(differences, rng)

    results.append({
        "method": name,
        "baseline_avg_searches": baseline.mean(),
        "strategy_avg_searches": strategy.mean(),
        "delta_searches": differences.mean(),
        "p_value": p_value,
    })

adjusted = holm_adjust([r["p_value"] for r in results])

print("\nPAIRED PERMUTATION TEST — RETRIEVAL EFFICIENCY")
print(f"Questions: {len(qids)}")
print(f"Permutations: {N_PERMUTATIONS}")
print("Alternative: two-sided")
print("Multiple testing correction: Holm")
print(f"Alpha: {ALPHA}\n")

for result, p_adjusted in zip(results, adjusted):
    result["p_holm"] = p_adjusted
    result["significant"] = p_adjusted < ALPHA

    print(
        f"Baseline vs {result['method']}: "
        f"Delta={result['delta_searches']:+.4f} searches/question "
        f"| p={result['p_value']:.6f} "
        f"| p_holm={p_adjusted:.6f} "
        f"| Significant={result['significant']}"
    )

output = "phase2_efficiency_significance_results.csv"

with open(output, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(results[0].keys())
    )
    writer.writeheader()
    writer.writerows(results)

print(f"\nResults saved to: {output}")
