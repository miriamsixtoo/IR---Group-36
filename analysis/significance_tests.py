import json
import csv
from pathlib import Path

import numpy as np

# Statistical test configuration
N_PERMUTATIONS = 50000
ALPHA = 0.05
SEED = 42

BASELINE = Path("phase1_search_o1_per_query.jsonl")

STRATEGIES = {
    "D": Path("phase2_test_D_entity_recall_per_query.jsonl"),
    "E": Path("phase2_test_E_entity_recall_per_query.jsonl"),
    "F": Path("phase2_test_F_entity_recall_per_query.jsonl"),
}


def load_scores(path):
    scores = {}

    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            row = json.loads(line)
            qid = row["qid"]

            if qid in scores:
                raise ValueError(f"Duplicate QID: {qid}")

            if "entity_recall" not in row:
                # Missing ER is zero only when no documents
                # were retrieved, as previously verified.
                steps = row.get("reasoning_path", [])

                if any(step.get("docs") for step in steps):
                    raise ValueError(
                        f"Missing ER with documents: {qid}"
                    )

            scores[qid] = float(
                row.get("entity_recall", 0.0)
            )

    return scores


def paired_permutation_test(differences, rng):
    # Test the absolute difference in mean Entity Recall
    observed = abs(np.mean(differences))

    extreme = 0
    processed = 0

    while processed < N_PERMUTATIONS:
        batch = min(
            256, N_PERMUTATIONS - processed
        )

        # Randomly swap system labels within each question
        signs = rng.choice(
            [-1.0, 1.0],
            size=(batch, len(differences))
        )

        permuted = np.abs(
            np.mean(signs * differences, axis=1)
        )

        extreme += np.count_nonzero(
            permuted >= observed - 1e-12
        )

        processed += batch

    # Monte Carlo p-value
    return (extreme + 1) / (N_PERMUTATIONS + 1)


# Load baseline results
baseline = load_scores(BASELINE)

assert len(baseline) == 1258
qids = sorted(baseline)

results = []
rng = np.random.default_rng(SEED)

# Three paired comparisons
for name, path in STRATEGIES.items():
    strategy = load_scores(path)

    assert len(strategy) == 1258
    assert set(strategy) == set(baseline)

    a = np.array([
        baseline[qid] for qid in qids
    ])

    b = np.array([
        strategy[qid] for qid in qids
    ])

    differences = b - a

    p_value = paired_permutation_test(
        differences, rng
    )

    results.append({
        "method": name,
        "baseline_er": float(a.mean() * 100),
        "strategy_er": float(b.mean() * 100),
        "delta_pp": float(differences.mean() * 100),
        "p_raw": float(p_value)
    })


# Holm correction (three comparisons)
order = sorted(
    range(len(results)),
    key=lambda i: results[i]["p_raw"]
)

running_max = 0.0
m = len(results)

for rank, index in enumerate(order):
    adjusted = (
        (m - rank) * results[index]["p_raw"]
    )

    running_max = max(running_max, adjusted)

    results[index]["p_holm"] = min(
        1.0, running_max
    )

    results[index]["significant"] = (
        results[index]["p_holm"] < ALPHA
    )


# Print results
print("\nPAIRED PERMUTATION TEST")
print(f"Questions: {len(qids)}")
print(f"Permutations: {N_PERMUTATIONS}")
print("Alternative: two-sided")
print("Multiple testing correction: Holm")
print(f"Alpha: {ALPHA}\n")

for r in results:
    print(
        f"Baseline vs {r['method']}: "
        f"Delta={r['delta_pp']:+.3f} pp | "
        f"p={r['p_raw']:.6f} | "
        f"p_holm={r['p_holm']:.6f} | "
        f"Significant={r['significant']}"
    )


# Save results for report and GitHub
output = Path("phase2_significance_results.csv")

with output.open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(results[0].keys())
    )
    writer.writeheader()
    writer.writerows(results)

print(f"\nResults saved to: {output}")
