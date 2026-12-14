# IR - Group-36
Reproduction of Total Recall QA baselines and novelty aware query diversification for Search-o1
## Authors
Youri Joosten
Míriam Sixto Sala

## 1. Project Overview
This project investigates whether novelty-aware query diversification can improve the retrieval effectiveness and efficiency of Search-o1. We first reproduce the baselines from Total Recall QA and then evaluate strategies designed to reduce repeated queries and retrieve more diverse documents.
The experiments use the TRQA-Wiki2 benchmark, Contriever as the retriever, and Qwen2.5-7B-Instruct as the language model.

## 2. Research Question
Can novelty-aware query diversification in Search-o1 improve entity recall and retrieval efficiency on TRQA-Wiki2 compared to the original Search-o1 strategy? 

## 3. Methodology
### 3.1. Phase 1: Baseline Reproduction
We reproduce three retrieval approaches:
 - Contriever: standalone dense retrieval.
 - Single-step: one retrieval step followed by answer generation using Qwen2.5-7B-Instruct.
 - Search-o1: iterative retrieval and reasoning with up to 10 search iterations.
### 3.2. Phase 2: Query Diversification Strategies
We evaluate six strategies:
- A–D: Prompt-based diversification. Detect retrieval stagnation using Document Novelty and encourage the language model to generate different queries.
- E: Direct query reformulation. Reformulate proposed queries when their Jaccard similarity to previous queries is at least 0.7.
- F: Novelty-guided reformulation. Apply the same similarity condition as E, but also require low Document Novelty in the preceding search.

Strategies A–F were evaluated on the validation set, and D, E, and F were selected for final test evaluation.
Effectiveness was evaluated using Entity Recall, Exact Match and Soft Exact Match. Retrieval efficiency was analyzed through search iterations, Document Novelty and additional reformulation tokens. Paired permutation tests were used to assess statistical significance.

## 4. Setup
Repository Structure:
- src/: modified Python implementation and evaluation code.
- scripts/phase1/: SLURM jobs for baseline reproduction.
- scripts/phase2_validation/: SLURM jobs for baseline and A-F validation.
- scripts/phase2_test/: SLURM jobs for D, E and F test evaluation.
- scripts/analysis/: Python scripts for efficiency analysis and statistical significance testing.
- results/: CSV files containing the main experimental analysis results.

The original codebases, datasets, and pretrained models are not included in this repository and must be downloaded separately.
