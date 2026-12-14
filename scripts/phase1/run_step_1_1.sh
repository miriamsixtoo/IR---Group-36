#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=08:00:00
#SBATCH --output=script_logging/slurm_%A.out

export SCRATCH_USER=/vol/csedu-nobackup/course/I00041_informationretrieval/users/$USER
export HF_HOME=$SCRATCH_USER/.cache/huggingface
export TMPDIR=$SCRATCH_USER/.cache/tmp
export OPENAI_API_KEY="sk-dummy-key-to-bypass-pyserini-import"

cd $SCRATCH_USER/total-recall-qa || exit 1
mkdir -p script_logging

# 1. Step 1.1: Standalone Contriever Retrieval (Table 4 baseline)
./.venv/bin/python -u c5_task_evaluation/run_evalution.py \
  --pipeline retrieval \
  --dataset wikidata \
  --subset test \
  --retriever contriever \
  --index_dir corpus_datasets/corpus \
  --retrieval_eval_ks 3 10 100 1000 \
  --devices "0" \
  --run phase1_repro
 
