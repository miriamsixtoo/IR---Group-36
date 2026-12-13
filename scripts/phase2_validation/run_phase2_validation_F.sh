#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=12:00:00
#SBATCH --output=script_logging/phase2_validation_F_%j.out

set -e

# Course storage and cache directories
export SCRATCH_USER=/vol/csedu-nobackup/course/I00041_informationretrieval/users/$USER

export HF_HOME="$SCRATCH_USER/.cache/huggingface"
export TMPDIR="$SCRATCH_USER/.cache/tmp"
export UV_CACHE_DIR="$SCRATCH_USER/.cache/uv"
export PIP_CACHE_DIR="$SCRATCH_USER/.cache/pip"

export OPENAI_API_KEY=unused
export PYTORCH_ALLOC_CONF=expandable_segments:True

cd "$SCRATCH_USER/total-recall-qa" || exit 1

mkdir -p "$HF_HOME" "$TMPDIR" "$UV_CACHE_DIR" "$PIP_CACHE_DIR"

./conda-env/bin/python -u -c '
import sys
import runpy
import torch
import transformers
import torch.nn.functional as F

from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP

# Reduce GPU memory usage for long sequences
orig_mlp_forward = Qwen2MLP.forward

def chunked_mlp_forward(self, x):
    if x.dim() == 3 and x.size(1) > 2048:
        return torch.cat(
            [orig_mlp_forward(self, x[:, i:i+2048, :])
             for i in range(0, x.size(1), 2048)],
            dim=1,
        )
    return orig_mlp_forward(self, x)

Qwen2MLP.forward = chunked_mlp_forward

# Allow float32 attention for Contriever
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(True)

original_sdpa = F.scaled_dot_product_attention

def safe_sdpa(query, key, value, *args, **kwargs):
    torch.backends.cuda.enable_math_sdp(query.dtype == torch.float32)
    return original_sdpa(query, key, value, *args, **kwargs)

F.scaled_dot_product_attention = safe_sdpa

# Load Qwen with Hugging Face
original_load = transformers.AutoModelForCausalLM.from_pretrained

def load_qwen(*args, **kwargs):
    kwargs["device_map"] = "auto"
    kwargs["dtype"] = torch.float16
    kwargs.pop("torch_dtype", None)
    kwargs["low_cpu_mem_usage"] = True
    kwargs["max_memory"] = {
        0: "7.5GiB",
        1: "8.5GiB",
        "cpu": "24GiB"
    }

    model = original_load(*args, **kwargs)

    print("Model device map:", model.hf_device_map, flush=True)

    # Compatibility with the Total Recall QA model wrapper
    model.to = lambda *a, **kw: model

    return model

transformers.AutoModelForCausalLM.from_pretrained = load_qwen

# Search-O1 evaluation
sys.argv = [
    "c5_task_evaluation/run_evalution.py",
    "--pipeline", "generation",
    "--dataset", "qald10_quest",
    "--subset", "test",
    "--retriever", "contriever",
    "--index_dir", "indices/wiki_partial/contriever_partial",
    "--corpus_path",
    "/vol/csedu-nobackup/course/I00041_informationretrieval/shared/trqa/data/shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl",
    "--dataset_file",
    "dataset/TRQA/wiki2/validation/queries_wiki2_val.jsonl",
    "--qrel_file",
    "dataset/TRQA/wiki2/validation/trec_qrels_wiki2_val.txt",
    "--model", "Qwen/Qwen2.5-7B-Instruct",
    "--generation_method", "deep_research",
    "--deep_research_model", "search_o1_novelty",
    "--retrieval_topk", "3",
    "--devices", "0",
    "--novelty_threshold", "0.5",
    "--consecutive_low_novelty", "2",
    "--query_diversification_mode", "F",
    "--query_similarity_threshold", "0.7",
    "--run", "phase2_validation_F",
]

runpy.run_path(sys.argv[0], run_name="__main__")
'
