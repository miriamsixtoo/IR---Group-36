#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=12:00:00
#SBATCH --output=script_logging/slurm_step1_2b_%A.out

export SCRATCH_USER=/vol/csedu-nobackup/course/I00041_informationretrieval/users/$USER
export HF_HOME=$SCRATCH_USER/.cache/huggingface
export TMPDIR=$SCRATCH_USER/.cache/tmp
export OPENAI_API_KEY="sk-dummy-key-to-bypass-pyserini-import"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTORCH_ALLOC_CONF=expandable_segments:True

cd "$SCRATCH_USER/total-recall-qa" || exit 1
mkdir -p script_logging

./.venv/bin/python -u -c '
import sys, runpy, torch, transformers
import torch.nn.functional as F
from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP

orig_mlp_forward = Qwen2MLP.forward
def chunked_mlp_forward(self, x):
    if x.dim() == 3 and x.size(1) > 2048:
        return torch.cat(
            [orig_mlp_forward(self, x[:, i : i + 2048, :]) for i in range(0, x.size(1), 2048)],
            dim=1,
        )
    return orig_mlp_forward(self, x)

Qwen2MLP.forward = chunked_mlp_forward

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(True)

orig_sdpa = F.scaled_dot_product_attention
def safe_sdpa(query, key, value, *args, **kwargs):
    torch.backends.cuda.enable_math_sdp(query.dtype == torch.float32)
    return orig_sdpa(query, key, value, *args, **kwargs)

F.scaled_dot_product_attention = safe_sdpa

print("Patched SDPA (expand GQA heads + dtype-aware backend) and Qwen2MLP (2048-token chunks)", flush=True)

orig = transformers.AutoModelForCausalLM.from_pretrained

def sharded(*args, **kwargs):
    kwargs["device_map"] = "auto"
    kwargs["torch_dtype"] = torch.float16
    kwargs["low_cpu_mem_usage"] = True
    kwargs["max_memory"] = {0: "7.5GiB", 1: "8.5GiB", "cpu": "24GiB"}

    model = orig(*args, **kwargs)
    print("Model device map:", model.hf_device_map, flush=True)
    model.to = lambda *a, **kw: model
    return model

transformers.AutoModelForCausalLM.from_pretrained = sharded

sys.argv = [
    "c5_task_evaluation/run_evalution.py",
    "--pipeline", "generation",
    "--dataset", "wikidata",
    "--subset", "test",
    "--retriever", "contriever",
    "--index_dir", "corpus_datasets/corpus",
    "--model", "Qwen/Qwen2.5-7B-Instruct",
    "--generation_method", "deep_research",
    "--deep_research_model", "search_o1",
    "--retrieval_topk", "3",
    "--devices", "0",
    "--run", "phase1_repro",
]

runpy.run_path(sys.argv[0], run_name="__main__")
'
