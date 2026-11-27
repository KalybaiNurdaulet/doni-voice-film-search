"""Downloads the large checkpoints that are not stored in git (Hugging Face Hub: Nurik2005/doni-models).

Run from the project root: python src/fetch_checkpoints.py
- model_50000.nemo                         ASR (NeMo FastConformer-TDT, kk + ru)
- models/xlmr-sentiment/model.safetensors  sentiment (XLM-R base, fine-tuned)
- models/search_v3_gpu/app_lex.npz         BM25 matrix of the search index
"""
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
REPO = "Nurik2005/doni-models"
FILES = {
    "model_50000.nemo": ROOT,
    "xlmr-sentiment/model.safetensors": ROOT / "models",
    "search_v3_gpu/app_lex.npz": ROOT / "models",
}

for name, base in FILES.items():
    path = hf_hub_download(REPO, name, local_dir=base)
    print("ok:", path)
