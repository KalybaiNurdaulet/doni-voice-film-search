"""Downloads the large checkpoints we trained that are not stored in git (Hugging Face Hub: Nurik2005/doni-models).

Run from the project root: python src/fetch_checkpoints.py
- models/xlmr-sentiment/model.safetensors  sentiment (XLM-R base, fine-tuned)
- models/search_v3_gpu/app_lex.npz         BM25 matrix of the search index
The ASR checkpoint model_50000.nemo was trained by fellow students and is not redistributed here (see README).
"""
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
REPO = "Nurik2005/doni-models"
FILES = {
    "xlmr-sentiment/model.safetensors": ROOT / "models",
    "search_v3_gpu/app_lex.npz": ROOT / "models",
}

for name, base in FILES.items():
    path = hf_hub_download(REPO, name, local_dir=base)
    print("ok:", path)
