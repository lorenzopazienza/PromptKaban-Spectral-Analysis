from sentence_transformers import SentenceTransformer
import numpy as np
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
while not (ROOT / "data").exists() and not (ROOT / "pyproject.toml").exists() and ROOT.parent != ROOT:
    ROOT = ROOT.parent

if not (ROOT / "data").exists():
    ROOT = Path(__file__).resolve().parent.parent 

DATA_DIR          = ROOT / "data"
DATASET_JSON_PATH = DATA_DIR / "dataset.json"

DATA_RAW_DIR      = DATA_DIR / "data_raw"
CORPUS_EMBS_DIR   = DATA_RAW_DIR / "corpus_embs"

CORPUS_EMBS_DIR.mkdir(parents=True, exist_ok=True)


data_path = DATASET_JSON_PATH
output_path = CORPUS_EMBS_DIR / "embeddings_04.npy"

def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)
    
def extract_nl(element):
    return f"{element['title']}\n{element['content']}"

def main():
    
    print("Loading dataset...")
    corpus = load_json(data_path)
    
    print(f"Extracting text from {len(corpus)} items...")
    sentences = [extract_nl(item) for item in corpus]

    
    print("Loading model...")
    model = SentenceTransformer(
        'perplexity-ai/pplx-embed-v1-0.6b',  
        trust_remote_code=True,
        device='mps' 
    )


    print("Generating embeddings...")
    embeddings = model.encode(
        sentences, 
        batch_size=128,           
        show_progress_bar=True,   
        convert_to_numpy=True
    )
    
    print(f"Saving embeddings of shape {embeddings.shape} to disk...")
    embs_np = embeddings.astype(np.float64)
    np.save(output_path, embs_np)
    
    print(f"Done! Saved to {output_path}")

if __name__ == '__main__':
    main()