import os
import json
from tqdm import tqdm

PROCESSED_DIR = "processed"
OUT_PATH = "processed/chunks.json"

CHUNK_SIZE = 800     # characters per chunk
OVERLAP = 100        # overlap between chunks

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start += chunk_size - overlap
    return chunks

def main():
    all_chunks = []
    doc_id = 1

    for fname in tqdm(os.listdir(PROCESSED_DIR)):
        if not fname.endswith(".txt"):
            continue
        fpath = os.path.join(PROCESSED_DIR, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            text = f.read()
        text = text.replace("\n", " ").strip()
        chunks = chunk_text(text)
        for i, c in enumerate(chunks):
            all_chunks.append({
                "id": f"doc{doc_id}_chunk{i+1}",
                "text": c,
                "meta": {
                    "source": fname,
                    "chunk_no": i+1
                }
            })
        doc_id += 1

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    print(f"✅ Saved {len(all_chunks)} chunks to {OUT_PATH}")

if __name__ == "__main__":
    main()
