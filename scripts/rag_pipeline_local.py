import os
import json
import numpy as np
import faiss
from tqdm import tqdm
from ollama import Client

# ======================================================
#                PATH HANDLING (IMPORTANT)
# ======================================================

# Directory where THIS file is located → /scripts
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# Project root → one folder above /scripts
ROOT_DIR = os.path.dirname(CURRENT_DIR)

# Absolute paths
CHUNKS_PATH = os.path.join(ROOT_DIR, "processed", "chunks.json")
INDEX_PATH = os.path.join(ROOT_DIR, "processed", "seceon_index.faiss")

# ======================================================
#                OLLAMA CONFIG
# ======================================================

OLLAMA_HOST = "http://localhost:11434"

EMBED_MODEL = "nomic-embed-text"
     # Local embedding model
LLM_MODEL = "qwen2.5:0.5b"             # Local LLM

client = Client(host=OLLAMA_HOST)

# ======================================================
#            LOAD CHUNKS FROM JSON
# ======================================================

print(f"Loading chunks from: {CHUNKS_PATH}")

with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    chunks = json.load(f)

texts = [c["text"] for c in chunks]

print(f"Loaded {len(texts)} chunks.\n")

# ======================================================
#           EMBEDDING FUNCTION (OLLAMA)
# ======================================================

def get_embedding(text):
    try:
        res = client.embeddings(
            model=EMBED_MODEL,
            prompt=text[:1000]  # safety trim
        )
        return np.array(res["embedding"], dtype=np.float32)
    except Exception as e:
        print("❌ Embedding Error:", e)
        return np.zeros(768, dtype=np.float32)

# ======================================================
#                BUILD FAISS INDEX
# ======================================================

print("⚡ Generating embeddings...")

embeddings = np.array(
    [get_embedding(t) for t in tqdm(texts)],
    dtype=np.float32
)

dim = embeddings.shape[1]

index = faiss.IndexFlatL2(dim)
index.add(embeddings)

faiss.write_index(index, INDEX_PATH)

print(f"\n✅ FAISS index saved at: {INDEX_PATH}\n")

# ======================================================
#                QUERY FUNCTION
# ======================================================

def ask_seceon(query, top_k=3):
    # 1️⃣ Embed query
    q_embed = get_embedding(query).reshape(1, -1)

    # 2️⃣ Search FAISS
    distances, indices = index.search(q_embed, top_k)

    retrieved_chunks = [texts[i] for i in indices[0]]

    # 3️⃣ Prepare prompt
    context = "\n\n".join(retrieved_chunks)

    final_prompt = f"""
You are a Seceon AI assistant. Use ONLY the context below to answer concisely.

CONTEXT:
{context}

QUESTION: {query}

ANSWER:
"""

    # 4️⃣ Call local LLM
    response = client.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": final_prompt}]
    )

    print("\n🤖 Answer:\n")
    print(response["message"]["content"])
    print("\n" + "-"*50 + "\n")

# ======================================================
#                CHAT LOOP
# ======================================================

if __name__ == "__main__":
    print("Ask about Seceon products (type 'exit' to quit):")

    while True:
        q = input("\nYou: ")
        if q.lower() == "exit":
            break
        ask_seceon(q)
