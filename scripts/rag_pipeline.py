import os
import json
import numpy as np
import faiss
from tqdm import tqdm
from dotenv import load_dotenv
import cohere

# -----------------------------------------------------------
# 1. Load API Key
# -----------------------------------------------------------
load_dotenv()
co = cohere.Client(os.getenv("COHERE_API_KEY"))

# -----------------------------------------------------------
# 2. Paths
# -----------------------------------------------------------
CHUNKS_PATH = "processed/chunks.json"
INDEX_PATH = "processed/seceon_index.faiss"

# -----------------------------------------------------------
# 3. Load Chunks
# -----------------------------------------------------------
with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    chunks = json.load(f)

texts = [c["text"] for c in chunks]
print(f"Loaded {len(texts)} chunks from Seceon documents.\n")

# -----------------------------------------------------------
# 4. Embedding Function (Cohere v3)
# -----------------------------------------------------------
def embed_text_document(text):
    """Embedding for stored documents (RAG DB)."""
    try:
        resp = co.embed(
            texts=[text],
            model="embed-english-v3.0",
            input_type="search_document"
        )
        return np.array(resp.embeddings[0], dtype=np.float32)
    except Exception as e:
        print("❌ Embedding Error:", e)
        return np.zeros(1024, dtype=np.float32)


def embed_query(text):
    """Embedding for live user queries."""
    try:
        resp = co.embed(
            texts=[text],
            model="embed-english-v3.0",
            input_type="search_query"
        )
        return np.array(resp.embeddings[0], dtype=np.float32)
    except Exception as e:
        print("❌ Query Embedding Error:", e)
        return np.zeros(1024, dtype=np.float32)


# -----------------------------------------------------------
# 5. Generate Embeddings for All Chunks
# -----------------------------------------------------------
print("⚡ Generating embeddings...")
embeddings = np.array([embed_text_document(t) for t in tqdm(texts)])

dim = embeddings.shape[1]

# -----------------------------------------------------------
# 6. Build FAISS Index
# -----------------------------------------------------------
index = faiss.IndexFlatL2(dim)
index.add(embeddings)

faiss.write_index(index, INDEX_PATH)
print(f"\n✅ FAISS index saved at: {INDEX_PATH}")

# -----------------------------------------------------------
# 7. Retrieval + Cohere Answering
# -----------------------------------------------------------
def ask_seceon(query, top_k=3):

    # --- embed query ---
    q_embed = embed_query(query).reshape(1, -1)

    # --- search nearest chunks ---
    distances, indices = index.search(q_embed, top_k)
    retrieved_chunks = [texts[i] for i in indices[0]]

    # --- build RAG prompt ---
    context = "\n\n".join(retrieved_chunks)

    prompt = f"""
You are Seceon AI — an expert on Seceon aiSIEM, aiXDR, and aiMSSP products.

Answer ONLY using the context provided.
If the context does not contain the answer, say:
"I don’t have information about this in the provided documents."

Context:
{context}

Question: {query}

Answer in clear, professional language:
"""

    # --- Cohere Chat Call ---
    response = co.chat(
    model="command-r-08-2024",
        message=prompt,
        max_tokens=400
    )

    print("\n🤖 Seceon AI Answer:\n")
    print(response.text.strip())
    print("\n" + "-"*80)

# -----------------------------------------------------------
# 8. Chatbot Loop
# -----------------------------------------------------------
if __name__ == "__main__":
    while True:
        user_input = input("\nAsk about Seceon products (or type 'exit'): ")

        if user_input.lower() == "exit":
            print("Exiting Seceon RAG chatbot...")
            break

        ask_seceon(user_input)
