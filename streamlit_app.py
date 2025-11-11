import streamlit as st
import faiss
import numpy as np
import json
from ollama import Client

# -----------------------------------
# CONFIG
# -----------------------------------
OLLAMA_LLM = "qwen2.5:0.5b"
OLLAMA_EMBED = "nomic-embed-text:latest"
CHUNKS_PATH = "processed/chunks.json"
INDEX_PATH = "processed/seceon_index.faiss"

client = Client()

# -----------------------------------
# Load Chunks
# -----------------------------------
with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    chunks = json.load(f)

texts = [c["text"] for c in chunks]

# -----------------------------------
# Load FAISS Index
# -----------------------------------
index = faiss.read_index(INDEX_PATH)

# -----------------------------------
# Embedding Function (Local)
# -----------------------------------
def embed_text(text):
    try:
        resp = client.embeddings(
            model=OLLAMA_EMBED,
            prompt=text
        )
        return np.array(resp["embedding"], dtype=np.float32)
    except Exception as e:
        st.error(f"Embedding Error: {e}")
        return np.zeros(index.d)  # matching FAISS dimension


# -----------------------------------
# RAG Answer Function
# -----------------------------------
def ask_rag(question, top_k=3):
    # 1. Embed question
    q_embed = embed_text(question).reshape(1, -1)

    # 2. Vector search
    distances, indices = index.search(q_embed, top_k)
    retrieved_chunks = [texts[i] for i in indices[0]]

    context = "\n---\n".join(retrieved_chunks)

    # 3. Build prompt
    prompt = f"""
You are Seceon AI Assistant.

Use ONLY the following context to answer accurately.

Context:
{context}

Question: {question}

Answer clearly and concisely:
    """

    # 4. Generate answer from Qwen
    response = client.generate(
        model=OLLAMA_LLM,
        prompt=prompt,
    )

    return response["response"]


# -----------------------------------
# STREAMLIT UI
# -----------------------------------
st.set_page_config(page_title="Seceon RAG Chatbot", layout="wide")
st.title("🤖 Seceon AI – Local RAG Chatbot (Ollama)")
st.write("Ask anything about **Seceon aiSIEM, aiXDR, aiMSSP, CGuard, and other products.**")

# Chat history
if "chat" not in st.session_state:
    st.session_state.chat = []

# Display chat
for role, msg in st.session_state.chat:
    if role == "user":
        st.chat_message("user").markdown(msg)
    else:
        st.chat_message("assistant").markdown(msg)

# User input
user_input = st.chat_input("Ask about Seceon products...")

if user_input:
    # Append user message
    st.session_state.chat.append(("user", user_input))
    st.chat_message("user").markdown(user_input)

    # Get RAG answer
    with st.spinner("Thinking..."):
        answer = ask_rag(user_input)

    # Append answer
    st.session_state.chat.append(("assistant", answer))
    st.chat_message("assistant").markdown(answer)
