import os
import re
import pickle
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

ARTIFACTS_DIR = Path("artifacts")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

SYSTEM_PROMPT = """You are a careful medical knowledge assistant backed by NIH reference passages.
1. Answer ONLY using the provided reference passages. Do not add outside claims or guess.
2. Cite supporting passages inline as [Source 1], [Source 2], etc.
3. Keep the explanation clear and easy to follow.
4. If the passages do not answer the question, clearly say you do not have enough verified reference information.
"""

DISCLAIMER = (
    "Medical Disclaimer: Generated from public NIH MedQuAD reference passages for informational "
    "purposes only and is not a substitute for professional medical advice, diagnosis, or treatment."
)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


@st.cache_resource
def load_assets():
    df = pd.read_csv(ARTIFACTS_DIR / "records.csv")
    index = faiss.read_index(str(ARTIFACTS_DIR / "medquad.faiss"))
    with open(ARTIFACTS_DIR / "bm25_tokens.pkl", "rb") as f:
        tokens = pickle.load(f)
    bm25 = BM25Okapi(tokens)
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    topics = df["focus_area"].value_counts().index.tolist()
    return df, index, bm25, embedder, topics


def retrieve(df, index, bm25, embedder, query, top_k=5, mode="hybrid", focus_area="All", alpha=0.5, rrf_k=60):
    valid_ids = None if focus_area == "All" else df.index[df["focus_area"] == focus_area].to_numpy()
    candidate_k = max(top_k * 10, 50)

    # 1. Dense vector search
    q_vec = embedder.encode([query], normalize_embeddings=True).astype("float32")
    if valid_ids is None:
        scores, ids = index.search(q_vec, min(candidate_k, index.ntotal))
        dense_ids = [int(i) for i in ids[0] if i != -1]
        dense_scores = {int(i): float(s) for i, s in zip(ids[0], scores[0]) if i != -1}
    elif len(valid_ids) == 0:
        dense_ids, dense_scores = [], {}
    else:
        subset = np.vstack([index.reconstruct(int(i)) for i in valid_ids])
        scores = (subset @ q_vec[0]).astype(float)
        order = np.argsort(scores)[::-1][:candidate_k]
        dense_ids = [int(valid_ids[p]) for p in order]
        dense_scores = {int(valid_ids[p]): float(scores[p]) for p in order}

    # 2. BM25 keyword search
    q_tokens = tokenize(query)
    if not q_tokens:
        bm25_ids, bm25_scores = [], {}
    else:
        all_scores = bm25.get_scores(q_tokens)
        if valid_ids is None:
            k = min(candidate_k, len(all_scores))
            top_ids = np.argpartition(all_scores, -k)[-k:]
            top_ids = top_ids[np.argsort(all_scores[top_ids])[::-1]]
        elif len(valid_ids) == 0:
            top_ids = np.array([], dtype=int)
        else:
            order = np.argsort(all_scores[valid_ids])[::-1][:candidate_k]
            top_ids = valid_ids[order]
        bm25_ids = [int(i) for i in top_ids if all_scores[i] > 0]
        bm25_scores = {int(i): float(all_scores[i]) for i in bm25_ids}

    # 3. Combine with Reciprocal Rank Fusion (RRF)
    if mode == "vector":
        final_ids = dense_ids[:top_k]
    elif mode == "bm25":
        final_ids = bm25_ids[:top_k]
    else:
        fused = {}
        for rank, doc_id in enumerate(dense_ids, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + alpha / (rrf_k + rank)
        for rank, doc_id in enumerate(bm25_ids, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + (1.0 - alpha) / (rrf_k + rank)
        final_ids = sorted(fused, key=fused.get, reverse=True)[:top_k]

    results = []
    for doc_id in final_ids:
        dense_sim = dense_scores.get(doc_id)
        if dense_sim is None:
            dense_sim = float(np.dot(index.reconstruct(doc_id), q_vec[0]))
        row = df.iloc[doc_id]
        results.append({
            "question": row["question"],
            "answer": row["answer"],
            "source": row["source"],
            "focus_area": row["focus_area"],
            "dense_score": round(dense_sim, 4),
            "bm25_score": round(bm25_scores.get(doc_id, 0.0), 4),
        })
    return results


st.set_page_config(page_title="Medical Knowledge Q&A Assistant", page_icon="🩺", layout="wide")
st.title("Medical Knowledge Q&A Assistant")
st.caption("Hybrid RAG (FAISS + BM25) over NIH MedQuAD passages with source citations and refusal checks.")

df, index, bm25, embedder, topics = load_assets()

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("Gemini API Key", value=os.getenv("GEMINI_API_KEY", ""), type="password")
    model_name = st.text_input("Gemini Model", value=DEFAULT_MODEL)
    mode = st.radio(
        "Retrieval Mode",
        options=["hybrid", "vector", "bm25"],
        format_func=lambda m: {"hybrid": "Hybrid (FAISS + BM25)", "vector": "Vector Only", "bm25": "BM25 Only"}[m],
    )
    topic = st.selectbox("Topic Filter (focus_area)", options=["All"] + topics)
    top_k = st.slider("Retrieved Passages (Top-K)", 2, 8, 5)
    min_sim = st.slider("Confidence Cutoff (Cosine Similarity)", 0.20, 0.75, 0.42, 0.02)

examples = [
    "What are the symptoms of glaucoma?",
    "How is Marfan syndrome inherited?",
    "What is the treatment for high blood pressure?",
    "Who won the last cricket World Cup?",
]
cols = st.columns(len(examples))
for col, ex in zip(cols, examples):
    if col.button(ex, use_container_width=True):
        st.session_state["query"] = ex

query = st.text_input("Ask a health or medical question:", key="query", placeholder="e.g., What causes Type 2 diabetes?")

if st.button("Search & Answer", type="primary") and query.strip():
    with st.spinner("Searching NIH passages..."):
        passages = retrieve(df, index, bm25, embedder, query, top_k=top_k, mode=mode, focus_area=topic)

    if not passages:
        st.warning("No matching NIH passages found. Try broadening your topic filter.")
    elif not api_key:
        st.warning("Add your Gemini API key in the sidebar to generate an answer. Retrieved passages are shown below.")
    else:
        top_sim = max(p["dense_score"] for p in passages)
        if top_sim < min_sim:
            st.warning(
                f"Low-confidence match (top cosine similarity: {top_sim:.2f} < {min_sim:.2f}). "
                "Refusing to answer without strong NIH reference support."
            )
        else:
            context = "\n\n---\n\n".join(
                f"[Source {i}] ({p['source']} | {p['focus_area']})\n{p['answer']}"
                for i, p in enumerate(passages, start=1)
            )
            prompt = f"Reference Passages:\n{context}\n\nUser Question: {query}\n\nProvide a grounded answer with citations."
            with st.spinner("Generating grounded answer..."):
                client = genai.Client(api_key=api_key)
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
                )
            st.subheader("Answer")
            st.markdown((resp.text or "").strip())
        st.caption(DISCLAIMER)

    st.divider()
    st.subheader(f"Retrieved NIH Reference Passages ({len(passages)})")
    for i, p in enumerate(passages, start=1):
        title = f"[Source {i}] {p['focus_area']} — {p['source']} (Cosine: {p['dense_score']:.2f} | BM25: {p['bm25_score']:.2f})"
        with st.expander(title, expanded=(i == 1)):
            st.markdown(f"**Matched Question:** {p['question']}")
            st.write(p["answer"])
