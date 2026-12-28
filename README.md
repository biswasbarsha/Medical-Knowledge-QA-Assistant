# Medical Knowledge Q&A Assistant (Hybrid RAG)

A retrieval-based medical Q&A assistant built over the **NIH MedQuAD** dataset (16,000+ verified question–answer pairs across 12 NIH sources). Instead of relying only on dense embeddings, it combines **FAISS** vector search with **BM25** keyword matching and `focus_area` topic filtering, pairs generation with inline source citations via the **Gemini API**, and blocks low-confidence queries with a cosine-similarity refusal guardrail.

## Demo

### Grounded Medical Answer with Inline Citations
![Medical Answer Demo](screenshots/demo_answers.png)

### Low-Confidence Refusal Guardrail (Off-Topic Query)
![Off-Topic Refusal Demo](screenshots/demo_refusal.png)

## How It Works
1. **Leak-Free Indexing:** Cleans the MedQuAD dataset and indexes `focus_area + answer` (leaving the original `question` text out of the indexed passage so retrieval evaluation doesn't benefit from exact question-string matching).
2. **Hybrid Retrieval (`FAISS` + `BM25` + `RRF`):** Encodes passages with `all-MiniLM-L6-v2` into a normalized FAISS Inner Product index (cosine similarity) and pairs it with `rank-bm25` lexical search, merging both ranked lists via Reciprocal Rank Fusion (RRF) with optional `focus_area` filtering.
3. **Grounded Generation & Refusal Check:** Before calling the Gemini API, checks the highest raw cosine similarity across the retrieved passages. If it drops below the cutoff (default `0.42`), the assistant refuses to answer instead of guessing. When above the threshold, it answers strictly from the retrieved passages with `[Source N]` citations and a medical disclaimer.
4. **Interactive UI:** Streamlit interface with live switching between Hybrid, Vector-Only, and BM25-Only search, topic filtering, Top-K control, and expandable NIH reference passages.

## Retrieval Evaluation (50-Question Holdout)

Tested all three retrieval modes on a 50-question random holdout split (`seed = 42`, `Top-K = 5`):

| Retrieval Mode | Hit@1 (%) | Hit@5 (%) | MRR@5 |
| :--- | :---: | :---: | :---: |
| **Vector Only (FAISS)** | **58.0** | **86.0** | **0.6857** |
| Keyword Only (BM25) | 30.0 | 64.0 | 0.4157 |
| Hybrid (FAISS + BM25, 50/50 RRF) | 56.0 | 80.0 | 0.6523 |

**Key takeaway from the benchmark:**
- Pure BM25 underperformed on conversational health phrasing (`64.0%` Hit@5) because everyday questions often paraphrase clinical answers and include unstripped filler words.
- Giving BM25 equal `50/50` weight (`alpha = 0.5`) in RRF slightly pulled down overall Hit@5 compared to vector-only (`80.0%` vs. `86.0%`), showing that equal fusion isn't automatically optimal. Next improvements: stopword removal for BM25 and weighting dense retrieval higher (`alpha = 0.75–0.85`) so semantic search leads while BM25 still catches exact drug names and rare conditions.

## Repository Structure

```text
medical-qa-hybrid-rag/
├── medical_qa_hybrid_rag.ipynb   # End-to-end Kaggle notebook (EDA, indexing, eval, export)
├── app.py                        # Standalone Streamlit interface
├── requirements.txt
├── screenshots/
│   ├── demo_answer.png
│   └── demo_refusal.png
└── README.md
