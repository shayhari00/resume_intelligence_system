# Resume Intelligence System (End-to-End)
A self-contained Resume Intelligence System tailored for interview/demo use.
This project extracts text from resumes, computes similarity with job descriptions using TF-IDF (RAG-like retrieval),
trains a small ML ranker, and produces a human-readable fit summary using a deterministic template (no external LLM/API required).

## Features
- PDF/text resume ingestion
- Text preprocessing (NLTK)
- TF-IDF embeddings & cosine similarity
- Simple ML ranker (RandomForest) using engineered features
- Template-based "LLM-style" explanation generator (no external API)
- Streamlit demo app for upload + job description input
- Sample data included

## Quick start (local)
1. Create a Python virtual environment and activate it.
2. Install requirements:
```bash
pip install -r requirements.txt
```
3. Run the Streamlit app:
```bash
streamlit run app.py
```
4. Open the URL shown by Streamlit (usually http://localhost:8501).

## Notes for interview/demo
- This project is intentionally self-contained and deterministic so you can demo without API keys.
- Replace template-based summarizer with an LLM (OpenAI/HuggingFace) if you want to extend to RAG with real LLMs.
