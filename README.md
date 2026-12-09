# RAG Agent

An agent that answers questions from PDF documents and shows the source file and page for each answer.

## How it works
1. PDF is split into small chunks, page by page
2. Chunks are converted to embeddings (Gemini) and stored in PostgreSQL
3. A Gemini agent decides whether to search the documents or answer directly
4. If it searches, the top matching chunks are used to write the answer
5. If the answer is not in the documents, it says "I don't know"

## Tech stack
Python, FastAPI, PostgreSQL, NumPy, Gemini API

## Run locally
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
Create a `.env` file:
```
GEMINI_API_KEY=your_key
DATABASE_URL=postgresql://postgres:password@localhost:5432/rag_db
```
Run:
```
python -m uvicorn main:app --reload
```
Open http://127.0.0.1:8000

## Limitations
- Only text-based PDFs work (no scanned PDFs)
- Search loads all chunks into memory, so it suits small datasets
ADMIN_PASSWORD=your_admin_password_here