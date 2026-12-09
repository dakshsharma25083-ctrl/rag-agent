import os 
from contextlib import asynccontextmanager
from dotenv import load_dotenv

load_dotenv(".env", override=True)
load_dotenv("rag.env", override=True)

import numpy as np
import psycopg
from fastapi import FastAPI, UploadFile, File, HTTPException
from pypdf import PdfReader
from google import genai
from google.genai import types

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/rag_db",
)
EMBED_MODEL = "gemini-embedding-001"
MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
]

llm = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options=types.HttpOptions(
        timeout=15000,
        retry_options=types.HttpRetryOptions(attempts=1),
    ),
)


def init_db() -> None:
    """Create the document_chunks table and source index if they do not exist."""
    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id SERIAL PRIMARY KEY,
                    source TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding REAL[] NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
                CREATE INDEX IF NOT EXISTS idx_document_chunks_source
                    ON document_chunks (source);
                """
            )


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="RAG Agent (PostgreSQL)", lifespan=lifespan)


def make_chunks(text: str, size: int = 500, overlap: int = 100) -> list[str]:
    """Split text into overlapping non-empty chunks."""
    step = max(1, size - overlap)
    return [c for i in range(0, len(text), step) if (c := text[i:i + size]).strip()]


def embed_texts(texts: list[str], batch_size: int = 50) -> list[list[float]]:
    """Generate embeddings in batches via the Gemini Embeddings API."""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        resp = llm.models.embed_content(model=EMBED_MODEL, contents=batch)
        vectors.extend(list(item.values) for item in resp.embeddings)
    return vectors


def retrieve_top_chunks(question: str, top_k: int) -> list[dict]:
    """Return the top_k most similar chunks from PostgreSQL using cosine similarity."""
    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT source, content, embedding FROM document_chunks")
            rows = cur.fetchall()

    if not rows:
        return []

    query_vec = np.asarray(embed_texts([question])[0], dtype=np.float32)
    q_norm = float(np.linalg.norm(query_vec))
    if q_norm == 0.0:
        return []

    matrix = np.asarray([row[2] for row in rows], dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1) * q_norm
    scores = np.where(norms > 0, (matrix @ query_vec) / norms, 0.0)

    k = min(top_k, len(rows))
    top_indices = np.argsort(scores)[::-1][:k]
    return [
        {"source": rows[idx][0], "content": rows[idx][1], "score": round(float(scores[idx]), 4)}
        for idx in top_indices
    ]


@app.get("/")
def home():
    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM document_chunks")
            count = cur.fetchone()[0]
    return {"message": "RAG Agent (PostgreSQL) is running", "documents_count": count}


@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file")

    reader = PdfReader(file.file)
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    if not text.strip():
        raise HTTPException(status_code=400, detail="No text found in the PDF")

    chunks = make_chunks(text)
    embeddings = embed_texts(chunks)

    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM document_chunks WHERE source = %s", (file.filename,))
            cur.executemany(
                """
                INSERT INTO document_chunks (source, chunk_index, content, embedding)
                VALUES (%s, %s, %s, %s)
                """,
                [(file.filename, idx, chunk, emb) for idx, (chunk, emb) in enumerate(zip(chunks, embeddings))],
            )

    return {"filename": file.filename, "chunks": len(chunks)}


@app.get("/search")
def search(question: str):
    matches = retrieve_top_chunks(question, top_k=2)
    return {"matches": matches}


@app.get("/ask")
def ask(question: str):
    matches = retrieve_top_chunks(question, top_k=3)
    if not matches:
        raise HTTPException(status_code=404, detail="No documents uploaded yet. Upload a PDF first.")

    context = "\n\n".join(m["content"] for m in matches)
    prompt = f"""Answer only from the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {question}"""

    errors = []
    for model in MODELS:
        try:
            response = llm.models.generate_content(model=model, contents=prompt)
            return {
                "answer": response.text,
                "model": model,
                "sources": list({m["source"] for m in matches}),
            }
        except Exception as e:
            errors.append(f"{model}: {str(e)[:150]}")

    raise HTTPException(status_code=502, detail=errors)
