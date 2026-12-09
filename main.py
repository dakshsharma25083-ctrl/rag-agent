import os
import secrets
import time
from dotenv import load_dotenv
load_dotenv(".env", override=True)
load_dotenv("rag.env", override=True)

import numpy as np
import psycopg
from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from fastapi.responses import HTMLResponse
from pypdf import PdfReader
from google import genai
from google.genai import types

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/rag_db")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "")
EMBED_MODEL = "gemini-embedding-001"
MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash",
          "gemini-3.7-flash", "gemini-3.6-flash"]
INSTRUCTION = """You are a document assistant.
For greetings or small talk, reply directly without searching.
For questions about the documents, use the search_documents tool.
If the results are not enough, search again with different words.
Answer only from the search results. If not found, say "I don't know".
Reply in the user's language."""

llm = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options=types.HttpOptions(timeout=30000),
)

with psycopg.connect(DATABASE_URL) as conn:
    conn.execute("""CREATE TABLE IF NOT EXISTS agent_chunks (
        id SERIAL PRIMARY KEY, source TEXT, page INTEGER,
        content TEXT, embedding REAL[])""")

app = FastAPI(title="RAG Agent")

CHAT_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAG Agent</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 700px; margin: 0 auto;
         padding: 16px; background: #f5f5f7; color: #1d1d1f; }
  h1 { font-size: 20px; }
  #chat { height: 55vh; overflow-y: auto; background: #fff; border-radius: 12px;
          padding: 12px; border: 1px solid #ddd; }
  .msg { margin: 8px 0; padding: 10px 12px; border-radius: 10px; max-width: 85%;
         white-space: pre-wrap; }
  .user { background: #0a66ff; color: #fff; margin-left: auto; }
  .bot { background: #eee; }
  .src { font-size: 12px; color: #666; margin-top: 6px; }
  .row { display: flex; gap: 8px; margin-top: 12px; }
  input[type=text], input[type=password] { flex: 1; padding: 10px;
         border-radius: 8px; border: 1px solid #ccc; }
  button { padding: 10px 16px; border: 0; border-radius: 8px; background: #0a66ff;
           color: #fff; cursor: pointer; }
  button:disabled { opacity: .5; }
  details { margin-top: 16px; font-size: 14px; }
  details .row { flex-wrap: wrap; align-items: center; }
</style>
</head>
<body>
<h1>RAG Agent</h1>
<div id="chat"></div>
<div class="row">
  <input id="q" type="text" placeholder="Ask a question...">
  <button id="send">Send</button>
</div>
<details>
  <summary>Admin: upload a PDF</summary>
  <div class="row">
    <input id="pw" type="password" placeholder="Admin password">
    <input id="file" type="file" accept=".pdf">
    <button id="upbtn">Upload</button>
  </div>
  <div id="upstatus"></div>
</details>
<script>
const chat = document.getElementById("chat");
const q = document.getElementById("q");
const send = document.getElementById("send");

function add(text, cls, sources) {
  const d = document.createElement("div");
  d.className = "msg " + cls;
  d.textContent = text;
  if (sources && sources.length) {
    const s = document.createElement("div");
    s.className = "src";
    s.textContent = "Sources: " + sources.join(", ");
    d.appendChild(s);
  }
  chat.appendChild(d);
  chat.scrollTop = chat.scrollHeight;
  return d;
}

async function ask() {
  const text = q.value.trim();
  if (!text) return;
  q.value = "";
  add(text, "user");
  const wait = add("Thinking...", "bot");
  send.disabled = true;
  try {
    const r = await fetch("/ask?question=" + encodeURIComponent(text));
    const data = await r.json();
    wait.remove();
    if (!r.ok) add("Error: " + JSON.stringify(data.detail), "bot");
    else add(data.answer, "bot", data.sources_searched);
  } catch (e) {
    wait.remove();
    add("Network error", "bot");
  }
  send.disabled = false;
}

send.onclick = ask;
q.addEventListener("keydown", e => { if (e.key === "Enter") ask(); });

document.getElementById("upbtn").onclick = async () => {
  const f = document.getElementById("file").files[0];
  const st = document.getElementById("upstatus");
  if (!f) { st.textContent = "Choose a PDF first"; return; }
  st.textContent = "Uploading...";
  const fd = new FormData();
  fd.append("file", f);
  const r = await fetch("/upload", {
    method: "POST",
    headers: { "X-Admin-Key": document.getElementById("pw").value },
    body: fd,
  });
  const data = await r.json();
  st.textContent = r.ok ? "Done: " + data.chunks + " chunks"
                        : "Error: " + JSON.stringify(data.detail);
};
</script>
</body>
</html>"""


def make_chunks(text, size=80, overlap=20):
    words = text.split()
    return [" ".join(words[i:i + size])
            for i in range(0, len(words), size - overlap)]


def embed(texts):
    vectors = []
    for i in range(0, len(texts), 25):
        batch = texts[i:i + 25]
        for attempt in range(5):
            try:
                result = llm.models.embed_content(model=EMBED_MODEL, contents=batch)
                vectors += [list(e.values) for e in result.embeddings]
                break
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    if attempt < 4:
                        time.sleep(20 * (attempt + 1))
                        continue
                raise
    return vectors


def retrieve(query, top_k=3):
    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute(
            "SELECT source, page, content, embedding FROM agent_chunks").fetchall()
    if not rows:
        return []
    q = np.array(embed([query])[0], dtype=np.float32)
    q_norm = np.linalg.norm(q)
    if q_norm == 0:
        return []
    m = np.array([r[3] for r in rows], dtype=np.float32)
    norms = np.linalg.norm(m, axis=1) * q_norm
    scores = np.where(norms > 0, (m @ q) / norms, 0.0)
    return [rows[i] for i in np.argsort(scores)[::-1][:top_k]]


@app.get("/", response_class=HTMLResponse)
def home():
    return CHAT_PAGE


@app.post("/upload")
def upload_pdf(file: UploadFile = File(...),
               x_admin_key: str = Header(default="")):
    if not ADMIN_PASSWORD:
        raise HTTPException(503, "Uploads are disabled: ADMIN_PASSWORD is not set")
    if not secrets.compare_digest(x_admin_key.encode(), ADMIN_PASSWORD.encode()):
        raise HTTPException(401, "Wrong admin password")
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a PDF file")

    items = [(page_no, chunk)
             for page_no, page in enumerate(PdfReader(file.file).pages, 1)
             for chunk in make_chunks(page.extract_text() or "")]
    if not items:
        raise HTTPException(400, "No text found in the PDF")
    try:
        vectors = embed([chunk for _, chunk in items])
    except Exception as e:
        raise HTTPException(502, str(e)[:200])

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("DELETE FROM agent_chunks WHERE source = %s", (file.filename,))
        conn.cursor().executemany(
            "INSERT INTO agent_chunks (source, page, content, embedding) "
            "VALUES (%s, %s, %s, %s)",
            [(file.filename, p, c, v) for (p, c), v in zip(items, vectors)])
    return {"filename": file.filename, "chunks": len(items)}


@app.get("/ask")
def ask(question: str):
    errors = []
    for model in MODELS:
        searches, sources = [], set()

        def search_documents(query: str) -> str:
            """Search the uploaded documents."""
            searches.append(query)
            found = []
            for source, page, content, _ in retrieve(query):
                label = f"{source} (page {page})"
                sources.add(label)
                found.append(f"[{label}] {content}")
            return "\n\n".join(found) or "No results found."

        try:
            response = llm.models.generate_content(
                model=model, contents=question,
                config=types.GenerateContentConfig(
                    system_instruction=INSTRUCTION,
                    tools=[search_documents]))
            return {"answer": response.text, "searches": searches,
                    "sources_searched": sorted(sources), "model": model}
        except Exception as e:
            errors.append(f"{model}: {str(e)[:150]}")
    raise HTTPException(502, errors)