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
from pydantic import BaseModel, Field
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
Use conversation history to understand follow-up questions, then search with clear standalone keywords.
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
  body { font-family: system-ui, sans-serif; max-width: 740px; margin: 0 auto;
         padding: 16px; background: #f5f5f7; color: #1d1d1f; }
  .topbar { display: flex; justify-content: space-between; align-items: center;
            gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }
  h1 { font-size: 20px; margin: 0; }
  .badge { font-size: 12px; color: #555; background: #e8e8ed; padding: 4px 10px;
           border-radius: 999px; }
  .controls { display: flex; gap: 8px; align-items: center; margin-bottom: 10px; flex-wrap: wrap; }
  select { flex: 1; min-width: 180px; padding: 8px; border-radius: 8px;
           border: 1px solid #ccc; background: #fff; }
  .chips { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 10px; }
  .chip { font-size: 12px; background: #fff; color: #0a66ff; border: 1px solid #cfe0ff;
          border-radius: 999px; padding: 5px 10px; cursor: pointer; }
  .chip:hover { background: #eef4ff; }
  #chat { height: 50vh; overflow-y: auto; background: #fff; border-radius: 12px;
          padding: 12px; border: 1px solid #ddd; }
  .msg { margin: 8px 0; padding: 10px 12px; border-radius: 10px; max-width: 85%;
         white-space: pre-wrap; line-height: 1.45; }
  .user { background: #0a66ff; color: #fff; margin-left: auto; }
  .bot { background: #eee; }
  .src { font-size: 12px; color: #555; margin-top: 6px; }
  .row { display: flex; gap: 8px; margin-top: 12px; }
  input[type=text], input[type=password] { flex: 1; padding: 10px;
         border-radius: 8px; border: 1px solid #ccc; }
  button { padding: 10px 16px; border: 0; border-radius: 8px; background: #0a66ff;
           color: #fff; cursor: pointer; }
  button.secondary { background: #e5e5ea; color: #1d1d1f; }
  button.danger { background: #d93025; padding: 4px 10px; font-size: 12px; }
  button:disabled { opacity: .5; cursor: not-allowed; }
  details { margin-top: 16px; font-size: 14px; background: #fff; padding: 10px 12px;
            border-radius: 10px; border: 1px solid #ddd; }
  details .row { flex-wrap: wrap; align-items: center; }
  .doclist { margin-top: 10px; display: flex; flex-direction: column; gap: 6px; }
  .docitem { display: flex; justify-content: space-between; align-items: center;
             gap: 8px; padding: 6px 8px; background: #f7f7fa; border-radius: 6px; font-size: 13px; }
</style>
</head>
<body>
<div class="topbar">
  <h1>RAG Agent</h1>
  <span id="stats" class="badge">Loading docs...</span>
</div>
<div class="controls">
  <select id="srcFilter"><option value="">Search all documents</option></select>
  <button id="clearBtn" class="secondary" type="button">Clear Chat</button>
</div>
<div class="chips" id="chips">
  <button class="chip" type="button">Who is eligible for PM-USP CSSS?</button>
  <button class="chip" type="button">What is the income limit?</button>
  <button class="chip" type="button">What is AICTE Pragati scholarship?</button>
  <button class="chip" type="button">What is Top Class Education Scheme?</button>
</div>
<div id="chat"></div>
<div class="row">
  <input id="q" type="text" placeholder="Ask a question (supports follow-ups)...">
  <button id="send">Send</button>
</div>
<details>
  <summary>Admin: upload or manage PDFs</summary>
  <div class="row">
    <input id="pw" type="password" placeholder="Admin password">
    <input id="file" type="file" accept=".pdf">
    <button id="upbtn">Upload</button>
  </div>
  <div id="upstatus"></div>
  <div id="doclist" class="doclist"></div>
</details>
<script>
const chat = document.getElementById("chat");
const q = document.getElementById("q");
const send = document.getElementById("send");
const srcFilter = document.getElementById("srcFilter");
const stats = document.getElementById("stats");
const doclist = document.getElementById("doclist");
const pw = document.getElementById("pw");
let history = [];

function add(text, cls, sources, meta) {
  const d = document.createElement("div");
  d.className = "msg " + cls;
  d.textContent = text;
  if (sources && sources.length) {
    const s = document.createElement("div");
    s.className = "src";
    s.textContent = "Sources: " + sources.join(", ");
    d.appendChild(s);
  }
  if (meta) {
    const m = document.createElement("div");
    m.className = "src";
    m.textContent = meta;
    d.appendChild(m);
  }
  chat.appendChild(d);
  chat.scrollTop = chat.scrollHeight;
  return d;
}

async function loadDocs() {
  try {
    const r = await fetch("/documents");
    const data = await r.json();
    const docs = data.documents || [];
    stats.textContent = docs.length + " PDFs • " + (data.total_chunks || 0) + " chunks";

    const prev = srcFilter.value;
    srcFilter.replaceChildren(new Option("Search all documents", ""));
    doclist.replaceChildren();

    for (const item of docs) {
      srcFilter.appendChild(new Option(item.source + " (" + item.chunks + ")", item.source));
      const row = document.createElement("div");
      row.className = "docitem";
      const label = document.createElement("span");
      label.textContent = item.source + " — " + item.chunks + " chunks";
      const del = document.createElement("button");
      del.className = "danger";
      del.type = "button";
      del.textContent = "Delete";
      del.onclick = () => deleteDoc(item.source);
      row.append(label, del);
      doclist.appendChild(row);
    }
    srcFilter.value = prev;
  } catch (e) {
    stats.textContent = "Docs unavailable";
  }
}

async function deleteDoc(source) {
  const st = document.getElementById("upstatus");
  if (!pw.value) { st.textContent = "Enter admin password first"; return; }
  st.textContent = "Deleting " + source + "...";
  const r = await fetch("/documents/" + encodeURIComponent(source), {
    method: "DELETE",
    headers: { "X-Admin-Key": pw.value },
  });
  const data = await r.json();
  st.textContent = r.ok ? "Deleted " + data.deleted + " (" + data.chunks + " chunks)"
                        : "Error: " + JSON.stringify(data.detail);
  if (r.ok) loadDocs();
}

async function ask(presetText) {
  const text = (typeof presetText === "string" ? presetText : q.value).trim();
  if (!text) return;
  if (typeof presetText !== "string") q.value = "";
  add(text, "user");
  const wait = add("Thinking...", "bot");
  send.disabled = true;
  try {
    const r = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: text,
        history: history.slice(-8),
        source: srcFilter.value || null,
      }),
    });
    const data = await r.json();
    wait.remove();
    if (!r.ok) {
      add("Error: " + JSON.stringify(data.detail), "bot");
    } else {
      const meta = data.model ? ("Model: " + data.model + (data.searches && data.searches.length ? " • Searches: " + data.searches.length : "")) : "";
      add(data.answer, "bot", data.sources_searched, meta);
      history.push({ role: "user", text }, { role: "model", text: data.answer });
    }
  } catch (e) {
    wait.remove();
    add("Network error", "bot");
  }
  send.disabled = false;
}

send.onclick = () => ask();
q.addEventListener("keydown", e => { if (e.key === "Enter") ask(); });
document.getElementById("clearBtn").onclick = () => {
  history = [];
  chat.replaceChildren();
};
for (const btn of document.querySelectorAll(".chip")) {
  btn.onclick = () => ask(btn.textContent);
}

document.getElementById("upbtn").onclick = async () => {
  const f = document.getElementById("file").files[0];
  const st = document.getElementById("upstatus");
  if (!f) { st.textContent = "Choose a PDF first"; return; }
  st.textContent = "Uploading...";
  const fd = new FormData();
  fd.append("file", f);
  const r = await fetch("/upload", {
    method: "POST",
    headers: { "X-Admin-Key": pw.value },
    body: fd,
  });
  const data = await r.json();
  st.textContent = r.ok ? "Done: " + data.chunks + " chunks"
                        : "Error: " + JSON.stringify(data.detail);
  if (r.ok) loadDocs();
};

loadDocs();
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


class ChatTurn(BaseModel):
    role: str
    text: str


class AskRequest(BaseModel):
    question: str
    history: list[ChatTurn] = Field(default_factory=list)
    source: str | None = None


def require_admin(x_admin_key: str) -> None:
    if not ADMIN_PASSWORD:
        raise HTTPException(503, "Admin actions are disabled: ADMIN_PASSWORD is not set")
    if not secrets.compare_digest(x_admin_key.encode(), ADMIN_PASSWORD.encode()):
        raise HTTPException(401, "Wrong admin password")


def retrieve(query, top_k=5, source=None):
    with psycopg.connect(DATABASE_URL) as conn:
        if source:
            rows = conn.execute(
                "SELECT source, page, content, embedding FROM agent_chunks WHERE source = %s",
                (source,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT source, page, content, embedding FROM agent_chunks"
            ).fetchall()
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


def run_agent(question: str, history: list[ChatTurn] | None = None, source: str | None = None) -> dict:
    contents = [
        types.Content(
            role="model" if t.role == "model" else "user",
            parts=[types.Part.from_text(text=t.text)],
        )
        for t in (history or [])[-8:]
        if t.text.strip()
    ]
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=question)]))

    errors = []
    for model in MODELS:
        searches, sources = [], set()

        def search_documents(query: str) -> str:
            """Search the uploaded documents."""
            if len(searches) >= 4:
                return "Search limit reached. Answer from the results already retrieved, or say I don't know."
            searches.append(query)
            found = []
            for doc_source, page, content, _ in retrieve(query, source=source):
                label = f"{doc_source} (page {page})"
                sources.add(label)
                found.append(f"[{label}] {content}")
            return "\n\n".join(found) or "No results found."

        try:
            response = llm.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=INSTRUCTION,
                    tools=[search_documents],
                ),
            )
            if not (response.text or "").strip():
                raise ValueError("Empty response from model")
            return {
                "answer": response.text,
                "searches": searches,
                "sources_searched": sorted(sources),
                "model": model,
            }
        except Exception as e:
            errors.append(f"{model}: {str(e)[:150]}")
    raise HTTPException(502, errors)


@app.get("/", response_class=HTMLResponse)
def home():
    return CHAT_PAGE


@app.get("/documents")
def list_documents():
    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute(
            "SELECT source, COUNT(*) FROM agent_chunks GROUP BY source ORDER BY source"
        ).fetchall()
    docs = [{"source": s, "chunks": c} for s, c in rows]
    return {"documents": docs, "total_chunks": sum(c for _, c in rows)}


@app.delete("/documents/{source}")
def delete_document(source: str, x_admin_key: str = Header(default="")):
    require_admin(x_admin_key)
    with psycopg.connect(DATABASE_URL) as conn:
        cur = conn.execute("DELETE FROM agent_chunks WHERE source = %s", (source,))
    if cur.rowcount == 0:
        raise HTTPException(404, f"Document '{source}' not found")
    return {"deleted": source, "chunks": cur.rowcount}


@app.post("/upload")
def upload_pdf(file: UploadFile = File(...),
               x_admin_key: str = Header(default="")):
    require_admin(x_admin_key)
    if not file.filename or not file.filename.lower().endswith(".pdf"):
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
def ask(question: str, source: str | None = None):
    return run_agent(question, source=source)


@app.post("/ask")
def ask_chat(req: AskRequest):
    return run_agent(req.question, history=req.history, source=req.source)