"""
PiTutor v2 — Complete Offline AI Tutor for Raspberry Pi 5
=========================================================
Features: SSE streaming, persistent sessions, quiz/flashcard/summary,
          hybrid search, export, live system stats, adaptive inference.

No data ever leaves this device.

Run:  uvicorn main:app --host 0.0.0.0 --port 8080 --workers 1

Install:
  pip install fastapi uvicorn python-multipart pypdf
  pip install sentence-transformers faiss-cpu
  pip install llama-cpp-python psutil
"""

import os, json, time, psutil, shutil, sqlite3, uuid, random, re, gc, threading
from pathlib import Path
from typing import List, Optional
from datetime import datetime

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
try:
    from libzim.reader import Archive as ZimArchive
except ImportError:
    ZimArchive = None

ZIM_ARCHIVES = {} # Global cache for open .zim files to avoid high IO overhead
try:
    from llama_cpp import Llama
except ImportError:
    print("[PiTutor] llama-cpp-python not installed — LLM features disabled (install on Pi)")
    Llama = None

# ─────────────────────────────────────────────────────────────
# Paths & Config
# ─────────────────────────────────────────────────────────────
BASE   = Path(__file__).parent
DOCS   = BASE / "docs"
MODELS = BASE / "models"
LIBRARY = BASE / "library"
DB     = BASE / "pitutor.db"
IDX    = BASE / "faiss.index"
META   = BASE / "meta.json"
MODEL_Q4_PATH = MODELS / "Phi-3-mini-4k-instruct-q4.gguf"
MODEL_Q8_PATH = MODELS / "Phi-3-mini-4k-instruct-q8_0.gguf"

DOCS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)
LIBRARY.mkdir(exist_ok=True)

SETTINGS_DEFAULT = {
    "chunk_size": 400, "chunk_overlap": 80, "top_k": 3,
    "max_tokens_full": 220, "max_tokens_reduced": 160, "max_tokens_simple": 90,
    "temp_warn": 60, "temp_hot": 75, "temperature": 0.7, "n_threads": 4,
}
SETTINGS_FILE = BASE / "settings.json"

def load_cfg():
    if SETTINGS_FILE.exists():
        try: return {**SETTINGS_DEFAULT, **json.loads(SETTINGS_FILE.read_text())}
        except Exception as e:
            print(f"[PiTutor] Error loading config: {e}")
    return SETTINGS_DEFAULT.copy()

def save_cfg(s):
    SETTINGS_FILE.write_text(json.dumps(s, indent=2))

cfg = load_cfg()

# ─────────────────────────────────────────────────────────────
# SQLite
# ─────────────────────────────────────────────────────────────
def db():
    c = sqlite3.connect(str(DB))
    c.row_factory = sqlite3.Row
    return c

def init_db():
    c = db()
    c.executescript("""
    CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY, name TEXT, created_at REAL, updated_at REAL, message_count INTEGER DEFAULT 0
    );
    CREATE TABLE IF NOT EXISTS messages (
        id TEXT PRIMARY KEY, session_id TEXT, role TEXT, content TEXT,
        sources TEXT DEFAULT '[]', time_s REAL DEFAULT 0, mode TEXT DEFAULT 'full', created_at REAL
    );
    CREATE TABLE IF NOT EXISTS study_results (
        id TEXT PRIMARY KEY, doc_name TEXT, type TEXT,
        score INTEGER DEFAULT 0, total INTEGER DEFAULT 0, created_at REAL
    );
    CREATE VIRTUAL TABLE IF NOT EXISTS library_index USING fts5(
        zim_file, title, path, namespace
    );
    """)
    c.commit(); c.close()

init_db()

# ─────────────────────────────────────────────────────────────
# Load AI models
# ─────────────────────────────────────────────────────────────
print("[PiTutor] Loading embeddings…")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
EMBED_DIM = 384

print("[PiTutor] Initializing dynamic LLM loader…")
llm = None
current_model_type = None
llm_lock = threading.Lock()
queue_depth = 0  # requests currently waiting for the lock

def _load_model_locked(mode):
    """MUST be called while holding llm_lock.
    Switches Q8 (Pi cool <60C) <-> Q4 (Pi warm/hot >=60C) based on thermal mode.
    """
    global llm, current_model_type

    target_type = "Q8" if mode == "full" else "Q4"
    path = MODEL_Q8_PATH if target_type == "Q8" else MODEL_Q4_PATH

    if not path.exists():
        q4_matches = list(MODELS.glob("*q4*"))
        q8_matches = list(MODELS.glob("*q8*"))
        if q4_matches:
            path, actual_type = q4_matches[0], "Q4"
        elif q8_matches:
            path, actual_type = q8_matches[0], "Q8"
        else:
            print("[PiTutor] ERROR: No model files found in models/")
            return None
    else:
        actual_type = target_type

    if current_model_type == actual_type and llm is not None:
        return llm  # Already correct model — reuse

    # Thermal model swap
    if llm is not None:
        print(f"[PiTutor] Thermal swap: {current_model_type} → {actual_type}")
        try: del llm
        except Exception: pass
        llm = None
        gc.collect()

    ctx_size = 1536 if actual_type == "Q4" else 2048
    print(f"[PiTutor] Loading {actual_type} ({path.name}) ctx={ctx_size}…")
    try:
        new_llm = Llama(model_path=str(path), n_ctx=ctx_size,
                        n_threads=cfg["n_threads"], verbose=False)
        llm = new_llm
        current_model_type = actual_type
        return llm
    except Exception as e:
        print(f"[PiTutor] Failed to load model: {e}")
        llm = None; current_model_type = None
        return None

def get_llm_for_mode(mode):
    """Public accessor — acquires lock, then loads the correct model for the thermal mode."""
    with llm_lock:
        return _load_model_locked(mode)

# ─────────────────────────────────────────────────────────────
# FAISS
# ─────────────────────────────────────────────────────────────
def load_index():
    if IDX.exists() and META.exists():
        return faiss.read_index(str(IDX)), json.loads(META.read_text())
    return faiss.IndexFlatIP(EMBED_DIM), {"chunks": [], "docs": {}}

def save_index(idx, meta):
    tmp_idx = str(IDX) + ".tmp"
    tmp_meta = str(META) + ".tmp"
    faiss.write_index(idx, tmp_idx)
    Path(tmp_meta).write_text(json.dumps(meta, indent=2))
    os.replace(tmp_idx, str(IDX))
    os.replace(tmp_meta, str(META))

index, metadata = load_index()

# ─────────────────────────────────────────────────────────────
# PDF processing
# ─────────────────────────────────────────────────────────────
def chunk_text(text, size, overlap):
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start:start+size].strip()
        if len(chunk) > 60: chunks.append(chunk)
        start += size - overlap
    return chunks

def index_document(pdf_path: Path) -> dict:
    global index, metadata
    reader = PdfReader(str(pdf_path))
    page_count = len(reader.pages)

    kept = [c for c in metadata["chunks"] if c["source"] != pdf_path.name]
    new_index = faiss.IndexFlatIP(EMBED_DIM)
    if kept:
        vecs = embedder.encode([c["text"] for c in kept], normalize_embeddings=True,
                               show_progress_bar=False).astype("float32")
        new_index.add(vecs)
    metadata["chunks"] = kept

    new_chunks = []
    for pn, page in enumerate(reader.pages):
        txt = (page.extract_text() or "").strip()
        for chunk in chunk_text(txt, cfg["chunk_size"], cfg["chunk_overlap"]):
            new_chunks.append({"text": chunk, "source": pdf_path.name, "page": pn+1})

    if new_chunks:
        vecs = embedder.encode([c["text"] for c in new_chunks], normalize_embeddings=True,
                               show_progress_bar=True).astype("float32")
        new_index.add(vecs)
        metadata["chunks"].extend(new_chunks)

    size_mb = float(round(pdf_path.stat().st_size / 1024**2, 1))
    metadata["docs"][pdf_path.name] = {
        "name": pdf_path.name, "size_mb": size_mb, "pages": page_count,
        "chunks": len(new_chunks), "indexed_at": time.time()
    }
    index = new_index
    save_index(index, metadata)
    print(f"[PiTutor] Indexed {len(new_chunks)} chunks from {pdf_path.name}")
    return metadata["docs"][pdf_path.name]

# ─────────────────────────────────────────────────────────────
# Library (ZIM Support with libzim)
# ─────────────────────────────────────────────────────────────
def sync_library_index():
    """Builds an FTS5 index of article titles in ZIM files for instant search."""
    if not ZimArchive: return
    conn = db()
    # Check if we have any data. If it's the old schema or limited, we might want to refresh.
    # We'll use a simple count to decide if we need a full sync or skip.
    count = conn.execute("SELECT count(*) FROM library_index").fetchone()[0]
    if count > 5000: # Already has a decent index
        conn.close()
        return

    # Clear old potentially corrupted/incomplete index
    conn.execute("DELETE FROM library_index")
    conn.commit()
    
    for zf in LIBRARY.glob("*.zim"):
        print(f"[PiTutor] Deep-indexing {zf.name} (one-time)…")
        try:
            archive = ZimArchive(str(zf))
            batch = []
            for i in range(archive.all_entry_count):
                try:
                    entry = archive._get_entry_by_id(i)
                    if entry.is_redirect: continue
                    
                    # Optimization: only index articles (html) to keep index small and relevant
                    item = entry.get_item()
                    if item.mimetype != 'text/html': continue

                    if entry.title:
                        ns = 'A'
                        if hasattr(entry, 'namespace'):
                            ns = entry.namespace
                        elif '/' in entry.path:
                            parts = entry.path.split('/')
                            if len(parts) > 1 and len(parts[0]) == 1: ns = parts[0]
                                
                        if ns == 'A':
                            batch.append((zf.name, entry.title, entry.path, ns))
                except Exception: continue

                if len(batch) >= 5000:
                    conn.executemany("INSERT INTO library_index (zim_file, title, path, namespace) VALUES (?,?,?,?)", batch)
                    conn.commit()
                    batch = []
            if batch:
                conn.executemany("INSERT INTO library_index (zim_file, title, path, namespace) VALUES (?,?,?,?)", batch)
                conn.commit()
            print(f"[PiTutor] Finished indexing {zf.name}")
        except Exception as e:
            print(f"[PiTutor] Error indexing {zf.name}: {e}")
    conn.close()

# Start background sync
threading.Thread(target=sync_library_index, daemon=True).start()

def search_library(query, limit=5):
    """Searches .zim files using the SQLite FTS5 index."""
    if not ZimArchive:
        return [{"title":"System Note", "snippet":"libzim not installed", "source":"System", "type":"err"}]
    
    conn = db()
    # FTS5 search is much faster and supports better matching
    try:
        # Clean query: Remove punctuation and common stop words to focus on real keywords
        stop_words = {'what', 'is', 'a', 'the', 'of', 'in', 'on', 'at', 'for', 'with', 'about', 'how', 'why', 'explain', 'define'}
        words = [w for w in re.findall(r'[a-zA-Z0-9]+', query.lower()) if w not in stop_words]
        
        if not words:
            # Fallback if query only contained stop words (e.g. "What is?")
            words = re.findall(r'[a-zA-Z0-9]+', query.lower())

        if not words: return []

        # Try strict prefix match first (all words)
        strict_q = " AND ".join([f"{w}*" for w in words])
        sql = "SELECT * FROM library_index WHERE title MATCH ? ORDER BY rank LIMIT ?"
        matches = conn.execute(sql, (strict_q, limit)).fetchall()
        
        if not matches:
            # Try lenient match (any word) if strict fails
            lenient_q = " OR ".join([f"{w}*" for w in words])
            matches = conn.execute(sql, (lenient_q, limit)).fetchall()
            
    except Exception as e:
        print(f"[PiTutor] FTS5 search error: {e}")
        # Fallback to LIKE
        q_parts = query.lower().split()
        where = " AND ".join(["title LIKE ?" for _ in q_parts])
        params = [f"%{p}%" for p in q_parts]
        sql = f"SELECT * FROM library_index WHERE {where} LIMIT ?"
        matches = conn.execute(sql, params + [limit]).fetchall()
    conn.close()
    
    results = []
    for m in matches:
        try:
            # Use Archive Cache to avoid repeated slow file opens
            zname = m["zim_file"]
            if zname not in ZIM_ARCHIVES:
                # Keep cache small (max 5 open archives)
                if len(ZIM_ARCHIVES) >= 5:
                    ZIM_ARCHIVES.pop(next(iter(ZIM_ARCHIVES)))
                ZIM_ARCHIVES[zname] = ZimArchive(str(LIBRARY / zname))
            
            archive = ZIM_ARCHIVES[zname]
            entry = archive.get_entry_by_path(m["path"])
            raw = bytes(entry.get_item().content).decode('utf-8', 'ignore')
            # Extract clean snippet
            clean = re.sub(r'<[^>]+>', '', raw).strip()
            # Collapse whitespace
            clean = re.sub(r'\s+', ' ', clean)
            
            # Smarter Snippet: Find where the keywords appear
            best_snippet = ""
            search_low = clean.lower()
            found_at = -1
            for w in words:
                idx = search_low.find(w.lower())
                if idx != -1:
                    found_at = idx
                    break
            
            if found_at != -1:
                start_ptr = max(0, found_at - 100)
                end_ptr = min(len(clean), found_at + 400)
                best_snippet = ("..." if start_ptr > 0 else "") + clean[start_ptr:end_ptr] + "..."
            else:
                best_snippet = clean[:500] + "..."
            
            results.append({
                "title": m["title"],
                "snippet": best_snippet,
                "source": m["zim_file"],
                "type": "zim"
            })
        except Exception as e:
            print(f"[PiTutor] Search detail error: {e}")
            
    if not results and not matches:
        return [{"title":"No Results", "snippet":"Try different keywords.", "source":"Library", "type":"guide"}]
    return results

# ─────────────────────────────────────────────────────────────
def retrieve(question: str, k: int) -> List[dict]:
    results = []
    if index.ntotal > 0:
        q_vec = embedder.encode([question], normalize_embeddings=True).astype("float32")
        k_actual = min(k, index.ntotal)
        scores, ids = index.search(q_vec, k_actual)
        seen = set()
        for score, idx_id in zip(scores[0], ids[0]):
            if idx_id < 0 or idx_id >= len(metadata["chunks"]): continue
            c = metadata["chunks"][idx_id]
            key = (c["source"], c["page"])
            if key not in seen:
                seen.add(key)
                results.append({**c, "score": float(score)})
    
    if len(results) < k:
        try:
            lib_res = search_library(question, k - len(results))
            for lr in lib_res:
                if lr.get("type") == "zim":
                    results.append({
                        "text": lr["snippet"], "source": lr["source"], "page": 0,
                        "type": "zim", "score": 0.45
                    })
        except Exception as e:
            print(f"[PiTutor] Retrieval fallback error: {e}")
    return results

# ─────────────────────────────────────────────────────────────
# Hardware
# ─────────────────────────────────────────────────────────────
def cpu_temp():
    for p in ["/sys/class/thermal/thermal_zone0/temp",
              "/sys/class/thermal/thermal_zone1/temp"]:
        try: return int(Path(p).read_text().strip()) / 1000.0
        except: pass
    try:
        for v in psutil.sensors_temperatures().values():
            for e in v:
                if e.current > 0: return e.current
    except: pass
    return 45.0

def adaptive_params():
    """Returns inference params for current CPU temperature.
    Includes temp_c and model_type so callers can surface thermal decisions in the UI.
    """
    t = cpu_temp()
    if t < cfg["temp_warn"]:             # Cool  (<60C) — Q8, full quality
        return {"max_tokens": cfg["max_tokens_full"],    "top_k": cfg["top_k"],
                "ctx": 2048, "mode": "full",       "model_type": "Q8", "temp_c": float(round(t, 1))}
    elif t < cfg["temp_hot"]:            # Warm  (60-75C) — Q4, reduced
        return {"max_tokens": cfg["max_tokens_reduced"], "top_k": max(1,cfg["top_k"]-1),
                "ctx": 1024, "mode": "reduced",    "model_type": "Q4", "temp_c": float(round(t, 1))}
    else:                                # Hot   (>75C) — Q4, simplified
        return {"max_tokens": cfg["max_tokens_simple"],  "top_k": 1,
                "ctx": 512,  "mode": "simplified", "model_type": "Q4", "temp_c": float(round(t, 1))}

# ─────────────────────────────────────────────────────────────
# Prompts & parsers
# ─────────────────────────────────────────────────────────────
def rag_prompt(question, chunks):
    if not chunks:
        return (f"<|system|>\nYou are a helpful tutor. No documents uploaded yet."
                f" Ask the student to upload study materials.<|end|>\n<|user|>\n{question}<|end|>\n<|assistant|>\n")
    ctx = "\n---\n".join(c["text"] for c in chunks)
    return (f"<|system|>\nYou are a helpful, encouraging teacher. Your goal is to help the student learn concepts in the easiest possible way. "
            f"Always provide your explanation in clear, point-wise steps using standard Markdown bullet points (e.g., * Item). "
            f"Use **bold text** for key terms and separate points with double-newlines for better readability. "
            f"Answer using ONLY the provided context. If not in context, say so gracefully.<|end|>\n"
            f"<|user|>\nContext:\n{ctx}\n\nQuestion: {question}<|end|>\n<|assistant|>\n")

def quiz_prompt(ctx, n=5):
    return (f"<|system|>\nGenerate exactly {n} MCQ questions. Format:\n"
            f"Q: question\nA) opt\nB) opt\nC) opt\nD) opt\nANS: letter\n\nSeparate with blank lines.<|end|>\n"
            f"<|user|>\nText:\n{ctx}<|end|>\n<|assistant|>\n")

def flashcard_prompt(ctx, n=8):
    return (f"<|system|>\nCreate exactly {n} flashcards. Format:\n"
            f"FRONT: term\nBACK: explanation\n---<|end|>\n"
            f"<|user|>\nText:\n{ctx}<|end|>\n<|assistant|>\n")

def summary_prompt(ctx):
    return (f"<|system|>\nSummarize the key points as bullet points starting with •. Be concise.<|end|>\n"
            f"<|user|>\nText:\n{ctx}<|end|>\n<|assistant|>\n")

def parse_quiz(raw):
    questions = []
    q, opts, ans = None, {}, None
    
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            if q and len(opts) >= 2 and ans:
                questions.append({"question": q, "options": opts, "answer": ans})
                q, opts, ans = None, {}, None
            continue
            
        m_q = re.match(r"^(?:Q:?|\d+\.)\s*(.+)", line, re.IGNORECASE)
        m_ans = re.match(r"^(?:ANS:|ANSWER:?)\s*([A-D])", line, re.IGNORECASE)
        m_opt = re.match(r"^([A-D])[\)\.]\s*(.+)", line, re.IGNORECASE)
        
        if m_q:
            if q and len(opts) >= 2 and ans:
                questions.append({"question": q, "options": opts, "answer": ans})
                opts, ans = {}, None
            q = m_q.group(1).strip()
        elif m_ans:
            ans = m_ans.group(1).upper()
        elif m_opt:
            opts[m_opt.group(1).upper()] = m_opt.group(2).strip()
            
    if q and len(opts) >= 2 and ans:
        questions.append({"question": q, "options": opts, "answer": ans})
        
    return questions[:8]

def parse_flashcards(raw):
    cards = []
    front, back = None, None
    
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("---"):
            if front and back:
                cards.append({"front": front, "back": back})
                front, back = None, None
            continue
            
        m_front = re.match(r"^FRONT:\s*(.+)", line, re.IGNORECASE)
        m_back = re.match(r"^BACK:\s*(.+)", line, re.IGNORECASE)
        
        if m_front:
            if front and back:
                cards.append({"front": front, "back": back})
                back = None
            front = m_front.group(1).strip()
        elif m_back:
            back = m_back.group(1).strip()
            
    if front and back:
        cards.append({"front": front, "back": back})
        
    return cards[:12]

# ─────────────────────────────────────────────────────────────
# FastAPI
# ─────────────────────────────────────────────────────────────
app = FastAPI(title="PiTutor v2")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class AskReq(BaseModel):
    question: str
    session_id: Optional[str] = None

class SessionCreate(BaseModel):
    name: Optional[str] = "New chat"

class StudyReq(BaseModel):
    doc_name: str
    n: Optional[int] = 5

class StudyResultIn(BaseModel):
    doc_name: str; type: str; score: int; total: int

class StudyResultPush(BaseModel):
    doc_name: str
    type: str  # 'quiz' or 'flashcards'
    score: int
    total: int

class SearchResult(BaseModel):
    title: str
    snippet: str
    source: str
    type: str

class SettingsIn(BaseModel):
    settings: dict

# ── Streaming chat ─────────────────────────────────────────
@app.post("/api/ask/stream")
async def ask_stream(req: AskReq):
    if not req.question.strip(): raise HTTPException(400, "Empty question")
    
    params = adaptive_params()
    active_llm = get_llm_for_mode(params["mode"])
    if active_llm is None: raise HTTPException(503, "Model not loaded — run setup.sh")

    chunks = retrieve(req.question, params["top_k"])
    sources = [{"file": c["source"], "page": c["page"]} for c in chunks if c.get("type") != "zim"]
    # Add library sources if present
    sources.extend([{"file": c["source"], "page": 0, "type": c["type"]} for c in chunks if c.get("type") == "zim"])

    prompt = rag_prompt(req.question, chunks)
    session_id = req.session_id or str(uuid.uuid4())
    collected = []

    conn = db()
    history = []
    if not conn.execute("SELECT id FROM sessions WHERE id=?", (session_id,)).fetchone():
        name = " ".join(req.question.split()[:5]).rstrip("?").title() or "New chat"
        conn.execute("INSERT INTO sessions VALUES (?,?,?,?,?)",
                     (session_id, name, time.time(), time.time(), 0))
    else:
        history = conn.execute("SELECT role, content FROM messages WHERE session_id=? ORDER BY created_at ASC LIMIT 10", (session_id,)).fetchall()
        
    conn.execute("INSERT INTO messages VALUES (?,?,?,?,?,?,?,?)",
                 (str(uuid.uuid4()), session_id, "user", req.question, "[]", 0, "full", time.time()))
    conn.execute("UPDATE sessions SET updated_at=?, message_count=message_count+1 WHERE id=?",
                 (time.time(), session_id))
    conn.commit(); conn.close()
    ai_id = str(uuid.uuid4())
    
    # Process history into prompt
    history_ctx = ""
    if history:
        history_ctx = "Recent conversation:\n"
        for msg in history[-4:]: # Use last 4 messages for context
            role = "Tutor" if msg["role"] == "assistant" else "Student"
            history_ctx += f"{role}: {msg['content']}\n"
    
    question_with_ctx = f"{history_ctx}\nStudent: {req.question}" if history_ctx else req.question
    prompt = rag_prompt(question_with_ctx, chunks)

    def generate():
        global queue_depth
        queue_depth += 1
        yield 'data: ' + json.dumps({'type':'queued','queue_pos':queue_depth,'model_hint':params['model_type'],'temp_c':params['temp_c']}) + '\n\n'
        start = time.time()
        try:
            with llm_lock:
                queue_depth = max(0, queue_depth - 1)
                live_p = adaptive_params()
                active_llm = _load_model_locked(live_p['mode'])
                if active_llm is None:
                    yield 'data: ' + json.dumps({'type':'error','msg':'Model not loaded — run setup.sh'}) + '\n\n'
                    return
                # Emit meta with thermal context for the UI thermal badge
                yield 'data: ' + json.dumps({'type':'meta','session_id':session_id,'sources':sources,'mode':live_p['mode'],'model_type':live_p['model_type'],'temp_c':live_p['temp_c']}) + '\n\n'
                stop_tokens = ['<|end|>', '<|user|>', '<|system|>']
                for chunk in active_llm(prompt, max_tokens=live_p['max_tokens'],
                                        temperature=cfg['temperature'], top_p=0.9,
                                        stream=True, stop=stop_tokens):
                    tok = chunk['choices'][0]['text']
                    if tok:
                        collected.append(tok)
                        yield 'data: ' + json.dumps({'type':'token','text':tok}) + '\n\n'
        except Exception as e:
            yield 'data: ' + json.dumps({'type':'error','msg':str(e)}) + '\n\n'
            return

        elapsed = round(time.time() - start, 1)
        full = ''.join(collected)
        final_temp = live_p['temp_c'] if 'live_p' in dir() else params['temp_c']
        final_model = live_p['model_type'] if 'live_p' in dir() else params['model_type']
        c2 = db()
        c2.execute('INSERT INTO messages VALUES (?,?,?,?,?,?,?,?)',
                   (ai_id, session_id, 'assistant', full, json.dumps(sources), elapsed, params['mode'], time.time()))
        c2.execute('UPDATE sessions SET updated_at=?, message_count=message_count+1 WHERE id=?',
                   (time.time(), session_id))
        c2.commit(); c2.close()
        yield 'data: ' + json.dumps({'type':'done','time_s':elapsed,'temp_c':final_temp,'model_type':final_model,'mode':params['mode']}) + '\n\n'

    return StreamingResponse(generate(), media_type="text/event-stream",
                             headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})

@app.post("/api/library/ask")
async def ask_library_stream(req: AskReq):
    """
    Experimental: Answers questions exclusively from the Offline Library (ZIM files).
    """
    if not req.question.strip(): raise HTTPException(400, "Empty question")
    
    params = adaptive_params()
    # For library search, we might want slightly more snippets to synthesize well
    chunks_raw = search_library(req.question, 5)
    chunks = []
    for lr in chunks_raw:
        if lr.get("type") == "zim":
            chunks.append({"text": lr["snippet"], "source": lr["source"], "page": 0})
    
    sources = [{"file": c["source"], "page": 0, "type": "zim"} for c in chunks]
    
    # Custom synthesis prompt for library
    prompt = (f"<|system|>\nYou are PiTutor, a friendly and helpful AI teacher. "
              f"Explain concepts to the student in the easiest possible way using point-wise Markdown steps. "
              f"Use * for bullet points and **bold** for emphasis. Separate main points with double-newlines. "
              f"Answer the question strictly using the provided encyclopedia snippets if possible. "
              f"If the answer is found in the snippets, start with 'Based on the local library...'. "
              f"If not in snippets, use your general knowledge but start with 'Note: I couldn't find a direct match in the library, but based on general knowledge...'. "
              f"Provide a clear, educational breakdown.<|end|>\n"
              f"<|user|>\nContext:\n" + "\n---\n".join(c["text"] for c in chunks) + 
              f"\n\nQuestion: {req.question}<|end|>\n<|assistant|>\n")

    session_id = req.session_id or str(uuid.uuid4())
    collected = []

    def generate():
        global queue_depth
        queue_depth += 1
        yield 'data: ' + json.dumps({'type':'queued','queue_pos':queue_depth,'model_hint':params['model_type'],'temp_c':params['temp_c']}) + '\n\n'
        start = time.time()
        try:
            with llm_lock:
                queue_depth = max(0, queue_depth - 1)
                live_p = adaptive_params()
                active_llm = _load_model_locked(live_p['mode'])
                if active_llm is None:
                    yield 'data: ' + json.dumps({'type':'error','msg':'Model not loaded — run setup.sh'}) + '\n\n'
                    return
                # Emit meta
                yield 'data: ' + json.dumps({'type':'meta','session_id':session_id,'sources':sources,'mode':live_p['mode'],'model_type':live_p['model_type'],'temp_c':live_p['temp_c']}) + '\n\n'
                stop_tokens = ['<|end|>', '<|user|>', '<|system|>']
                for chunk in active_llm(prompt, max_tokens=live_p['max_tokens'],
                                        temperature=cfg['temperature'], top_p=0.9,
                                        stream=True, stop=stop_tokens):
                    tok = chunk['choices'][0]['text']
                    if tok:
                        collected.append(tok)
                        yield 'data: ' + json.dumps({'type':'token','text':tok}) + '\n\n'
        except Exception as e:
            yield 'data: ' + json.dumps({'type':'error','msg':str(e)}) + '\n\n'
            return

        elapsed = round(time.time() - start, 1)
        yield 'data: ' + json.dumps({'type':'done','time_s':elapsed,'temp_c':params['temp_c'],'model_type':params['model_type'],'mode':params['mode']}) + '\n\n'

    return StreamingResponse(generate(), media_type="text/event-stream",
                             headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})

# ── Sessions ───────────────────────────────────────────────
@app.get("/api/sessions")
def get_sessions():
    c = db()
    rows = c.execute("SELECT * FROM sessions ORDER BY updated_at DESC LIMIT 100").fetchall()
    c.close(); return [dict(r) for r in rows]

@app.post("/api/sessions")
def create_session(body: SessionCreate):
    sid = str(uuid.uuid4()); c = db()
    c.execute("INSERT INTO sessions VALUES (?,?,?,?,?)", (sid, body.name, time.time(), time.time(), 0))
    c.commit(); c.close(); return {"id": sid, "name": body.name}

@app.delete("/api/sessions/{sid}")
def delete_session(sid: str):
    c = db()
    c.execute("DELETE FROM messages WHERE session_id=?", (sid,))
    c.execute("DELETE FROM sessions WHERE id=?", (sid,))
    c.commit(); c.close(); return {"status": "deleted"}

@app.get("/api/sessions/{sid}/messages")
def get_messages(sid: str):
    c = db()
    rows = c.execute("SELECT * FROM messages WHERE session_id=? ORDER BY created_at", (sid,)).fetchall()
    c.close(); return [dict(r) for r in rows]

@app.get("/api/sessions/{sid}/export")
def export_session(sid: str):
    c = db()
    session = c.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
    msgs = c.execute("SELECT * FROM messages WHERE session_id=? ORDER BY created_at", (sid,)).fetchall()
    c.close()
    if not session: raise HTTPException(404, "Session not found")
    lines = [f"PiTutor Export — {session['name']}", "="*60, ""]
    for m in msgs:
        role = "You" if m["role"] == "user" else "PiTutor"
        ts = datetime.fromtimestamp(m["created_at"]).strftime("%H:%M")
        lines += [f"[{ts}] {role}:", m["content"], ""]
        if m["role"] == "assistant" and m["sources"] != "[]":
            srcs = json.loads(m["sources"])
            if srcs: lines += ["Sources: " + ", ".join(f"{s['file']} p.{s['page']}" for s in srcs), ""]
    return StreamingResponse(iter(["\n".join(lines)]), media_type="text/plain",
        headers={"Content-Disposition": f"attachment; filename=pitutor-{sid[:8]}.txt"})

# ── Documents ──────────────────────────────────────────────
@app.get("/api/docs")
def list_docs(): return list(metadata["docs"].values())

@app.post("/api/docs/upload")
async def upload_doc(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"): raise HTTPException(400, "PDF only")
    safe_name = re.sub(r'[^a-zA-Z0-9_\-.]', '_', os.path.basename(file.filename))
    dest = DOCS / safe_name
    try:
        with open(dest, "wb") as f: shutil.copyfileobj(file.file, f)
        result = index_document(dest)
        return result
    except Exception as e:
        print(f"[PiTutor] Upload error: {e}")
        import traceback; traceback.print_exc()
        raise HTTPException(500, f"Indexing failed: {str(e)}")

@app.delete("/api/docs/{filename}")
def delete_doc(filename: str):
    global index, metadata
    dest = DOCS / filename
    if dest.exists(): dest.unlink()
    kept = [c for c in metadata["chunks"] if c["source"] != filename]
    new_index = faiss.IndexFlatIP(EMBED_DIM)
    if kept:
        vecs = embedder.encode([c["text"] for c in kept], normalize_embeddings=True,
                               show_progress_bar=False).astype("float32")
        new_index.add(vecs)
    metadata["chunks"] = kept; metadata["docs"].pop(filename, None)
    index = new_index; save_index(index, metadata)
    return {"status": "deleted"}

@app.get("/api/docs/search")
def search_docs(q: str = Query(..., min_length=2)):
    ql = q.lower()
    results = []
    for c in metadata["chunks"]:
        if ql in c["text"].lower():
            results.append({"source": c["source"], "page": c["page"], "excerpt": c["text"][:200]})
    return results[:20]

# ── Study tools ────────────────────────────────────────────
@app.post("/api/study/quiz")
def gen_quiz(req: StudyReq):
    chunks = [c for c in metadata["chunks"] if c["source"] == req.doc_name]
    if not chunks: raise HTTPException(404, "Document not indexed")
    import random as _r
    sample = _r.sample(chunks, min(6, len(chunks)))
    ctx = "\n---\n".join(c["text"] for c in sample)
    with llm_lock:
        p = adaptive_params()
        active_llm = _load_model_locked(p["mode"])
        if active_llm is None: raise HTTPException(503, "Model not loaded")
        stop_tokens = ['<|end|>', '<|user|>']
        raw = active_llm(quiz_prompt(ctx, req.n or 5), max_tokens=400, temperature=0.5,
                         stop=stop_tokens)["choices"][0]["text"]
    questions = parse_quiz(raw)
    if not questions: raise HTTPException(500, "Parse failed — try again")
    return {"questions": questions, "doc": req.doc_name, "model": p["model_type"], "temp_c": p["temp_c"]}

@app.post("/api/study/flashcards")
def gen_flashcards(req: StudyReq):
    chunks = [c for c in metadata["chunks"] if c["source"] == req.doc_name]
    if not chunks: raise HTTPException(404, "Document not indexed")
    import random as _r
    sample = _r.sample(chunks, min(5, len(chunks)))
    ctx = "\n---\n".join(c["text"] for c in sample)
    with llm_lock:
        p = adaptive_params()
        active_llm = _load_model_locked(p["mode"])
        if active_llm is None: raise HTTPException(503, "Model not loaded")
        stop_tokens = ['<|end|>', '<|user|>']
        raw = active_llm(flashcard_prompt(ctx, req.n or 8), max_tokens=300, temperature=0.5,
                         stop=stop_tokens)["choices"][0]["text"]
    cards = parse_flashcards(raw)
    if not cards: raise HTTPException(500, "Parse failed — try again")
    return {"cards": cards, "doc": req.doc_name, "model": p["model_type"], "temp_c": p["temp_c"]}

@app.post("/api/study/summary")
def gen_summary(req: StudyReq):
    chunks = [c for c in metadata["chunks"] if c["source"] == req.doc_name]
    if not chunks: raise HTTPException(404, "Document not indexed")
    step = max(1, len(chunks) // 8)
    sample = chunks[::step][:8]
    ctx = "\n---\n".join(c["text"] for c in sample)
    with llm_lock:
        p = adaptive_params()
        active_llm = _load_model_locked(p["mode"])
        if active_llm is None: raise HTTPException(503, "Model not loaded")
        stop_tokens = ['<|end|>', '<|user|>']
        raw = active_llm(summary_prompt(ctx), max_tokens=400, temperature=0.5,
                         stop=stop_tokens)["choices"][0]["text"].strip()
    return {"summary": raw, "doc": req.doc_name, "model": p["model_type"], "temp_c": p["temp_c"]}

@app.post("/api/study/results")
def save_result(r: StudyResultIn):
    c = db()
    c.execute("INSERT INTO study_results VALUES (?,?,?,?,?,?)",
              (str(uuid.uuid4()), r.doc_name, r.type, r.score, r.total, time.time()))
    c.commit(); c.close(); return {"status": "saved"}

@app.get("/api/study/results")
def get_results():
    c = db()
    rows = c.execute("SELECT * FROM study_results ORDER BY created_at DESC LIMIT 50").fetchall()
    c.close(); return [dict(r) for r in rows]

# ── System ─────────────────────────────────────────────────
_start = time.time()

@app.get("/api/system")
def system_status():
    mem = psutil.virtual_memory()
    p = adaptive_params()
    up = int(time.time() - _start)
    h, r = divmod(up, 3600); m = r // 60
    return {"temp_c": p["temp_c"], "cpu_percent": psutil.cpu_percent(interval=0.3),
            "ram_used_gb": round(mem.used/1024**3,1), "ram_total_gb": round(mem.total/1024**3,1),
            "ram_percent": mem.percent, "doc_count": len(metadata["docs"]),
            "chunk_count": len(metadata["chunks"]), "index_total": index.ntotal,
            "mode": p["mode"], "ctx": p["ctx"], "uptime": f"{h}h {m:02d}m",
            "model_loaded": current_model_type is not None, "active_model": current_model_type,
            "next_model": p["model_type"], "queue_depth": queue_depth}

@app.post("/api/study/results")
def save_study_result(req: StudyResultPush):
    c = db()
    res_id = str(uuid.uuid4())
    c.execute("INSERT INTO study_results VALUES (?,?,?,?,?,?)",
              (res_id, req.doc_name, req.type, req.score, req.total, time.time()))
    c.commit(); c.close()
    return {"status": "ok", "id": res_id}

@app.get("/api/admin/analytics")
def get_analytics():
    """Aggregates scores into a learning gap heatmap."""
    c = db()
    # Get document performance
    rows = c.execute("""
        SELECT doc_name, type, AVG(score * 100.0 / total) as avg_pct, COUNT(*) as attempts
        FROM study_results 
        GROUP BY doc_name, type
    """).fetchall()
    
    # Get recent global stats
    daily = c.execute("""
        SELECT strftime('%Y-%m-%d', datetime(created_at, 'unixepoch')) as date, COUNT(*) as count
        FROM messages WHERE role='user'
        GROUP BY date ORDER BY date LIMIT 7
    """).fetchall()
    
    c.close()
    return {
        "heatmap": [dict(r) for r in rows],
        "activity": [dict(r) for r in daily]
    }

@app.get("/api/library/stats")
def get_library_stats():
    """Returns count of valid .zim files."""
    try:
        files = list(LIBRARY.glob("*.zim"))
        # Filter out 404/truncated files (under 1KB)
        valid_files = [f for f in files if f.stat().st_size > 1024]
        return {"count": len(valid_files)}
    except Exception:
        return {"count": 0}

@app.get("/api/library/search")
def api_library_search(q: str = Query(...)):
    return search_library(q)

@app.get("/api/settings")
def get_settings_ep(): return load_cfg()

@app.post("/api/settings")
def update_settings(body: SettingsIn):
    global cfg
    cfg = {**load_cfg(), **body.settings}
    save_cfg(cfg); return {"status": "saved", "settings": cfg}

# ── Serve frontend ─────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def frontend():
    p = BASE / "index.html"
    return p.read_text() if p.exists() else "<h1>index.html not found</h1>"
