from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import pandas as pd
import yfinance as yf
import numpy as np
import faiss
import json
import os
import io
import uuid
import re
from typing import List, Optional
from openai import OpenAI
from datetime import datetime

app = FastAPI(title="VEKTOR API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Config ────────────────────────────────────────────────────────────
OPENAI_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "")
FAISS_DIM = 1536
INDEX_PATH = "/tmp/vektor_index.faiss"
META_PATH = "/tmp/vektor_meta.json"

# ── In-memory state (per-process, fine for MVP) ───────────────────────
portfolios = {}   # portfolio_id -> dict
faiss_index = None
chunks_meta = []

def get_faiss_index():
    global faiss_index, chunks_meta
    if faiss_index is None:
        if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
            faiss_index = faiss.read_index(INDEX_PATH)
            with open(META_PATH) as f:
                chunks_meta = json.load(f)
        else:
            faiss_index = faiss.IndexFlatIP(FAISS_DIM)
            chunks_meta = []
    return faiss_index

def save_faiss():
    faiss.write_index(faiss_index, INDEX_PATH)
    with open(META_PATH, "w") as f:
        json.dump(chunks_meta, f)

# ── Helpers ───────────────────────────────────────────────────────────
SECTOR_MAP = {
    "AAPL":"Technology","MSFT":"Technology","GOOGL":"Communication",
    "NVDA":"Technology","JPM":"Financials","AMZN":"Consumer Disc.",
    "META":"Communication","JNJ":"Healthcare","TSLA":"Consumer Disc.",
    "BRK-B":"Financials","AMGN":"Healthcare","V":"Financials",
    "MA":"Financials","PG":"Consumer Staples","HD":"Consumer Disc.",
}
NAME_MAP = {
    "AAPL":"Apple Inc.","MSFT":"Microsoft Corp.","GOOGL":"Alphabet Inc.",
    "NVDA":"NVIDIA Corp.","JPM":"JPMorgan Chase","AMZN":"Amazon.com",
    "META":"Meta Platforms","JNJ":"Johnson & Johnson","TSLA":"Tesla Inc.",
    "BRK-B":"Berkshire Hathaway","AMGN":"Amgen Inc.","V":"Visa Inc.",
    "MA":"Mastercard","PG":"Procter & Gamble","HD":"Home Depot",
}

def fetch_prices(tickers: List[str]) -> dict:
    prices = {}
    try:
        raw = yf.download(tickers, period="1d", auto_adjust=True, progress=False)
        if "Close" in raw.columns:
            last = raw["Close"].iloc[-1]
            for t in tickers:
                try:
                    prices[t] = float(last[t]) if t in last else None
                except:
                    prices[t] = None
        elif len(tickers) == 1:
            prices[tickers[0]] = float(raw["Close"].iloc[-1])
    except Exception as e:
        print(f"yfinance error: {e}")
    return prices

def chunk_text(text: str, size=700, overlap=80) -> List[str]:
    words = text.split()
    chunks, step = [], size - overlap
    for i in range(0, len(words), step):
        c = " ".join(words[i:i+size])
        if c.strip():
            chunks.append(c)
    return chunks

def embed_texts(texts: List[str], api_key: str) -> np.ndarray:
    client = OpenAI(api_key=api_key)
    resp = client.embeddings.create(model="text-embedding-3-small", input=texts)
    vecs = np.array([r.embedding for r in resp.data], dtype="float32")
    faiss.normalize_L2(vecs)
    return vecs

def portfolio_to_context(pid: str) -> str:
    if pid not in portfolios:
        return "No portfolio loaded."
    pf = portfolios[pid]
    positions = sorted(pf["positions"], key=lambda x: -x["weight"])
    total = pf["total_value"]
    pnl = sum(p["pnl"] for p in positions)
    lines = [
        f"PORTFOLIO: {pf.get('name','My Portfolio')}",
        f"Total Value: ${total:,.2f} | Total P&L: ${pnl:+,.2f} | Positions: {len(positions)}",
        "",
        f"{'TICKER':<8} {'SHARES':>8} {'PRICE':>10} {'VALUE':>12} {'WEIGHT':>8} {'P&L':>10} {'P&L%':>7}  SECTOR",
    ]
    for p in positions:
        lines.append(
            f"{p['ticker']:<8} {p['shares']:>8.1f} {p['current_price']:>10.2f} "
            f"{p['market_value']:>12,.2f} {p['weight']:>7.1f}% {p['pnl']:>+10,.2f} "
            f"{p['pnl_pct']:>+6.1f}%  {p['sector']}"
        )
    return "\n".join(lines)

# ── Routes ────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "version": "1.0.0", "timestamp": datetime.now().isoformat()}

# Portfolio
class PortfolioUploadResponse(BaseModel):
    portfolio_id: str
    total_value: float
    position_count: int
    positions: list

@app.post("/portfolio/upload")
async def upload_portfolio(file: UploadFile = File(...)):
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
        df.columns = [c.strip().lower() for c in df.columns]
        required = {"ticker", "shares", "avg_cost"}
        if not required.issubset(set(df.columns)):
            raise HTTPException(422, f"CSV must contain: {required}")
        tickers = [t.strip().upper() for t in df["ticker"].tolist()]
        prices = fetch_prices(tickers)
        positions = []
        for _, row in df.iterrows():
            tk = row["ticker"].strip().upper()
            sh = float(row["shares"])
            ac = float(row["avg_cost"])
            cp = prices.get(tk) or ac
            mv = sh * cp
            cost = sh * ac
            positions.append({
                "ticker": tk,
                "name": NAME_MAP.get(tk, tk),
                "shares": sh,
                "avg_cost": ac,
                "current_price": cp,
                "market_value": mv,
                "weight": 0,
                "pnl": mv - cost,
                "pnl_pct": ((mv - cost) / cost * 100) if cost else 0,
                "sector": SECTOR_MAP.get(tk, "Other"),
            })
        total = sum(p["market_value"] for p in positions)
        for p in positions:
            p["weight"] = (p["market_value"] / total * 100) if total else 0
        pid = str(uuid.uuid4())
        portfolios[pid] = {"positions": positions, "total_value": total,
                           "name": file.filename, "created": datetime.now().isoformat()}
        return {"portfolio_id": pid, "total_value": total,
                "position_count": len(positions), "positions": positions}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(422, str(e))

@app.post("/portfolio/sample")
def load_sample():
    sample = [
        ("AAPL", 150, 165.00), ("MSFT", 80, 310.00), ("GOOGL", 45, 140.00),
        ("NVDA", 60, 450.00), ("JPM", 120, 175.00), ("AMZN", 55, 170.00),
        ("META", 70, 320.00), ("JNJ", 90, 158.00), ("TSLA", 40, 220.00),
        ("BRK-B", 100, 355.00),
    ]
    tickers = [s[0] for s in sample]
    prices = fetch_prices(tickers)
    positions = []
    for tk, sh, ac in sample:
        cp = prices.get(tk) or ac
        mv = sh * cp
        cost = sh * ac
        positions.append({
            "ticker": tk, "name": NAME_MAP.get(tk, tk),
            "shares": sh, "avg_cost": ac, "current_price": cp,
            "market_value": mv, "weight": 0,
            "pnl": mv - cost, "pnl_pct": ((mv - cost) / cost * 100),
            "sector": SECTOR_MAP.get(tk, "Other"),
        })
    total = sum(p["market_value"] for p in positions)
    for p in positions:
        p["weight"] = p["market_value"] / total * 100
    pid = str(uuid.uuid4())
    portfolios[pid] = {"positions": positions, "total_value": total,
                       "name": "Sample Portfolio", "created": datetime.now().isoformat()}
    return {"portfolio_id": pid, "total_value": total,
            "position_count": len(positions), "positions": positions}

@app.get("/portfolio/{pid}/summary")
def get_summary(pid: str):
    if pid not in portfolios:
        raise HTTPException(404, "Portfolio not found")
    pf = portfolios[pid]
    positions = pf["positions"]
    total = pf["total_value"]
    pnl = sum(p["pnl"] for p in positions)
    cost = sum(p["shares"] * p["avg_cost"] for p in positions)
    sectors = {}
    for p in positions:
        sectors[p["sector"]] = sectors.get(p["sector"], 0) + p["market_value"]
    return {
        "portfolio_id": pid,
        "total_value": total,
        "total_pnl": pnl,
        "total_pnl_pct": (pnl / cost * 100) if cost else 0,
        "position_count": len(positions),
        "sectors": {k: v / total * 100 for k, v in sectors.items()},
        "positions": sorted(positions, key=lambda x: -x["weight"]),
    }

# Documents
documents_store = {}  # pid -> list of doc info

@app.post("/documents/ingest")
async def ingest_document(
    file: UploadFile = File(...),
    portfolio_id: str = Form(...),
    openai_key: str = Form(""),
):
    global faiss_index, chunks_meta
    key = openai_key or OPENAI_KEY
    if not key:
        raise HTTPException(400, "OpenAI API key required for document indexing")
    content = await file.read()
    try:
        text = content.decode("utf-8", errors="ignore")
    except:
        text = content.decode("latin-1", errors="ignore")
    text = re.sub(r'\s+', ' ', text).strip()
    if len(text) < 50:
        raise HTTPException(422, "Could not extract text from document")
    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(422, "Document produced no chunks")
    idx = get_faiss_index()
    vecs = embed_texts(chunks, key)
    start = idx.ntotal
    idx.add(vecs)
    for i, c in enumerate(chunks):
        chunks_meta.append({
            "faiss_id": start + i,
            "portfolio_id": portfolio_id,
            "filename": file.filename,
            "chunk_index": i,
            "text": c,
        })
    save_faiss()
    if portfolio_id not in documents_store:
        documents_store[portfolio_id] = []
    doc_id = str(uuid.uuid4())
    documents_store[portfolio_id].append({
        "id": doc_id, "filename": file.filename,
        "chunk_count": len(chunks), "indexed_at": datetime.now().isoformat(),
    })
    return {"document_id": doc_id, "filename": file.filename,
            "chunks_indexed": len(chunks), "status": "indexed"}

@app.get("/documents/{pid}")
def list_documents(pid: str):
    return documents_store.get(pid, [])

# Chat
class ChatRequest(BaseModel):
    portfolio_id: str
    query: str
    openai_key: Optional[str] = ""
    history: Optional[list] = []

SYSTEM_PROMPT = """You are VEKTOR, an elite AI assistant for professional asset managers.

You have access to two data sources:

1. PORTFOLIO DATA (always available - live prices and positions):
{portfolio_context}

2. DOCUMENT CONTEXT (retrieved from analyst's uploaded documents):
{doc_context}

Response rules:
- Cite every factual claim: [source: portfolio_data] or [source: filename]
- Format numbers clearly with $ and % symbols
- Be concise, sharp, and professional
- If data is insufficient, say exactly what you're missing
- NEVER invent or extrapolate numbers beyond the provided context
- Use bullet points for multi-part answers
- Highlight key risks and opportunities proactively"""

@app.post("/chat/query")
async def chat_query(req: ChatRequest):
    key = req.openai_key or OPENAI_KEY
    if not key:
        raise HTTPException(400, "OpenAI API key required")
    pf_ctx = portfolio_to_context(req.portfolio_id)
    # Retrieve relevant doc chunks
    doc_ctx = "No documents uploaded."
    relevant_chunks = []
    idx = get_faiss_index()
    if idx.ntotal > 0 and key:
        try:
            q_vec = embed_texts([req.query], key)
            k = min(5, idx.ntotal)
            dists, idxs = idx.search(q_vec, k * 3)
            seen = []
            for d, i in zip(dists[0], idxs[0]):
                if i < 0 or len(seen) >= 5:
                    break
                m = chunks_meta[i]
                if m["portfolio_id"] == req.portfolio_id:
                    seen.append({"text": m["text"], "filename": m["filename"],
                                 "chunk_index": m["chunk_index"], "score": float(d)})
            if seen:
                doc_ctx = "\n\n".join(
                    f'[Source: {c["filename"]}, chunk {c["chunk_index"]+1}]\n{c["text"]}'
                    for c in seen
                )
                relevant_chunks = seen
        except Exception as e:
            print(f"Retrieval error: {e}")
    system = SYSTEM_PROMPT.format(portfolio_context=pf_ctx, doc_context=doc_ctx)
    messages = []
    for h in (req.history or [])[-6:]:
        messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": req.query})
    client = OpenAI(api_key=key)
    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "system", "content": system}] + messages,
        temperature=0.1,
        max_tokens=1000,
    )
    answer = resp.choices[0].message.content
    sources = list({c["filename"] for c in relevant_chunks})
    return {
        "answer": answer,
        "sources": sources,
        "chunks_used": len(relevant_chunks),
        "tokens_used": resp.usage.total_tokens,
    }

# Serve frontend
app.mount("/", StaticFiles(directory="/app/frontend", html=True), name="frontend")
