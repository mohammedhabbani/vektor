from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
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
import anthropic
from datetime import datetime

app = FastAPI(title="VEKTOR API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "")
FAISS_DIM = 384
INDEX_PATH = "/tmp/vektor_index.faiss"
META_PATH  = "/tmp/vektor_meta.json"

portfolios  = {}
faiss_index = None
chunks_meta = []
_embedder   = None

def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder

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

def fetch_prices(tickers):
    prices = {}
    try:
        data  = yf.download(tickers, period="1d", auto_adjust=True, progress=False)
        close = data["Close"] if "Close" in data.columns else data
        last  = close.iloc[-1] if len(close) > 0 else {}
        for t in tickers:
            try:   prices[t] = float(last[t]) if t in last else None
            except: prices[t] = None
    except Exception as e:
        print(f"yfinance error: {e}")
    return prices

def chunk_text(text, size=600, overlap=80):
    words, chunks, step = text.split(), [], size - overlap
    for i in range(0, len(words), step):
        c = " ".join(words[i:i+size])
        if c.strip(): chunks.append(c)
    return chunks

def embed_texts(texts):
    vecs = get_embedder().encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vecs.astype("float32")

def portfolio_to_context(pid):
    if pid not in portfolios: return "No portfolio loaded."
    pf  = portfolios[pid]
    pos = sorted(pf["positions"], key=lambda x: -x["weight"])
    pnl = sum(p["pnl"] for p in pos)
    lines = [
        f"PORTFOLIO: {pf.get('name','My Portfolio')}",
        f"Total Value: ${pf['total_value']:,.2f} | Total P&L: ${pnl:+,.2f} | Positions: {len(pos)}","",
        f"{'TICKER':<8} {'SHARES':>8} {'PRICE':>10} {'VALUE':>12} {'WEIGHT':>8} {'P&L':>10} {'P&L%':>7}  SECTOR",
    ]
    for p in pos:
        lines.append(f"{p['ticker']:<8} {p['shares']:>8.1f} {p['current_price']:>10.2f} "
            f"{p['market_value']:>12,.2f} {p['weight']:>7.1f}% {p['pnl']:>+10,.2f} {p['pnl_pct']:>+6.1f}%  {p['sector']}")
    return "\n".join(lines)

@app.get("/health")
def health():
    return {"status":"ok","version":"1.0.0","model":"claude-sonnet-4-20250514","timestamp":datetime.now().isoformat()}

@app.post("/portfolio/upload")
async def upload_portfolio(file: UploadFile = File(...)):
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
        df.columns = [c.strip().lower() for c in df.columns]
        if not {"ticker","shares","avg_cost"}.issubset(set(df.columns)):
            raise HTTPException(422, "CSV must contain: ticker, shares, avg_cost")
        tickers = [t.strip().upper() for t in df["ticker"].tolist()]
        prices  = fetch_prices(tickers)
        positions = []
        for _, row in df.iterrows():
            tk=row["ticker"].strip().upper(); sh=float(row["shares"]); ac=float(row["avg_cost"])
            cp=prices.get(tk) or ac; mv=sh*cp; cost=sh*ac
            positions.append({"ticker":tk,"name":NAME_MAP.get(tk,tk),"shares":sh,"avg_cost":ac,
                "current_price":cp,"market_value":mv,"weight":0,"pnl":mv-cost,
                "pnl_pct":((mv-cost)/cost*100) if cost else 0,"sector":SECTOR_MAP.get(tk,"Other")})
        total = sum(p["market_value"] for p in positions)
        for p in positions: p["weight"] = p["market_value"]/total*100 if total else 0
        pid = str(uuid.uuid4())
        portfolios[pid] = {"positions":positions,"total_value":total,"name":file.filename,"created":datetime.now().isoformat()}
        return {"portfolio_id":pid,"total_value":total,"position_count":len(positions),"positions":positions}
    except HTTPException: raise
    except Exception as e: raise HTTPException(422, str(e))

@app.post("/portfolio/sample")
def load_sample():
    sample = [("AAPL",150,165.),("MSFT",80,310.),("GOOGL",45,140.),("NVDA",60,450.),
              ("JPM",120,175.),("AMZN",55,170.),("META",70,320.),("JNJ",90,158.),
              ("TSLA",40,220.),("BRK-B",100,355.)]
    prices = fetch_prices([s[0] for s in sample])
    positions = []
    for tk,sh,ac in sample:
        cp=prices.get(tk) or ac; mv=sh*cp; cost=sh*ac
        positions.append({"ticker":tk,"name":NAME_MAP.get(tk,tk),"shares":sh,"avg_cost":ac,
            "current_price":cp,"market_value":mv,"weight":0,"pnl":mv-cost,
            "pnl_pct":(mv-cost)/cost*100,"sector":SECTOR_MAP.get(tk,"Other")})
    total = sum(p["market_value"] for p in positions)
    for p in positions: p["weight"] = p["market_value"]/total*100
    pid = str(uuid.uuid4())
    portfolios[pid] = {"positions":positions,"total_value":total,"name":"Sample Portfolio","created":datetime.now().isoformat()}
    return {"portfolio_id":pid,"total_value":total,"position_count":len(positions),"positions":positions}

@app.get("/portfolio/{pid}/summary")
def get_summary(pid: str):
    if pid not in portfolios: raise HTTPException(404, "Portfolio not found")
    pf=portfolios[pid]; pos=pf["positions"]; total=pf["total_value"]
    pnl=sum(p["pnl"] for p in pos); cost=sum(p["shares"]*p["avg_cost"] for p in pos)
    sectors={}
    for p in pos: sectors[p["sector"]]=sectors.get(p["sector"],0)+p["market_value"]
    return {"portfolio_id":pid,"total_value":total,"total_pnl":pnl,
            "total_pnl_pct":(pnl/cost*100) if cost else 0,"position_count":len(pos),
            "sectors":{k:v/total*100 for k,v in sectors.items()},
            "positions":sorted(pos,key=lambda x:-x["weight"])}

documents_store = {}

@app.post("/documents/ingest")
async def ingest_document(file: UploadFile = File(...), portfolio_id: str = Form(...)):
    global faiss_index, chunks_meta
    content = await file.read()
    text = content.decode("utf-8", errors="ignore")
    text = re.sub(r'\s+', ' ', text).strip()
    if len(text) < 50: raise HTTPException(422, "Could not extract text from document")
    chunks = chunk_text(text)
    if not chunks: raise HTTPException(422, "Document produced no chunks")
    idx=get_faiss_index(); vecs=embed_texts(chunks); start=idx.ntotal; idx.add(vecs)
    for i,c in enumerate(chunks):
        chunks_meta.append({"faiss_id":start+i,"portfolio_id":portfolio_id,
            "filename":file.filename,"chunk_index":i,"text":c})
    save_faiss()
    if portfolio_id not in documents_store: documents_store[portfolio_id]=[]
    doc_id=str(uuid.uuid4())
    documents_store[portfolio_id].append({"id":doc_id,"filename":file.filename,
        "chunk_count":len(chunks),"indexed_at":datetime.now().isoformat()})
    return {"document_id":doc_id,"filename":file.filename,"chunks_indexed":len(chunks),"status":"indexed"}

@app.get("/documents/{pid}")
def list_documents(pid: str):
    return documents_store.get(pid, [])

class ChatRequest(BaseModel):
    portfolio_id: str
    query: str
    anthropic_key: Optional[str] = ""
    history: Optional[list] = []

SYSTEM_PROMPT = """You are VEKTOR, an elite AI assistant for professional asset managers.

You have access to two data sources:

1. PORTFOLIO DATA (live positions and prices):
{portfolio_context}

2. DOCUMENT CONTEXT (retrieved from analyst's uploaded documents):
{doc_context}

Rules:
- Cite every factual claim: [source: portfolio_data] or [source: filename]
- Format numbers clearly with $ and % symbols
- Be concise, sharp, and professional
- If data is insufficient, say exactly what you are missing
- NEVER invent numbers beyond the provided context
- Use bullet points for multi-part answers"""

@app.post("/chat/query")
async def chat_query(req: ChatRequest):
    key = req.anthropic_key or ANTHROPIC_KEY
    if not key: raise HTTPException(400, "Anthropic API key required")
    pf_ctx=portfolio_to_context(req.portfolio_id)
    doc_ctx="No documents uploaded yet."; relevant_chunks=[]
    idx=get_faiss_index()
    if idx.ntotal > 0:
        try:
            q_vec=embed_texts([req.query]); k=min(5,idx.ntotal)
            dists,idxs=idx.search(q_vec,k*3); seen=[]
            for d,i in zip(dists[0],idxs[0]):
                if i<0 or len(seen)>=5: break
                m=chunks_meta[i]
                if m["portfolio_id"]==req.portfolio_id:
                    seen.append({"text":m["text"],"filename":m["filename"],"chunk_index":m["chunk_index"],"score":float(d)})
            if seen:
                doc_ctx="\n\n".join(f'[Source: {c["filename"]}, chunk {c["chunk_index"]+1}]\n{c["text"]}' for c in seen)
                relevant_chunks=seen
        except Exception as e: print(f"Retrieval error: {e}")
    system=SYSTEM_PROMPT.format(portfolio_context=pf_ctx,doc_context=doc_ctx)
    messages=[]
    for h in (req.history or [])[-6:]: messages.append({"role":h["role"],"content":h["content"]})
    messages.append({"role":"user","content":req.query})
    client=anthropic.Anthropic(api_key=key)
    resp=client.messages.create(model="claude-sonnet-4-20250514",max_tokens=1024,system=system,messages=messages)
    return {"answer":resp.content[0].text,"sources":list({c["filename"] for c in relevant_chunks}),
            "chunks_used":len(relevant_chunks),"tokens_used":resp.usage.input_tokens+resp.usage.output_tokens}

app.mount("/", StaticFiles(directory="/app/frontend", html=True), name="frontend")
