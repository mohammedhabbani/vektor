# VEKTOR — AI Portfolio Intelligence

> RAG-powered asset management assistant. Upload your portfolio + documents, ask anything, get cited answers grounded in your real data.

## Live Demo

Deploy in 5 minutes on Render (free tier):

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy)

---

## Quick Start (Local)

```bash
git clone <your-repo-url>
cd vektor

# Set your OpenAI key
export OPENAI_API_KEY=sk-...

# Run with Docker
docker build -t vektor .
docker run -p 8000:8000 -e OPENAI_API_KEY=$OPENAI_API_KEY vektor

# Open http://localhost:8000
```

Or without Docker:
```bash
pip install -r backend/requirements.txt
cd backend
uvicorn main:app --reload --port 8000
# Open http://localhost:8000
```

---

## Deploy to Render (Free — Get a Public URL)

1. Push this repo to GitHub
2. Go to https://render.com → New → Web Service
3. Connect your GitHub repo
4. Settings:
   - **Environment**: Docker
   - **Dockerfile path**: `./Dockerfile`
   - **Plan**: Free
5. Add environment variable: `OPENAI_API_KEY` = your key
6. Click **Deploy** → get your `https://vektor-app.onrender.com` URL

---

## Features

- **Portfolio ingestion** — upload CSV (ticker, shares, avg_cost) → live prices via Yahoo Finance
- **Document RAG** — upload TXT/PDF → chunked, embedded (OpenAI), stored in FAISS
- **GPT-4o chat** — answers grounded in your portfolio + documents, with citations
- **Dashboard** — holdings table, sector allocation, P&L metrics, Chart.js visualizations
- **Sample portfolio** — 10 US equities pre-loaded for instant demo

## CSV Format

```csv
ticker,shares,avg_cost
AAPL,150,165.00
MSFT,80,310.00
NVDA,60,450.00
```

## Tech Stack

| Layer | Tech |
|---|---|
| Backend | FastAPI + Python 3.11 |
| AI / LLM | GPT-4o via OpenAI API |
| Embeddings | text-embedding-3-small |
| Vector DB | FAISS (in-process) |
| Market Data | yfinance (free) |
| Frontend | Vanilla HTML/CSS/JS + Chart.js |
| Deployment | Docker → Render |

## API Endpoints

```
POST /portfolio/upload     Upload CSV portfolio
POST /portfolio/sample     Load sample 10-stock portfolio
GET  /portfolio/{id}/summary  Get analytics
POST /documents/ingest     Upload + index document
GET  /documents/{id}       List indexed documents
POST /chat/query           RAG chat query
GET  /health               Health check
```

## Architecture

```
User → Frontend (HTML/JS)
         │
         ▼
    FastAPI Backend
    ├── Portfolio Service  ← yfinance prices
    ├── RAG Pipeline       ← FAISS + OpenAI embeddings
    └── LLM Service        ← GPT-4o synthesis
```

---

Built with ❤ as a VEKTOR MVP. Start conversations, not spreadsheets.
