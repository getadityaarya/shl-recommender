# SHL Assessment Recommender

Conversational agent that helps hiring managers find the right SHL Individual Test Solutions.

## Architecture

```
POST /chat  →  FastAPI (main.py)
                  │
                  ▼
             SHLAgent (agent.py)
            ┌────────────────────────────────┐
            │  1. Off-topic guard (regex)     │
            │  2. LLM intent extraction       │  ← Gemini 1.5 Flash
            │     (slots: role, level, types) │
            │  3. Catalog retrieval (TF-IDF)  │  ← CatalogRetriever
            │  4. Grounded reply generation   │  ← Gemini 1.5 Flash
            └────────────────────────────────┘
```

**Key design choices:**
- **Gemini 1.5 Flash** — free tier, fast (~2-5s), reliable JSON output
- **TF-IDF retrieval** — no embedding API dependency, runs in-process, handles the catalog size (50-200 items) well
- **Two-phase LLM call** — first extracts slots, then re-prompts with catalog context for grounded recommendations
- **Stateless API** — full history sent on every call, no server-side session state
- **Hard off-topic guard** — regex pre-filter before any LLM call to catch injection attempts cheaply

## Setup

### 1. Get a Gemini API key
Go to https://aistudio.google.com/ → Get API Key (free, no credit card needed)

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Build the catalog
The scraper fetches Individual Test Solutions from the SHL catalog.
If the site blocks automated scraping, a seed `catalog.json` with ~55 items is included.

```bash
python scraper.py   # optional — updates catalog.json from live site
```

### 4. Run locally
```bash
export GEMINI_API_KEY=your_key_here
uvicorn main:app --host 0.0.0.0 --port 8000
```

### 5. Test locally
```bash
export GEMINI_API_KEY=your_key_here
python test_local.py
```

### 6. Test the API
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "I am hiring a Java developer who works with stakeholders"},
      {"role": "assistant", "content": "What is the seniority level?"},
      {"role": "user", "content": "Mid-level, around 4 years"}
    ]
  }'
```

## Deploy to Render (free)

1. Push this folder to a GitHub repo
2. Go to https://render.com → New Web Service → connect your repo
3. Set environment variable `GEMINI_API_KEY` in Render dashboard
4. Build command: `pip install -r requirements.txt`
5. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
6. Health check path: `/health`

## API Reference

### GET /health
Returns `{"status": "ok"}` with HTTP 200.

### POST /chat

**Request:**
```json
{
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

**Response:**
```json
{
  "reply": "Got it. Here are 5 assessments...",
  "recommendations": [
    {"name": "Java 8 (New)", "url": "https://www.shl.com/...", "test_type": "K"},
    {"name": "OPQ32r", "url": "https://www.shl.com/...", "test_type": "P"}
  ],
  "end_of_conversation": false
}
```

- `recommendations` is empty when gathering context or refusing
- `end_of_conversation` is true only when the agent considers the task complete
- Max 10 recommendations per response
- All URLs come from the scraped catalog only

## Evaluation Coverage

The agent handles all required behaviors:

| Behavior | Implementation |
|----------|---------------|
| Clarify vague queries | LLM extracts slots; asks for missing info if `ready_to_recommend=false` |
| Recommend 1-10 from catalog | TF-IDF retrieval → top-10 formatted items |
| Refine mid-conversation | Stateless history re-processed on every call; intent=refine updates shortlist |
| Compare assessments | Catalog context injected; LLM answers from data, not prior |
| Stay in scope | Regex off-topic guard + LLM system prompt scope rules |
| No URL hallucination | All URLs come from `catalog.json`, never from LLM |
| Turn cap (≤8 turns) | History truncated to last 16 messages (8 turns) |
| 30s timeout | Gemini Flash is typically 2-5s; two-phase design stays well within limit |
