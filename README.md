# SHL Assessment Recommender

A conversational FastAPI agent that recommends SHL Individual Test Solutions.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Scrape the latest catalog
python scrape_catalog.py   # writes app/catalog.json

# 3. Set your Anthropic API key
export ANTHROPIC_API_KEY=sk-ant-...

# 4. Start the server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## API

### GET /health
```json
{"status": "ok"}
```

### POST /chat
**Request:**
```json
{
  "messages": [
    {"role": "user", "content": "I need to hire a Java developer"},
    {"role": "assistant", "content": "Sure, what seniority level?"},
    {"role": "user", "content": "Mid-level, 4 years experience"}
  ]
}
```

**Response:**
```json
{
  "reply": "Here are 5 assessments suited for a mid-level Java developer...",
  "recommendations": [
    {"name": "Java 8 (New)", "url": "https://www.shl.com/...", "test_type": "K"},
    {"name": "OPQ32r",       "url": "https://www.shl.com/...", "test_type": "P"}
  ],
  "end_of_conversation": false
}
```

## Deployment (Render)

1. Push this repo to GitHub
2. Create a new **Web Service** on [render.com](https://render.com)
3. Connect your GitHub repo
4. Set environment variable: `ANTHROPIC_API_KEY=sk-ant-...`
5. Render detects `render.yaml` automatically

The `/health` endpoint wakes a cold-start instance within 2 minutes.

## Run Evaluation

```bash
# Against local server
ENDPOINT=http://localhost:8000 python eval.py

# Against deployed service
ENDPOINT=https://your-service.onrender.com python eval.py
```

## Design Notes

### Architecture
- **Stateless API** — full conversation history sent on every request; no server-side session state
- **Single-stage LLM** — Claude claude-sonnet-4-20250514 with a compact catalog injected into the system prompt (no vector DB needed given catalog size ~60 entries)
- **Strict validation** — all returned URLs are cross-checked against the scraped catalog; hallucinated recommendations are dropped silently

### Agent Behaviors
| Scenario | Behavior |
|---|---|
| Vague query ("I need an assessment") | Asks 1 clarifying question |
| Role + level given | Recommends 1–10 grounded items |
| User adds constraints mid-conversation | Updates shortlist, doesn't restart |
| Comparison question | Answers from catalog descriptions only |
| Off-topic / injection | Refuses, returns empty recommendations |

### Catalog
- Source: `https://www.shl.com/solutions/products/product-catalog/` (type=1, Individual Test Solutions)
- Fallback: `app/catalog.json` (60 assessments, manually curated from SHL public docs)
- Run `scrape_catalog.py` to refresh from live site

### Trade-offs
- Chose direct prompt injection over vector RAG: catalog is small enough (~60 items, ~8k tokens) to fit entirely in context, giving the model perfect recall without retrieval errors
- Chose Claude claude-sonnet-4-20250514 over cheaper models: the structured JSON output requirement and the nuanced clarify/refuse/recommend decision tree benefit from a stronger model within the 30s timeout budget
