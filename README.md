# Research Harness

A multi-source research agent that takes a topic, plans a web research campaign,
fetches and extracts facts from multiple sources, verifies claims by corroboration,
and synthesizes a structured final report.

Built with Python 3.11+, Pydantic v2, FastAPI, LangGraph, Anthropic Claude, and Tavily.

---

## Architecture

### Compiled LangGraph (Phases 6–10)

```
                    ┌─────────────┐
       START ──────►│ check_cache │
                    └──────┬──────┘
                           │
              ┌────────────┴────────────┐
         cache hit                 cache miss
              │                         │
              ▼                         ▼
       ┌─────────────┐           ┌─────────────┐
       │ report_ready│           │    plan     │
       └─────────────┘           └──────┬──────┘
              │                         │
             END                        ▼
                                 ┌─────────────┐
                                 │   search    │
                                 └──────┬──────┘
                                        │
                                        ▼
                                 ┌─────────────┐
                                 │    read     │
                                 └──────┬──────┘
                                        │
                                        ▼
                                 ┌─────────────┐
                                 │   extract   │
                                 └──────┬──────┘
                                        │
                                        ▼
                                 ┌─────────────┐
                                 │   verify    │
                                 └──────┬──────┘
                                        │
               ┌────────────────────────┴────────────────────────┐
          low_conf + retries < depth                    verified or retries >= depth
               │                                                  │
               ▼                                                  ▼
        ┌─────────────┐                                   ┌─────────────┐
        │    plan     │◄── (narrowed query,               │  summarize  │
        └─────────────┘     retries += 1)                 └──────┬──────┘
                                                                 │
                                                                 ▼
                                                          ┌─────────────┐
                                                          │   report    │
                                                          └──────┬──────┘
                                                                 │
                                                                 ▼
                                                          ┌─────────────┐
                                                          │ report_ready│
                                                          └──────┬──────┘
                                                                 │
                                                                END
```

**Conditional edges:**
1. `check_cache` → `report_ready` (cache hit) **or** `plan` (cache miss)
2. `verify` → `plan` (low-confidence findings exist AND `retries < request.depth`) **or** `summarize` (otherwise)

**SqliteSaver checkpointer** makes every run resumable by `thread_id`.

---

## Project Structure

```
research_harness/
├── app.py                   # FastAPI app (POST /research, /research/stream)
├── config.py                # All tunables (LLM, Tavily, confidence, cache, etc.)
├── requirements.txt
├── .env.example
├── README.md
│
├── agent/
│   ├── controller.py        # Linear pipeline (Phases 1–5)
│   ├── graph.py             # LangGraph StateGraph (Phase 8)
│   ├── planner.py           # LLM → ResearchPlan
│   ├── researcher.py        # search() + read()
│   ├── extractor.py         # Chunk → LLM → Finding[]
│   ├── summarizer.py        # Verified findings → synthesis
│   ├── verifier.py          # Confidence scoring & split
│   └── report.py            # FinalReport assembly
│
├── llm/
│   └── client.py            # ONLY file importing anthropic SDK
│
├── tools/
│   ├── web_search.py        # Tavily wrapper → SearchResult[]
│   ├── webpage.py           # httpx HTML fetcher
│   └── parser.py            # trafilatura → Document
│
├── models/
│   ├── plan.py              # ResearchRequest, ResearchPlan
│   ├── source.py            # SearchResult, Document
│   ├── result.py            # Finding, FinalReport
│   └── state.py             # GraphState TypedDict
│
├── storage/
│   └── memory.py            # SQLite cache with TTL (Phase 6)
│
├── logs/
│   └── run_logger.py        # Structured run logger (Phase 7)
│
└── tests/
    ├── eval_questions.json  # 5–10 test topics + expected keywords
    └── test_pipeline.py     # End-to-end graph evaluation (Phase 10)
```

---

## Setup

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env and add your ANTHROPIC_API_KEY and TAVILY_API_KEY
   ```

3. **Run the linear pipeline (CLI)**
   ```bash
   cd research_harness
   python -m agent.controller --topic "quantum computing advances 2024" --depth 2 --max-sources 8
   ```

4. **Run the FastAPI server (after Phase 9)**
   ```bash
   uvicorn app:app --reload
   ```
   Then POST to `http://localhost:8000/research` with JSON body:
   ```json
   { "topic": "AI safety", "depth": 2, "max_sources": 10 }
   ```

---

## Configuration

All tunables are in [`config.py`](config.py):

| Variable | Default | Description |
|---|---|---|
| `LLM_MODEL` | `claude-sonnet-4-6` | Anthropic model name |
| `LLM_MAX_TOKENS` | `4096` | Max tokens per LLM response |
| `CHUNK_SIZE_CHARS` | `6000` | Document chunk size (~1500 tokens) |
| `DEDUP_SIMILARITY_THRESHOLD` | `0.85` | Claim deduplication cutoff |
| `CONFIDENCE_THRESHOLD` | `0.5` | Verified vs low-confidence split |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformer model for claim similarity |
| `SEMANTIC_SIMILARITY_THRESHOLD` | `0.65` | Cosine similarity cutoff for corroboration |
| `CACHE_TTL_SECONDS` | `86400` | SQLite cache TTL (24 hours) |
| `MAX_RETRIES` | `3` | Max verify→plan retry loops |

---

## Key Design Decisions

- **LLM isolation**: Only `llm/client.py` imports the Anthropic SDK.
- **Chunk size**: 6000 chars (~1500 tokens) balances context vs. LLM cost.
- **Confidence**: Semantic embedding similarity (sentence-transformers) for cross-source corroboration scoring (1=0.40, 2=0.75, 3+=0.95). Falls back to SequenceMatcher if sentence-transformers is unavailable.
- **Dedup**: SequenceMatcher ratio ≥ 0.85 removes near-identical claims.
- **Retry loop**: Capped at `request.depth` to prevent infinite loops.
- **Checkpointing**: SqliteSaver makes LangGraph runs resumable by `thread_id`.
