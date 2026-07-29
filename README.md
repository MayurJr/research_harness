# Research Harness

A highly concurrent, multi-source research agent that takes a topic, plans a web research campaign, fetches and extracts facts from multiple sources concurrently, verifies claims by corroboration, and synthesizes a structured final report.

Built with Python 3.11+, Pydantic v2, FastAPI, LangGraph, and Tavily. Supports LLMs from **Anthropic, Groq, Google Gemini, Ollama, and HuggingFace**.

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
                                 │    read     │ (Concurrent fetching)
                                 └──────┬──────┘
                                        │
                                        ▼
                                 ┌─────────────┐
                                 │   extract   │ (Concurrent batch extraction)
                                 └──────┬──────┘
                                        │
                                        ▼
                                 ┌─────────────┐
                                 │   verify    │ (sentence-transformers pre-warmed)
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
                                                          │   report    │ (Concurrent assembly)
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
│   ├── controller.py        # Linear pipeline (Phases 1–5) with background pre-warming
│   ├── graph.py             # LangGraph StateGraph (Phase 8)
│   ├── planner.py           # LLM → ResearchPlan
│   ├── researcher.py        # Concurrent web search & fetch
│   ├── extractor.py         # Concurrent batched chunk extraction
│   ├── summarizer.py        # Verified findings → synthesis
│   ├── verifier.py          # Confidence scoring via embeddings
│   └── report.py            # Concurrent 2-phase FinalReport assembly
│
├── llm/
│   ├── client.py            # Multi-provider LLM client
│   └── tracker.py           # Token usage and cost tracking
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
├── logs/                    # Output directory for token/cost tracking logs
│
└── tests/
    ├── eval_questions.json  
    └── test_pipeline.py     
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
   # Edit .env and add your API keys:
   # ANTHROPIC_API_KEY, GROQ_API_KEY, GEMINI_API_KEY, HF_TOKEN, or TAVILY_API_KEY
   ```

3. **Run the linear pipeline (CLI)**
   ```bash
   cd research_harness
   # Auto-detects the first available provider:
   python -m agent.controller --topic "quantum computing advances 2024" --depth 2 --max-sources 8
   
   # Or specify explicitly:
   python -m agent.controller --provider ollama --topic "quantum computing"
   python -m agent.controller --provider huggingface --topic "quantum computing"
   ```

4. **Run the FastAPI server (after Phase 9)**
   ```bash
   uvicorn app:app --reload
   ```

---

## Configuration

All tunables are in [`config.py`](config.py):

| Variable | Default | Description |
|---|---|---|
| `DEFAULT_MODELS` | dict | Default models for anthropic, groq, gemini, ollama, huggingface |
| `DEFAULT_MAX_TOKENS` | dict | Max output tokens respecting provider limits |
| `CHUNK_SIZE_BY_PROVIDER` | dict | Document chunk sizes tailored to avoid HTTP 413 limits |
| `DEDUP_SIMILARITY_THRESHOLD` | `0.85` | Claim deduplication cutoff |
| `CONFIDENCE_THRESHOLD` | `0.5` | Verified vs low-confidence split |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformer model for claim similarity |
| `SEMANTIC_SIMILARITY_THRESHOLD` | `0.65` | Cosine similarity cutoff for corroboration |
| `COST_PER_1K_TOKENS` | dict | Cost rates for token logging |

---

## Key Design Decisions

- **Multi-Provider LLM Isolation**: Only `llm/client.py` interacts with APIs. It abstracts Anthropic, Groq, Gemini, Ollama, and HuggingFace under a unified `generate()` method.
- **High Concurrency**: The pipeline utilizes `ThreadPoolExecutor` heavily to eliminate I/O bottlenecks. Webpage fetching, document chunk extraction, and final report assembly sections are all executed concurrently.
- **Pre-warming**: The `all-MiniLM-L6-v2` sentence-transformer model is loaded asynchronously in a background thread early in the pipeline so it is ready instantly for the verification phase.
- **Confidence Scoring**: Semantic embedding similarity (sentence-transformers) for cross-source corroboration scoring (1=0.40, 2=0.75, 3+=0.95). 
- **Token & Cost Tracking**: Every LLM call logs prompt and completion tokens, categorized by phase (Planning, Extraction, Synthesis, Report Assembly). Cost is calculated dynamically and dumped to timestamped `.log` files in the `logs/` directory.
- **Checkpointing**: SqliteSaver makes LangGraph runs resumable by `thread_id`.
