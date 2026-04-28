# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Is

A RAG (Retrieval-Augmented Generation) system that serves as a documentation assistant for **Itasca simulation software** (3DEC, FLAC3D, PFC). It exposes a **FastAPI HTTP server** that combines semantic vector search, keyword-filtered command matching, and OpenAI LLM explanations to answer user queries about simulation commands.

## Running the Application

```bash
python rag_command_help_v7.py --host 127.0.0.1 --port 7432
```

On first run, it builds two ChromaDB vector databases from `commands.json` and `fish.json` (inside `./doc/`). Subsequent runs load the existing `./doc/vector_db_commandsjson/` and `./doc/vector_db_fishjson/`.

**Dependencies:**
- `chromadb`
- `sentence-transformers`
- `beautifulsoup4`
- `requests`
- `fastapi`
- `uvicorn`
- `pydantic`
- `python-dotenv` (optional)

**External requirement**: OpenAI API key must be set as `OPENAI_API_KEY` environment variable (or in a `.env` file).

## Architecture

### FastAPI Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Returns server readiness and init state |
| `/ask` | POST | Main query endpoint — accepts `{"query": "..."}` + optional `?db=commands\|fish` |
| `/shutdown` | POST | Graceful shutdown (requires `X-AIServer-Token` header if token configured) |

### Query Resolution Pipeline (`/ask`)

1. **Keyword extraction** — `extract_keywords_with_llm()` calls OpenAI to translate and normalize the user query into Itasca command keywords (handles multilingual input).
2. **Keyword normalization** — filters extracted keywords against `ALLOWED_COMMAND_TOKENS` / `ALLOWED_FISH_TOKENS` (built from the JSON tree).
3. **Semantic search** — `search_commands_semantically()` queries the `commands` ChromaDB collection for top-20 candidate command paths.
4. **Keyword filter** — `filter_by_keywords()` retains only candidates with ≥60% keyword overlap; falls back to top 50% if nothing meets threshold.
5. **Documentation context** — `get_context_from_vector_db()` retrieves top-3 chunks from the `command_docs` ChromaDB collection.
6. **OpenAI explanation** — `ask_openai()` sends matched command paths + doc context; conversation history keeps last 3 exchanges (6 messages).

### Key Files

| File | Role |
|------|------|
| `rag_command_help_v7.py` | FastAPI server: vector DB init, search pipeline, OpenAI calls, HTTP endpoints |
| `command_builderV2.py` | `CommandBuilder` class — scores and traverses the command JSON tree; `extract_allowed_words()` builds keyword allowlists |
| `doc/commands.json` | Hierarchical command tree for 3DEC/FLAC3D/PFC (cmdname, helpUrl, inputs, children) |
| `doc/fish.json` | Hierarchical FISH language command tree |
| `doc/vector_db_commandsjson/` | ChromaDB for commands (collections: `commands`, `command_docs`) |
| `doc/vector_db_fishjson/` | ChromaDB for fish (collections: `commands`, `command_docs`) |
| `doc/` | 400+ HTML documentation files referenced by helpUrl entries |

### Configuration Constants (top of `rag_command_help_v7.py`)

```python
DOC_ROOT = "./doc"                                         # relative to executable
COMMANDSJSON_VECTOR_DB = os.path.join(DOC_ROOT, "vector_db_commandsjson")
FISHJSON_VECTOR_DB     = os.path.join(DOC_ROOT, "vector_db_fishjson")
EMBED_MODEL   = "all-MiniLM-L6-v2"
OPENAI_MODEL  = "gpt-3.5-turbo"
OPENAI_URL    = "https://api.openai.com/v1/chat/completions"
```

### Command Scoring (`command_builderV2.py` — `_score_match`)

- Per overlapping query word: +10 pts
- Exact path == query: +100 pts
- Query is substring of path: +30 pts
- Per unmatched title word: −1 pt

Hyphenated tokens (e.g. `from-topography`) are matched when consecutive query words join with `-`.

### Initialization

Both `isCommands` and `isFish` indexes are initialized in parallel background threads on FastAPI startup. Each thread builds or loads two ChromaDB collections:
- `commands` — one document per command path (for semantic search)
- `command_docs` — one document per unique HTML doc file (for RAG context)
