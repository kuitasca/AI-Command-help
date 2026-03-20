# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Is

A RAG (Retrieval-Augmented Generation) system that serves as a documentation assistant for **Itasca simulation software** (3DEC, FLAC3D, PFC). It combines structured command tree lookup with semantic vector search and a local LLM to answer user queries about simulation commands.

## Running the Application

```bash
python rag_command_help.py
```

On first run, it builds a ChromaDB vector database from the HTML docs in `./doc/` (takes significant time — ~10M chunks). Subsequent runs load the existing `./vector_db/`.

**Dependencies** (install manually — no requirements.txt):
- `chromadb`
- `sentence-transformers`
- `beautifulsoup4`
- `requests`

**External requirement**: Ollama must be running locally at `http://localhost:11434` with model `qwen3-coder:30b` loaded.

## Architecture

### Query Resolution Pipeline

1. **Keyword extraction** — `extract_keywords_with_llm()` uses the local LLM to strip natural language noise and isolate technical terms from the user query.
2. **Command tree lookup** — `CommandBuilder` (in `command_builderV2.py`) searches `commands.json` using a scoring algorithm and returns a matched command with typed syntax placeholders.
3. **Vector RAG** — If a command matches, top-3 chunks from ChromaDB are retrieved and formatted as the answer. If no command matches, top-5 chunks are fed to the LLM as fallback context.
4. **LLM fallback** — `ask_llm()` sends the question + retrieved context to Ollama; conversation history keeps the last 3 exchanges (6 messages).

### Key Files

| File | Role |
|------|------|
| `rag_command_help.py` | Main app: vector DB init, chunking, LLM calls, interactive loop |
| `command_builderV2.py` | `CommandBuilder` class — scores and traverses the `commands.json` tree |
| `commands.json` | 108 MB hierarchical command tree (titles, inputs, help URLs) |
| `out_commands.txt` | Tab-separated index of command IDs, HTML refs, and doc text |
| `doc/` | 400+ HTML documentation files for 3DEC, FLAC3D, PFC, etc. |

### Configuration Constants (top of `rag_command_help.py`)

```python
COMMAND_INDEX = "out_commands.txt"
DOC_ROOT = "./doc"
VECTOR_DB = "./vector_db"
EMBED_MODEL = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "qwen3-coder:30b"
OLLAMA_URL = "http://localhost:11434/api/chat"
```

### Command Scoring (command_builderV2.py)

- Exact match: +100 pts
- Substring match: +30 pts
- Per overlapping word: +10 pts
- Per unmatched title word: −1 pt

### Chunking Strategy

- Max 500 chars, min 40 chars per chunk
- Splits on blank lines; respects newlines
- Each chunk includes surrounding command context
