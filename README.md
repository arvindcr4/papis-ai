# Papis AI — Semantic Search for Your Paper Library

A `papis ai` plugin that gives you CLI-based semantic search and Q&A over your Papis library, using either OpenAI or local sentence-transformer embeddings.

This is inspired by `papis-qa` but built to work locally and avoid LanceDB.

## Features

- **`papis ai index`** — extract text from all PDFs, chunk, embed, and save an index (incremental by default; use `--rebuild` for a full rebuild)
- **`papis ai search "query"`** — semantic search with ranked chunks
- **`papis ai ask "question"`** — retrieve relevant chunks and answer via Groq (if `GROQ_API_KEY` is set)
- **`papis-add-index`** — convenience wrapper to `papis add` a paper and update the index in one step
- Cloud-sync ready: put `library/` and `data/papis-ai/` in Dropbox/Nextcloud/Syncthing

## Directory Layout

```
.
├── bin/                   # Convenience wrappers
│   ├── papis-add-index    # Add a paper and index in one step
│   ├── papis-ai-index
│   ├── papis-ai-search
│   └── papis-ai-ask
├── data/papis-ai/         # Vector index (cloud-syncable)
├── library/               # Papis paper library (cloud-syncable)
├── papis_ai/              # Plugin source
├── venv/                  # Python virtual environment
├── papis.config           # Papis configuration
└── pyproject.toml         # Plugin packaging
```

## Quick Start

```bash
cd /Users/arvind/papis-lancedb

# Add and index a paper in one step
./bin/papis-add-index --from arxiv 2509.02547v4 --batch

# Or add a local PDF manually
./venv/bin/papis -c papis.config add /path/to/paper.pdf -s title "Paper Title" -s author "Author Name" -s year 2026 --batch

# Index with OpenAI embeddings (requires OPENAI_API_KEY)
export OPENAI_API_KEY="your-key"
./bin/papis-ai-index --backend openai --model text-embedding-3-small

# Or index with local embeddings (no API key)
./bin/papis-ai-index --backend local --model all-MiniLM-L6-v2

# Search
./bin/papis-ai-search --backend openai "outer loop optimization"

# Ask (requires GROQ_API_KEY, otherwise shows retrieved context)
./bin/papis-ai-ask --backend openai "What is the 5x improvement?"
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | Required for OpenAI embeddings |
| `HF_TOKEN` | — | Optional, for higher HuggingFace rate limits when using local embeddings |
| `GROQ_API_KEY` | — | Optional, for LLM answers in `ai ask` |
| `PAPIS_LIBRARY` | `./library` | Papis library path |
| `PAPIS_AI_INDEX_DIR` | `./data/papis-ai` | Index directory |
| `PAPIS_AI_EMBEDDING_BACKEND` | `local` | Default backend: `local` or `openai` |

## Cloud Sync

Sync these two folders with your preferred cloud provider:
- `library/` — your papers and metadata
- `data/papis-ai/` — the vector index

On each machine, point `PAPIS_LIBRARY` and `PAPIS_AI_INDEX_DIR` to the synced folders and re-run `./bin/papis-ai-index` after adding new papers.

## Papis Commands

```bash
# List papers
./venv/bin/papis -c papis.config list

# Open a paper
./venv/bin/papis -c papis.config open "paper title"

# Export to BibTeX
./venv/bin/papis -c papis.config export --bibtex "paper title"
```

## Notes

- Indexing is incremental by default; only new or changed papers are re-embedded. Use `--rebuild` for a full rebuild.
- OpenAI embeddings cost a few cents per hundred pages.
- Local embeddings are free but require ~500 MB for the transformer model.
