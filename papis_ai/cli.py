"""Papis AI plugin CLI."""

import os
from pathlib import Path

import click

from papis_ai import indexer, searcher


DEFAULT_LOCAL_MODEL = "all-MiniLM-L6-v2"
DEFAULT_OPENAI_MODEL = "text-embedding-3-small"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_OVERLAP = 200
DEFAULT_TOP_K = 10


def get_index_dir() -> Path:
    """Directory where the AI index is stored."""
    path = os.environ.get("PAPIS_AI_INDEX_DIR")
    if path:
        return Path(path)
    # Default to a cloud-syncable location inside the project
    return Path.home() / "papis-lancedb" / "data" / "papis-ai"


def default_model(backend: str) -> str:
    return DEFAULT_OPENAI_MODEL if backend == "openai" else DEFAULT_LOCAL_MODEL


@click.group("ai")
@click.pass_context
def cli(ctx):
    """Semantic search and Q&A over your Papis library."""
    ctx.ensure_object(dict)
    ctx.obj["index_dir"] = get_index_dir()


@cli.command()
@click.option("--backend", default="local", help="Embedding backend: 'local' or 'openai'")
@click.option("--model", default=None, help="Embedding model name")
@click.option("--chunk-size", default=DEFAULT_CHUNK_SIZE, help="Text chunk size")
@click.option("--overlap", default=DEFAULT_OVERLAP, help="Chunk overlap")
@click.option("--library", default=None, help="Papis library path")
@click.option("--rebuild", is_flag=True, help="Rebuild the entire index from scratch")
@click.pass_context
def index(ctx, backend, model, chunk_size, overlap, library, rebuild):
    """Index all PDFs in the Papis library (incremental by default)."""
    index_dir = ctx.obj["index_dir"]
    model = model or default_model(backend)
    if rebuild:
        indexer.build_index(
            index_dir=index_dir,
            library_dir=library,
            model_name=model,
            backend=backend,
            chunk_size=chunk_size,
            overlap=overlap,
        )
    else:
        indexer.incremental_index(
            index_dir=index_dir,
            library_dir=library,
            model_name=model,
            backend=backend,
            chunk_size=chunk_size,
            overlap=overlap,
        )


@cli.command()
@click.argument("query")
@click.option("-n", "--top-k", default=DEFAULT_TOP_K, help="Number of results")
@click.option("--backend", default="local", help="Embedding backend: 'local' or 'openai'")
@click.option("--model", default=None, help="Embedding model name")
@click.pass_context
def search(ctx, query, top_k, backend, model):
    """Semantic search over indexed papers."""
    index_dir = ctx.obj["index_dir"]
    model = model or default_model(backend)
    searcher.run_search(index_dir=index_dir, query=query, top_k=top_k, backend=backend, model_name=model)


@cli.command()
@click.argument("question")
@click.option("-n", "--top-k", default=5, help="Number of chunks to retrieve")
@click.option("--backend", default="local", help="Embedding backend: 'local' or 'openai'")
@click.option("--model", default=None, help="Embedding model name")
@click.pass_context
def ask(ctx, question, top_k, backend, model):
    """Ask a question over your papers. Uses Groq if GROQ_API_KEY is set."""
    index_dir = ctx.obj["index_dir"]
    model = model or default_model(backend)
    searcher.run_ask(index_dir=index_dir, question=question, top_k=top_k, backend=backend, model_name=model)


if __name__ == "__main__":
    cli()
