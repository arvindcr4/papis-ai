"""Search and ask over a local Papis AI index."""

import json
import os
import textwrap
from pathlib import Path
from typing import List, Dict, Any

import numpy as np

from papis_ai import embeddings as emb_module


def load_index(index_dir: Path) -> tuple:
    index_dir = Path(index_dir)
    meta_path = index_dir / "meta.json"
    chunks_path = index_dir / "chunks.json"
    embeddings_path = index_dir / "embeddings.npz"

    if not meta_path.exists() or not chunks_path.exists() or not embeddings_path.exists():
        raise FileNotFoundError(f"Index not found in {index_dir}. Run 'papis ai index' first.")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    embeddings = np.load(embeddings_path)["embeddings"]

    return meta, chunks, embeddings


def cosine_similarity(query_emb: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
    return np.dot(embeddings, query_emb).flatten()


def search(query: str, index_dir: Path, top_k: int = 10, backend: str = "local", model_name: str | None = None) -> List[Dict[str, Any]]:
    meta, chunks, embeddings = load_index(index_dir)
    backend = backend or meta.get("backend", "local")
    model_name = model_name or meta.get("model")

    embedder = emb_module.get_embedder(backend, model_name)
    query_emb = embedder.embed([query])[0]

    scores = cosine_similarity(query_emb, embeddings)
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        r = dict(chunks[idx])
        r["score"] = float(scores[idx])
        results.append(r)
    return results


def run_search(index_dir: Path, query: str, top_k: int, backend: str = "local", model_name: str | None = None):
    print(f"Searching: {query}\n")
    try:
        results = search(query, index_dir, top_k, backend, model_name)
    except FileNotFoundError as e:
        print(e)
        return

    if not results:
        print("No results found.")
        return

    for i, r in enumerate(results, 1):
        header = f"{i}. {r['title']}"
        if r.get("year"):
            header += f" ({r['year']})"
        print(header)
        print(f"   Authors: {r['authors']}")
        print(f"   Score: {r['score']:.4f}")
        print(f"   Path: {r['papis_path']}")
        snippet = textwrap.shorten(r['chunk_text'], width=300, placeholder="...")
        print(f"   {snippet}")
        print()


def run_ask(index_dir: Path, question: str, top_k: int, backend: str = "local", model_name: str | None = None):
    print(f"Question: {question}\n")
    try:
        results = search(question, index_dir, top_k, backend, model_name)
    except FileNotFoundError as e:
        print(e)
        return

    if not results:
        print("No relevant chunks found.")
        return

    context = "\n\n---\n\n".join(
        f"[Source: {r['title']} by {r['authors']}]\n{r['chunk_text']}" for r in results
    )

    if os.environ.get("GROQ_API_KEY"):
        try:
            from groq import Groq
            client = Groq(api_key=os.environ["GROQ_API_KEY"])
            response = client.chat.completions.create(
                model="kimi-k2-0905-preview",
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful research assistant. Answer the question using only the provided context from academic papers. Cite the sources.",
                    },
                    {
                        "role": "user",
                        "content": f"Context:\n{context}\n\nQuestion: {question}",
                    },
                ],
            )
            print(response.choices[0].message.content)
        except Exception as e:
            print(f"LLM answer failed: {e}", file=os.sys.stderr)
            print("\nRetrieved context:\n")
            run_search(index_dir, question, top_k, backend, model_name)
    else:
        print("GROQ_API_KEY not set. Showing retrieved context instead.\n")
        run_search(index_dir, question, top_k, backend, model_name)
