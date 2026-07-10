"""Build and save a local vector index over a Papis library."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import List, Dict, Any, Tuple

import fitz
import numpy as np
import yaml
from tqdm import tqdm

from papis_ai import embeddings as emb_module


DEFAULT_LIBRARY = Path.home() / "Documents" / "papers"
META_FILE = "meta.json"
CHUNKS_FILE = "chunks.json"
EMBEDDINGS_FILE = "embeddings.npz"


def find_papis_library() -> Path:
    """Find the default Papis library from Papis config or environment."""
    env = os.environ.get("PAPIS_LIBRARY")
    if env:
        return Path(env)
    # Try to read Papis config
    config_paths = [
        Path.home() / "Library" / "Application Support" / "papis" / "config",
        Path.home() / ".config" / "papis" / "config",
    ]
    for config_path in config_paths:
        if config_path.exists():
            try:
                import configparser
                cfg = configparser.ConfigParser()
                cfg.read(config_path)
                default = cfg.get("settings", "default-library", fallback=None)
                if default and cfg.has_section(default):
                    return Path(cfg.get(default, "dir"))
            except Exception:
                pass
    return DEFAULT_LIBRARY


def load_info(paper_dir: Path) -> Dict[str, Any]:
    info_path = paper_dir / "info.yaml"
    if not info_path.exists():
        return {}
    with open(info_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def find_pdf(paper_dir: Path) -> Path | None:
    info = load_info(paper_dir)
    files = info.get("files", [])
    for fname in files:
        if fname.lower().endswith(".pdf"):
            pdf = paper_dir / fname
            if pdf.exists():
                return pdf
    for ext in (".pdf", ".PDF"):
        for pdf in paper_dir.glob(f"*{ext}"):
            return pdf
    return None


def extract_text(pdf_path: Path) -> str:
    try:
        doc = fitz.open(pdf_path)
        texts = [page.get_text("text") for page in doc]
        doc.close()
        return "\n".join(texts)
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}", file=sys.stderr)
        return ""


def clean_text(text: str) -> str:
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    text = clean_text(text)
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            for sep in (". ", "\n", " "):
                pos = text.rfind(sep, start + chunk_size // 2, end)
                if pos != -1:
                    end = pos + len(sep)
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap
    return chunks


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def get_paper_dirs(library_dir: Path) -> List[Path]:
    if not library_dir.exists():
        return []
    return [d for d in library_dir.iterdir() if d.is_dir()]


def index_paper_dir(paper_dir: Path, chunk_size: int, overlap: int) -> List[Dict[str, Any]]:
    """Return chunks for a single paper directory."""
    info = load_info(paper_dir)
    pdf_path = find_pdf(paper_dir)
    if not pdf_path:
        return []

    text = extract_text(pdf_path)
    if not text.strip():
        return []

    title = info.get("title") or pdf_path.stem
    authors = info.get("author", "Unknown")
    if "author_list" in info:
        authors = ", ".join(f"{a.get('given', '')} {a.get('family', '')}".strip() for a in info["author_list"])
    elif isinstance(authors, list):
        authors = ", ".join(str(a) for a in authors)
    year = info.get("year") or ""
    tags = info.get("tags", [])
    if isinstance(tags, list):
        tags = ", ".join(tags)

    pdf_hash = file_hash(pdf_path)
    chunks = []
    for idx, chunk in enumerate(chunk_text(text, chunk_size, overlap)):
        chunks.append({
            "paper_id": paper_dir.name,
            "title": str(title),
            "authors": str(authors),
            "year": str(year),
            "tags": str(tags),
            "chunk_index": idx,
            "chunk_text": chunk,
            "source_file": str(pdf_path.name),
            "papis_path": str(paper_dir),
            "file_hash": pdf_hash,
        })
    return chunks


def build_chunks(library_dir: Path, chunk_size: int, overlap: int) -> List[Dict[str, Any]]:
    chunks = []
    for paper_dir in tqdm(get_paper_dirs(library_dir), desc="Reading papers"):
        chunks.extend(index_paper_dir(paper_dir, chunk_size, overlap))
    return chunks


def load_index(index_dir: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]], np.ndarray]:
    index_dir = Path(index_dir)
    with open(index_dir / META_FILE, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(index_dir / CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    embeddings = np.load(index_dir / EMBEDDINGS_FILE)["embeddings"]
    return meta, chunks, embeddings


def save_index(index_dir: Path, chunks: List[Dict[str, Any]], embeddings: np.ndarray, meta: Dict[str, Any]):
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    with open(index_dir / META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    with open(index_dir / CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)
    np.savez_compressed(index_dir / EMBEDDINGS_FILE, embeddings=embeddings)


def build_index(index_dir: Path, library_dir: str | None, model_name: str, backend: str, chunk_size: int, overlap: int):
    library_dir = Path(library_dir) if library_dir else find_papis_library()
    index_dir = Path(index_dir)

    print(f"Library: {library_dir}")
    print(f"Index dir: {index_dir}")
    print(f"Backend: {backend}")
    print(f"Model: {model_name}")

    print("Reading and chunking PDFs...")
    chunks = build_chunks(library_dir, chunk_size, overlap)
    if not chunks:
        print("No chunks found. Add papers to the Papis library first.")
        return

    print("Loading embedder...")
    embedder = emb_module.get_embedder(backend, model_name)

    print(f"Embedding {len(chunks)} chunks...")
    embeddings = embedder.embed([c["chunk_text"] for c in chunks])

    meta = {
        "backend": backend,
        "model": model_name,
        "dim": embedder.dim,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "num_chunks": len(chunks),
        "num_papers": len(set(c["paper_id"] for c in chunks)),
    }
    save_index(index_dir, chunks, embeddings, meta)
    print(f"Done. Indexed {len(chunks)} chunks from {meta['num_papers']} papers.")


def incremental_index(index_dir: Path, library_dir: str | None, model_name: str | None, backend: str | None, chunk_size: int | None, overlap: int | None):
    """Add only new or changed papers to an existing index."""
    library_dir = Path(library_dir) if library_dir else find_papis_library()
    index_dir = Path(index_dir)

    if not (index_dir / META_FILE).exists():
        print("No existing index found. Building from scratch...")
        build_index(index_dir, str(library_dir), model_name, backend, chunk_size, overlap)
        return

    meta, existing_chunks, existing_embeddings = load_index(index_dir)
    backend = backend or meta.get("backend", "local")
    model_name = model_name or meta.get("model")
    chunk_size = chunk_size or meta.get("chunk_size", 1000)
    overlap = overlap or meta.get("overlap", 200)

    print(f"Library: {library_dir}")
    print(f"Index dir: {index_dir}")
    print(f"Existing index: {len(existing_chunks)} chunks from {len(set(c['paper_id'] for c in existing_chunks))} papers")

    # Determine which papers are already indexed and unchanged
    indexed_hashes = {}
    for c in existing_chunks:
        indexed_hashes[c["paper_id"]] = c["file_hash"]

    new_chunks = []
    changed_paper_ids = set()

    for paper_dir in tqdm(get_paper_dirs(library_dir), desc="Scanning papers"):
        paper_id = paper_dir.name
        pdf_path = find_pdf(paper_dir)
        if not pdf_path:
            continue
        current_hash = file_hash(pdf_path)

        if paper_id in indexed_hashes and indexed_hashes[paper_id] == current_hash:
            continue

        if paper_id in indexed_hashes:
            print(f"Paper {paper_id} changed, re-indexing...")
            changed_paper_ids.add(paper_id)
        else:
            print(f"New paper {paper_id}, indexing...")

        paper_chunks = index_paper_dir(paper_dir, chunk_size, overlap)
        new_chunks.extend(paper_chunks)

    if not new_chunks and not changed_paper_ids:
        print("Index is already up to date.")
        return

    # Remove old chunks for changed papers
    kept_chunks = [c for c in existing_chunks if c["paper_id"] not in changed_paper_ids]
    kept_embeddings = existing_embeddings[[i for i, c in enumerate(existing_chunks) if c["paper_id"] not in changed_paper_ids]]

    all_chunks = kept_chunks + new_chunks

    print("Loading embedder...")
    embedder = emb_module.get_embedder(backend, model_name)

    print(f"Embedding {len(new_chunks)} new/changed chunks...")
    new_embeddings = embedder.embed([c["chunk_text"] for c in new_chunks])

    all_embeddings = np.vstack([kept_embeddings, new_embeddings]).astype(np.float32)

    meta = {
        "backend": backend,
        "model": model_name,
        "dim": embedder.dim,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "num_chunks": len(all_chunks),
        "num_papers": len(set(c["paper_id"] for c in all_chunks)),
    }
    save_index(index_dir, all_chunks, all_embeddings, meta)
    print(f"Done. Index now has {len(all_chunks)} chunks from {meta['num_papers']} papers.")
