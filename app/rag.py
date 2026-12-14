"""Retrieval (Stage 8+).

The corpus is data/papers/*.md (one document per catalogue paper, written by
scripts/build_corpus.py). Documents are cut into overlapping character windows, embedded with
OpenAI's text-embedding-3-small, and searched with an in-memory vector store. The store is built
on first use, never at import (embedding is an API call), and cached on disk per corpus content,
chunk settings and embedder in data/cache/vectors/ (gitignored), so a process re-embeds only when
the corpus or the settings change.
"""
import functools
import hashlib
import os
import threading
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "papers"
VECTOR_CACHE_DIR = ROOT / "data" / "cache" / "vectors"
EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_CHUNK_SIZE = 800
DEFAULT_OVERLAP = 150
TOP_K = 4

_stores: dict[tuple, InMemoryVectorStore] = {}
_build_lock = threading.Lock()


def load_chunks(folder: Path = CORPUS_DIR, size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP) -> list[Document]:
    """Overlapping character windows over every *.md file; the source is the file name
    (the arXiv id) and `start` the window's offset, so a hit can be traced to a passage.
    An empty or missing corpus is an error, not an empty index."""
    if not 0 <= overlap < size:
        raise ValueError(f"overlap must be in [0, size): size={size}, overlap={overlap}")
    docs = []
    step = size - overlap
    for path in sorted(Path(folder).glob("*.md")):
        text = path.read_text(encoding="utf-8", errors="replace")
        if not text.strip():
            continue
        for i in range(0, len(text), step):
            docs.append(Document(text[i:i + size], metadata={"source": path.stem, "start": i}))
            if i + size >= len(text):
                break
    if not docs:
        raise FileNotFoundError(f"no corpus documents in {folder}; run scripts/build_corpus.py")
    return docs


@functools.lru_cache(maxsize=1)
def _embeddings():
    """The embedding model, created once on first use. Tests pass their own (a deterministic fake)."""
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model=EMBEDDING_MODEL)


def _embedder_id(embeddings) -> str:
    """Identifies the embedder in cache keys: the model name, or the class and its size for fakes."""
    model = getattr(embeddings, "model", None)
    return str(model) if model else f"{type(embeddings).__name__}{getattr(embeddings, 'size', '')}"


def _corpus_fingerprint(folder: Path) -> str:
    h = hashlib.sha1()
    for path in sorted(Path(folder).glob("*.md")):
        h.update(path.name.encode()); h.update(path.read_bytes())
    return h.hexdigest()[:12]


def _usable(store, expected_chunks: int, embeddings) -> bool:
    """A loaded cache must hold the expected number of chunks with vectors of the embedder's size."""
    try:
        rows = store.store
        if not isinstance(rows, dict) or len(rows) != expected_chunks:
            return False
        dim = len(embeddings.embed_query("probe"))
        return all(len(r["vector"]) == dim for r in rows.values())
    except Exception:
        return False


def get_store(size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP, folder: Path = CORPUS_DIR,
              embeddings=None, cache_dir: Path | None | str = "default") -> InMemoryVectorStore:
    """The vector store for one chunking of the corpus, built once per process and cached on disk
    (keyed by corpus content, chunk settings and embedder). cache_dir None disables the disk
    cache; "default" uses VECTOR_CACHE_DIR as set at call time."""
    fingerprint = _corpus_fingerprint(folder)
    embedder = _embedder_id(embeddings) if embeddings is not None else EMBEDDING_MODEL
    key = (str(folder), fingerprint, size, overlap, embedder)
    if key in _stores:
        return _stores[key]
    with _build_lock:                                     # concurrent first calls embed once
        if key in _stores:
            return _stores[key]
        embeddings = embeddings or _embeddings()
        chunks = load_chunks(folder, size, overlap)
        if cache_dir == "default":
            cache_dir = VECTOR_CACHE_DIR
        cache = Path(cache_dir) / f"{fingerprint}_{size}_{overlap}_{embedder}.json" if cache_dir is not None else None
        if cache is not None and cache.exists():
            try:
                store = InMemoryVectorStore.load(str(cache), embeddings)
            except Exception:
                store = None                              # unreadable: rebuild
            if store is not None and _usable(store, len(chunks), embeddings):
                _stores[key] = store
                return store
        store = InMemoryVectorStore(embeddings)
        store.add_documents(chunks)
        if cache is not None:
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_suffix(f".{os.getpid()}.tmp")
                store.dump(str(tmp))
                os.replace(tmp, cache)                    # atomic: a reader never sees a partial file
            except OSError:
                pass
        _stores[key] = store
        return store


def retrieve_docs(query: str, k: int = TOP_K, size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP) -> list[dict]:
    """Top-k passages for a query: [{"source": arxiv_id, "start": offset, "score": float, "text": ...}].
    An empty query retrieves nothing (and makes no embedding call)."""
    if not query or not query.strip():
        return []
    store = get_store(size, overlap)
    return [{"source": d.metadata["source"], "start": d.metadata["start"], "score": round(float(s), 3),
             "text": d.page_content}
            for d, s in store.similarity_search_with_score(query, k=k)]


TOOL_PAPERS = 6          # Stage 13: distinct papers the tool returns (the best passage of each)


@tool
def search_abstracts(query: str) -> list[dict]:
    """Search the abstracts of the papers in the collection by meaning (not keywords). Returns
    the best-matching passage of each of the most relevant papers (up to six distinct papers)
    with their source arXiv id; cite a passage as [arxiv_id]. Use it to explain what a paper
    proposes or to find papers about an idea; use search_papers for titles, authors and short
    names. A returned paper is a candidate: list it as being about the topic only when its
    passage shows that it is."""
    # Stage 13: the evaluation's failure analysis found the top-4 passages often cover only two
    # papers (several chunks of the same abstract), so a topic search missed papers the collection
    # has. Retrieve more passages and keep the best one per paper.
    best: dict[str, dict] = {}
    for d in retrieve_docs(query, k=TOOL_PAPERS * 3):
        if d["source"] not in best:
            best[d["source"]] = {"source": d["source"], "text": d["text"]}
        if len(best) >= TOOL_PAPERS:
            break
    return list(best.values())
