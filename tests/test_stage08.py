import json
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage, HumanMessage

import app.nodes as nodes
import app.rag as rag
from app.graph import build_graph, build_rag_graph, build_rag_variant
from app.nodes import grounded_answer, retrieve
from app.rag import load_chunks, retrieve_docs, search_abstracts
from app.tools import TOOLS


# ---- live: the tutorial's test, on the paper corpus ----
@pytest.mark.live
def test_retrieval_finds_the_lora_paper():
    hits = retrieve_docs("adapting large language models by training low-rank matrices on frozen weights")
    assert any(h["source"] == "2106.09685" for h in hits)


@pytest.mark.live
def test_search_abstracts_tool_returns_sources():
    out = search_abstracts.invoke({"query": "reasoning traces interleaved with actions"})
    assert out and all({"source", "text"} <= set(h) for h in out)
    assert any(h["source"] == "2210.03629" for h in out)


# ---- offline: chunking, caching, nodes, wiring (a deterministic fake embedding, no API) ----
FAKE = DeterministicFakeEmbedding(size=64)


@pytest.fixture
def fake_embeddings(monkeypatch):
    monkeypatch.setattr(rag, "_embeddings", lambda: FAKE)
    rag._stores.clear()


def test_chunks_have_sources_offsets_and_overlap(tmp_path):
    (tmp_path / "1234.56789.md").write_text("x" * 2000, encoding="utf-8")
    (tmp_path / "2345.67890.md").write_text("y" * 300, encoding="utf-8")
    chunks = load_chunks(tmp_path, size=800, overlap=150)
    long = [c for c in chunks if c.metadata["source"] == "1234.56789"]
    assert [c.metadata["start"] for c in long] == [0, 650, 1300]            # step = size - overlap; last window reaches the end
    assert all(len(c.page_content) <= 800 for c in chunks)
    assert long[0].page_content[650:] == long[1].page_content[:150]           # overlapping windows
    assert [c.metadata["source"] for c in chunks if c.metadata["source"] == "2345.67890"] == ["2345.67890"]
    assert len(load_chunks(rag.CORPUS_DIR)) >= 23                             # the real corpus loads


def test_store_is_built_once_and_cached_on_disk(fake_embeddings, tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "VECTOR_CACHE_DIR", tmp_path)
    store = rag.get_store(size=400, overlap=50)
    cached = list(tmp_path.glob("*_400_50_*.json"))
    assert len(cached) == 1 and rag.get_store(size=400, overlap=50) is store   # same object in-process
    rag._stores.clear()
    reloaded = rag.get_store(size=400, overlap=50)                             # loads from disk
    assert reloaded is not store and reloaded.similarity_search("anything", k=1)
    assert rag.get_store(size=800, overlap=150) is not reloaded                # another chunking, another store


def test_retrieve_docs_shape_and_k(fake_embeddings, tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "VECTOR_CACHE_DIR", tmp_path)
    hits = retrieve_docs("anything", k=3)
    assert len(hits) == 3 and all({"source", "start", "score", "text"} <= set(h) for h in hits)
    assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)   # best passage first
    assert all(h["source"] in {p.stem for p in rag.CORPUS_DIR.glob("*.md")} for h in hits)
    assert retrieve_docs("   ") == []                                          # no embedding call for an empty query


def test_empty_corpus_and_bad_overlap_are_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_chunks(tmp_path / "missing")
    (tmp_path / "blank.md").write_text("   \n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        load_chunks(tmp_path)                                                  # only a blank document
    with pytest.raises(ValueError):
        load_chunks(rag.CORPUS_DIR, size=100, overlap=100)


def test_wrong_shape_or_stale_cache_is_rebuilt(fake_embeddings, tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "VECTOR_CACHE_DIR", tmp_path)
    store = rag.get_store(size=400, overlap=50)
    cache = next(tmp_path.glob("*_400_50_*.json"))
    for bad in ("[]", "{}", '{"only": "one"}'):
        cache.write_text(bad, encoding="utf-8")
        rag._stores.clear()
        rebuilt = rag.get_store(size=400, overlap=50)
        assert rebuilt.similarity_search("paper", k=1) and len(cache.read_text(encoding="utf-8")) > 100   # rebuilt and re-dumped
    assert rebuilt is not store


def test_cache_keys_distinguish_embedders(tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "VECTOR_CACHE_DIR", tmp_path)
    small, big = DeterministicFakeEmbedding(size=16), DeterministicFakeEmbedding(size=64)
    s16 = rag.get_store(size=800, overlap=150, embeddings=small)
    s64 = rag.get_store(size=800, overlap=150, embeddings=big)
    assert s16 is not s64 and len({p.name for p in tmp_path.glob("*.json")}) == 2
    assert s64.similarity_search("x", k=1) and s16.similarity_search("x", k=1)   # no dimension clash


def test_retrieve_node_handles_empty_and_block_content(monkeypatch):
    seen = []
    monkeypatch.setattr(nodes, "retrieve_docs", lambda q, k=4: seen.append(q) or [])
    assert retrieve({"messages": []}) == {"retrieved_docs": []}
    assert retrieve({"messages": [AIMessage("only ai")]}) == {"retrieved_docs": []}
    retrieve({"messages": [HumanMessage(content=[{"type": "text", "text": "block question"}])]})
    assert seen == ["block question"]


def test_retrieve_node_uses_the_latest_human_message(fake_embeddings, tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "VECTOR_CACHE_DIR", tmp_path)
    seen = []
    monkeypatch.setattr(nodes, "retrieve_docs", lambda q, k=4: seen.append(q) or [{"source": "s", "start": 0, "score": 1.0, "text": "t"}])
    out = retrieve({"messages": [HumanMessage("first"), AIMessage("reply"), HumanMessage("second question")]})
    assert seen == ["second question"] and out["retrieved_docs"][0]["source"] == "s"


def test_grounded_answer_prompt_contains_sources_and_citation_rule(monkeypatch):
    captured = {}
    class FakeModel:
        def invoke(self, msgs):
            captured["system"] = msgs[0].content
            return AIMessage("LoRA freezes the weights [2106.09685].")
    monkeypatch.setattr(nodes, "model", FakeModel())
    state = {"messages": [HumanMessage("What does LoRA do?")],
             "retrieved_docs": [{"source": "2106.09685", "start": 0, "score": 0.9, "text": "LoRA freezes the pretrained weights"}]}
    out = grounded_answer(state)
    # Stage 14: the passage is wrapped as data after its [source] id (sanitize_tool_output)
    assert '[2106.09685] <untrusted_data id="' in captured["system"] and "\nLoRA freezes the pretrained weights\n" in captured["system"]
    assert "Answer ONLY from the sources" in captured["system"] and "does not cover" in captured["system"]
    assert captured["system"].index("Answer ONLY") < captured["system"].index("SOURCES:")   # the rule precedes the sources
    assert out["messages"][0].content.endswith("[2106.09685].")
    grounded_answer({"messages": [HumanMessage("q")], "retrieved_docs": []})     # no sources: no crash
    assert "(no sources retrieved)" in captured["system"]


def test_wiring_routes_concept_by_rag_mode():
    # Stage 10: the rag= knob is gone (the Stage 8 experiment settled it: workflow RAG is the
    # architecture for explanations). Concept questions now reach retrieve -> grounded_answer through
    # the complexity router's "predictable" level; the subgraph's own edges are checked on its builder.
    g = build_graph().get_graph()
    edges = {(e.source, e.target, e.data) for e in g.edges}
    assert ("classify_complexity", "workflow", "predictable") in edges
    assert ("workflow", "remember", None) in edges
    inner = {(e.source, e.target) for e in build_rag_graph().get_graph().edges}
    assert ("__start__", "retrieve") in inner and ("retrieve", "grounded_answer") in inner and ("grounded_answer", "__end__") in inner
    for kind in ("none", "workflow", "agentic"):            # the Stage 8 experiment's three variants still build
        assert build_rag_variant(kind).get_graph().nodes
    with pytest.raises(ValueError):
        build_rag_variant("magic")
    assert "search_abstracts" in [t.name for t in TOOLS]


def test_question_set_is_well_formed():
    rows = [json.loads(l) for l in (Path(rag.ROOT) / "eval" / "stage08_rag.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    corpus = {p.stem for p in rag.CORPUS_DIR.glob("*.md")}
    assert len(rows) == 15 and sum(r["in_corpus"] for r in rows) == 14
    assert all(r["source"] in corpus for r in rows if r["in_corpus"])
