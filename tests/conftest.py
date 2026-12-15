"""Shared test setup.

- Loads .env so live tests find the key; tests that need the model are marked `live` and are
  skipped when no real OPENAI_API_KEY is configured (a placeholder key is set so that graphs can
  still be *built* offline: constructing ChatOpenAI needs a key string but makes no request).
- Redirects the Semantic Scholar disk cache and snapshot, and the Stage 8 vector cache, to a
  temporary directory for every test, so tests never read or write data/cache/ or
  data/citations_snapshot.json; offline Stage 8 tests use a deterministic fake embedding.
"""
import os

import pytest
from dotenv import load_dotenv

load_dotenv()
_PLACEHOLDER = "sk-offline-tests-no-real-key"
if not os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY", "").startswith("sk-..."):
    os.environ["OPENAI_API_KEY"] = _PLACEHOLDER

import app.rag as rag       # noqa: E402  (imports no model and embeds nothing at import)
import app.tools as tools   # noqa: E402  (imports no model)


def pytest_collection_modifyitems(config, items):
    if os.environ.get("OPENAI_API_KEY") == _PLACEHOLDER:
        skip = pytest.mark.skip(reason="live test: no real OPENAI_API_KEY configured")
        for item in items:
            if "live" in item.keywords:
                item.add_marker(skip)


@pytest.fixture(autouse=True)
def isolated_citation_cache(tmp_path, monkeypatch):
    """Offline tests must not depend on the user's .env: arXiv stays off, the Semantic Scholar
    flag is on (tests that exercise it stub `_s2_get` or set S2_LIVE=0 themselves), the TTL is the
    default, and the cache and snapshot live in a temporary directory."""
    monkeypatch.setenv("ARXIV_LIVE", "0")
    monkeypatch.setenv("INJECTION_JUDGE", "0")
    monkeypatch.setenv("REFLECTION", "0")
    monkeypatch.delenv("AGENT_CONFIG", raising=False)   # Stage 16: tests run the v001 config whatever .env says            # Stage 15: offline tests of earlier stages describe the graph without
                                                     # reflection and never call a live validator (tests turn it on with a stub)       # Stage 14: offline tests never call the injection judge (tests turn it on with a stub)
    monkeypatch.setenv("S2_LIVE", "1")
    monkeypatch.delenv("S2_CACHE_TTL_HOURS", raising=False)
    monkeypatch.setattr(tools, "S2_CACHE_DIR", tmp_path / "s2cache")
    monkeypatch.setattr(tools, "S2_SNAPSHOT_PATH", tmp_path / "no_snapshot.json")
    monkeypatch.setattr(tools, "_SNAPSHOT", None)
    monkeypatch.setattr(rag, "VECTOR_CACHE_DIR", tmp_path / "vectors")   # Stage 8: never touch data/cache
    monkeypatch.setattr(tools, "LIBRARY_PATH", tmp_path / "library.jsonl")   # Stage 11: never touch data/library.jsonl
    monkeypatch.setattr(tools, "EXPORT_DIR", tmp_path / "exports")
    tools._S2_CACHE.clear()
    rag._stores.clear()
    yield
    tools._S2_CACHE.clear()
    rag._stores.clear()
