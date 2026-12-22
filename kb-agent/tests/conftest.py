"""Фікстури тестів: мінімальне тестове сховище та Chroma у тимчасовій теці."""

from pathlib import Path

import chromadb
import pytest

from kb.embedder import HashEmbedder
from kb.indexer import index_vault
from kb.store import KnowledgeStore
from kb.tools import KnowledgeTools


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    root = tmp_path / "vault"
    (root / "A").mkdir(parents=True)
    (root / "B").mkdir()
    (root / "_templates").mkdir()
    (root / "_templates" / "tpl.md").write_text("---\ntags: [tpl]\n---\n# Template\nSkip me.", encoding="utf-8")
    (root / "A" / "Alpha.md").write_text(
        "---\ntags: [alpha, core]\naliases: [A1]\nsource: Test\n---\n"
        "# Alpha\nAlpha explains one concept.\n\n## Details\n```python\n# not a heading\n```\nLinks [[Beta]].\n",
        encoding="utf-8",
    )
    (root / "B" / "Beta.md").write_text(
        "---\ntags: [beta]\nsource: Test\n---\n# Beta\nBeta describes another concept.\n\n## Usage\nUsed with [[Alpha]].\n",
        encoding="utf-8",
    )
    return root


@pytest.fixture
def store(tmp_path: Path) -> KnowledgeStore:
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    return KnowledgeStore(HashEmbedder(), "test_kb", client=client)


@pytest.fixture
def tools(vault: Path, store: KnowledgeStore) -> KnowledgeTools:
    index_vault(vault, store)
    return KnowledgeTools(store, vault, top_k=3, max_distance=0.95)