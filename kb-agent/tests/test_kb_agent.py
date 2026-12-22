import chromadb
import pytest

from agent.errors import DecisionError
from agent.loop import run_agent
from agent.validator import validate_decision
from eval.citations import check_citations
from kb.chunker import chunk_note
from kb.embedder import HashEmbedder
from kb.indexer import index_vault
from kb.store import EmbedderMismatch, KnowledgeStore
from kb.tools import NOT_FOUND, KnowledgeTools
from kb.vault import parse_note, resolve_note_path


def test_parse_note_metadata_and_links(vault):
    note = parse_note(vault, vault / "A" / "Alpha.md")
    assert note.tags == ["alpha", "core"]
    assert note.aliases == ["A1"]
    assert note.links == ["Beta"]


@pytest.mark.parametrize("bad_path", ["../../etc/passwd", "/etc/passwd", "..\\..\\secret.md"])
def test_resolve_note_path_blocks_traversal(vault, bad_path):
    with pytest.raises(ValueError):
        resolve_note_path(vault, bad_path)


def test_chunk_note_ignores_code_fence_headings(vault):
    note = parse_note(vault, vault / "A" / "Alpha.md")
    chunks = chunk_note(note, max_chars=500)
    assert all("not a heading" not in c.heading for c in chunks)
    assert len(chunks) >= 2


def test_index_and_incremental_reindex(vault, store):
    r1 = index_vault(vault, store)
    assert (r1.added, r1.updated, r1.deleted) == (2, 0, 0)
    assert store.count() == r1.chunks

    r2 = index_vault(vault, store)
    assert r2.unchanged == 2 and r2.chunks == 0

    (vault / "A" / "Alpha.md").write_text(
        "---\ntags: [alpha]\n---\n# Alpha\nUpdated text.\n", encoding="utf-8"
    )
    (vault / "B" / "Beta.md").unlink()
    r3 = index_vault(vault, store)
    assert (r3.updated, r3.deleted, r3.unchanged) == (1, 1, 0)


def test_tag_filter(vault, store):
    index_vault(vault, store)
    hits = store.search("concept", k=4, tag="beta")
    assert hits and all(h.path.startswith("B/") for h in hits)


def test_embedder_mismatch_is_detected(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "db"))
    KnowledgeStore(HashEmbedder(dim=256), "kb_one", client=client)
    with pytest.raises(EmbedderMismatch):
        KnowledgeStore(HashEmbedder(dim=128), "kb_one", client=client)


def test_search_threshold_not_found(tools):
    strict = KnowledgeTools(tools.store, tools.vault, max_distance=0.01)
    assert strict.search_knowledge("unrelated banana recipe").startswith(NOT_FOUND)


def test_read_note_and_errors(tools):
    assert 'path="A/Alpha.md"' in tools.read_note("Alpha")
    assert tools.read_note("MissingNote").startswith(NOT_FOUND)
    assert tools.read_note("../../etc/passwd").startswith("ERROR:")


@pytest.mark.parametrize(
    "bad",
    [
        {"action": "delete_note", "arguments": {"path": "A/Alpha.md"}},
        {"action": "search_knowledge", "arguments": {}},
        {"action": "search_knowledge", "arguments": {"query": "x", "extra": "y"}},
        {"action": "read_note", "arguments": {"path": 123}},
    ],
)
def test_validator_rejects_invalid_decisions(bad):
    with pytest.raises(DecisionError):
        validate_decision(bad)


def test_loop_search_read_finish_and_citations(tools):
    seq = iter([
        {"action": "search_knowledge", "arguments": {"query": "Alpha concept"}},
        {"action": "read_note", "arguments": {"path": "A/Alpha.md"}},
        {"action": "finish", "arguments": {"answer": "Alpha explains one concept [[Alpha]]."}},
    ])
    state = run_agent("Alpha?", tools, decide=lambda *_: next(seq))
    assert state.stop_reason == "finish" and state.llm_calls == 3
    cit = check_citations(state.final_answer, state.observations)
    assert cit["grounded"] is True


def test_loop_rejected_action_and_max_steps(tools):
    endless = lambda *_: {"action": "search_knowledge", "arguments": {"query": "Alpha"}}
    assert run_agent("Loop", tools, decide=endless, max_steps=3).stop_reason == "max_steps"

    seq = iter([
        {"action": "delete_note", "arguments": {"path": "A/Alpha.md"}},
        {"action": "finish", "arguments": {"answer": "ok"}},
    ])
    s = run_agent("Guard", tools, decide=lambda *_: next(seq))
    assert s.observations[0].startswith("ERROR: unknown action")
    assert (tools.vault / "A" / "Alpha.md").exists()