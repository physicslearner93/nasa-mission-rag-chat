"""Offline tests (no API key needed): fake embeddings replace the OpenAI calls.

Run: python -m pytest -q tests   (from the project folder)
"""
import hashlib
import math
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import embedding_pipeline as ep  # noqa: E402
import rag_client  # noqa: E402
import ragas_evaluator  # noqa: E402
import llm_client  # noqa: E402


def fake_vec(text, dim=64):
    v = [0.0] * dim
    for w in re.findall(r"[a-z]{3,}", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


@pytest.fixture()
def pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(ep.ChromaEmbeddingPipelineTextOnly, "get_embeddings",
                        lambda self, texts, max_retries=5: [fake_vec(t) for t in texts])
    p = ep.ChromaEmbeddingPipelineTextOnly(openai_api_key="test", chroma_persist_directory=str(tmp_path / "chroma"),
                                           collection_name="nasa_test", chunk_size=300, chunk_overlap=60)
    p.batch_size = 20
    return p


@pytest.fixture()
def data_dir(tmp_path):
    d = tmp_path / "data"
    for mission, text in [("apollo13", "Houston, we've had a problem. Oxygen tank two pressure is zero. " * 40),
                          ("apollo11", "The Eagle has landed. Tranquility Base here. Program alarm 1202. " * 40),
                          ("challenger", "Go at throttle up. Obviously a major malfunction. " * 40)]:
        (d / mission).mkdir(parents=True)
        (d / mission / f"{mission}_sample_transcript.txt").write_text(text, encoding="utf-8")
    return d


def test_chunks_respect_size_and_overlap(pipeline):
    text = "Sentence number %d is here. " * 200 % tuple(range(200))
    chunks = pipeline.chunk_text(text, {"source": "x", "mission": "apollo_11"})
    assert len(chunks) > 5
    for chunk, meta in chunks:
        assert len(chunk) <= 300
    for (a, ma), (b, mb) in zip(chunks, chunks[1:]):
        assert ma["chunk_end"] - mb["chunk_start"] == 60          # exact overlap
        assert a[-60:] == b[:60]
    assert chunks[0][1]["total_chunks"] == len(chunks)


def test_short_text_single_chunk(pipeline):
    chunks = pipeline.chunk_text("short text", {"source": "x"})
    assert len(chunks) == 1 and chunks[0][0] == "short text"


def test_invalid_overlap_rejected(tmp_path):
    with pytest.raises(ValueError):
        ep.ChromaEmbeddingPipelineTextOnly("k", str(tmp_path / "c"), "nasa_test", chunk_size=100, chunk_overlap=80)


def test_ids_and_metadata(pipeline, data_dir):
    f = data_dir / "apollo13" / "apollo13_sample_transcript.txt"
    docs = pipeline.process_text_file(f)
    meta = docs[0][1]
    assert meta["mission"] == "apollo_13" and meta["source"] == f.stem and meta["file_path"].endswith(f.name)
    assert pipeline.generate_document_id(f, meta) == f"apollo_13_{f.stem}_chunk_0000"


def test_update_modes(pipeline, data_dir):
    s1 = pipeline.process_all_text_data(str(data_dir), update_mode="skip")
    total = pipeline.collection.count()
    assert s1["documents_added"] == total == s1["total_chunks"] and s1["errors"] == 0
    assert set(s1["missions"]) == {"apollo_11", "apollo_13", "challenger"}

    s2 = pipeline.process_all_text_data(str(data_dir), update_mode="skip")
    assert s2["documents_added"] == 0 and s2["documents_skipped"] == total

    s3 = pipeline.process_all_text_data(str(data_dir), update_mode="update")
    assert s3["documents_updated"] == total and pipeline.collection.count() == total

    s4 = pipeline.process_all_text_data(str(data_dir), update_mode="replace")
    assert s4["documents_added"] == total and pipeline.collection.count() == total


def test_stats_and_info(pipeline, data_dir):
    pipeline.process_all_text_data(str(data_dir))
    info = pipeline.get_collection_info()
    stats = pipeline.get_collection_stats()
    assert info["document_count"] == stats["total_documents"] > 0
    assert set(stats["missions"]) == {"apollo_11", "apollo_13", "challenger"}


def test_retrieval_filter_dedup_and_context(pipeline, data_dir, monkeypatch):
    pipeline.process_all_text_data(str(data_dir))
    monkeypatch.setattr(rag_client, "embed_query", lambda q: fake_vec(q))
    coll, ok, err = rag_client.initialize_rag_system(pipeline.chroma_persist_directory, "nasa_test")
    assert ok and err is None

    res = rag_client.retrieve_documents(coll, "oxygen tank problem", n_results=3, mission_filter="apollo_13")
    assert res["metadatas"][0] and all(m["mission"] == "apollo_13" for m in res["metadatas"][0])
    assert res["distances"][0] == sorted(res["distances"][0])
    fingerprints = [" ".join(d.split())[:300] for d in res["documents"][0]]
    assert len(fingerprints) == len(set(fingerprints))          # no repeated snippets

    all_res = rag_client.retrieve_documents(coll, "landed", n_results=5, mission_filter="all")
    assert len(all_res["documents"][0]) <= 5

    ctx = rag_client.format_context(res["documents"][0], res["metadatas"][0])
    assert "[Source 1] Apollo 13" in ctx and "-----" in ctx
    assert rag_client.format_context([], []) == ""
    assert rag_client.retrieve_documents(coll, "   ") is None


def test_missing_collection_reported(tmp_path):
    coll, ok, err = rag_client.initialize_rag_system(str(tmp_path / "nothing"), "missing")
    assert coll is None and ok is False and err


def test_messages_keep_recent_history_and_context():
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(10)]
    msgs = llm_client.build_messages("What failed?", "[Source 1] ...", history)
    assert msgs[0]["role"] == "system" and "NASA" in msgs[0]["content"]
    assert [m["content"] for m in msgs[1:-1]] == [f"m{i}" for i in range(4, 10)]
    assert "[Source 1]" in msgs[-1]["content"] and "What failed?" in msgs[-1]["content"]
    assert all(set(m) == {"role", "content"} for m in msgs)
    no_ctx = llm_client.build_messages("Q", "", [])
    assert "No documents were retrieved" in no_ctx[-1]["content"]


@pytest.mark.parametrize("q,a,c,needle", [
    ("", "a", ["c"], "Question"),
    ("q", "", ["c"], "Answer"),
    ("q", "a", [], "context"),
    ("q", "a", None, "context"),
    ("q", "a", ["ok", ""], "non-empty"),
])
def test_evaluator_rejects_bad_inputs(q, a, c, needle):
    out = ragas_evaluator.evaluate_response_quality(q, a, c)
    assert "error" in out and needle.lower() in out["error"].lower()
