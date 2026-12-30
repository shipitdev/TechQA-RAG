from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langsmith import Client

import rag_app.retriever as retriever_module
import rag_app.tracing as tracing
from rag_app.retriever import Retriever


@pytest.fixture(autouse=True)
def isolated_runtime_manifest(tmp_path, monkeypatch):
    manifest = tmp_path / 'run.json'
    manifest.write_text('{"cache_key":"test-index"}')
    monkeypatch.setattr(retriever_module, 'RUN', manifest)
    monkeypatch.setattr(retriever_module, '_versions', lambda names: {name: 'test' for name in names})


class Source:
    documents = {
        "doc-a": {"document_id": "doc-a", "title": "A", "metadata": {"canonicalUrl": "https://a"},
                  "text": "Alpha support."},
        "doc-b": {"document_id": "doc-b", "title": "B", "metadata": {"canonicalUrl": "https://b"},
                  "text": "Beta support."},
    }
    chunks = {
        "html_v1:doc-a:0": {"chunk_id": "html_v1:doc-a:0", "document_id": "doc-a", "start": 0,
                            "end": 14, "search_text": "Alpha support.", "section": ""},
        "html_v1:doc-b:0": {"chunk_id": "html_v1:doc-b:0", "document_id": "doc-b", "start": 0,
                            "end": 13, "search_text": "Beta support.", "section": ""},
    }

    def get_chunk(self, chunk_id):
        return self.chunks[chunk_id]

    def get_document(self, docid):
        return self.documents[docid]


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=text.split())


class FakeQdrant:
    def __init__(self):
        self.calls = []

    def query_points(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(points=[
            SimpleNamespace(payload={"chunk_id": cid, "doc_id": docid, "corpus_version": "html_v1"}, score=score)
            for cid, docid, score in [
                ("html_v1:doc-a:0", "doc-a", 0.9), ("html_v1:doc-b:0", "doc-b", 0.8)]
        ])


def test_retrieve_uses_exact_search_audited_packing_and_cache(tmp_path, monkeypatch):
    qdrant, encoded, scored = FakeQdrant(), [], []
    packed_calls = []
    pack = retriever_module.pack_evidence

    def record_pack(*args, **kwargs):
        packed_calls.append(kwargs.copy())
        return pack(*args, **kwargs)

    monkeypatch.setattr(retriever_module, "pack_evidence", record_pack)

    def embed(text):
        encoded.append(text)
        return [1.0] + [0.0] * 767

    def score(pairs):
        scored.extend(pairs)
        return [2.0, 1.0]

    retriever = Retriever(source_store=Source(), qdrant_client=qdrant, embed_query=embed,
                          score_pairs=score, tokenizer=FakeTokenizer(), cache_path=tmp_path / "cache.sqlite")
    try:
        first = retriever.retrieve("question text")
        second = retriever.retrieve("question text")
    finally:
        retriever.close()

    assert len(encoded) == 1
    assert encoded[0].startswith("task: question answering | query: ")
    assert len(scored) == 2
    assert first["sources"][0] == {"id": "S1", "document_id": "doc-a", "chunk_id": "html_v1:doc-a:0",
                                  "title": "A", "url": "https://a", "text": "Alpha support."}
    assert first["selected_passages"][0]["source_id"] == "S1"
    assert first["context_tokens"] > 0
    assert packed_calls[0]["budget"] == 4096
    assert packed_calls[0]["per_doc"] == 5
    assert packed_calls[0]["max_docs"] == 8
    assert qdrant.calls[0]["limit"] == 100
    params = qdrant.calls[0]["search_params"]
    assert params.get("exact") if isinstance(params, dict) else params.exact
    assert first["metrics"]["query_cache_misses"] == 1
    assert second["metrics"]["query_cache_hits"] == 1
    assert second["metrics"]["pair_cache_hits"] == 2


def test_retrieval_trace_exposes_component_handoffs(tmp_path, monkeypatch):
    client = Client(api_key="test", api_url="http://localhost:1", auto_batch_tracing=False)
    create, update = Mock(), Mock()
    monkeypatch.setattr(Client, "create_run", create)
    monkeypatch.setattr(Client, "update_run", update)
    monkeypatch.setattr(tracing, "get_client", lambda: client)
    monkeypatch.setenv("LANGSMITH_API_KEY", "test")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    retriever = Retriever(source_store=Source(), qdrant_client=FakeQdrant(),
                          embed_query=lambda _: [1.] + [0.] * 767,
                          score_pairs=lambda _: [1., 2.], tokenizer=FakeTokenizer(),
                          cache_path=tmp_path / "cache.sqlite")
    try:
        with tracing.trace_span("Pipeline / Retrieval") as root:
            result = retriever.retrieve("Which product?")
            root.end(outputs=result)
    finally:
        retriever.close()
    runs = {call.kwargs["name"]: call.kwargs for call in create.call_args_list}
    outputs = {call.kwargs["run_id"]: call.kwargs["outputs"] for call in update.call_args_list}
    search, fusion, pack = (runs[name] for name in ("Qdrant exact search", "Reciprocal rank fusion", "Pack context"))
    assert search["parent_run_id"] == pack["parent_run_id"] == root.id
    assert fusion["parent_run_id"] == runs["Rerank and fuse"]["id"]
    assert outputs[search["id"]]["candidates"][0]["score"] == 0.9
    assert fusion["inputs"]["cross_encoder_scores"] == outputs[runs["Cross-encoder scores"]["id"]]["scores"]
    assert pack["inputs"]["ranked_chunk_ids"] == outputs[fusion["id"]]["ranked_chunk_ids"]
    assert outputs[pack["id"]]["sources"] == result["sources"]


def test_retrieve_rejects_empty_questions(tmp_path):
    retriever = Retriever(source_store=Source(), qdrant_client=FakeQdrant(), embed_query=lambda _: [0] * 768,
                          score_pairs=lambda pairs: [0] * len(pairs), tokenizer=FakeTokenizer(),
                          cache_path=tmp_path / "cache.sqlite")
    try:
        with pytest.raises(ValueError, match="non-empty"):
            retriever.retrieve("  ")
    finally:
        retriever.close()


def test_default_source_requires_imported_database(tmp_path, monkeypatch):
    monkeypatch.setattr(retriever_module, "ROOT", tmp_path)
    with pytest.raises(FileNotFoundError, match="run scripts/import_qdrant.py first"):
        Retriever(cache_path=tmp_path / "cache.sqlite")
    assert not (tmp_path / "data/source.sqlite3").exists()


def test_index_identity_rejects_a_different_active_build(tmp_path):
    qdrant=FakeQdrant()
    r=Retriever(source_store=Source(),qdrant_client=qdrant,embed_query=lambda _: [1.]+[0.]*767,
                score_pairs=lambda pairs: [0.]*len(pairs),tokenizer=FakeTokenizer(),cache_path=tmp_path/'cache.sqlite')
    try:
        qdrant.scroll=lambda *a,**k: ([SimpleNamespace(payload={'index_build_id':r.run_config['cache_key']})],None)
        assert r.index_identity()['build']==r.run_config['cache_key']
        qdrant.scroll=lambda *a,**k: ([SimpleNamespace(payload={'index_build_id':'another-build'})],None)
        with pytest.raises(ValueError,match='index version'):r.index_identity()
    finally:r.close()


def test_retrieval_cache_evicts_old_entries(tmp_path):
    retriever = Retriever(source_store=Source(), qdrant_client=FakeQdrant(),
                          embed_query=lambda _: [1.] + [0.] * 767, score_pairs=lambda _: [],
                          tokenizer=FakeTokenizer(), cache_path=tmp_path/'bounded.sqlite')
    try:
        retriever.cache.executemany('INSERT INTO query_vectors VALUES (?,?)',
                                   ((str(i),'[]') for i in range(2050)))
        retriever._prune_cache()
        assert retriever.cache.execute('SELECT count(*) FROM query_vectors').fetchone()[0] == 2048
        assert retriever.cache.execute('SELECT 1 FROM query_vectors WHERE cache_key=?',('0',)).fetchone() is None
        assert retriever.cache.execute('SELECT 1 FROM query_vectors WHERE cache_key=?',('2049',)).fetchone()
    finally:
        retriever.close()


def test_missing_managed_activation_does_not_serve_legacy_data(tmp_path,monkeypatch):
    monkeypatch.setattr(retriever_module,'ROOT',tmp_path)
    version=tmp_path/'data/indexes/version';version.mkdir(parents=True)
    (version/'manifest.json').write_text('{}')
    with pytest.raises(ValueError,match='activation is missing'):
        Retriever()


def _retriever(tmp_path, **kwargs):
    return Retriever(source_store=Source(), qdrant_client=FakeQdrant(),
                     embed_query=lambda _: [1.] + [0.] * 767,
                     score_pairs=lambda pairs: [], tokenizer=FakeTokenizer(),
                     cache_path=tmp_path / 'cache.sqlite', **kwargs)


def test_reranker_batch_order_is_stable_by_length():
    from rag_app.retriever import _reranker_batch_order
    assert _reranker_batch_order([3, 1, 4, 2, 5], True) == [1, 3, 0, 2, 4]
    assert _reranker_batch_order([3, 1, 4, 2, 5], False) == [0, 1, 2, 3, 4]


def test_reranker_environment_controls_batch_policy(tmp_path, monkeypatch):
    retriever = _retriever(tmp_path)
    try:
        assert retriever.reranker_batch_size == 8
        assert retriever.reranker_sort_by_length is True
        policy = retriever._reranker_policy()
        assert policy['batch_size'] == 8 and policy['length_sorted'] is True
    finally:
        retriever.close()
    monkeypatch.setenv('RAG_RERANKER_BATCH_SIZE', '4')
    monkeypatch.setenv('RAG_RERANKER_SORT_BY_LENGTH', '0')
    retriever = _retriever(tmp_path / 'second')
    try:
        assert retriever.reranker_batch_size == 4
        assert retriever.reranker_sort_by_length is False
        policy = retriever._reranker_policy()
        assert policy['batch_size'] == 4 and policy['length_sorted'] is False
    finally:
        retriever.close()
    monkeypatch.setenv('RAG_RERANKER_BATCH_SIZE', '0')
    with pytest.raises(ValueError, match='positive integer'):
        _retriever(tmp_path / 'third')
    monkeypatch.setenv('RAG_RERANKER_BATCH_SIZE', '8')
    monkeypatch.setenv('RAG_RERANKER_SORT_BY_LENGTH', 'sometimes')
    with pytest.raises(ValueError, match='boolean value'):
        _retriever(tmp_path / 'fourth')


def test_length_sorted_reranker_batches_map_scores_to_original_pairs(tmp_path, monkeypatch):
    import contextlib, sys
    class LengthTokenizer:
        def __init__(self):
            self.batches = []
        def __call__(self, queries, passages, **kwargs):
            if kwargs.get('return_tensors') == 'pt':
                ids = [int(passage.split(':')[0]) for passage in passages]
                self.batches.append(ids)
                return {'ids': ids}
            return {'input_ids': [[0] * int(passage.split(':')[1]) for passage in passages]}
    class Logits:
        def __init__(self, values):
            self.values = values
        def squeeze(self, dim):
            return self
        def detach(self):
            return self
        def cpu(self):
            return self
        def tolist(self):
            return self.values
    class Model:
        def __call__(self, ids):
            return SimpleNamespace(logits=Logits([float(i + 1) for i in ids]))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(inference_mode=contextlib.nullcontext))
    retriever = Retriever(source_store=Source(), qdrant_client=FakeQdrant(),
                          embed_query=lambda _: [1.] + [0.] * 767,
                          tokenizer=FakeTokenizer(), cache_path=tmp_path / 'score.sqlite')
    try:
        retriever.reranker_batch_size = 2
        retriever.reranker_sort_by_length = True
        retriever.ce_tokenizer = LengthTokenizer()
        retriever.ce_model = Model()
        pairs = [('question', f'{i}:{length}') for i, length in enumerate([3, 1, 4, 2, 5])]
        assert retriever._score(pairs) == [1.0, 2.0, 3.0, 4.0, 5.0]
        assert retriever.ce_tokenizer.batches == [[1, 3], [0, 2], [4]]
    finally:
        retriever.close()


def test_reranker_device_selection_and_explicit_mps_unavailable(tmp_path, monkeypatch):
    import sys
    fake_torch = SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(is_built=lambda: True, is_available=lambda: True)))
    monkeypatch.setitem(sys.modules, 'torch', fake_torch)
    monkeypatch.delenv('RAG_RERANKER_DEVICE', raising=False)
    auto = _retriever(tmp_path / 'auto')
    try:
        assert auto.reranker_device == 'auto'
        assert auto._resolve_reranker_device() == 'mps'
    finally:
        auto.close()
    monkeypatch.setenv('RAG_RERANKER_DEVICE', 'cpu')
    cpu = _retriever(tmp_path / 'cpu')
    try:
        assert cpu._resolve_reranker_device() == 'cpu'
    finally:
        cpu.close()
    monkeypatch.setenv('RAG_RERANKER_DEVICE', 'mps')
    unavailable = SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(is_built=lambda: True, is_available=lambda: False)))
    monkeypatch.setitem(sys.modules, 'torch', unavailable)
    explicit = _retriever(tmp_path / 'explicit')
    try:
        with pytest.raises(RuntimeError, match='MPS reranker requested'):
            explicit._resolve_reranker_device()
    finally:
        explicit.close()
    monkeypatch.setenv('RAG_RERANKER_DEVICE', 'invalid')
    with pytest.raises(ValueError, match='RAG_RERANKER_DEVICE'):
        _retriever(tmp_path / 'invalid')


def test_reranker_policy_records_resolved_device(tmp_path, monkeypatch):
    import sys
    fake_torch = SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(is_built=lambda: True, is_available=lambda: True)))
    monkeypatch.setitem(sys.modules, 'torch', fake_torch)
    model_dir = tmp_path / 'reranker'
    model_dir.mkdir()
    (model_dir / 'model.safetensors').write_bytes(b'weights')
    (model_dir / 'config.json').write_text('{}')
    monkeypatch.setattr(retriever_module, 'RERANKER_DIR', model_dir)
    monkeypatch.setenv('RAG_RERANKER_DEVICE', 'auto')
    retriever = Retriever(source_store=Source(), qdrant_client=FakeQdrant(),
                          embed_query=lambda _: [1.] + [0.] * 767,
                          tokenizer=FakeTokenizer(), cache_path=tmp_path / 'auto.sqlite')
    try:
        assert retriever._reranker_policy()['device'] == 'mps'
    finally:
        retriever.close()
    monkeypatch.setenv('RAG_RERANKER_DEVICE', 'cpu')
    retriever = Retriever(source_store=Source(), qdrant_client=FakeQdrant(),
                          embed_query=lambda _: [1.] + [0.] * 767,
                          tokenizer=FakeTokenizer(), cache_path=tmp_path / 'cpu.sqlite')
    try:
        assert retriever._reranker_policy()['device'] == 'cpu'
    finally:
        retriever.close()


def test_auto_mps_runtime_failure_falls_back_to_cpu(tmp_path, monkeypatch):
    import sys
    fake_torch = SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(is_built=lambda: True, is_available=lambda: True)))
    monkeypatch.setitem(sys.modules, 'torch', fake_torch)
    monkeypatch.setenv('RAG_RERANKER_DEVICE', 'auto')
    retriever = Retriever(source_store=Source(), qdrant_client=FakeQdrant(),
                          embed_query=lambda _: [1.] + [0.] * 767,
                          tokenizer=FakeTokenizer(), cache_path=tmp_path / 'fallback.sqlite')
    calls = []
    def fake_score(pairs, device):
        calls.append(device)
        if device == 'mps':
            raise RuntimeError('MPS failed')
        return [1.0] * len(pairs)
    monkeypatch.setattr(retriever, '_score_on_device', fake_score)
    try:
        assert retriever._score([('q', 'p')]) == [1.0]
        assert calls == ['mps', 'cpu']
        assert retriever._reranker_device == 'cpu'
    finally:
        retriever.close()
    monkeypatch.setenv('RAG_RERANKER_DEVICE', 'mps')
    explicit = Retriever(source_store=Source(), qdrant_client=FakeQdrant(),
                         embed_query=lambda _: [1.] + [0.] * 767,
                         tokenizer=FakeTokenizer(), cache_path=tmp_path / 'explicit.sqlite')
    monkeypatch.setattr(explicit, '_score_on_device', lambda pairs, device: (_ for _ in ()).throw(RuntimeError('MPS failed')))
    try:
        with pytest.raises(RuntimeError, match='MPS failed'):
            explicit._score([('q', 'p')])
    finally:
        explicit.close()
