from citesight.retrieval.embedder import Embedder
from citesight.retrieval.vector_store import VectorStore
from citesight.ingestion.chunker import Chunk

def make_chunk(i: int) -> Chunk:
    return Chunk(chunk_id=f"test_{i}", paper_id="test",
                 text=f"This is test chunk number {i} about machine learning.",
                 section="Methods", char_start=0, char_end=100,
                 paper_title="Test Paper", authors=["Alice"],
                 doi="", arxiv_url="https://arxiv.org/abs/test",
                 published_date="2024-01-01")

def test_embed_and_retrieve(tmp_path):
    embedder = Embedder()
    store = VectorStore(persist_dir=str(tmp_path))
    chunks = [make_chunk(i) for i in range(3)]
    embeddings = embedder.embed([c.text for c in chunks])
    store.add_chunks(chunks, embeddings)
    query_emb = embedder.embed_query("machine learning chunk")
    results = store.retrieve(query_emb, n_results=2)
    assert len(results) == 2
    assert results[0].similarity_score >= 0.0
