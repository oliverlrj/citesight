from citesight.ingestion.arxiv_fetcher import search_papers, PaperMeta

def test_search_returns_papers():
    results = search_papers("RAG hallucination", max_results=2)
    assert len(results) >= 1
    assert isinstance(results[0], PaperMeta)
    assert results[0].title != ""
    assert results[0].arxiv_id != ""
    assert results[0].arxiv_url.startswith("https://arxiv.org")
