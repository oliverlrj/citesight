import time
from dataclasses import dataclass
import google.generativeai as genai
from citesight.ingestion.arxiv_fetcher import search_papers, fetch_by_id
from citesight.ingestion.chunker import chunk_paper
from citesight.retrieval.embedder import Embedder
from citesight.retrieval.vector_store import VectorStore
from citesight.generation.generator import generate_grounded_answer
from citesight.generation.verifier import verify_claims, VerifiedClaim
from citesight.scoring.confidence import compute_confidence

@dataclass
class PipelineResult:
    query: str
    summary: str
    verified_claims: list[VerifiedClaim]
    confidence_scores: dict[str, float]
    elapsed_seconds: float

class CiteSightPipeline:
    def __init__(self, gemini_api_key: str, persist_dir: str = "data/chroma_db"):
        genai.configure(api_key=gemini_api_key)
        self._gen_model = genai.GenerativeModel(
            model_name="gemini-2.0-flash",
            system_instruction=None,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                max_output_tokens=2048,
            ),
        )
        self._ver_model = genai.GenerativeModel(
            model_name="gemini-2.0-flash",
            system_instruction=None,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                max_output_tokens=1024,
            ),
        )
        self._embedder = Embedder()
        self._store = VectorStore(persist_dir=persist_dir)

    def ingest_paper_by_id(self, arxiv_id: str) -> list[str]:
        if self._store.paper_exists(arxiv_id):
            return [f"{arxiv_id} (already indexed)"]
        paper = fetch_by_id(arxiv_id)
        return self._index_paper(paper)

    def ingest_query_papers(self, query: str, max_papers: int = 5) -> list[str]:
        papers = search_papers(query, max_results=max_papers)
        titles = []
        for paper in papers:
            if not self._store.paper_exists(paper.arxiv_id):
                titles.extend(self._index_paper(paper))
        return titles

    def answer(self, query: str, n_chunks: int = 8) -> PipelineResult:
        t0 = time.time()
        query_emb = self._embedder.embed_query(query)
        chunks = self._store.retrieve(query_emb, n_results=n_chunks)

        answer = generate_grounded_answer(query, chunks, self._gen_model)
        chunks_by_id = {c.chunk_id: c for c in chunks}
        verified = verify_claims(answer.claims, chunks_by_id, self._ver_model)

        scores = {
            vc.claim.chunk_id: compute_confidence(vc.claim, chunks_by_id[vc.claim.chunk_id])
            for vc in verified
            if vc.claim.chunk_id in chunks_by_id
        }

        return PipelineResult(
            query=query,
            summary=answer.summary,
            verified_claims=verified,
            confidence_scores=scores,
            elapsed_seconds=round(time.time() - t0, 2),
        )

    def list_papers(self) -> list[str]:
        return self._store.list_indexed_papers()

    def _index_paper(self, paper) -> list[str]:
        chunks = chunk_paper(paper)
        if not chunks:
            return []
        embeddings = self._embedder.embed([c.text for c in chunks])
        self._store.add_chunks(chunks, embeddings)
        return [paper.title]
