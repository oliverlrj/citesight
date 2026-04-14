import os
from dotenv import load_dotenv
from openai import OpenAI
from citesight.generation.generator import GroundedClaim
from citesight.generation.verifier import verify_claims, VerifiedClaim
from citesight.ingestion.chunker import Chunk

load_dotenv()

def make_claim() -> GroundedClaim:
    return GroundedClaim(
        claim_text="RAG improves factual accuracy.",
        quoted_chunk="Retrieval-Augmented Generation improves factual accuracy by grounding responses.",
        chunk_id="paper1_0", paper_title="RAG Paper",
        authors=["Lewis et al."], doi="", arxiv_url="https://arxiv.org/abs/2005.11401",
        section="Introduction"
    )

def make_chunks_by_id() -> dict:
    c = Chunk(
        chunk_id="paper1_0", paper_id="paper1",
        text="Retrieval-Augmented Generation improves factual accuracy by grounding responses in retrieved documents.",
        section="Introduction", char_start=0, char_end=100,
        paper_title="RAG Paper", authors=["Lewis et al."],
        doi="", arxiv_url="https://arxiv.org/abs/2005.11401", published_date="2020-05-22"
    )
    return {"paper1_0": c}

def test_verify_claim():
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    results = verify_claims([make_claim()], make_chunks_by_id(), client)
    assert len(results) == 1
    assert isinstance(results[0], VerifiedClaim)
    assert results[0].verdict in ("SUPPORTED", "PARTIAL", "UNSUPPORTED")
    assert results[0].rationale != ""

def test_verify_empty_claims():
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    results = verify_claims([], {}, client)
    assert results == []
