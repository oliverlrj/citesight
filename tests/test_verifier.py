import os
import google.generativeai as genai
from dotenv import load_dotenv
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

def _make_model():
    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    return genai.GenerativeModel(
        model_name="gemini-2.0-flash",
        generation_config=genai.GenerationConfig(
            response_mime_type="application/json",
            max_output_tokens=1024,
        ),
    )

def test_verify_claim():
    model = _make_model()
    results = verify_claims([make_claim()], make_chunks_by_id(), model)
    assert len(results) == 1
    assert isinstance(results[0], VerifiedClaim)
    assert results[0].verdict in ("SUPPORTED", "PARTIAL", "UNSUPPORTED")
    assert results[0].rationale != ""

def test_verify_empty_claims():
    model = _make_model()
    results = verify_claims([], {}, model)
    assert results == []
