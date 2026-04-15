import os
import google.generativeai as genai
from dotenv import load_dotenv
from citesight.generation.generator import generate_grounded_answer, GeneratedAnswer, GroundedClaim
from citesight.retrieval.vector_store import RetrievedChunk

load_dotenv()

def make_retrieved_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="paper1_0", paper_id="paper1",
        text="Retrieval-Augmented Generation improves factual accuracy by grounding responses in retrieved documents.",
        section="Introduction", char_start=0, char_end=100,
        paper_title="RAG Paper", authors=["Lewis et al."],
        doi="", arxiv_url="https://arxiv.org/abs/2005.11401",
        published_date="2020-05-22", similarity_score=0.92
    )

def test_generate_returns_structured_answer():
    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    model = genai.GenerativeModel(
        model_name="gemini-2.0-flash",
        generation_config=genai.GenerationConfig(
            response_mime_type="application/json",
            max_output_tokens=2048,
        ),
    )
    chunks = [make_retrieved_chunk()]
    answer = generate_grounded_answer("What is RAG?", chunks, model)
    assert isinstance(answer, GeneratedAnswer)
    assert len(answer.claims) >= 1
    assert all(isinstance(c, GroundedClaim) for c in answer.claims)
    assert all(c.chunk_id != "" for c in answer.claims)
    assert answer.summary != ""
