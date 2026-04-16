"""Reproducible demo queries for the report. Run with: uv run python demo/sample_queries.py"""
import os
from dotenv import load_dotenv
from citesight.pipeline import CiteSightPipeline

load_dotenv()

PAPERS = [
    "2005.11401",   # Lewis et al. RAG (2020)
    "2312.10997",   # Gao et al. RAG Survey (2023)
    "2309.01219",   # Ji et al. Hallucination Survey (2023)
]

QUERIES = [
    "What is retrieval-augmented generation and why does it reduce hallucination?",
    "How do researchers evaluate citation accuracy in language models?",
    "What is the provenance problem in AI-generated scholarly text?",
    "What methods exist for verifying factual claims in generated text?",
    "How does semantic similarity affect retrieval quality in RAG systems?",
]

def run_demo():
    pipeline = CiteSightPipeline(
        gemini_api_key=os.environ["GEMINI_API_KEY"]
    )
    print("=== Indexing papers ===")
    for pid in PAPERS:
        titles = pipeline.ingest_paper_by_id(pid)
        print(f"  Indexed: {titles}")

    print("\n=== Running demo queries ===")
    for q in QUERIES:
        print(f"\nQuery: {q}")
        result = pipeline.answer(q)
        print(f"Summary: {result.summary[:200]}...")
        for vc in result.verified_claims:
            score = result.confidence_scores.get(vc.claim.chunk_id, 0)
            print(f"  [{vc.verdict} | conf={score:.2f}] {vc.claim.claim_text[:80]}")

if __name__ == "__main__":
    run_demo()
