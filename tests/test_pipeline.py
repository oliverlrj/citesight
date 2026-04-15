import os
from dotenv import load_dotenv
from citesight.pipeline import CiteSightPipeline, PipelineResult

load_dotenv()

def test_pipeline_instantiates():
    pipeline = CiteSightPipeline(
        gemini_api_key=os.environ["GEMINI_API_KEY"],
        persist_dir="/tmp/test_citesight_pipeline"
    )
    assert pipeline is not None
    assert isinstance(pipeline.list_papers(), list)

def test_ingest_paper_by_id(tmp_path):
    """Ingest a real arxiv paper — no Gemini API call needed for this step."""
    pipeline = CiteSightPipeline(
        gemini_api_key=os.environ["GEMINI_API_KEY"],
        persist_dir=str(tmp_path)
    )
    titles = pipeline.ingest_paper_by_id("2005.11401")  # Lewis RAG paper
    assert len(titles) >= 1
    # Second call should return "already indexed"
    titles2 = pipeline.ingest_paper_by_id("2005.11401")
    assert "already indexed" in titles2[0]
