import arxiv
import tempfile
from dataclasses import dataclass
from pathlib import Path

@dataclass
class PaperMeta:
    arxiv_id: str
    title: str
    authors: list[str]
    doi: str
    abstract: str
    pdf_path: str | None
    published_date: str
    arxiv_url: str

def search_papers(query: str, max_results: int = 5) -> list[PaperMeta]:
    client = arxiv.Client()
    # Wrap bare queries in title+abstract search for better precision
    if not any(op in query for op in ["ti:", "abs:", "au:", "AND", "OR"]):
        formatted = " AND ".join(f'(ti:"{w}" OR abs:"{w}")' for w in query.split())
    else:
        formatted = query
    search = arxiv.Search(query=formatted, max_results=max_results,
                          sort_by=arxiv.SortCriterion.Relevance)
    results = []
    for paper in client.results(search):
        pdf_path = _download_pdf(paper)
        arxiv_url = str(paper.entry_id).replace("http://", "https://")
        results.append(PaperMeta(
            arxiv_id=paper.get_short_id(),
            title=paper.title,
            authors=[str(a) for a in paper.authors],
            doi=paper.doi or "",
            abstract=paper.summary,
            pdf_path=pdf_path,
            published_date=str(paper.published.date()),
            arxiv_url=arxiv_url,
        ))
    return results

def fetch_by_id(arxiv_id: str) -> PaperMeta:
    client = arxiv.Client()
    search = arxiv.Search(id_list=[arxiv_id])
    paper = next(client.results(search))
    pdf_path = _download_pdf(paper)
    arxiv_url = str(paper.entry_id).replace("http://", "https://")
    return PaperMeta(
        arxiv_id=paper.get_short_id(),
        title=paper.title,
        authors=[str(a) for a in paper.authors],
        doi=paper.doi or "",
        abstract=paper.summary,
        pdf_path=pdf_path,
        published_date=str(paper.published.date()),
        arxiv_url=arxiv_url,
    )

def _download_pdf(paper: arxiv.Result) -> str | None:
    try:
        tmp_dir = Path(tempfile.gettempdir()) / "citesight_pdfs"
        tmp_dir.mkdir(exist_ok=True)
        pdf_path = tmp_dir / f"{paper.get_short_id()}.pdf"
        if not pdf_path.exists():
            paper.download_pdf(dirpath=str(tmp_dir),
                               filename=f"{paper.get_short_id()}.pdf")
        return str(pdf_path)
    except Exception:
        return None
