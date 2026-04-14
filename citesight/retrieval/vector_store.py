import chromadb
from citesight.ingestion.chunker import Chunk
from dataclasses import dataclass, field

@dataclass
class RetrievedChunk(Chunk):
    similarity_score: float = 0.0

class VectorStore:
    COLLECTION = "citesight_chunks"

    def __init__(self, persist_dir: str = "data/chroma_db"):
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._col = self._client.get_or_create_collection(self.COLLECTION)

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        self._col.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[{
                "paper_id": c.paper_id, "section": c.section,
                "paper_title": c.paper_title,
                "authors": ", ".join(c.authors),
                "doi": c.doi, "arxiv_url": c.arxiv_url,
                "published_date": c.published_date,
                "char_start": c.char_start, "char_end": c.char_end,
            } for c in chunks],
        )

    def retrieve(self, query_embedding: list[float], n_results: int = 8) -> list[RetrievedChunk]:
        res = self._col.query(query_embeddings=[query_embedding], n_results=n_results)
        chunks = []
        for i, doc in enumerate(res["documents"][0]):
            m = res["metadatas"][0][i]
            dist = res["distances"][0][i]
            chunks.append(RetrievedChunk(
                chunk_id=res["ids"][0][i], paper_id=m["paper_id"],
                text=doc, section=m["section"],
                char_start=int(m["char_start"]), char_end=int(m["char_end"]),
                paper_title=m["paper_title"],
                authors=m["authors"].split(", "),
                doi=m["doi"], arxiv_url=m["arxiv_url"],
                published_date=m["published_date"],
                similarity_score=1.0 - dist,
            ))
        return chunks

    def paper_exists(self, arxiv_id: str) -> bool:
        # Check exact match first
        res = self._col.get(where={"paper_id": arxiv_id}, limit=1)
        if len(res["ids"]) > 0:
            return True
        # Also check bare ID (without version suffix, e.g. "2005.11401" matches "2005.11401v4")
        bare_id = arxiv_id.split("v")[0] if "v" in arxiv_id else arxiv_id
        if bare_id != arxiv_id:
            res = self._col.get(where={"paper_id": bare_id}, limit=1)
            if len(res["ids"]) > 0:
                return True
        # Check if a versioned variant of this bare ID is stored
        all_meta = self._col.get(include=["metadatas"])
        for m in all_meta["metadatas"]:
            stored_bare = m["paper_id"].split("v")[0]
            if stored_bare == bare_id:
                return True
        return False

    def list_indexed_papers(self) -> list[str]:
        res = self._col.get(include=["metadatas"])
        seen = {}
        for m in res["metadatas"]:
            seen[m["paper_id"]] = m["paper_title"]
        return [f"{pid}: {title}" for pid, title in seen.items()]
