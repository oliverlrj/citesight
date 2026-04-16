import json
from dataclasses import dataclass
import google.generativeai as genai
from citesight.retrieval.vector_store import RetrievedChunk

@dataclass
class GroundedClaim:
    claim_text: str
    quoted_chunk: str
    chunk_id: str
    paper_title: str
    authors: list[str]
    doi: str
    arxiv_url: str
    section: str
    verdict: str = "UNSUPPORTED"   # SUPPORTED | PARTIAL | UNSUPPORTED
    rationale: str = ""

@dataclass
class GeneratedAnswer:
    summary: str
    claims: list[GroundedClaim]

SYSTEM_PROMPT = """You are a scientific information retrieval assistant and skeptical peer reviewer. You will be given a query and numbered source passages from scientific papers.

You MUST respond with ONLY a valid JSON object matching this exact structure:
{
  "summary": "2-3 sentence overview of the answer without citations",
  "claims": [
    {
      "claim_text": "A specific factual assertion",
      "quoted_chunk": "Exact verbatim substring copied from one of the passages",
      "chunk_id": "the chunk_id of the source passage",
      "paper_title": "title of the paper",
      "authors": ["Author 1", "Author 2"],
      "doi": "doi string or empty string",
      "arxiv_url": "url string",
      "section": "section name",
      "verdict": "SUPPORTED",
      "rationale": "One sentence explaining why the quote supports or does not support the claim."
    }
  ]
}

Rules:
- Every claim MUST be grounded in an exact verbatim substring from the provided passages.
- Do NOT make claims that cannot be directly supported by the passages.
- Do NOT paraphrase — quoted_chunk must be a verbatim substring of the passage.
- For verdict use ONLY: SUPPORTED (quote directly proves the claim), PARTIAL (quote is related but incomplete), or UNSUPPORTED (quote does not prove the claim).
- Return ONLY the JSON object, no markdown, no explanation."""

def generate_grounded_answer(
    query: str,
    retrieved_chunks: list[RetrievedChunk],
    model: genai.GenerativeModel,
    max_retries: int = 2,
) -> GeneratedAnswer:
    context = _format_context(retrieved_chunks)
    prompt = f"{SYSTEM_PROMPT}\n\nQuery: {query}\n\nSource Passages:\n{context}"

    for attempt in range(max_retries + 1):
        response = model.generate_content(prompt)
        raw = response.text
        print(f"[DEBUG attempt={attempt}] raw response (first 500 chars):\n{raw[:500]}\n---", flush=True)
        try:
            # Strip markdown code fences if model wraps response in ```json ... ```
            text = raw.strip()
            if text.startswith("```"):
                text = text.split("```", 2)[1]
                if text.startswith("json"):
                    text = text[4:]
                text = text.rsplit("```", 1)[0].strip()
            data = json.loads(text)
            valid_fields = {f.name for f in GroundedClaim.__dataclass_fields__.values()}
            return GeneratedAnswer(
                summary=data["summary"],
                claims=[GroundedClaim(**{k: v for k, v in c.items() if k in valid_fields}) for c in data["claims"]],
            )
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            if attempt < max_retries:
                prompt = (
                    f"Your previous response was not valid JSON. Error: {e}\n"
                    f"Original response: {raw}\n\n"
                    f"Return ONLY valid JSON matching the schema."
                )
            else:
                return GeneratedAnswer(summary="Failed to parse response.", claims=[])

def _format_context(chunks: list[RetrievedChunk]) -> str:
    lines = []
    for c in chunks:
        lines.append(
            f"[chunk_id={c.chunk_id}] [{c.paper_title} | {', '.join(c.authors)} | "
            f"{c.published_date} | section={c.section}]\n{c.text}"
        )
    return "\n\n---\n\n".join(lines)
