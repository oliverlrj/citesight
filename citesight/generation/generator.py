import json
import re
from dataclasses import dataclass
from openai import OpenAI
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

@dataclass
class GeneratedAnswer:
    summary: str
    claims: list[GroundedClaim]

SYSTEM_PROMPT = """You are a scientific information retrieval assistant. You will be given a query and numbered source passages from scientific papers.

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
      "section": "section name"
    }
  ]
}

Rules:
- Every claim MUST be grounded in an exact verbatim substring from the provided passages.
- Do NOT make claims that cannot be directly supported by the passages.
- Do NOT paraphrase — quoted_chunk must be a verbatim substring of the passage.
- Return ONLY the JSON object, no markdown, no explanation."""

def generate_grounded_answer(
    query: str,
    retrieved_chunks: list[RetrievedChunk],
    client: OpenAI,
    max_retries: int = 2,
) -> GeneratedAnswer:
    context = _format_context(retrieved_chunks)
    user_message = f"Query: {query}\n\nSource Passages:\n{context}"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    for attempt in range(max_retries + 1):
        response = client.chat.completions.create(
            model="gpt-4o",
            max_tokens=2048,
            messages=messages,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content
        try:
            data = json.loads(raw)
            return GeneratedAnswer(
                summary=data["summary"],
                claims=[GroundedClaim(**c) for c in data["claims"]],
            )
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            if attempt < max_retries:
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user", "content": f"Your response was not valid. Error: {e}. Return ONLY valid JSON matching the schema."})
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
