import json
from dataclasses import dataclass
from openai import OpenAI
from citesight.generation.generator import GroundedClaim

@dataclass
class VerifiedClaim:
    claim: GroundedClaim
    is_valid: bool
    verdict: str    # "SUPPORTED" | "PARTIAL" | "UNSUPPORTED"
    rationale: str

VERIFIER_PROMPT = """You are a skeptical peer reviewer auditing citation accuracy.

For each claim-quote pair below, determine whether the quoted text actually supports the stated claim.

Respond with ONLY a JSON array of objects:
[
  {
    "verdict": "SUPPORTED",
    "rationale": "One sentence explaining your verdict."
  }
]

Verdicts:
- SUPPORTED: The quote directly and clearly supports the claim.
- PARTIAL: The quote is related but does not fully support the claim.
- UNSUPPORTED: The quote does not support the claim or the claim goes beyond what the quote says.

Return ONLY the JSON array, nothing else."""

def verify_claims(
    claims: list[GroundedClaim],
    chunks_by_id: dict,
    client: OpenAI,
) -> list[VerifiedClaim]:
    if not claims:
        return []

    pairs = []
    for i, c in enumerate(claims):
        source = chunks_by_id.get(c.chunk_id)
        source_text = source.text if source else c.quoted_chunk
        pairs.append(
            f"Pair {i+1}:\nClaim: {c.claim_text}\nQuote: {c.quoted_chunk}\nFull source: {source_text}"
        )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=1024,
        messages=[
            {"role": "system", "content": VERIFIER_PROMPT},
            {"role": "user", "content": "\n\n".join(pairs)},
        ],
        response_format={"type": "json_object"},
    )

    raw = response.choices[0].message.content
    try:
        # gpt-4o-mini with json_object mode may wrap in an object
        parsed = json.loads(raw)
        # Handle both {"verdicts": [...]} and direct array (as string)
        if isinstance(parsed, list):
            verdicts = parsed
        elif isinstance(parsed, dict):
            # find the first list value
            verdicts = next(v for v in parsed.values() if isinstance(v, list))
    except (json.JSONDecodeError, StopIteration):
        verdicts = [{"verdict": "UNSUPPORTED", "rationale": "Parse error"}] * len(claims)

    results = []
    for i, c in enumerate(claims):
        v = verdicts[i] if i < len(verdicts) else {"verdict": "UNSUPPORTED", "rationale": "Missing verdict"}
        results.append(VerifiedClaim(
            claim=c,
            is_valid=v.get("verdict") == "SUPPORTED",
            verdict=v.get("verdict", "UNSUPPORTED"),
            rationale=v.get("rationale", ""),
        ))
    return results
