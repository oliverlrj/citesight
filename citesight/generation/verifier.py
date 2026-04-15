import json
from dataclasses import dataclass
import google.generativeai as genai
from citesight.generation.generator import GroundedClaim

@dataclass
class VerifiedClaim:
    claim: GroundedClaim
    is_valid: bool
    verdict: str    # "SUPPORTED" | "PARTIAL" | "UNSUPPORTED"
    rationale: str

VERIFIER_PROMPT = """You are a skeptical peer reviewer auditing citation accuracy.

For each claim-quote pair below, determine whether the quoted text actually supports the stated claim.

Respond with ONLY a JSON object with a "verdicts" array:
{
  "verdicts": [
    {
      "verdict": "SUPPORTED",
      "rationale": "One sentence explaining your verdict."
    }
  ]
}

Verdicts:
- SUPPORTED: The quote directly and clearly supports the claim.
- PARTIAL: The quote is related but does not fully support the claim.
- UNSUPPORTED: The quote does not support the claim or the claim goes beyond what the quote says.

Return ONLY the JSON object, nothing else."""

def verify_claims(
    claims: list[GroundedClaim],
    chunks_by_id: dict,
    model: genai.GenerativeModel,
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

    response = model.generate_content("\n\n".join(pairs))
    raw = response.text

    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            verdicts = parsed
        elif isinstance(parsed, dict):
            verdicts = parsed.get("verdicts") or next(
                (v for v in parsed.values() if isinstance(v, list)), []
            )
        else:
            verdicts = []
    except json.JSONDecodeError:
        verdicts = []

    if not verdicts:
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
