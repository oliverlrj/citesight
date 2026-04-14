import difflib


def compute_confidence(claim, source_chunk) -> float:
    """
    Aggregates three signals:
    - Retrieval similarity (40%): cosine similarity from ChromaDB
    - Lexical overlap (30%): token F1 between claim text and quoted chunk
    - Quote fidelity (30%): is quoted_chunk a near-substring of source text?
    """
    retrieval_score = max(0.0, min(1.0, source_chunk.similarity_score))
    lexical_score = token_f1(claim.claim_text, claim.quoted_chunk)
    fidelity_score = _quote_fidelity(claim.quoted_chunk, source_chunk.text)

    return round(
        0.4 * retrieval_score +
        0.3 * lexical_score +
        0.3 * fidelity_score,
        3
    )


def token_f1(text_a: str, text_b: str) -> float:
    tokens_a = set(text_a.lower().split())
    tokens_b = set(text_b.lower().split())
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a & tokens_b
    precision = len(intersection) / len(tokens_b)
    recall = len(intersection) / len(tokens_a)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _quote_fidelity(quoted: str, source_text: str) -> float:
    """
    Measures how faithfully the quoted_chunk appears in the source text.
    Uses difflib SequenceMatcher for fuzzy substring match.
    Returns 1.0 if exact substring, 0.0 if completely absent.
    """
    quoted_lower = quoted.lower().strip()
    source_lower = source_text.lower()
    if quoted_lower in source_lower:
        return 1.0
    matcher = difflib.SequenceMatcher(None, quoted_lower, source_lower)
    return matcher.ratio()
