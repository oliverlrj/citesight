from citesight.scoring.confidence import compute_confidence, token_f1


# Simple mock objects — don't import GroundedClaim/RetrievedChunk (not implemented yet)
class MockClaim:
    def __init__(self, claim_text: str, quoted_chunk: str):
        self.claim_text = claim_text
        self.quoted_chunk = quoted_chunk


class MockChunk:
    def __init__(self, text: str, similarity: float = 0.9):
        self.text = text
        self.similarity_score = similarity


def test_high_confidence_when_quote_present():
    text = "RAG improves factual accuracy by grounding responses."
    claim = MockClaim("RAG improves accuracy.", "RAG improves factual accuracy")
    chunk = MockChunk(text, similarity=0.95)
    score = compute_confidence(claim, chunk)
    assert score > 0.6


def test_low_confidence_when_quote_absent():
    text = "Transformers use attention mechanisms."
    claim = MockClaim("RAG improves accuracy.", "RAG improves factual accuracy")
    chunk = MockChunk(text, similarity=0.3)
    score = compute_confidence(claim, chunk)
    assert score < 0.6


def test_token_f1():
    assert token_f1("the cat sat", "the cat sat") == 1.0
    assert token_f1("cat", "dog") == 0.0
    assert 0.0 < token_f1("the cat", "cat sat") < 1.0


def test_confidence_returns_float_in_range():
    claim = MockClaim("some claim", "some text")
    chunk = MockChunk("some text here", similarity=0.7)
    score = compute_confidence(claim, chunk)
    assert 0.0 <= score <= 1.0
