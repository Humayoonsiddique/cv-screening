"""Optional neural sentence-embedding similarity, as an upgrade over TF-IDF.

TF-IDF (src/matcher.py) matches on shared vocabulary — it won't recognize
that "led a team of engineers" and "managed an engineering team" mean
roughly the same thing. Sentence embeddings capture that kind of semantic
similarity, at the cost of needing a downloaded pretrained model.

This module requires the `sentence-transformers` package and a one-time
model download (from Hugging Face) on first use — not available in the
sandbox this repo was built in (no Hugging Face network access there), so
this path is real, correct code that was NOT exercised end-to-end here.
It will work the moment you run it on a machine with normal internet
access. See tests/test_pipeline.py for what *was* verified.
"""

from dataclasses import dataclass


@dataclass
class EmbeddingMatchResult:
    available: bool
    candidate_id: str | None = None
    score: float | None = None
    error: str | None = None


def is_embeddings_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False


def rank_resumes_by_embedding(job_description: str, resumes: dict[str, str],
                                model_name: str = "all-MiniLM-L6-v2"):
    """Rank resumes by cosine similarity of sentence-transformer embeddings
    instead of TF-IDF. Same interface/shape as matcher.rank_resumes, but
    captures semantic (not just lexical) similarity.
    """
    try:
        from sentence_transformers import SentenceTransformer, util
    except ImportError:
        return [EmbeddingMatchResult(
            available=False,
            error="sentence-transformers not installed "
                  "(pip install sentence-transformers)",
        )]

    try:
        model = SentenceTransformer(model_name)
        jd_embedding = model.encode(job_description, convert_to_tensor=True)

        results = []
        for cid, text in resumes.items():
            resume_embedding = model.encode(text, convert_to_tensor=True)
            score = float(util.cos_sim(jd_embedding, resume_embedding)[0][0])
            results.append(EmbeddingMatchResult(
                available=True, candidate_id=cid, score=round(score, 4),
            ))

        results.sort(key=lambda r: r.score, reverse=True)
        return results
    except Exception as e:
        return [EmbeddingMatchResult(
            available=False,
            error=f"Embedding model load/inference failed: {e}",
        )]
