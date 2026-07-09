"""Core matching engine: TF-IDF vectorization + cosine similarity between
resumes and a job description. Fully local — scikit-learn's TfidfVectorizer
requires no model download, unlike neural sentence embeddings — so this
runs end-to-end with zero external dependencies or network access.
"""

import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class MatchResult:
    candidate_id: str
    score: float                 # 0-1 cosine similarity
    matched_terms: list[str]     # terms present in both JD and resume
    missing_terms: list[str]     # important JD terms absent from resume


def _tokenize_for_overlap(text: str) -> set[str]:
    """Lowercase word tokenization for the human-readable overlap
    explanation (separate from the TF-IDF vectorizer's own internal
    tokenization, kept simple so it's easy to reason about)."""
    return set(re.findall(r"[a-zA-Z][a-zA-Z0-9+.#-]{1,}", text.lower()))


def _top_jd_terms(vectorizer: TfidfVectorizer, jd_vector, n=15) -> list[str]:
    """Extract the JD's highest-TF-IDF-weight terms — these are the terms
    that most distinguish this JD from generic text, and therefore the
    most meaningful ones to check for in a resume."""
    feature_names = vectorizer.get_feature_names_out()
    scores = jd_vector.toarray()[0]
    top_indices = scores.argsort()[::-1][:n]
    return [feature_names[i] for i in top_indices if scores[i] > 0]


def rank_resumes(job_description: str, resumes: dict[str, str],
                  top_n_terms: int = 15) -> list[MatchResult]:
    """Rank resumes against a job description by TF-IDF cosine similarity.

    Args:
        job_description: the job description text
        resumes: dict of candidate_id -> resume text
        top_n_terms: how many top JD terms to use for the matched/missing
            terms explanation

    Returns:
        MatchResults sorted by score, descending.
    """
    candidate_ids = list(resumes.keys())
    corpus = [job_description] + [resumes[cid] for cid in candidate_ids]

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    tfidf_matrix = vectorizer.fit_transform(corpus)

    jd_vector = tfidf_matrix[0:1]
    resume_vectors = tfidf_matrix[1:]

    similarities = cosine_similarity(jd_vector, resume_vectors)[0]
    jd_top_terms = _top_jd_terms(vectorizer, jd_vector, n=top_n_terms)

    results = []
    for cid, score in zip(candidate_ids, similarities):
        resume_tokens = _tokenize_for_overlap(resumes[cid])
        matched = [t for t in jd_top_terms if any(
            word in resume_tokens for word in t.split()
        )]
        missing = [t for t in jd_top_terms if t not in matched]

        results.append(MatchResult(
            candidate_id=cid,
            score=round(float(score), 4),
            matched_terms=matched,
            missing_terms=missing,
        ))

    results.sort(key=lambda r: r.score, reverse=True)
    return results
