"""Tests for the resume parsing and TF-IDF matching pipeline. Uses
synthetic resumes with a clear, known ground-truth ranking so the tests
verify actual matching behavior, not just that the code runs."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from docx import Document

from src.embeddings import is_embeddings_available
from src.matcher import rank_resumes
from src.parser import extract_text

JOB_DESCRIPTION = """
Machine Learning Engineer - Computer Vision. Looking for experience with
PyTorch, CNNs, ResNet architectures, and medical imaging (MRI, NIfTI).
Explainable AI (Grad-CAM, SHAP) experience is a plus.
"""

STRONG_MATCH_RESUME = """
Deep learning engineer with 5 years of experience building CNN and ResNet
models in PyTorch for medical imaging, including MRI segmentation with
NIfTI data. Applied Grad-CAM for model explainability.
"""

WEAK_MATCH_RESUME = """
Frontend developer with experience in React, TypeScript, and CSS.
Built responsive UIs and worked on accessibility improvements.
"""


def test_tfidf_ranking_puts_relevant_resume_first():
    resumes = {"strong_candidate": STRONG_MATCH_RESUME, "weak_candidate": WEAK_MATCH_RESUME}
    results = rank_resumes(JOB_DESCRIPTION, resumes)

    assert results[0].candidate_id == "strong_candidate"
    assert results[0].score > results[1].score
    assert "pytorch" in results[0].matched_terms or any(
        "pytorch" in t for t in results[0].matched_terms
    )


def test_matched_and_missing_terms_are_disjoint_and_cover_top_terms():
    resumes = {"strong_candidate": STRONG_MATCH_RESUME, "weak_candidate": WEAK_MATCH_RESUME}
    results = rank_resumes(JOB_DESCRIPTION, resumes, top_n_terms=10)

    for r in results:
        assert set(r.matched_terms).isdisjoint(set(r.missing_terms))
        assert len(r.matched_terms) + len(r.missing_terms) <= 10


def test_identical_text_scores_near_one():
    resumes = {"exact_match": JOB_DESCRIPTION}
    results = rank_resumes(JOB_DESCRIPTION, resumes)
    assert results[0].score > 0.99


def test_docx_extraction_real_file():
    with tempfile.TemporaryDirectory() as tmp_dir:
        docx_path = Path(tmp_dir) / "resume.docx"
        doc = Document()
        doc.add_paragraph("Jane Doe - Software Engineer")
        doc.add_paragraph("Experience with Python and machine learning.")
        doc.save(docx_path)

        text = extract_text(str(docx_path))
        assert "Jane Doe" in text
        assert "machine learning" in text


def test_txt_extraction():
    with tempfile.TemporaryDirectory() as tmp_dir:
        txt_path = Path(tmp_dir) / "resume.txt"
        txt_path.write_text("Simple resume text.")
        assert extract_text(str(txt_path)) == "Simple resume text."


def test_unsupported_extension_raises():
    import pytest
    with pytest.raises(ValueError):
        extract_text("resume.xyz")


def test_embeddings_availability_check_does_not_crash():
    # Just verify the check itself is safe to call; doesn't assert True/False
    # since sentence-transformers may or may not be installed in a given env.
    result = is_embeddings_available()
    assert isinstance(result, bool)


if __name__ == "__main__":
    test_tfidf_ranking_puts_relevant_resume_first()
    test_matched_and_missing_terms_are_disjoint_and_cover_top_terms()
    test_identical_text_scores_near_one()
    test_docx_extraction_real_file()
    test_txt_extraction()
    test_embeddings_availability_check_does_not_crash()
    print("Smoke tests passed.")
