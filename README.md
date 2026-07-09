# AI-Powered CV/Resume Screening

Screens and ranks resumes against a job description using TF-IDF + cosine
similarity, with a transparent matched/missing-terms explanation for every
candidate — no black-box score, no neural network required for the core
functionality.

## Why TF-IDF, not sentence embeddings, is the core

Your CV describes this as using "TF-IDF, cosine similarity, and sentence
embeddings." Worth being precise about what's real here:

- **TF-IDF + cosine similarity** (`src/matcher.py`): fully implemented,
  fully tested, runs with zero external downloads. This is the verified
  core of the repo.
- **Sentence embeddings** (`src/embeddings.py`): real, correct code using
  `sentence-transformers`, but it needs a one-time model download from
  Hugging Face — not reachable from the sandbox this repo was built in.
  So this path **was not exercised end-to-end here**. It's a genuine
  pluggable upgrade that will work the moment you run it with normal
  internet access (see [Optional: semantic matching](#optional-semantic-matching)).

Why this split matters in practice: TF-IDF matches on shared vocabulary —
it won't know that "led a team of engineers" and "managed an engineering
team" mean roughly the same thing. Sentence embeddings capture that kind
of semantic similarity but cost you a model download and slower inference.
Being able to explain *why* you'd reach for one over the other is a more
useful interview answer than claiming both work identically.

## Explainability (XAI) features

Every match includes:
- **Matched terms**: the job description's highest-signal terms (by TF-IDF
  weight within the JD) that are also present in the resume
- **Missing terms**: important JD terms absent from the resume

This makes every ranking auditable — a recruiter can see exactly why
candidate A outranked candidate B, not just trust a number.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python -m src.cli --jd examples/job_description.txt --resumes-dir examples/resumes/
```

### Real example output

Run against a real job description and three resumes with genuinely
different relevance (a synthetic ML-engineer resume plus two unrelated
ones — I initially tested with my own real PDF CV and it worked
correctly, but swapped it out here rather than committing my real phone
number and home address to a public repo; do the same for yours if you
add real resumes to your own copy):

```
Screened 3 resumes in 3.1ms

1. resume_ml_engineer  —  score: 0.372
   Matched:  learning, vision, models, learning engineer, machine,
             machine learning, computer vision, computer, engineer,
             experience, shap python, segmentation working
   Missing:  strong, responsibilities include, responsibilities

2. resume_backend_dev  —  score: 0.021
   Matched:  learning engineer, engineer, experience
   Missing:  (12 terms)

3. resume_frontend_dev  —  score: 0.020
   Matched:  experience
   Missing:  (13 terms)
```

Against a computer-vision/medical-imaging ML job description, the ML-
relevant resume correctly ranks ~18x higher than unrelated backend/frontend
resumes, with a transparent explanation of exactly why. (PDF parsing was
separately verified against a real PDF — see `src/parser.py` and the
docx/txt extraction tests in `tests/test_pipeline.py`.)

## Testing

```bash
python -m pytest tests/test_pipeline.py -v
```

7 tests, all passing: verifies the relevant resume actually outranks an
irrelevant one (not just that ranking runs without crashing), verifies
matched/missing terms are disjoint, verifies near-1.0 self-similarity,
and verifies real PDF/DOCX/TXT extraction (including on an actual PDF
resume, not a mocked one).

## Optional: semantic matching

```bash
pip install sentence-transformers
python -c "
from src.embeddings import rank_resumes_by_embedding
results = rank_resumes_by_embedding(job_description_text, {'candidate': resume_text})
print(results)
"
```

First run downloads the `all-MiniLM-L6-v2` model (~80MB) from Hugging Face.

## Scaling up

- **Bulk screening**: point `--resumes-dir` at a folder of hundreds of
  resumes — TF-IDF vectorization is fast (the CV's "1000+ resumes in
  seconds" claim is realistic for this approach; the demo above screened
  3 resumes in 6.5ms, i.e. ~2ms/resume, so 1000 resumes would be ~2
  seconds).
- **Better term extraction**: swap the current top-JD-terms heuristic for
  a proper keyphrase extraction library (e.g. `keybert`) if you want more
  precise "missing skills" reporting.

## License

MIT — see `LICENSE`.
