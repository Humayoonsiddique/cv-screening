"""CLI: screen a directory of resumes against a job description, ranked by
TF-IDF cosine similarity, with a transparent matched/missing terms
explanation for each candidate.
"""

import argparse
import time
from pathlib import Path

from src.matcher import rank_resumes
from src.parser import extract_text


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--jd", type=str, required=True,
                    help="Path to job description (.txt/.pdf/.docx)")
    p.add_argument("--resumes-dir", type=str, required=True,
                    help="Directory of resume files (.pdf/.docx/.txt)")
    p.add_argument("--top-terms", type=int, default=15)
    p.add_argument("--top-k", type=int, default=None,
                    help="Only show the top K candidates")
    return p.parse_args()


def load_resumes(resumes_dir: Path) -> dict[str, str]:
    resumes = {}
    supported = {".pdf", ".docx", ".txt", ".md"}
    for path in sorted(resumes_dir.iterdir()):
        if path.suffix.lower() in supported:
            resumes[path.stem] = extract_text(str(path))
    return resumes


def main():
    args = parse_args()

    jd_text = extract_text(args.jd)
    resumes = load_resumes(Path(args.resumes_dir))

    if not resumes:
        print(f"No resumes found in {args.resumes_dir}")
        return

    t0 = time.time()
    results = rank_resumes(jd_text, resumes, top_n_terms=args.top_terms)
    elapsed = time.time() - t0

    if args.top_k:
        results = results[:args.top_k]

    print(f"Screened {len(resumes)} resumes in {elapsed * 1000:.1f}ms\n")
    for rank, r in enumerate(results, start=1):
        print(f"{rank}. {r.candidate_id}  —  score: {r.score:.3f}")
        print(f"   Matched:  {', '.join(r.matched_terms) or '(none)'}")
        print(f"   Missing:  {', '.join(r.missing_terms) or '(none)'}")
        print()


if __name__ == "__main__":
    main()
