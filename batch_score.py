"""
batch_score.py
---------------
Command-line utility to rank all resumes in a folder against a job
description text file, without needing to run the Flask server.

Usage:
    python batch_score.py --jd job_description.txt --resumes ./sample_data --out results.csv
"""

import argparse
import os
import sys

from resume_parser import ResumeParser
from text_preprocessor import TextPreprocessor, DEFAULT_SKILL_VOCAB
from ranking_engine import RankingEngine


def main():
    ap = argparse.ArgumentParser(description="Batch-score resumes against a job description.")
    ap.add_argument("--jd", required=True, help="Path to a .txt file containing the job description.")
    ap.add_argument("--resumes", required=True, help="Folder containing resume PDFs.")
    ap.add_argument("--out", default="results.csv", help="Output CSV path (default: results.csv).")
    args = ap.parse_args()

    if not os.path.isfile(args.jd):
        sys.exit(f"Job description file not found: {args.jd}")
    if not os.path.isdir(args.resumes):
        sys.exit(f"Resumes folder not found: {args.resumes}")

    with open(args.jd, "r", encoding="utf-8") as f:
        job_description = f.read()

    parser = ResumeParser()
    preprocessor = TextPreprocessor()
    engine = RankingEngine()

    pdf_files = [f for f in os.listdir(args.resumes) if f.lower().endswith(".pdf")]
    if not pdf_files:
        sys.exit(f"No PDF files found in {args.resumes}")

    print(f"Found {len(pdf_files)} resume(s). Parsing...")

    resume_payload = []
    for fname in pdf_files:
        full_path = os.path.join(args.resumes, fname)
        try:
            parsed = parser.parse(full_path)
            processed = preprocessor.preprocess(parsed["text"])
            resume_payload.append({"filename": fname, "text": processed})
        except ValueError as e:
            print(f"  [skipped] {fname}: {e}")

    if not resume_payload:
        sys.exit("No resumes could be parsed successfully.")

    jd_processed = preprocessor.preprocess(job_description)
    results_df = engine.rank(jd_processed, resume_payload)

    results_df.to_csv(args.out, index=False)
    print(f"\nRanked {len(results_df)} resumes. Results saved to: {args.out}\n")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
