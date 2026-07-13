"""
app.py
------
Flask web application for the Resume Screening System.

Flow:
  1. User pastes/enters a job description and uploads one or more resume PDFs.
  2. resume_parser.py extracts raw text from each PDF (PyMuPDF).
  3. text_preprocessor.py cleans + lemmatizes text (SpaCy).
  4. ranking_engine.py builds TF-IDF vectors and ranks resumes by cosine
     similarity to the job description (Scikit-learn).
  5. Results are rendered as a sortable table (Pandas -> HTML) with the
     matched-skills and top-shared-terms shown per candidate.
"""

import os
import uuid
import logging
from flask import Flask, render_template, request, redirect, url_for, flash, session
from werkzeug.utils import secure_filename

from resume_parser import ResumeParser
from text_preprocessor import TextPreprocessor, DEFAULT_SKILL_VOCAB
from ranking_engine import RankingEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
ALLOWED_EXTENSIONS = {"pdf"}
MAX_CONTENT_LENGTH = 20 * 1024 * 1024  # 20 MB total upload cap

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")

# Instantiate the pipeline components once (SpaCy model load is expensive,
# so we do it a single time at process startup, not per-request).
parser = ResumeParser()
preprocessor = TextPreprocessor()
engine = RankingEngine()


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/screen", methods=["POST"])
def screen_resumes():
    job_description = request.form.get("job_description", "").strip()

    if not job_description:
        flash("Please enter a job description.", "error")
        return redirect(url_for("index"))

    files = request.files.getlist("resumes")
    files = [f for f in files if f and f.filename]

    if not files:
        flash("Please upload at least one resume (PDF).", "error")
        return redirect(url_for("index"))

    # Create a unique subfolder per screening session so concurrent users
    # / repeated runs don't collide or overwrite each other's files.
    session_id = uuid.uuid4().hex[:10]
    session_folder = os.path.join(app.config["UPLOAD_FOLDER"], session_id)
    os.makedirs(session_folder, exist_ok=True)

    parsed_resumes = []
    errors = []

    for file in files:
        if not allowed_file(file.filename):
            errors.append(f"'{file.filename}' skipped — only PDF files are supported.")
            continue

        safe_name = secure_filename(file.filename)
        save_path = os.path.join(session_folder, safe_name)
        file.save(save_path)

        try:
            parsed = parser.parse(save_path)
            parsed_resumes.append(parsed)
        except ValueError as e:
            errors.append(str(e))

    if not parsed_resumes:
        flash("None of the uploaded files could be processed. " + " ".join(errors), "error")
        return redirect(url_for("index"))

    # Preprocess JD + all resumes
    jd_processed = preprocessor.preprocess(job_description)

    resume_payload = []
    raw_text_by_filename = {}
    for r in parsed_resumes:
        processed_text = preprocessor.preprocess(r["text"])
        resume_payload.append({"filename": r["filename"], "text": processed_text})
        raw_text_by_filename[r["filename"]] = r["text"]

    # Rank
    results_df = engine.rank(jd_processed, resume_payload)

    # Enrich each result with matched skills + top shared terms for explainability
    enriched_results = []
    for _, row in results_df.iterrows():
        filename = row["filename"]
        raw_text = raw_text_by_filename[filename]
        matched_skills = preprocessor.extract_skills(raw_text, DEFAULT_SKILL_VOCAB)
        top_terms = engine.get_top_matching_terms(
            jd_processed,
            next(rp["text"] for rp in resume_payload if rp["filename"] == filename),
            top_n=8,
        )
        enriched_results.append({
            "rank": int(row["rank"]),
            "filename": filename,
            "score": row["score"],
            "matched_skills": matched_skills,
            "top_terms": top_terms,
        })

    return render_template(
        "results.html",
        results=enriched_results,
        job_description=job_description,
        num_resumes=len(parsed_resumes),
        errors=errors,
    )


@app.errorhandler(413)
def too_large(e):
    flash("Upload too large. Total upload size must be under 20 MB.", "error")
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
