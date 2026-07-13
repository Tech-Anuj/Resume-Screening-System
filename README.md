# Resume Screening System

Automated resume ranking system that scores candidate resumes against a job
description using **TF-IDF** vectorization and **cosine similarity**.

Built to match the project stack: **Python, SpaCy, Scikit-learn, PyMuPDF,
Pandas, Flask**.

---

## How It Works

1. **Parse** — `resume_parser.py` uses **PyMuPDF** to extract raw text from
   uploaded PDF resumes.
2. **Preprocess** — `text_preprocessor.py` uses **SpaCy** to lowercase,
   tokenize, remove stopwords, and lemmatize both the job description and
   every resume.
3. **Vectorize & Score** — `ranking_engine.py` uses **Scikit-learn**'s
   `TfidfVectorizer` (unigrams + bigrams) to build a shared vocabulary across
   the JD and all resumes, then computes **cosine similarity** between each
   resume vector and the JD vector.
4. **Rank & Present** — Results are sorted with **Pandas** and rendered as a
   ranked table via **Flask**, along with matched skills and the top shared
   keywords per candidate (for explainability).

---

## Project Structure

```
resume_screening_system/
├── app.py                  # Flask routes (upload -> screen -> results)
├── resume_parser.py        # PyMuPDF text extraction
├── text_preprocessor.py    # SpaCy cleaning + lemmatization + skill matching
├── ranking_engine.py       # TF-IDF + cosine similarity ranking
├── batch_score.py          # CLI tool to score a folder of resumes (no UI needed)
├── requirements.txt
├── templates/
│   ├── index.html          # Upload form
│   └── results.html        # Ranked results table
├── static/
│   └── style.css
└── uploads/                 # Runtime folder for uploaded PDFs (auto-created)
```

---

## Setup

```bash
# 1. Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the SpaCy English model
python -m spacy download en_core_web_sm

# 4. Run the app
python app.py
```

Then open **http://localhost:5000** in your browser.

---

## Usage (Web UI)

1. Paste the job description into the text box.
2. Upload one or more resume PDFs.
3. Click **Rank Resumes**.
4. View candidates sorted by match score (0–100%), with matched skills and
   top shared keywords shown per candidate.

## Usage (Command Line / Batch Mode)

Useful for scoring many resumes at once, e.g. for a hiring pipeline script:

```bash
python batch_score.py --jd job_description.txt --resumes ./resumes_folder --out results.csv
```

This prints a ranked table to the console and saves a CSV.

---

## Design Notes / Talking Points (for interviews)

- **Shared vocabulary fitting**: The TF-IDF vectorizer is fit once on the
  combined corpus (JD + all resumes), not separately per resume — this keeps
  similarity scores comparable across candidates.
- **Cosine similarity over Euclidean distance**: Cosine similarity is
  length-invariant, so a 1-page resume isn't unfairly penalized against a
  2-page resume just for having fewer words.
- **Bigrams matter**: `ngram_range=(1,2)` captures multi-word technical
  phrases like "machine learning" or "power bi" that unigrams alone would
  miss.
- **`sublinear_tf=True`**: Dampens the effect of a term appearing many times
  in one document (e.g. a resume that repeats "Python" 15 times shouldn't
  dominate purely on repetition).
- **Explainability**: Beyond just a similarity score, the system surfaces
  *which* skills and keywords actually matched — this is important for any
  system making decisions about people, so a recruiter can sanity-check the
  ranking rather than trusting a black-box score.
- **Separation of concerns**: Parsing (I/O), preprocessing (NLP), and ranking
  (ML) are in separate modules so each is independently testable and you
  could swap in a different parser (e.g. .docx support) without touching the
  ranking logic.

---

## Possible Extensions

- Add `.docx` resume support (e.g. via `python-docx`).
- Replace TF-IDF with sentence embeddings (e.g. `sentence-transformers`) for
  semantic (not just lexical) matching.
- Add a weighted scoring model that combines TF-IDF similarity with
  rule-based signals (years of experience, education level, certifications).
- Persist results to a database (SQLite/Postgres) instead of ephemeral
  session-based CSV/HTML output.
- Add authentication so multiple recruiters can have private screening
  sessions.
