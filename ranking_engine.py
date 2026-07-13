"""
ranking_engine.py
------------------
Core scoring logic: builds a TF-IDF representation of the job description
and every candidate resume, then ranks resumes by cosine similarity to the
job description vector.

Design notes:
- We fit ONE TfidfVectorizer on the combined corpus (JD + all resumes) so
  that all documents share the same vocabulary / IDF weights. Fitting
  separately per-resume would make similarity scores incomparable across
  candidates.
- Cosine similarity is used (rather than Euclidean distance) because it is
  invariant to document length — a 1-page resume shouldn't be penalized
  against a 2-page resume purely for having fewer words.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd


class RankingEngine:
    def __init__(self, ngram_range=(1, 2), max_features=5000):
        # unigrams + bigrams capture phrases like "machine learning",
        # "power bi", "data analysis" — much stronger signal than unigrams alone.
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            sublinear_tf=True,  # dampens the effect of very high term counts
        )

    def rank(self, job_description: str, resumes: list) -> pd.DataFrame:
        """
        Args:
            job_description: preprocessed JD text (single string).
            resumes: list of dicts, each with at least
                      {"filename": str, "text": str}  (preprocessed text).

        Returns:
            pandas DataFrame sorted by descending similarity score, with
            columns: filename, score, rank.
        """
        if not resumes:
            raise ValueError("No resumes provided for ranking.")

        corpus = [job_description] + [r["text"] for r in resumes]

        tfidf_matrix = self.vectorizer.fit_transform(corpus)

        jd_vector = tfidf_matrix[0:1]
        resume_vectors = tfidf_matrix[1:]

        similarities = cosine_similarity(jd_vector, resume_vectors).flatten()

        results = pd.DataFrame({
            "filename": [r["filename"] for r in resumes],
            "score": similarities,
        })

        results["score"] = (results["score"] * 100).round(2)  # as percentage
        results = results.sort_values(by="score", ascending=False).reset_index(drop=True)
        results.insert(0, "rank", results.index + 1)

        return results

    def get_top_matching_terms(self, job_description: str, resume_text: str, top_n: int = 10) -> list:
        """
        Returns the top N shared TF-IDF terms between a single resume and the
        JD — useful to explain *why* a resume scored the way it did.
        """
        corpus = [job_description, resume_text]
        matrix = self.vectorizer.fit_transform(corpus)
        feature_names = self.vectorizer.get_feature_names_out()

        jd_row = matrix[0].toarray().flatten()
        resume_row = matrix[1].toarray().flatten()

        # terms present in both documents, scored by combined TF-IDF weight
        shared_scores = []
        for idx, term in enumerate(feature_names):
            if jd_row[idx] > 0 and resume_row[idx] > 0:
                shared_scores.append((term, jd_row[idx] + resume_row[idx]))

        shared_scores.sort(key=lambda x: x[1], reverse=True)
        return [term for term, _ in shared_scores[:top_n]]
