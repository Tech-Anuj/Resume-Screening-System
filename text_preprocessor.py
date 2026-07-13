"""
text_preprocessor.py
---------------------
NLP preprocessing pipeline built on SpaCy. Cleans raw resume / job-description
text before it is fed into the TF-IDF vectorizer.

Pipeline steps:
    1. Lowercasing
    2. Tokenization (via SpaCy)
    3. Stopword removal
    4. Punctuation / whitespace token removal
    5. Lemmatization
    6. Optional: keep only alphabetic tokens above a min length

We disable SpaCy's parser and NER components since we only need
tokenization + lemmatization + POS for stopword-ish filtering — this keeps
processing fast, which matters when screening hundreds of resumes.
"""

import re
import spacy


class TextPreprocessor:
    def __init__(self, model_name: str = "en_core_web_sm", min_token_len: int = 2):
        try:
            self.nlp = spacy.load(model_name, disable=["ner", "parser"])
        except OSError as e:
            raise OSError(
                f"SpaCy model '{model_name}' not found. Run:\n"
                f"    python -m spacy download {model_name}\n"
            ) from e

        self.min_token_len = min_token_len

        # Domain-specific noise words common in resumes/JDs that don't carry
        # discriminative signal for TF-IDF ranking.
        self.custom_stopwords = {
            "resume", "curriculum", "vitae", "cv", "page", "email", "phone",
            "address", "linkedin", "github", "http", "https", "www",
        }

    def clean_text(self, text: str) -> str:
        """Basic regex-level cleanup before tokenization."""
        text = text.lower()
        text = re.sub(r"[\r\n\t]+", " ", text)          # collapse newlines/tabs
        text = re.sub(r"\S+@\S+", " ", text)             # strip emails
        text = re.sub(r"http\S+|www\.\S+", " ", text)    # strip URLs
        text = re.sub(r"[^a-z0-9\s+#./-]", " ", text)    # keep tech symbols like c++, c#
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def preprocess(self, text: str) -> str:
        """
        Full pipeline: clean -> tokenize -> filter -> lemmatize.

        Returns a single space-joined string of lemmatized tokens, ready to
        be passed into TfidfVectorizer.
        """
        cleaned = self.clean_text(text)
        doc = self.nlp(cleaned)

        tokens = []
        for token in doc:
            if token.is_space or token.is_punct:
                continue
            if token.is_stop:
                continue
            if len(token.text) < self.min_token_len:
                continue
            if token.lemma_.strip() in self.custom_stopwords:
                continue
            tokens.append(token.lemma_.strip())

        return " ".join(tokens)

    def extract_skills(self, text: str, skill_vocabulary: set) -> list:
        """
        Naive skill-matching: intersects lemmatized tokens with a known
        skill vocabulary. Useful for showing "matched skills" in the UI
        alongside the numeric similarity score.
        """
        cleaned = self.clean_text(text)
        found = set()
        for skill in skill_vocabulary:
            if skill.lower() in cleaned:
                found.add(skill)
        return sorted(found)


# A small default technical-skill vocabulary used for the "matched skills"
# feature in the UI. Extend this list for your own domain.
DEFAULT_SKILL_VOCAB = {
    "python", "java", "c++", "sql", "javascript", "react", "node.js",
    "flask", "django", "tensorflow", "pytorch", "scikit-learn", "pandas",
    "numpy", "spacy", "nlp", "machine learning", "deep learning",
    "power bi", "tableau", "excel", "aws", "azure", "gcp", "docker",
    "kubernetes", "git", "rest api", "html", "css", "mongodb", "mysql",
    "data analysis", "data visualization", "statistics", "lstm", "bert",
}
