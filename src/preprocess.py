"""Text preprocessing and feature pipeline for resume↔JD matching."""
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

_WORD_RE = re.compile(r"[a-z0-9+#]+")


def clean(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    return " ".join(_WORD_RE.findall(text.lower()))


def build_vectorizer() -> FeatureUnion:
    """TF-IDF over resume + JD as separate feature spaces, then concatenated."""
    return FeatureUnion([
        ("resume_tfidf", TfidfVectorizer(
            preprocessor=clean,
            ngram_range=(1, 2),
            min_df=1,
            max_features=5000,
        )),
        ("jd_tfidf", TfidfVectorizer(
            preprocessor=clean,
            ngram_range=(1, 2),
            min_df=1,
            max_features=5000,
        )),
    ])


def make_pairs(resumes: list[str], jds: list[str]) -> list[str]:
    """Concatenate resume + JD with a separator token for joint encoding."""
    return [f"{clean(r)} [SEP] {clean(j)}" for r, j in zip(resumes, jds)]
