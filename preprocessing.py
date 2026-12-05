import re
import unicodedata

def normalize_text(text: str) -> str:
    """Lightweight normalization for English + Manglish text.

    Keep words and punctuation that may carry meaning. This does not translate
    Manglish; it only normalizes spacing, Unicode and repeated characters.
    """
    text = unicodedata.normalize("NFKC", str(text or "")).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"@\w+", " USER ", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"(.)\1{3,}", r"\1\1", text)
    text = re.sub(r"[^\w\s']", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text
