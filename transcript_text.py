"""Plain transcript formatting helpers. Time metadata is intentionally excluded."""
import re
import unicodedata


def clean_transcript(value):
    """Normalize transcript whitespace and punctuation without adding timecodes."""
    text = unicodedata.normalize("NFC", str(value or ""))
    text = text.replace("\ufeff", "").replace("\u200b", "").replace("\u00a0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    result = []
    for raw_line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            continue
        line = re.sub(r"\s+([،؛؟!.,:;)\]\}])", r"\1", line)
        line = re.sub(r"([\(\[\{])\s+", r"\1", line)
        result.append(line)
    return "\n\n".join(result)


def combine_transcripts(parts):
    """Join recordings into one clean document, without filenames or generated timestamps."""
    cleaned = [clean_transcript(part) for part in parts]
    return "\n\n".join(part for part in cleaned if part)
