"""Hàm chuẩn hóa trường BibTeX và tên tác giả dùng chung giữa ``bibtex`` và ``dedup``."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi\s*:\s*)", re.IGNORECASE)
GENERIC_REFERENCE_TITLES = frozenset(
    {
        "arxiv",
        "arxiv preprint",
        "preprint",
        "arxivorg",
        "preprint arxiv",
        "researchgate",
        "github",
        "available online",
        "in press",
        "to appear",
        "none",
        "null",
    }
)
GENERIC_REFERENCE_TITLE_RE = re.compile(
    r"^(?:arxiv(?:\.org)?\s*[:\s]|arxiv\s+preprint\b|preprint\b|researchgate\b|github\b|"
    r"available\s+online\b|in\s+press\b|to\s+appear\b|(?:arxiv )?(?:org )?\d{4} \d{4,5}$|^arxiv \d)",
    re.IGNORECASE,
)
_POLLUTED_FIELD_RE = re.compile(r"``|''|\bhttps?://|\bdoi\s*:|10\.\d{4,9}/", re.IGNORECASE)
_DEDUP_GENERIC_TITLES = frozenset({"arxiv", "arxiv preprint", "preprint", "arxivorg"})
_DEDUP_GENERIC_TITLE_RE = re.compile(r"^(?:arxiv )?(?:org )?\d{4} \d{4,5}$|^arxiv \d")
_AUTHOR_JUNK_RE = re.compile(r"(?:``|''|https?://|10\.\d{4,9}/)")


def as_text(value: object) -> str | None:
    """Chuẩn hóa giá trị bất kỳ thành chuỗi non-empty hoặc ``None``."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def clean_doi(value: object) -> str | None:
    """Bỏ tiền tố URL/``doi:`` và dấu câu cuối DOI, giữ dấu ngoặc cân bằng bên trong."""
    doi = as_text(value)
    if not doi:
        return None
    doi = _DOI_PREFIX_RE.sub("", doi).rstrip(".,;:")
    while doi.endswith(")") and doi.count("(") < doi.count(")"):
        doi = doi[:-1].rstrip(".,;:")
    return doi or None


def normalize_doi(value: object) -> str | None:
    """Chuẩn hóa DOI để so khớp (lowercase, không tiền tố URL)."""
    doi = clean_doi(value)
    return doi.casefold() if doi else None


def normalize_title(value: object) -> str | None:
    """Chuẩn hóa title để so khớp: NFKC, casefold, bỏ dấu câu."""
    title = as_text(value)
    if not title:
        return None
    title = unicodedata.normalize("NFKC", title).casefold()
    return re.sub(r"[^\w]+", " ", title, flags=re.UNICODE).strip() or None


def is_generic_reference_text(value: object) -> bool:
    """True với nhãn venue chung như ``arXiv preprint`` hoặc title rỗng."""
    title = normalize_title(value)
    if not title:
        return True
    return title in _DEDUP_GENERIC_TITLES or bool(_DEDUP_GENERIC_TITLE_RE.match(title))


def dedup_title(value: object) -> str | None:
    """Không dùng nhãn xuất bản chung làm bằng chứng hai entry là cùng công trình."""
    title = normalize_title(value)
    if not title:
        return None
    if title in _DEDUP_GENERIC_TITLES or _DEDUP_GENERIC_TITLE_RE.match(title):
        return None
    return title


def title_quality(value: object) -> int:
    """Điểm chất lượng title: title thật > có nội dung > nhãn generic."""
    text = as_text(value)
    if not text:
        return 0
    normalized = normalize_title(text) or ""
    if is_generic_reference_text(text):
        return 1
    if _POLLUTED_FIELD_RE.search(text):
        return 2
    if len(normalized) > 300:
        return 5
    return 10 + min(len(normalized), 400)


def journal_quality(value: object) -> int:
    """Điểm chất lượng journal: venue thật > ``arXiv preprint`` > rỗng."""
    text = as_text(value)
    if not text:
        return 0
    normalized = normalize_title(text) or ""
    if normalized in _DEDUP_GENERIC_TITLES:
        return 1
    if _POLLUTED_FIELD_RE.search(text):
        return 2
    return 10 + min(len(normalized), 300)


def author_key(name: str) -> str:
    """Lấy khóa so khớp tác giả: họ nếu có dạng ``Họ, Tên``, ngược lại token cuối."""
    cleaned = unicodedata.normalize("NFKC", name).casefold()
    part = cleaned.split(",", 1)[0] if "," in cleaned else (cleaned.split()[-1] if cleaned.split() else "")
    return re.sub(r"[^\w]+", "", part, flags=re.UNICODE)


def author_signature(name: str) -> tuple[str, str]:
    """Khóa so khớp tác giả bỏ qua thứ tự ``J. Smith`` và ``Smith, J.``."""
    normalized = re.sub(r"[^\w\s,]", " ", name.casefold())
    if "," in normalized:
        surname, _, rest = normalized.partition(",")
    else:
        tokens = normalized.split()
        surname, rest = (tokens[-1], " ".join(tokens[:-1])) if tokens else ("", "")
    first = rest.split()[0][0] if rest.split() else ""
    return surname.strip(), first


def clean_authors(authors: Iterable[object]) -> list[str]:
    """Bỏ tác giả rác (title/venue dính vào) và dedupe theo họ + chữ đầu."""
    cleaned: list[str] = []
    seen: set[tuple[str, str]] = set()
    for value in authors:
        name = as_text(value)
        if not name:
            continue
        if _AUTHOR_JUNK_RE.search(name) or len(name) > 120:
            continue
        signature = author_signature(name)
        if not signature[0] or signature in seen:
            continue
        seen.add(signature)
        cleaned.append(name)
    return cleaned


__all__ = [
    "GENERIC_REFERENCE_TITLES",
    "GENERIC_REFERENCE_TITLE_RE",
    "as_text",
    "author_key",
    "author_signature",
    "clean_authors",
    "clean_doi",
    "dedup_title",
    "is_generic_reference_text",
    "journal_quality",
    "normalize_doi",
    "normalize_title",
    "title_quality",
]
