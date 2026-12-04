"""Làm sạch văn bản: tiêu đề, tên tác giả, năm, ngày, arXiv ID và n-gram ký tự."""

from __future__ import annotations

import calendar
import re
import unicodedata
from datetime import date

# Archive hợp lệ của arXiv ID kiểu cũ (trước 2007); archive dài đứng trước để tránh backtrack.
_OLD_ARCHIVES = (
    "astro-ph|cond-mat|gr-qc|hep-ex|hep-lat|hep-ph|hep-th|math-ph|nlin|nucl-ex|nucl-th|physics|"
    "quant-ph|math|cs|q-bio|q-fin|stat|eess|econ|solv-int|chao-dyn|adap-org|alg-geom|comp-gas|"
    "dg-ga|funct-an|patt-sol|supr-con|acc-phys|ao-sci|atom-ph|bayes-an|chem-ph|cmp-lg|mtrl-th|"
    "plasm-ph|q-alg"
)
# ID mới "2310.12345" hoặc cũ "hep-th/9901001", hậu tố version tùy chọn; không dính chữ số hai đầu.
ARXIV_ID_PATTERN = re.compile(
    rf"(?<!\d)(?:\d{{4}}\.\d{{4,5}}|(?<![a-z\-])(?:{_OLD_ARCHIVES})(?:\.[a-z]{{2}})?/\d{{7}})"
    r"(?:v\d+)?(?!\d)",
    re.IGNORECASE,
)
VERSION_SUFFIX_PATTERN = re.compile(r"v\d+$")

# Mã dấu LaTeX ("\'e", "\"u", "\c{c}"...): giữ lại chữ cái gốc.
LATEX_ACCENT_PATTERN = re.compile(r"""\\(?:["'`^~=.]\s*\{?\s*|[hcvukrdb]\s*\{\s*)([a-z])\s*\}?""")
LATEX_DOTLESS_PATTERN = re.compile(r"\\([ij])\b")
LATEX_SPECIAL_PATTERN = re.compile(r"\\(ss|ae|oe|aa|o|l)\b")
LATEX_SPECIAL_LETTERS = {"ss": "ss", "ae": "ae", "oe": "oe", "aa": "a", "o": "o", "l": "l"}
LATEX_COMMAND_PATTERN = re.compile(r"\\[a-z]+\*?")
NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9\s]")
NON_NAME_PATTERN = re.compile(r"[^a-z,\s-]")
MULTI_SPACE_PATTERN = re.compile(r"\s+")
YEAR_PATTERN = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")
# Ngày ISO ở đầu chuỗi: "2017-06-12", "2017-06-12T17:57:34Z", "2017-06", "2017".
ISO_DATE_PATTERN = re.compile(r"^\s*(1[89]\d{2}|20\d{2})(?:-(\d{1,2})(?:-(\d{1,2}))?)?(?!\d)")

# Ký tự mà NFKD không tách được dấu.
UNICODE_LETTERS = str.maketrans(
    {"ø": "o", "ł": "l", "đ": "d", "ß": "ss", "æ": "ae", "œ": "oe", "ı": "i"}
)
STOPWORDS = frozenset(
    {"a", "an", "the", "of", "for", "and", "in", "on", "to", "with", "by", "from", "at", "as",
     "is", "are", "via", "using", "towards", "toward"}
)  # fmt: skip
ET_AL_NAMES = frozenset({"et al", "al", "others"})

# ID mới "YYMM.NNNNN": tháng 01..12; từ 1501 số thứ tự 5 chữ số, trước đó 4 (loại chuỗi số trong DOI).
_NEW_ID_PARTS = re.compile(r"^(\d{2})(\d{2})\.(\d{4,5})$")


def ascii_fold(text: str) -> str:
    """Chữ thường, đổi mã dấu LaTeX và ký tự có dấu về ASCII."""
    text = text.lower()
    text = LATEX_DOTLESS_PATTERN.sub(r"\1", text)
    text = LATEX_ACCENT_PATTERN.sub(r"\1", text)
    text = LATEX_SPECIAL_PATTERN.sub(lambda m: LATEX_SPECIAL_LETTERS[m.group(1)], text)
    text = text.translate(UNICODE_LETTERS)
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def preprocess(text: str | None, remove_stopwords: bool = False) -> str:
    """Bỏ LaTeX, bỏ dấu, chữ thường, bỏ dấu câu, gộp khoảng trắng."""
    if not text:
        return ""
    text = ascii_fold(text)
    text = LATEX_COMMAND_PATTERN.sub(" ", text)
    # Bỏ hẳn ngoặc nhọn để M{\"u}ller không bị cắt đôi.
    text = text.replace("{", "").replace("}", "")
    text = NON_ALNUM_PATTERN.sub(" ", text)
    tokens = text.split()
    if remove_stopwords:
        tokens = [token for token in tokens if token not in STOPWORDS]
    return " ".join(tokens)


def parse_year(raw: str | None) -> int | None:
    """Năm đầu tiên trong chuỗi (bỏ arXiv ID trước để "1806.01234" không thành năm 1806)."""
    if not raw:
        return None
    cleaned = ARXIV_ID_PATTERN.sub(" ", raw)
    match = YEAR_PATTERN.search(cleaned)
    return int(match.group()) if match else None


def parse_date_bounds(raw: str | None) -> tuple[date, date] | None:
    """Khoảng ngày [sớm nhất, muộn nhất] mà chuỗi ngày có thể chỉ tới; None nếu không đọc được.

    "2017-06-12" -> (2017-06-12, 2017-06-12); "2017-06" -> cả tháng; chuỗi không phải ISO thì rơi về
    ``parse_year`` -> cả năm. Giữ cả hai đầu để ràng buộc thời gian chỉ loại cặp *chắc chắn* vô lý.
    """
    if not raw:
        return None
    match = ISO_DATE_PATTERN.match(raw)
    try:
        if match:
            year, month, day = int(match[1]), match[2], match[3]
            if month is None:
                return date(year, 1, 1), date(year, 12, 31)
            if day is None:
                return date(year, int(month), 1), date(year, int(month), calendar.monthrange(year, int(month))[1])
            exact = date(year, int(month), int(day))
            return exact, exact
        year = parse_year(raw)
        return (date(year, 1, 1), date(year, 12, 31)) if year is not None else None
    except ValueError:  # tháng/ngày ngoài dải ("2017-13-40")
        return None


def extract_arxiv_ids(text: str | None) -> set[str]:
    """Mọi arXiv ID hợp lệ trong chuỗi, viết thường, bỏ hậu tố version."""
    if not text:
        return set()
    found = (m.group(0).lower() for m in ARXIV_ID_PATTERN.finditer(text))
    ids = {VERSION_SUFFIX_PATTERN.sub("", raw_id) for raw_id in found}
    return {i for i in ids if _is_plausible_new_id(i)}


def _is_plausible_new_id(arxiv_id: str) -> bool:
    """True với ID kiểu cũ, hoặc ID kiểu mới có tháng và độ dài số thứ tự hợp lệ."""
    match = _NEW_ID_PARTS.match(arxiv_id)
    if match is None:
        return True
    year, month, number = int(match[1]), int(match[2]), match[3]
    if not 1 <= month <= 12:
        return False
    return len(number) == (5 if (year, month) >= (15, 1) else 4)


def author_key(name: str) -> tuple[str, str] | None:
    """Tên tác giả -> (họ, chữ cái đầu của tên); "Kaiming He", "He, K." đều cho ("he", "k").

    Giới hạn: "He Kaiming" (họ trước, không dấu phẩy) bị đọc ngược.
    """
    folded = ascii_fold(name).replace("{", "").replace("}", "")
    folded = NON_NAME_PATTERN.sub(" ", folded)
    folded = MULTI_SPACE_PATTERN.sub(" ", folded).strip(" ,-")
    if not folded or folded in ET_AL_NAMES:
        return None
    if "," in folded:
        surname_part, _, given_part = folded.partition(",")
    else:
        tokens = folded.split()
        surname_part, given_part = tokens[-1], " ".join(tokens[:-1])
    surname_tokens = surname_part.split()
    if not surname_tokens:
        return None
    given = given_part.replace(",", " ").strip()
    return surname_tokens[-1], given[:1]


def author_keys(names: list[str]) -> list[tuple[str, str]]:
    """Chuẩn hóa cả danh sách tác giả, bỏ phần tử không phải tên người (et al.)."""
    keys = (author_key(name) for name in names)
    return [key for key in keys if key is not None]


def _normalize_arxiv_id(raw: str | None) -> str:
    """arXiv ID về dạng chuẩn (bỏ "arXiv:", version, chữ thường), cùng logic với phía entry."""
    ids = extract_arxiv_ids(raw)
    if ids:
        return min(ids)  # min để ổn định nếu dữ liệu lỗi có nhiều ID
    return VERSION_SUFFIX_PATTERN.sub("", (raw or "").strip().lower())


def char_ngrams(text: str, n: int = 3) -> set[str]:
    """Tập n-gram ký tự liên tiếp, ví dụ char_ngrams("night", 2) = {"ni","ig","gh","ht"}."""
    if not text:
        return set()
    if len(text) < n:
        return {text}
    return {text[i : i + n] for i in range(len(text) - n + 1)}
