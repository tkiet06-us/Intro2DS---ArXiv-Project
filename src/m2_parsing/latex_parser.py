"""Multi-file Resolver: gộp mã nguồn LaTeX của một version thành một chuỗi.

Đây là module chính thức của P2-03 trong package ``src.m2_parsing``.

Theo đề M2: gốc biên dịch là file ``.tex`` chứa ``\\documentclass``; từ đó lần theo
``\\input`` / ``\\include`` một cách bắc cầu. Lệnh nằm trong comment chỉ là văn bản thường.
File không nằm trên đường biên dịch bị bỏ qua. Đầu ra là chuỗi LaTeX gộp, vẫn còn phần
References để ``bibtex_extractor`` dùng; ``tree_builder`` sẽ tự cắt phần này khi dựng cây.

Dùng::

    text = resolve_paper(Path("data/2310-12345/v1"))
    text = resolve_includes(Path("data/2310-12345/v1/main.tex"))
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

# Mỗi dòng: gom phần trước dấu % chưa bị escape.
_COMMENT_LINE = re.compile(r"^((?:[^%\\\n]|\\.)*)%.*$", re.MULTILINE)
_DOCUMENTCLASS = re.compile(r"\\documentclass\b")
_BEGIN_DOCUMENT = re.compile(r"\\begin\s*\{\s*document\s*\}")
_BIB_HINT = re.compile(
    r"\\(?:bibliography|addbibresource|bibitem|begin\s*\{\s*thebibliography\s*\})\b",
    re.IGNORECASE,
)
# \input{a}, \include{a}, \subfile{a} hoặc dạng không ngoặc "\input a.tex".
_INCLUDE = re.compile(r"\\(?:input|include|subfile)(?![A-Za-z])\s*(?:\{([^{}]+)\}|([^\s{}\\]+))")
_TITLE = re.compile(r"\\title(?![A-Za-z])\s*(?:\[[^\]]*\])?\s*\{")

# Gợi ý từ tên file: ưu tiên bài chính, phạt supplement/appendix/ản phụ.
_MAIN_STEMS = frozenset({"main", "0_main", "paper", "manuscript", "article", "ms"})
_MAIN_PREFIXES = ("main", "paper", "manuscript", "article", "ms_")
_AUX_STEMS = frozenset(
    {"supplement", "supplementary", "supp", "supporting", "appendix", "appendices", "si", "sm", "aux", "backup", "old", "draft"}
)  # fmt: skip
_AUX_PREFIXES = ("supplement", "supp_", "supp-", "supporting", "appendix", "appendices", "backup_", "old_", "draft_")

_NOT_WORD = re.compile(r"[^a-z0-9]+")


def strip_comments(text: str) -> str:
    """Xóa comment ``%...`` đến hết dòng, giữ nguyên ``\\%``.

    Args:
        text: Mã nguồn LaTeX thô.

    Returns:
        Văn bản không còn comment (ký tự xuống dòng được giữ lại).
    """
    return _COMMENT_LINE.sub(r"\1", text)


def _read(path: Path) -> str:
    """Đọc file ``.tex`` chịu lỗi mã hóa (nhiều bài cũ dùng latin-1).

    Chuẩn hóa ``\\r\\n``/``\\r`` về ``\\n`` để kết quả giống nhau trên Windows và Linux.
    """
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _read_cached(path: Path, cache: dict[Path, str] | None) -> str:
    """Đọc + strip comment một lần cho mỗi file trong một version.

    ``find_main_tex`` đã quét mọi ``.tex`` để chọn root; ``resolve_includes`` sau đó cần lại
    chính nội dung đó. Cache theo đường dẫn đã resolve để không đọc/strip file root lần hai.
    """
    key = path.resolve()
    if cache is not None and key in cache:
        return cache[key]
    text = strip_comments(_read(path))
    if cache is not None:
        cache[key] = text
    return text


def _locate(base: Path, name: str, current_dir: Path | None = None) -> Path | None:
    """Tìm file được include, thử có/không đuôi ``.tex``, tính từ thư mục ``base``
    hoặc fallback sang ``current_dir`` (nơi chứa file cha đang gọi include).

    Args:
        base: Thư mục chứa file gốc (LaTeX tính đường dẫn tương đối từ đây).
        name: Tên trong ``\\input{...}``.
        current_dir: Thư mục chứa file hiện tại đang thực hiện include (fallback).

    Returns:
        Đường dẫn file tồn tại, hoặc ``None``.
    """
    name = name.strip().strip("\"'")
    bases = [base]
    if current_dir is not None:
        c_res = current_dir.resolve()
        if c_res != base.resolve():
            bases.append(current_dir)
    for b in bases:
        for candidate in (b / name, b / f"{name}.tex"):
            if candidate.is_file():
                return candidate.resolve()
    return None


def _read_braced_arg(text: str, start: int) -> tuple[str, int]:
    """Đọc đối số ``{...}`` có lồng nhau; ``start`` là vị trí ngay sau ``{``."""
    depth, i = 1, start
    while i < len(text):
        char = text[i]
        if char == "\\":
            i += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:i], i + 1
        i += 1
    return text[start:], len(text)


def _title_from_stripped(text: str) -> str | None:
    """Lấy title từ chuỗi đã strip comment (dùng lại text đã đọc khi chọn root)."""
    for match in _TITLE.finditer(text):
        inner, _ = _read_braced_arg(text, match.end())
        title = " ".join(inner.split())
        if title:
            return title
    return None


def extract_title(latex: str) -> str | None:
    """Lấy nội dung lệnh ``\\title[short]{long}`` đầu tiên trong LaTeX (kể cả preamble)."""
    return _title_from_stripped(strip_comments(latex))


def _plain_title(value: str | None) -> str:
    """Rút gọn title về dạng so sánh được: không lệnh TeX, không ngoặc, lower-case."""
    if not value:
        return ""
    text = re.sub(r"\\[A-Za-z@]+\*?(?:\[[^\]]*\])?", " ", value)
    text = text.replace("{", " ").replace("}", " ").replace("~", " ")
    return " ".join(_NOT_WORD.sub(" ", text).split()).casefold()


def _title_matches(candidate: str | None, hint: str | None) -> bool:
    """So khớp tương đối giữa title trong file và title từ metadata."""
    if not hint:
        return True
    left, right = _plain_title(candidate), _plain_title(hint)
    if not left:
        return False
    if left == right or left in right or right in left:
        return True
    left_words, right_words = set(left.split()), set(right.split())
    if not left_words or not right_words:
        return False
    return len(left_words & right_words) / min(len(left_words), len(right_words)) >= 0.6


def _file_role_score(path: Path) -> int:
    """0 = file bài chính, 1 = trung tính, 2 = supplement/appendix/ản phụ."""
    stem = path.stem.casefold()
    if stem in _AUX_STEMS or stem.startswith(_AUX_PREFIXES):
        return 2
    if stem in _MAIN_STEMS or stem.startswith(_MAIN_PREFIXES):
        return 0
    return 1


def find_main_tex(
    src_dir: str | Path,
    title_hint: str | None = None,
    text_cache: dict[Path, str] | None = None,
) -> Path:
    """Chọn file gốc biên dịch trong thư mục nguồn của một version.

    Ưu tiên: có ``\\begin{document}`` > title khớp metadata (nếu có) > tên file bài
    chính (không phải supplement/appendix) > không bị include > có bibliography >
    ở nông hơn > dài hơn. Tiêu chí "dài hơn" chỉ là phương án cuối cùng.

    Args:
        src_dir: Thư mục chứa các ``.tex`` đã giải nén của một version.
        title_hint: Title từ metadata; dùng để phân biệt main/supplement khi cả hai
            đều có ``\\documentclass``.
        text_cache: Dict nhận nội dung đã strip comment; dùng chung với ``resolve_includes``
            để không đọc lại file root.

    Returns:
        File gốc.

    Raises:
        FileNotFoundError: Khi không có ``.tex`` nào chứa ``\\documentclass``.
    """
    root = Path(src_dir)
    texts: dict[Path, str] = {}
    all_texts: dict[Path, str] = {}
    for path in sorted(root.rglob("*.tex")):
        if not path.is_file():
            continue
        resolved = path.resolve()
        text = _read_cached(path, text_cache)
        all_texts[resolved] = text
        if _DOCUMENTCLASS.search(text):
            texts[resolved] = text
    if not texts:
        logger.warning("%s: không có file .tex nào chứa \\documentclass", src_dir)
        raise FileNotFoundError(f"không tìm thấy file .tex chứa \\documentclass trong {src_dir}")

    included: set[str] = set()
    for text in all_texts.values():
        for match in _INCLUDE.finditer(text):
            included.add(Path((match.group(1) or match.group(2)).strip().strip("\"'")).stem)

    def rank(item: tuple[Path, str]) -> tuple:
        path, text = item
        return (
            not _BEGIN_DOCUMENT.search(text),  # False (có document) xếp trước
            not _title_matches(_title_from_stripped(text), title_hint),  # khớp metadata xếp trước
            _file_role_score(path),  # main hơn supplement
            path.stem in included,
            not bool(_BIB_HINT.search(text)),  # False (chứa bibliography) xếp trước
            len(path.relative_to(root.resolve()).parts),
            -len(text),
        )

    return min(texts.items(), key=rank)[0]


def _expand(
    path: Path,
    base: Path,
    stack: frozenset[Path],
    depth: int,
    max_depth: int | None,
    text_cache: dict[Path, str] | None = None,
) -> str:
    """Gộp đệ quy một file, chặn include vòng bằng tập ``stack`` các file đang mở.

    Args:
        path: File đang xử lý.
        base: Thư mục gốc để phân giải đường dẫn include.
        stack: Các file trên đường đi hiện tại (để phát hiện chu trình).
        depth: Độ sâu hiện tại (file gốc là 0), tăng 1 mỗi lần vào file con.
        max_depth: Trần độ sâu lồng nhau; ``None`` là không giới hạn.

    Returns:
        Nội dung file với mọi include hợp lệ đã được thay bằng nội dung file con.
    """
    text = _read_cached(path, text_cache)

    def replace(match: re.Match) -> str:
        name = match.group(1) or match.group(2)
        target = _locate(base, name, current_dir=path.parent)
        if target is None:
            logger.warning("%s: \\input{%s} trỏ tới file không tồn tại, bỏ qua", path.name, name)
            return " "
        if target in stack:
            logger.warning("%s: include vòng tới %s, bỏ qua", path.name, target.name)
            return " "
        if max_depth is not None and depth >= max_depth:
            logger.warning(
                "%s: vượt độ sâu include tối đa %d, bỏ qua %s", path.name, max_depth, name
            )
            return " "
        return "\n" + _expand(target, base, stack | {target}, depth + 1, max_depth, text_cache) + "\n"

    return _INCLUDE.sub(replace, text)


def resolve_includes(
    main_tex: str | Path,
    max_depth: int | None = None,
    text_cache: dict[Path, str] | None = None,
) -> str:
    """Gộp ``\\input`` / ``\\include`` bắt đầu từ một file ``.tex`` cụ thể.

    Args:
        main_tex: Đường dẫn file gốc (thường là file chứa ``\\documentclass``).
        max_depth: Trần độ sâu lồng nhau của ``\\input``/``\\include`` (file gốc là 0);
            ``None`` là không giới hạn (giữ hành vi cũ).
        text_cache: Nội dung đã strip comment từ ``find_main_tex``; nếu có thì dùng lại
            thay vì đọc file gốc lần nữa.

    Returns:
        Chuỗi LaTeX đã gộp.

    Raises:
        FileNotFoundError: Khi ``main_tex`` không tồn tại.
    """
    path = Path(main_tex).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"không tìm thấy file LaTeX: {main_tex}")
    return _expand(path, path.parent, frozenset({path}), 0, max_depth, text_cache)


def resolve_paper(
    src_dir: str | Path, max_depth: int | None = None, title_hint: str | None = None
) -> str:
    """Gộp toàn bộ nguồn LaTeX của một version thành một chuỗi duy nhất.

    Args:
        src_dir: Thư mục version, ví dụ ``data/2310-12345/v1``. Thư mục rỗng
            (bài PDF-only) là "record rỗng" hợp lệ.
        max_depth: Trần độ sâu lồng nhau của ``\\input``/``\\include``; ``None`` là không giới hạn.
        title_hint: Title từ metadata, giúp ``find_main_tex`` chọn đúng file gốc.

    Returns:
        Chuỗi LaTeX đã gộp; chuỗi rỗng nếu version không có TeX.
    """
    text_cache: dict[Path, str] = {}
    try:
        main = find_main_tex(src_dir, title_hint=title_hint, text_cache=text_cache)
    except FileNotFoundError:
        # Bài PDF-only là record rỗng hợp lệ (README mục 12, ghi chú 5).
        return ""
    return resolve_includes(main, max_depth=max_depth, text_cache=text_cache)


__all__ = ["extract_title", "find_main_tex", "resolve_includes", "resolve_paper", "strip_comments"]
