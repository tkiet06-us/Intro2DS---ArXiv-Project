"""Multi-file Resolver: gộp mã nguồn LaTeX của một version thành một chuỗi.

Theo đề M2: gốc biên dịch là file ``.tex`` chứa ``\\documentclass``; từ đó lần theo
``\\input`` / ``\\include`` một cách bắc cầu. Lệnh nằm trong comment chỉ là văn bản thường.
File không nằm trên đường biên dịch bị bỏ qua. Đầu ra là chuỗi LaTeX gộp, vẫn còn phần
References để ``bibtex`` dùng; ``tree`` sẽ tự cắt phần này khi dựng cây.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from src.m2_parsing.tex.syntax import read_braced, read_tex_file, strip_comments

logger = logging.getLogger(__name__)

_DOCUMENTCLASS = re.compile(r"\\documentclass\b")
_BEGIN_DOCUMENT = re.compile(r"\\begin\s*\{\s*document\s*\}")
_BIB_HINT = re.compile(
    r"\\(?:bibliography|addbibresource|bibitem|begin\s*\{\s*thebibliography\s*\})\b",
    re.IGNORECASE,
)
# \input{a}, \include{a}, \subfile{a} hoặc dạng không ngoặc "\input a.tex".
_INCLUDE = re.compile(r"\\(?:input|include|subfile)(?![A-Za-z])\s*(?:\{([^{}]+)\}|([^\s{}\\]+))")
_TITLE = re.compile(r"\\title(?![A-Za-z])\s*(?:\[[^\]]*\])?\s*\{")

# Gợi ý từ tên file: ưu tiên bài chính, phạt supplement/appendix/bản phụ.
_MAIN_STEMS = frozenset({"main", "0_main", "paper", "manuscript", "article", "ms"})
_MAIN_PREFIXES = ("main", "paper", "manuscript", "article", "ms_")
_AUX_STEMS = frozenset(
    {
        "supplement", "supplementary", "supp", "supporting", "appendix", "appendices",
        "si", "sm", "aux", "backup", "old", "draft",
    }
)  # fmt: skip
_AUX_PREFIXES = ("supplement", "supp_", "supp-", "supporting", "appendix", "appendices", "backup_", "old_", "draft_")

_NOT_WORD = re.compile(r"[^a-z0-9]+")


def _read_cached(path: Path, cache: dict[Path, str] | None) -> str:
    """Đọc + strip comment một lần cho mỗi file trong một version."""
    key = path.resolve()
    if cache is not None and key in cache:
        return cache[key]
    text = strip_comments(read_tex_file(path))
    if cache is not None:
        cache[key] = text
    return text


def _locate(base: Path, name: str, current_dir: Path | None = None) -> Path | None:
    """Tìm file được include, thử có/không đuôi ``.tex``, từ ``base`` rồi fallback ``current_dir``."""
    name = name.strip().strip("\"'")
    bases = [base]
    if current_dir is not None and current_dir.resolve() != base.resolve():
        bases.append(current_dir)
    for folder in bases:
        for candidate in (folder / name, folder / f"{name}.tex"):
            if candidate.is_file():
                return candidate.resolve()
    return None


def _title_from_stripped(text: str) -> str | None:
    """Lấy title từ chuỗi đã strip comment (dùng lại text đã đọc khi chọn root)."""
    for match in _TITLE.finditer(text):
        inner, _ = read_braced(text, match.end())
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
    """0 = file bài chính, 1 = trung tính, 2 = supplement/appendix/bản phụ."""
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
    ở nông hơn > dài hơn.
    """
    root = Path(src_dir)
    texts: dict[Path, str] = {}
    all_texts: dict[Path, str] = {}
    tex_files = (path for path in root.rglob("*") if path.suffix.lower() == ".tex" and path.is_file())
    for path in sorted(tex_files):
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

    root_resolved = root.resolve()

    def rank(item: tuple[Path, str]) -> tuple:
        path, text = item
        return (
            not _BEGIN_DOCUMENT.search(text),
            not _title_matches(_title_from_stripped(text), title_hint),
            _file_role_score(path),
            path.stem in included,
            not bool(_BIB_HINT.search(text)),
            len(path.relative_to(root_resolved).parts),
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
    """Gộp đệ quy một file, chặn include vòng bằng tập ``stack`` các file đang mở."""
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
    """Gộp ``\\input`` / ``\\include`` bắt đầu từ một file ``.tex`` cụ thể."""
    path = Path(main_tex).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"không tìm thấy file LaTeX: {main_tex}")
    return _expand(path, path.parent, frozenset({path}), 0, max_depth, text_cache)


def resolve_paper(
    src_dir: str | Path, max_depth: int | None = None, title_hint: str | None = None
) -> str:
    """Gộp toàn bộ nguồn LaTeX của một version thành một chuỗi duy nhất."""
    text_cache: dict[Path, str] = {}
    try:
        main = find_main_tex(src_dir, title_hint=title_hint, text_cache=text_cache)
    except FileNotFoundError:
        return ""
    return resolve_includes(main, max_depth=max_depth, text_cache=text_cache)


__all__ = ["extract_title", "find_main_tex", "resolve_includes", "resolve_paper", "strip_comments"]
