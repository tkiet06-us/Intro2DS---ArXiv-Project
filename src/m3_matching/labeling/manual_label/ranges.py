"""Dải ID cá nhân "yymm.nnnnn-yymm.nnnnn" của từng thành viên (từ configs/config.yaml)."""

from __future__ import annotations

import re
from pathlib import Path

IdRange = tuple[tuple[int, int], tuple[int, int]]
_NEW_ID_RE = re.compile(r"(\d{4})\.(\d{4,5})")


def _id_key(arxiv_id: str) -> tuple[int, int] | None:
    """``"2502.18235"`` -> ``(2502, 18235)``; ID kiểu cũ (``hep-th/9901001``) -> ``None``."""
    m = _NEW_ID_RE.fullmatch(arxiv_id)
    return (int(m.group(1)), int(m.group(2))) if m else None


def parse_range(text: str) -> IdRange:
    """Đọc dải ``"2502.18235-2503.01913"``; dải được phép đi qua hai tháng (dải của Nhi)."""
    parts = [p.strip() for p in str(text).split("-")]
    keys = [_id_key(p) for p in parts] if len(parts) == 2 else [None]
    if None in keys:
        raise ValueError(f"dải ID '{text}' sai dạng, cần 'yymm.nnnnn-yymm.nnnnn'")
    lo, hi = keys
    if lo > hi:
        raise ValueError(f"dải ID '{text}': đầu lớn hơn cuối")
    return lo, hi


def in_range(arxiv_id: str, id_range: IdRange) -> bool:
    key = _id_key(arxiv_id)
    return key is not None and id_range[0] <= key <= id_range[1]


def load_member_ranges(config_path: Path) -> dict[str, IdRange]:
    """Đọc ``m3_labeling.members`` trong ``configs/config.yaml`` (dải ID cá nhân)."""
    import yaml  # chỉ cần khi chọn bài theo dải

    if not config_path.is_file():
        return {}
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    raw = (cfg.get("m3_labeling") or {}).get("members") or {}
    ranges = {str(name): parse_range(text) for name, text in raw.items()}
    names = list(ranges)
    for i, a in enumerate(names):  # hai dải chồng nhau thì một bài có thể bị giao cho 2 người
        for b in names[i + 1:]:
            (lo1, hi1), (lo2, hi2) = ranges[a], ranges[b]
            if lo1 <= hi2 and lo2 <= hi1:
                raise SystemExit(f"config: dải ID của {a} và {b} chồng nhau")
    return ranges
