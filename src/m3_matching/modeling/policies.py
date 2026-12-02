"""Chính sách dùng nhãn khi huấn luyện (A, B, C) và feature cần che theo luật gán nhãn tự động."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

#: Luật gán nhãn tự động -> feature định nghĩa trùng luật, che (NaN) khi train.
#: Luật theo tiêu đề (``title_exact``, ``title_sim>=0.92``...) KHÔNG che: che F01–F04 sẽ mất gần
#: hết tín hiệu; ở đó dựa vào ``w_auto`` thấp và kiểm chứng trên bài manual.
RULE_MASK_FEATURES: dict[str, list[str]] = {"arxiv_in_url": ["arxiv_id_in_fields"]}

DEFAULT_W_AUTO = (0.1, 0.3, 0.5)


@dataclass(frozen=True)
class TrainPolicy:
    name: str  # A | B | C
    include_auto_matched: bool = False
    w_auto: float = 1.0
    mask_rule_features: bool = False

    @property
    def label(self) -> str:
        return f"B(w={self.w_auto:g})" if self.name == "B" else self.name


def policy_grid(w_auto: Sequence[float] = DEFAULT_W_AUTO) -> list[TrainPolicy]:
    grid = [TrainPolicy("A")]
    for w in w_auto:
        grid.append(TrainPolicy("B", include_auto_matched=True, w_auto=w, mask_rule_features=True))
    # C: manual và auto ngang nhau (w = 1.0), vẫn che feature trùng luật.
    grid.append(TrainPolicy("C", include_auto_matched=True, w_auto=1.0, mask_rule_features=True))
    return grid
