"""Chính sách dùng nhãn khi huấn luyện (A, B, C, D) và feature cần che theo luật gán nhãn tự động.

Hai điều chỉnh theo review PR #17:

* **Trọng số auto theo tỉ phần** (``auto_share`` = ρ). Train có khoảng 650 entry manual nhưng
  khoảng 67.000 entry auto, nên một trọng số cố định (``w_auto = 0.1``) vẫn cho auto tổng trọng số
  gấp khoảng 10 lần manual. Mỗi entry auto nay có trọng số ``ρ · N_manual / N_auto`` (tính trên
  chính tập train được đưa vào fit), tức tổng trọng số auto = ρ × tổng trọng số manual.
* **Policy D** che cả 6 feature tiêu đề (kéo theo 3 cột ``composite_*``) ở các entry do luật
  *tiêu đề* gán nhãn, để mô hình không học lại luật qua các feature tương quan với nó.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

#: Tên luật regex ID arXiv của ``labeling.auto_label`` (giữ bằng chuỗi để không kéo rapidfuzz vào).
ARXIV_RULE = "arxiv_in_url"

#: Luật gán nhãn tự động -> feature định nghĩa trùng luật, che (NaN) khi train ở B, C, D.
RULE_MASK_FEATURES: dict[str, list[str]] = {ARXIV_RULE: ["arxiv_id_in_fields"]}

#: 6 feature tiêu đề tương quan mạnh với nhau. Chỉ che ``title_lev_sim`` thì luật vẫn rò qua 5 cột
#: còn lại, nên Policy D che cả nhóm (``features.columns_to_mask`` tự thêm 3 cột ``composite_*``,
#: trong đó có ``composite_col_rank_in_paper``, tương ứng điều kiện ``mutual`` của luật).
TITLE_FEATURES: tuple[str, ...] = (
    "title_lev_sim",
    "title_word_jaccard",
    "title_char3_jaccard",
    "title_token_set",
    "title_containment",
    "title_tfidf_cos",
)

#: ρ mặc định của Policy B; C và D luôn dùng ρ = 1.0 (auto nặng ngang manual).
DEFAULT_AUTO_SHARE: tuple[float, ...] = (0.5,)
#: Tên cũ, giữ để mã gọi ``--w-auto`` / ``DEFAULT_W_AUTO`` không vỡ (ý nghĩa nay là ρ).
DEFAULT_W_AUTO = DEFAULT_AUTO_SHARE


def is_title_rule(rule: str | None) -> bool:
    """Luật gán nhãn dựa trên độ giống tiêu đề (``title_lev_compact>=1.00|any``, ``title_lev>=0.90|...``)."""
    return bool(rule) and str(rule).startswith("title_")


@dataclass(frozen=True)
class TrainPolicy:
    """Cách dùng nhãn khi fit.

    ``auto_share`` (ρ): tổng trọng số entry auto / tổng trọng số entry manual trong batch train.
    """

    name: str  # A | B | C | D
    include_auto_matched: bool = False
    auto_share: float = 1.0
    mask_rule_features: bool = False
    mask_title_rules: bool = False

    @property
    def w_auto(self) -> float:
        """Tên cũ của ``auto_share`` (giữ cho bảng/CSV cũ)."""
        return self.auto_share

    @property
    def label(self) -> str:
        return f"B(ρ={self.auto_share:g})" if self.name == "B" else self.name

    def mask_columns(self, rule: str | None) -> list[str]:
        """Feature gốc cần che cho một entry auto gán bởi ``rule`` (chưa gồm cột ``composite_*``)."""
        if not self.mask_rule_features or not rule:
            return []
        if rule in RULE_MASK_FEATURES:
            return list(RULE_MASK_FEATURES[rule])
        if self.mask_title_rules and is_title_rule(rule):
            return list(TITLE_FEATURES)
        return []


def policy_grid(auto_share: Sequence[float] = DEFAULT_AUTO_SHARE) -> list[TrainPolicy]:
    """Lưới chính sách, xếp từ đơn giản đến phức tạp (thứ tự dùng cho quy tắc 1-SE).

    * A: chỉ manual matched.
    * B(ρ): + auto matched với tổng trọng số ρ × manual, che feature trùng luật URL.
    * C: như B với ρ = 1.0.
    * D: như C, che thêm 6 feature tiêu đề ở entry do luật tiêu đề gán. So D với C cho biết mô
      hình có đang học lại luật tiêu đề hay không.
    """
    grid = [TrainPolicy("A")]
    for s in auto_share:
        if s != 1.0:
            grid.append(TrainPolicy("B", include_auto_matched=True, auto_share=s, mask_rule_features=True))
    grid.append(TrainPolicy("C", include_auto_matched=True, auto_share=1.0, mask_rule_features=True))
    grid.append(TrainPolicy("D", include_auto_matched=True, auto_share=1.0, mask_rule_features=True,
                            mask_title_rules=True))
    return grid
