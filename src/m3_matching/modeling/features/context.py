"""Danh sách cột cần che khi train theo luật gán nhãn tự động."""

from __future__ import annotations

from src.m3_matching.modeling.features.schema import FEATURE_NAMES


def columns_to_mask(rule_features: list[str]) -> list[str]:
    """Cột cần che khi train nếu luật gán nhãn dùng ``rule_features`` (bỏ trùng, giữ thứ tự)."""
    unknown = [name for name in rule_features if name not in FEATURE_NAMES]
    if unknown:
        raise KeyError(f"feature không tồn tại: {unknown}")
    return list(dict.fromkeys(rule_features))
