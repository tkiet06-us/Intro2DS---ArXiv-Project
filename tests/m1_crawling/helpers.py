"""Tiện ích dùng chung cho test M1.

Code M1 đã được tách thành nhiều module nhỏ; một tên (hằng số hay hàm) có thể được import vào
nhiều module. ``patch_attr`` thay tên đó ở MỌI module của ``src.m1_crawling`` đang giữ nó,
để test không phụ thuộc tên đó được đặt ở file nào.
"""

import importlib
import pkgutil

import src.m1_crawling as _package


def _modules():
    for info in pkgutil.iter_modules(_package.__path__):
        yield importlib.import_module(f"{_package.__name__}.{info.name}")


def patch_attr(monkeypatch, name: str, value) -> None:
    """Gán ``value`` cho ``name`` ở mọi module M1 có tên đó (hoàn tác khi hết test)."""
    patched = 0
    for module in _modules():
        if hasattr(module, name):
            monkeypatch.setattr(module, name, value)
            patched += 1
    assert patched, f"khong module M1 nao co ten {name!r}"
