"""Smoke test verifying the revealed package scaffold."""

from __future__ import annotations


def test_package_import() -> None:
    import revealed

    assert revealed.__version__ == "0.1.0"
