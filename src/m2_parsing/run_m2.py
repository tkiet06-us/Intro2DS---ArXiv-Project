"""Chạy stage M2 (parse) cho một dải bài: Resolver -> Cleanup -> Tree -> BibTeX -> Dedup.

Đặt tại ``src/m2_parsing/run_m2.py``, chạy từ thư mục gốc repo::

    python -m src.m2_parsing.run_m2 --id_start 2506.00788 --id_end 2506.05787
"""

from __future__ import annotations

import sys

from src.m2_parsing.pipeline.cli import (
    build_parser,
    main,
    run_stage,
    validate_args,
)
from src.m2_parsing.pipeline.ranges import (
    id_range_key,
    list_papers_in_range,
    list_version_dirs,
    validate_id_range,
)
from src.m2_parsing.pipeline.settings import (
    CHECKPOINT_STAGE,
    EXIT_BAD_INPUT,
    EXIT_INTERRUPTED,
    EXIT_OK,
    STATUS_EMPTY,
    STATUS_FAILED,
    STATUS_OK,
    STATUS_SKIPPED_LARGE,
    STATUS_TIMEOUT,
    TERMINAL_STATUSES,
    M2Paths,
    M2Settings,
    PaperResult,
)

__all__ = [
    "CHECKPOINT_STAGE",
    "EXIT_BAD_INPUT",
    "EXIT_INTERRUPTED",
    "EXIT_OK",
    "STATUS_EMPTY",
    "STATUS_FAILED",
    "STATUS_OK",
    "STATUS_SKIPPED_LARGE",
    "STATUS_TIMEOUT",
    "TERMINAL_STATUSES",
    "M2Paths",
    "M2Settings",
    "PaperResult",
    "build_parser",
    "id_range_key",
    "list_papers_in_range",
    "list_version_dirs",
    "main",
    "run_stage",
    "validate_args",
    "validate_id_range",
]

if __name__ == "__main__":
    sys.exit(main())
