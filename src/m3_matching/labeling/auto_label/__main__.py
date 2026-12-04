"""``python -m src.m3_matching.labeling.auto_label``."""

import sys

from src.m3_matching.labeling.auto_label.cli import main

sys.argv[0] = "auto_label.py"  # giữ dòng "usage:" như trước khi tách thành package
raise SystemExit(main())
