"""``python -m src.m3_matching.labeling.manual_label``."""

import sys

from src.m3_matching.labeling.manual_label.cli import main

sys.argv[0] = "manual_label.py"  # giữ dòng "usage:" như trước khi tách thành package
sys.exit(main())
