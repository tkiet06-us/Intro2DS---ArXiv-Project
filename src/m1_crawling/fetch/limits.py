"""Giới hạn kích thước dùng chung của M1 (tải về và giải nén).

Tách riêng để ``downloader.py`` và ``extractor.py`` cùng dùng mà không phải import lẫn nhau.
"""

MAX_DOWNLOAD_BYTES = 300 * 1024 * 1024  # chặn file tải về quá lớn
MAX_UNCOMPRESSED_BYTES = 2 * 1024 * 1024 * 1024  # chặn "zip bomb"
MAX_KEPT_FILE_BYTES = 50 * 1024 * 1024  # một file .tex/.bib lớn hơn mức này bị bỏ qua
