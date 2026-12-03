"""Danh sách 11 đặc trưng và giá trị điền khi thiếu."""

from __future__ import annotations

# Thứ tự cột của vector đặc trưng; mô hình và test đều dựa vào thứ tự này.
FEATURE_NAMES: tuple[str, ...] = (
    "arxiv_id_in_fields",  # ID arXiv của ứng viên có trong url/journal/doi/chuỗi thô
    # Tiêu đề (4): Levenshtein / trigram ký tự / chuỗi con (trích dẫn rút gọn) / từ có trọng số idf.
    "title_lev_sim",  # Levenshtein chuẩn hóa trên tiêu đề
    "title_char3_jaccard",  # Jaccard trên trigram ký tự (chịu lỗi chính tả, mã LaTeX)
    "title_containment",  # rapidfuzz partial_ratio / 100 (tiêu đề rút gọn nằm trong tiêu đề đầy đủ)
    "title_tfidf_cos",  # cosine TF-IDF, idf học trên ứng viên của chính bài
    "first_author_match",  # họ tác giả đầu trùng nhau
    "author_surname_jaccard",  # Jaccard trên tập họ tác giả
    "year_diff",  # chênh năm tuyệt đối, chuẩn hóa 0..1
    # Ngữ cảnh trích dẫn (cây M2): tương tác entry x ứng viên; NaN khi entry không có ngữ cảnh/ngày.
    "ctx_title_tfidf",  # cosine TF-IDF giữa các câu cite entry và tiêu đề ứng viên
    "ctx_author_in_text",  # họ tác giả đầu của ứng viên có trong các câu cite entry
    "temporal_feasible",  # ngày nộp của ứng viên <= ngày version đầu tiên cite entry
)

#: Đặc trưng tiêu đề đại diện cho "độ giống chuỗi tiêu đề": cột của Naive baseline và mặc định của
#: ``positive_by_source``.
PRIMARY_TITLE_FEATURE = "title_lev_sim"
assert PRIMARY_TITLE_FEATURE in FEATURE_NAMES

# Giá trị điền NaN theo ý nghĩa từng feature (hằng số, dùng chung cho mọi tập).
# "Thiếu" không được giả làm "rất giống": độ giống điền 0.0; khoảng cách năm và tính khả thi thời gian
# điền giữa dải (0.5 không trùng giá trị nào của year_diff vì year_diff chỉ nhận k/5, nên cũng là cờ thiếu ngầm).
MISSING_FILL_VALUES: dict[str, float] = {
    "arxiv_id_in_fields": 0.0,
    "title_lev_sim": 0.0,
    "title_char3_jaccard": 0.0,
    "title_containment": 0.0,
    "title_tfidf_cos": 0.0,
    "first_author_match": 0.0,
    "author_surname_jaccard": 0.0,
    "year_diff": 0.5,
    "ctx_title_tfidf": 0.0,
    "ctx_author_in_text": 0.0,
    "temporal_feasible": 0.5,  # thiếu ngày: không được giả làm "khả thi" (1) hay "bất khả thi" (0)
}
assert set(MISSING_FILL_VALUES) == set(FEATURE_NAMES), "mỗi feature phải có giá trị điền"

NAN = float("nan")

# Chênh quá 5 năm coi như "rất xa" (preprint thường sớm hơn bản xuất bản vài năm).
YEAR_DIFF_CAP = 5

# Dung sai (ngày) cho ràng buộc thời gian: lệch múi giờ/ngày công bố giữa ngày nộp và ngày version cite.
TEMPORAL_GRACE_DAYS = 1
