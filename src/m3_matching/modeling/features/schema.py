"""Danh sách 17 đặc trưng, trọng số điểm tổng hợp và giá trị điền khi thiếu."""

from __future__ import annotations

# Thứ tự cột của vector đặc trưng; mô hình và test đều dựa vào thứ tự này.
FEATURE_NAMES: tuple[str, ...] = (
    "arxiv_id_in_fields",  # ID arXiv của ứng viên có trong url/journal/doi/chuỗi thô
    "title_lev_sim",  # Levenshtein chuẩn hóa trên tiêu đề
    "title_word_jaccard",  # Jaccard trên tập từ
    "title_char3_jaccard",  # Jaccard trên trigram ký tự
    "title_token_set",  # rapidfuzz token_set_ratio / 100
    "title_containment",  # rapidfuzz partial_ratio / 100
    "title_tfidf_cos",  # cosine TF-IDF, idf học trên ứng viên của chính bài
    "first_author_match",  # họ tác giả đầu trùng nhau
    "author_surname_jaccard",  # Jaccard trên tập họ tác giả
    "year_match",  # cùng năm
    "year_diff",  # chênh năm tuyệt đối, chuẩn hóa 0..1
    "has_title",  # cả hai bên có tiêu đề
    "has_authors",  # cả hai bên có tác giả
    "has_year",  # cả hai bên có năm
    # Ngữ cảnh trong bài, tính từ composite_score (chỉ có ở build_feature_matrix, không bao giờ NaN).
    "composite_rank_in_pool",  # hạng phân vị theo hàng: 0 = ref khớp nhất với entry
    "composite_margin",  # điểm - điểm cao nhất của các ref còn lại cùng hàng
    "composite_col_rank_in_paper",  # hạng phân vị theo cột: 0 = entry khớp nhất với ref
)

# Trọng số composite_score (tổng = 1): tiêu đề mạnh nhất, tác giả trung bình, năm yếu.
COMPOSITE_WEIGHTS: dict[str, float] = {
    "title_lev_sim": 0.35,
    "title_tfidf_cos": 0.25,
    "title_token_set": 0.15,
    "first_author_match": 0.10,
    "author_surname_jaccard": 0.10,
    "year_match": 0.05,
}

# Giá trị điền NaN theo ý nghĩa từng feature (hằng số, dùng chung cho mọi tập).
# "Thiếu" không được giả làm "rất giống": độ giống điền 0.0; khoảng cách năm điền giữa dải.
MISSING_FILL_VALUES: dict[str, float] = {
    "arxiv_id_in_fields": 0.0,
    "title_lev_sim": 0.0,
    "title_word_jaccard": 0.0,
    "title_char3_jaccard": 0.0,
    "title_token_set": 0.0,
    "title_containment": 0.0,
    "title_tfidf_cos": 0.0,
    "first_author_match": 0.0,
    "author_surname_jaccard": 0.0,
    "year_match": 0.0,
    "year_diff": 0.5,
    "has_title": 0.0,
    "has_authors": 0.0,
    "has_year": 0.0,
    # Chỉ dùng cho đường single-pair: hạng tệ nhất, margin trung tính.
    "composite_rank_in_pool": 1.0,
    "composite_margin": 0.0,
    "composite_col_rank_in_paper": 1.0,
}
assert set(MISSING_FILL_VALUES) == set(FEATURE_NAMES), "mỗi feature phải có giá trị điền"

# Làm tròn điểm trước khi xếp hạng để sai khác ~1e-16 vẫn coi là hòa.
RANK_DECIMALS = 9
NAN = float("nan")

# Chênh quá 5 năm coi như "rất xa" (preprint thường sớm hơn bản xuất bản vài năm).
YEAR_DIFF_CAP = 5
