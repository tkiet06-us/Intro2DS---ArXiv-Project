# arXiv Pipeline: Crawl – Parse – Match — arXiv Project (Introduction to Data Science)

> **Tóm tắt:** Dự án xây dựng một luồng xử lý dữ liệu hoàn chỉnh trên tập bài báo arXiv. Hệ thống thu thập mã nguồn LaTeX của mọi phiên bản cùng metadata bài báo và metadata tài liệu tham khảo, sau đó phân tích mã nguồn thành cây phân cấp đã chuẩn hóa và hợp nhất BibTeX giữa các phiên bản. Cuối cùng, một pipeline học máy xếp hạng các tài liệu tham khảo ứng viên cho từng mục BibTeX và được đánh giá bằng độ đo MRR@5.

---

## Mục lục

1. [Giới thiệu tổng quan đồ án (Project Overview)](#1-giới-thiệu-tổng-quan-đồ-án-project-overview)
2. [Thông tin nhóm & Phân công công việc (Team & Contributions)](#2-thông-tin-nhóm--phân-công-công-việc-team--contributions)
3. [Tài nguyên & Liên kết nộp bài (Project Artifacts & Links)](#3-tài-nguyên--liên-kết-nộp-bài-project-artifacts--links)
4. [Cấu trúc thư mục mã nguồn (Repository Structure)](#4-cấu-trúc-thư-mục-mã-nguồn-repository-structure)
5. [Ý tưởng & Phương pháp tiếp cận từng Milestone (Methodology & Ideas per Milestone)](#5-ý-tưởng--phương-pháp-tiếp-cận-từng-milestone-methodology--ideas-per-milestone)
   - [5.1. Milestone 1 — Data Crawling](#51-milestone-1--data-crawling)
   - [5.2. Milestone 2 — Hierarchical Parsing & Standardization](#52-milestone-2--hierarchical-parsing--standardization)
   - [5.3. Milestone 3 — Reference Matching Pipeline](#53-milestone-3--reference-matching-pipeline)
6. [Đặc tả nhãn (Label Specification)](#6-đặc-tả-nhãn-label-specification)
7. [Đặc trưng (Features)](#7-đặc-trưng-features) 
   - [7.1. Đóng khung bài toán và dữ liệu phân tích](#71-đóng-khung-bài-toán-và-dữ-liệu-phân-tích)
   - [7.2. Danh mục 11 feature và ý tưởng](#72-danh-mục-11-feature-và-ý-tưởng)
   - [7.3. Insight từ dữ liệu theo từng nhóm feature](#73-insight-từ-dữ-liệu-theo-từng-nhóm-feature)
   - [7.4. Tỉ lệ thiếu và cách điền](#74-tỉ-lệ-thiếu-và-cách-điền)
   - [7.5. Sức phân biệt của từng feature](#75-sức-phân-biệt-của-từng-feature)
   - [7.6. Tương quan giữa các feature](#76-tương-quan-giữa-các-feature)
   - [7.7. Ablation: đóng góp của từng nhóm](#77-ablation-đóng-góp-của-từng-nhóm)
   - [7.8. Độ nhạy giá trị điền thiếu](#78-độ-nhạy-giá-trị-điền-thiếu)
   - [7.9. Phân tích lỗi](#79-phân-tích-lỗi)
   - [7.10. Hạn chế và hướng bổ sung](#710-hạn-chế-và-hướng-bổ-sung)
8. [Kết quả thu được (Outcomes)](#8-kết-quả-thu-được-outcomes)
9. [Đặc tả dữ liệu đầu ra (Output Data Schema)](#9-đặc-tả-dữ-liệu-đầu-ra-output-data-schema)
10. [Hướng dẫn cài đặt & Thực thi (Installation & Usage)](#10-hướng-dẫn-cài-đặt--thực-thi-installation--usage)
    - [10.1. Cài đặt môi trường](#101-cài-đặt-môi-trường)
    - [10.2. Biến môi trường](#102-biến-môi-trường)
    - [10.3. Tệp cấu hình](#103-tệp-cấu-hình)
    - [10.4. Hướng dẫn chạy từng giai đoạn](#104-hướng-dẫn-chạy-từng-giai-đoạn)
    - [10.5. Kiểm thử](#105-kiểm-thử)
11. [Tài liệu tham khảo & Quy định trích dẫn (References & Citations)](#11-tài-liệu-tham-khảo--quy-định-trích-dẫn-references--citations)

---

## 1. Giới thiệu tổng quan đồ án (Project Overview)

* **Mục tiêu đồ án:** Xây dựng luồng xử lý dữ liệu hoàn chỉnh (end-to-end) cho các bài báo khoa học trên arXiv qua 3 giai đoạn:
  1. Thu thập dữ liệu thô đa phiên bản (mã nguồn LaTeX, metadata bài báo và metadata tài liệu tham khảo).
  2. Phân tích cấu trúc cây phân cấp (hierarchical parsing), chuẩn hóa nội dung, chuyển đổi trích dẫn sang định dạng BibTeX và khử trùng lặp giữa các phiên bản.
  3. Xây dựng mô hình học máy giải quyết bài toán khớp tài liệu tham khảo (**Reference Matching**), đánh giá bằng độ đo **MRR@5**.
* **Phạm vi dữ liệu được giao:**
  * **Khoảng ID bài báo arXiv:** 5 dải, mỗi thành viên phụ trách 5.000 bài:

    | Thành viên | Dải ID |
    | :--- | :--- |
    | Trần Tuấn Kiệt | `2410.13025 – 2410.18024` |
    | Đinh Công Khang | `2411.03799 – 2411.08798` |
    | Trần Ngô Uyên Nhi | `2502.18235 – 2503.01913` (gồm `2502.18235 – 2502.21321` và `2503.00001 – 2503.01913`) |
    | Phạm Gia Bảo | `2503.16914 – 2503.21913` |
    | Tôn Thất Kiên | `2506.00788 – 2506.05787` |

  * **Lĩnh vực / Phân loại chính:** Không giới hạn phân loại; dữ liệu gồm mọi bài nằm trong các dải ID trên (đa lĩnh vực: cs, math, physics, astro-ph, ...).
  * **Tổng số lượng bài báo / phiên bản thu thập được:** 25.000 bài báo, thu thập đầy đủ mọi phiên bản của từng bài.

---

## 2. Thông tin nhóm & Phân công công việc (Team & Contributions)

### Danh sách thành viên

| STT | MSSV | Họ và Tên | GitHub Handle | Vai trò chính |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `24120078` | Tôn Thất Kiên | `@tonthatkien` | Discovery & Crawling M1, LaTeX Cleanup, báo cáo M1 |
| 2 | `24120170` | Phạm Gia Bảo | `@BB1311` | Schema dữ liệu, Semantic Scholar API & Profiler, Feature Engineering, xuất dữ liệu Hugging Face |
| 3 | `24120210` | Trần Ngô Uyên Nhi | `@uynnhi0317` | Hierarchical Parser M2, benchmark M2, báo cáo M2 |
| 4 | `24120332` | Đinh Công Khang | `@brumous1222` | BibTeX & Deduplication M2, Pipeline Runner, chạy parse toàn bộ dữ liệu |
| 5 | `24120359` | Trần Tuấn Kiệt | `@tkiet06-us` | Phụ trách M3: đặc tả ML, mô hình xếp hạng, đánh giá MRR@5 |

### Bảng phân công chi tiết qua các Milestone

| Giai đoạn | Hạng mục công việc | Người phụ trách | Mức độ hoàn thành |
| :--- | :--- | :--- | :---: |
| **Milestone 1** | Discovery: xác định ID và số phiên bản của từng bài | Tôn Thất Kiên | 100% |
| **Milestone 1** | Crawler tải mã nguồn LaTeX đa phiên bản, checkpoint/resume | Tôn Thất Kiên | 100% |
| **Milestone 1** | Semantic Scholar API, Profiler đo thời gian/RAM/đĩa | Phạm Gia Bảo | 100% |
| **Milestone 1** | Crawl dải ID cá nhân | Cả nhóm | 100% |
| **Milestone 1** | Phân tích dữ liệu & viết Chương 1 Jupyter Book | Tôn Thất Kiên | 100% |
| **Milestone 2** | Multi-file Resolver & Tree Builder (`elements`, `hierarchy`) | Trần Ngô Uyên Nhi | 100% |
| **Milestone 2** | LaTeX Cleanup & Math Normalization | Tôn Thất Kiên | 100% |
| **Milestone 2** | Chuẩn hóa `\bibitem` sang BibTeX & khử trùng lặp phiên bản | Đinh Công Khang | 100% |
| **Milestone 2** | Benchmark M2, phân tích dữ liệu & viết Chương 2 Jupyter Book | Trần Ngô Uyên Nhi | 100% |
| **Milestone 3** | Gán nhãn thủ công | Cả nhóm | 100% |
| **Milestone 3** | Gán nhãn tự động, chia tập Train/Valid/Test | Trần Tuấn Kiệt | 100% |
| **Milestone 3** | Làm sạch dữ liệu & trích xuất đặc trưng | Phạm Gia Bảo, Trần Tuấn Kiệt | 100% |
| **Milestone 3** | Huấn luyện mô hình, chọn mô hình, xuất bảng `predictions` | Trần Tuấn Kiệt | 100% |
| **Tổng kết** | Đóng gói 6 bảng Parquet lên Hugging Face | Phạm Gia Bảo | 100% |
| **Tổng kết** | Thiết kế Poster A2 | Đinh Công Khang, Trần Ngô Uyên Nhi | 100% |

Mỗi hạng mục có một người phụ trách và một người review chéo; mọi thay đổi được đưa vào nhánh `main` qua Pull Request đã được duyệt và vượt qua kiểm thử tự động (GitHub Actions).

---

## 3. Tài nguyên & Liên kết nộp bài (Project Artifacts & Links)

| Thành phần nộp bài | Mô tả | Liên kết / Đường dẫn |
| :--- | :--- | :--- |
| **Kho mã nguồn** | Mã nguồn toàn bộ pipeline M1–M3, commit cộng dồn qua các milestone | <https://github.com/tkiet06-us/Intro2DS---ArXiv-Project> |
| **Báo cáo Jupyter Book** | Trang báo cáo tĩnh host trên GitHub Pages (Chương 1 & Chương 2, hình/bảng sinh tự động khi build) | <https://uynnhi0317.github.io/ArXiv-Project-Book/intro.html> |
| **Kho mã nguồn Báo cáo** | Repository chứa mã nguồn Jupyter Book (`.md`, `.ipynb`, `_config.yml`, `_toc.yml`) | <https://github.com/uynnhi0317/ArXiv-Project-Book> |
| **Hugging Face Dataset** | Tập dữ liệu định dạng sharded Parquet gồm 6 bảng (`papers`, `references`, `elements`, `hierarchy`, `bibtex`, `predictions`) | <https://huggingface.co/datasets/bb1311/intro2ds-arxiv-dataset> (Bảo)<br><https://huggingface.co/datasets/24120332-DinhCongKhang/intro2ds-arxiv-5k> (Khang)<br><https://huggingface.co/datasets/uyennhi317/intro2ds-arxiv> (Nhi)<br><https://huggingface.co/datasets/KuteKat/intro2ds-arxiv-5k-kiet> (Kiệt)<br><https://huggingface.co/datasets/ttkien-hcmus/intro2ds-arxiv-5k> (Kiên) |
| **Poster Tổng kết (A2)** | File thiết kế 1 trang khổ dọc A2 (`.pptx`) phục vụ buổi Poster Session | `[Đường dẫn file]` |

---

## 4. Cấu trúc thư mục mã nguồn (Repository Structure)

> Mã nguồn được phát triển và commit cộng dồn qua từng milestone. Repository chỉ chứa mã nguồn và dữ liệu giả phục vụ kiểm thử; dữ liệu thật không được commit.

```text
.
├── configs/
│   └── config.yaml                 # Tham số crawler, S2 API, M2, dải ID thành viên cho M3
├── src/
│   ├── main.py                     # Pipeline Runner: chạy stage m1 / m2
│   ├── schemas.py                  # Schema Pydantic + PyArrow của 6 bảng Parquet
│   ├── requirements.txt            # Danh sách thư viện
│   ├── common/                     # Tiện ích dùng chung: chuẩn hóa arXiv ID, đọc/ghi JSON, checkpoint
│   ├── m1_crawling/
│   │   ├── discovery/              # Xác định bài và số phiên bản (Kaggle snapshot + arXiv API)
│   │   ├── fetch/                  # Tải gói nguồn theo luồng, giới hạn tốc độ, tải tiếp bằng Range
│   │   ├── extract/                # Giải nén, chỉ giữ .tex/.bib/.bbl
│   │   ├── crawl/                  # Vòng lặp crawl từng bài, từng phiên bản, checkpoint/resume
│   │   ├── s2/                     # Semantic Scholar API: lấy và lưu references
│   │   ├── pipeline/               # Tổng hợp thống kê M1
│   │   ├── profiler.py             # Đo thời gian, RAM đỉnh/trung bình, dung lượng đĩa
│   │   └── run_m1.py               # Runner M1: discovery + crawl arXiv + S2 song song
│   ├── m2_parsing/
│   │   ├── tex/                    # Multi-file Resolver, LaTeX Cleanup & Math Normalization
│   │   ├── tree/                   # Dựng cây phân cấp, tách câu, xử lý macro
│   │   ├── bibtex/                 # \bibitem và .bib -> BibTeX chuẩn hóa
│   │   ├── dedup/                  # Khử trùng lặp BibTeX (Field Union) và full-text giữa phiên bản
│   │   ├── pipeline/               # Điều phối song song, timeout từng bài, checkpoint, thống kê
│   │   ├── notebooks/benchmark.ipynb
│   │   └── run_m2.py               # Runner M2 độc lập
│   └── m3_matching/
│       ├── data/                   # Đọc bibtex, references, cây M2, file nhãn
│       ├── preprocessing/          # Làm sạch tiêu đề, tác giả, năm, arXiv ID, câu trích dẫn
│       ├── labeling/               # Gán nhãn thủ công (phiếu Excel), gán nhãn tự động, chia tập
│       ├── features/               # 11 đặc trưng cho từng cặp (entry, ứng viên)
│       ├── modeling/               # Các mô hình xếp hạng, chính sách nhãn, chọn mô hình
│       ├── evaluation/             # MRR@5, hit@k, xuất bảng predictions
│       ├── pipeline/               # run_m3.py: chạy trọn M3 bằng một lệnh
│       ├── export/                 # Xuất 6 bảng Parquet và tải lên Hugging Face
│       ├── notebooks/              # pipeline_matching.ipynb, feature_analysis.ipynb
│       └── paths.py                # Chứa địa chỉ đường dẫn
├── tests/                          # Unit test M1/M2/M3, script sinh dữ liệu giả, mock_data/
│   ├── __init__.py
│   ├── make_mock.py                # Sinh mock data (dạng làm việc + Parquet)         
│   ├── fetch_real_samples.py       # Tải 2-3 bài thật mẫu từ arXiv (KHÔNG commit bài tải về)
│   ├── test_main.py                # Test Pipeline Runner src/main.py (--stage m1/m2/all)
│   │
│   ├── mock_data/                  # Mock nhỏ sinh bởi make_mock.py (ĐƯỢC commit)
│   │   ├── mock_paper.json
│   │   ├── 2310-12345/             # Bài mẫu nhiều version: v1/, v2/, metadata.json,
│   │   ├── 2401-00001/             #   references.json, hierarchy.json, refs.bib
│   │   ├── 2402-99999/             # Bài chỉ có metadata + references (không có nguồn)
│   │   ├── hep-th_9901001/         # Bài cũ (định dạng ID archive/YYMMNNN)
│   │   └── parquet/                # Mock Parquet: parquet/<bảng>/part-000.parquet
│   │                               #   (papers, paper_references, elements, element_parents,
│   │                               #    bibtex_entries, predictions, sources)
│   │
│   ├── common/                     # Test cho src/common và schema
│   │   ├── test_ids.py             # Kiểm tra arXiv ID, đổi ID <-> tên folder
│   │   ├── test_schemas.py         # Pydantic schema + schema Parquet
│   │   ├── test_utils_io.py        # Checkpoint, đọc/ghi JSON
│   │   └── test_make_mock.py       # Script sinh mock chạy đúng
│   │
│   ├── m1_crawling/                # Test cho M1
│   │   ├── helpers.py              # Hàm dùng chung (giả lập response, dựng gói nguồn mẫu)
│   │   ├── test_crawler.py         # Tải theo version, checkpoint/resume, record rỗng
│   │   ├── test_m1_optimization.py # Tải spool + giải nén nền, Range, bỏ body PDF
│   │   ├── test_s2_api.py          # Semantic Scholar: batch, fallback, 429/retry
│   │   ├── test_profiler.py        # Đo RAM đỉnh/TB, đĩa, thời gian
│   │   └── test_run_m1.py          # Runner run_m1.py
│   │
│   ├── m2_parsing/                 # Test cho M2
│   │   ├── test_latex_parser.py    # Multi-file Resolver (\input, \include, file gốc)
│   │   ├── test_latex_cleanup.py   # Dọn LaTeX, chuẩn hóa toán
│   │   ├── test_tree_builder.py    # Dựng cây phân cấp, tách câu
│   │   ├── test_bibtex_extractor.py# \bibitem / .bib / .bbl -> BibTeX
│   │   ├── test_dedup.py           # Dedup BibTeX (Field Union, đổi \cite) + full-text
│   │   └── test_run_m2.py          # Runner run_m2.py, checkpoint, worker
│   │
│   └── m3_matching/                # Test cho M3 
│       ├── conftest.py             # Fixture dùng chung
│       ├── synth.py                # Sinh dữ liệu giả cho test
│       ├── test_raw_loader.py      # Đọc dữ liệu thô đầu vào
│       ├── test_preprocessing.py   # Làm sạch văn bản, chuẩn bị bài song song
│       ├── test_features.py        # Đặc trưng (Levenshtein, Jaccard, TF-IDF, ...)
│       ├── test_auto_label.py      # Gán nhãn tự động
│       ├── test_split.py           # Chia Train / Valid / Test
│       ├── test_matching_model.py  # Mô hình xếp hạng
│       ├── test_train_eval.py      # Huấn luyện + đánh giá
│       ├── test_evaluate.py        # Tính MRR
│       └── test_run_m3.py          # Runner M3
├── .github/workflows/              # CI: ruff + pytest
├── .env.example                    # Mẫu biến môi trường
├── pytest.ini
└── README.md
```

Dữ liệu khi chạy được tổ chức theo từng bài báo, thư mục đặt theo quy ước `yymm-nnnnn` (ví dụ `2410-13025`; bài định danh kiểu cũ dạng `hep-th_9901001`):

```text
data/
├── raw/<yymm-nnnnn>/               # Đầu ra M1
│   ├── v1/, v2/, ...               # Các file .tex/.bib của từng phiên bản (rỗng nếu chỉ có PDF)
│   ├── metadata.json               # Metadata bài báo
│   └── references.json             # Toàn bộ references từ Semantic Scholar
├── processed/<yymm-nnnnn>/         # Đầu ra M2
│   ├── hierarchy.json              # Element đã khử trùng lặp + quan hệ cha-con theo phiên bản
│   └── refs.bib                    # BibTeX hợp nhất giữa các phiên bản
└── labels/<yymm-nnnnn>.json        # Nhãn M3 (mục 6.1)
```

---

## 5. Ý tưởng & Phương pháp tiếp cận từng Milestone (Methodology & Ideas per Milestone)

### 5.1. Milestone 1 — Data Crawling

* **Ý tưởng thu thập đa phiên bản (Multi-version Crawling):**
  * Bước khám phá (discovery) lọc các bài thuộc dải ID từ snapshot metadata arXiv trên Kaggle để lấy danh sách bài và ngày của từng phiên bản. Với các bài thiếu thông tin, hệ thống tra arXiv API bằng `id_list`: truy vấn theo ID gốc trả về hậu tố phiên bản mới nhất (ví dụ `v4`), từ đó suy ra cần tải `v1` đến `v4`.
* **Chiến lược tải mã nguồn LaTeX & Metadata:**
  * Mỗi phiên bản được tải từ `export.arxiv.org/src/{id}v{n}`. Gói tải về được ghi thẳng xuống đĩa rồi giải nén theo luồng ở một tiến trình nền, nhờ đó RAM không phụ thuộc kích thước gói.
  * Định dạng gói được nhận diện theo nội dung (`.tar.gz`, `.tar`, `.gz` đơn, PDF, Word). Chỉ các file `.tex`, `.bib`, `.bbl` được giữ lại và chép nguyên văn; file ảnh không đưa vào corpus, các lệnh `figure`/`\includegraphics` trong mã nguồn được giữ nguyên.
  * Metadata bài báo (tiêu đề, tác giả, ngày nộp, ngày sửa đổi, venue) lấy từ arXiv. Danh sách tài liệu tham khảo lấy từ Semantic Scholar (`/graph/v1/paper/arXiv:{id}`) với các trường tiêu đề, tác giả, năm, ngày xuất bản và `externalIds`.
* **Tối ưu hiệu năng & Tuân thủ giới hạn truy cập (Rate Limiting):**
  * Với arXiv: một kết nối duy nhất, hai lần gửi request cách nhau tối thiểu 3 giây, User-Agent có email liên hệ. Kết nối treo quá lâu được cắt và tải tiếp bằng HTTP `Range`; gặp mã 403 thì dừng.
  * Với Semantic Scholar: dùng API key với tốc độ 1 request/giây, lùi thời gian theo cấp số nhân (exponential backoff) khi gặp lỗi 429/5xx.
  * Checkpoint được ghi sau mỗi bài; chạy lại cùng lệnh sẽ tiếp tục từ bài đang dở, gói đã tải nhưng chưa giải nén sẽ không bị tải lại.
* **Xử lý ngoại lệ & Tổ chức dữ liệu đầu ra:**
  * Phiên bản chỉ có PDF/Word vẫn được ghi nhận bằng một thư mục phiên bản rỗng kèm dòng log `pdf_only`, để thống kê độ phủ phản ánh đúng thực tế. Với các phiên bản này, kết nối được đóng ngay sau khi đọc header, không tải phần thân.
  * Gói nén chứa đường dẫn tuyệt đối, `..`, symlink hoặc hardlink bị bỏ qua để giải nén an toàn.
  * Toàn bộ references từ Semantic Scholar được lưu cục bộ; chỉ các reference có `externalIds.ArXiv` trở thành dòng của bảng `references`. Metadata bài báo tương ứng bảng `papers`.

### 5.2. Milestone 2 — Hierarchical Parsing & Standardization

* **Ý tưởng phân tích cấu trúc cây phân cấp (Hierarchical Tree Parsing):**
  * *Ghép nguồn:* file gốc là file `.tex` chứa `\documentclass`. Từ file gốc, bộ resolver lần theo `\input`/`\include` một cách bắc cầu; lệnh nằm trong comment được coi là văn bản thường; file không nằm trên đường biên dịch bị bỏ qua.
  * *Dựng cây:* parser tự xây dựng bằng biểu thức chính quy, không dùng thư viện parse LaTeX bên ngoài. Cấp của từng tiêu đề (`\chapter`, `\section`, `\subsection`, `\paragraph`, ...) được xác định tương đối theo các cấp thực sự xuất hiện trong bài, nên cây vẫn đúng với bài không dùng `\chapter` hoặc bắt đầu từ `\subsection`. Phần References bị loại; Acknowledgements và Appendix (kể cả dạng `\section*`) được giữ.
  * *Lá:* câu (chỉ tách tại dấu chấm kết câu, không tách trong công thức, lệnh, URL, số thập phân và các viết tắt như "i.e.", "et al.", "Fig. 1"), công thức khối và hình (bảng được coi là hình). Khối `itemize` là một nút, mỗi `\item` là nút con sâu hơn một cấp.
  * Mỗi node mang một `kind` thuộc tập `document`, `heading`, `itemize`, `item`, `sentence`, `formula`, `figure`, tương ứng bảng `elements`; quan hệ cha-con của từng phiên bản tương ứng bảng `hierarchy`.
* **Chuẩn hóa nội dung LaTeX (Content Standardization):**
  * Xóa các lệnh định dạng không mang ngữ nghĩa (`\centering`, `\vspace`, tùy chọn vị trí `[htbp]`, đường kẻ `\midrule`, ...) và comment `%`; gộp khoảng trắng thừa. Vùng verbatim và vùng toán được bảo vệ trong quá trình dọn.
  * Chuẩn hóa toán: `\(...\)` và môi trường `math` thành `$...$`; `$$...$$` và `\[...\]` thành `\begin{equation}...\end{equation}`.
  * Các macro định nghĩa đơn giản bằng `\newcommand` được thay thế trước khi dựng cây.
* **Chuyển đổi `\bibitem` sang chuẩn BibTeX:**
  * Mỗi khối `\bibitem{key} ...` (trong `.tex` hoặc `.bbl`) được tách bằng biểu thức chính quy thành tác giả, tiêu đề, năm, journal, DOI, URL theo các mẫu trình bày phổ biến, rồi ghi thành entry BibTeX chuẩn. File `.bib` có sẵn được đọc bằng `bibtexparser` và chuẩn hóa về cùng các trường của bảng `bibtex`.
* **Chiến lược khử trùng lặp giữa các phiên bản (Cross-version Deduplication):**
  * *Mức tài liệu tham khảo:* các entry của mọi phiên bản được gom nhóm bằng Union-Find theo DOI và tiêu đề đã chuẩn hóa (kèm kiểm tra tương thích tác giả/năm). Mỗi nhóm chọn một khóa đại diện; các trường được hợp nhất (Field Union), chọn giá trị đầy đủ hơn khi có xung đột. Các lệnh `\cite{}` dùng khóa cũ được đổi sang khóa đại diện.
  * *Mức element:* sau khi chuẩn hóa, element có nội dung trùng khớp hoàn toàn giữa các phiên bản được lưu một lần với một `element_id` duy nhất; bảng `hierarchy` của mỗi phiên bản tham chiếu tới cùng định danh đó.
  * Phiên bản không có mã nguồn TeX vẫn được ghi nhận là phiên bản rỗng.
* **Xử lý hiệu năng:** mỗi bài chạy trong một tiến trình worker riêng, nhiều worker chạy song song và mỗi bài có giới hạn thời gian; bài có mã nguồn quá lớn chạy ở chế độ nhẹ hoặc được bỏ qua và ghi nhận trong thống kê.

### 5.3. Milestone 3 — Reference Matching Pipeline

Toàn bộ M3 được đóng gói trong `src/m3_matching/pipeline/run_m3.py` và trình bày từng bước trong `src/m3_matching/notebooks/pipeline_matching.ipynb`. Phân tích dữ liệu làm cơ sở cho từng đặc trưng nằm trong `src/m3_matching/notebooks/feature_analysis.ipynb`.

#### 5.3.1. Định hình bài toán & Tạo tập ứng viên

* Bài toán được đặt ở dạng **xếp hạng (learning to rank)**. Mỗi entry BibTeX là một truy vấn; tập ứng viên là toàn bộ reference có arXiv ID của **chính bài đó** trong bảng `references`. Mỗi entry có tối đa một ứng viên đúng.
* Việc khớp chỉ diễn ra trong phạm vi một bài nên tập ứng viên vốn nhỏ, không cần bước blocking riêng. Không bỏ ứng viên nào trước khi xếp hạng, nhờ đó không có đáp án nào bị loại khỏi top-5 từ đầu.
* Mỗi bài được biểu diễn bằng một tensor kích thước `(m entry, n ứng viên, 11 đặc trưng)`. Mô hình chấm điểm từng cặp, điểm chỉ được so sánh trong cùng một entry để lấy top-5.
* Mỗi entry chỉ có một ứng viên đúng giữa nhiều ứng viên sai, nên lớp dữ liệu rất lệch. Vì vậy mô hình không được đánh giá bằng accuracy mà bằng MRR@5 và hit@1.

#### 5.3.2. Làm sạch dữ liệu (Data Cleaning)

Mỗi entry và mỗi ứng viên được làm sạch độc lập trước khi so khớp:

* **Tiêu đề:** bỏ lệnh LaTeX, đổi ký tự có dấu và mã dấu LaTeX về ASCII, đưa về chữ thường, bỏ dấu câu và stopword.
* **Tác giả:** chuẩn hóa mỗi tên về cặp (họ, chữ cái đầu của tên), nên "Kaiming He" và "He, K." cho cùng một khóa; bỏ "et al.".
* **Năm và ngày:** lấy từ trường `year` hoặc chuỗi thô; arXiv ID được loại trước để chuỗi "1806.01234" không bị đọc thành năm 1806.
* **arXiv ID:** trích từ `url`, `doi`, `journal` và chuỗi thô của entry; phía ứng viên được chuẩn hóa cùng quy tắc (bỏ tiền tố `arXiv:`, bỏ hậu tố phiên bản).
* **Câu trích dẫn:** từ cây M2, lấy các câu chứa `\cite{key}` của từng entry cùng ngày của phiên bản đầu tiên trích dẫn entry đó.

#### 5.3.3. Gán nhãn (Labeling)

* **Gán nhãn thủ công:** mỗi thành viên chọn ngẫu nhiên (theo seed) các bài trong dải ID của mình có số entry và số ứng viên đủ lớn. Với mỗi bài, hệ thống sinh một phiếu Excel, mỗi dòng là một entry kèm danh sách thả xuống các ứng viên; người gán chọn ứng viên đúng hoặc xác nhận không có. Một số bài được hai người cùng gán để đo mức đồng thuận. Mỗi bài gán thủ công có ít nhất 20 entry khớp.
* **Gán nhãn tự động:** chọn ngẫu nhiên 10% số bài ngoài nhóm thủ công trong dải của mỗi thành viên. Mỗi entry được thử lần lượt chuỗi luật sau, dừng ở luật đầu tiên khớp:
  1. `arxiv_in_url`: arXiv ID của ứng viên xuất hiện trong `url`/`doi`/`journal` của entry.
  2. `title_lev_compact>=1.00|any`: tiêu đề trùng khớp hoàn toàn sau chuẩn hóa và có ít nhất một họ tác giả chung.
  3. `title_lev>=0.90|m0.05|any|mutual`: độ giống Levenshtein đủ cao, cách xa ứng viên đứng thứ hai, có họ tác giả chung, và hai bên chọn nhau theo cả hai chiều.

  Các ngưỡng được chọn trên nhãn thủ công theo hướng ưu tiên precision, vì nhãn sai gây hại cho huấn luyện nhiều hơn nhãn thiếu. Các entry không thỏa luật nào được đánh dấu `unresolved`.

#### 5.3.4. Chia tập dữ liệu

* Việc chia tập thực hiện **theo bài báo** để các entry của cùng một bài không xuất hiện ở hai tập, tránh rò rỉ dữ liệu.
* Mỗi thành viên góp 1 bài thủ công và 1 bài tự động vào Valid, tương tự cho Test; toàn bộ bài còn lại thuộc Train. Thứ tự chọn cố định theo seed để kết quả tái lập được.

#### 5.3.5. Kỹ thuật trích xuất đặc trưng (Feature Engineering)

11 đặc trưng được tính cho mỗi cặp (entry, ứng viên), chia thành 5 nhóm. Định nghĩa đầy đủ và lý do lựa chọn nằm ở [mục 7.2](#7.2-danh-mục-11-feature-và-ý-tưởng).

* **Đặc trưng định danh:** arXiv ID ghi sẵn trong entry có trùng ID ứng viên hay không.
* **Đặc trưng tương đồng từ vựng trên tiêu đề:** Levenshtein chuẩn hóa, Jaccard trigram ký tự, mức chứa chuỗi con (partial ratio), cosine TF-IDF. Bốn thước đo bổ sung cho nhau trước các trường hợp tiêu đề bị rút gọn, thêm phụ đề, sai chính tả hoặc còn mã LaTeX.
* **Đặc trưng tác giả:** trùng họ tác giả đầu, Jaccard trên tập họ tác giả.
* **Đặc trưng thời gian:** chênh lệch năm đã chuẩn hóa.
* **Đặc trưng ngữ cảnh từ cây M2:** độ tương đồng giữa câu trích dẫn và tiêu đề ứng viên, sự xuất hiện họ tác giả ứng viên trong câu trích dẫn, và tính khả thi về thời gian (ứng viên phải được nộp trước ngày phiên bản đầu tiên trích dẫn entry).

Giá trị thiếu được để NaN và điền theo ý nghĩa của từng đặc trưng chứ không theo trung vị: `year_diff` và `temporal_feasible` nhận giá trị trung tính 0,5, các đặc trưng còn lại nhận 0, để "thiếu dữ liệu" không bị coi là "rất giống".

#### 5.3.6. Chính sách sử dụng nhãn khi huấn luyện

Nhãn tự động nhiều hơn nhãn thủ công rất nhiều và được sinh từ chính các tín hiệu mà đặc trưng đo lường, nên có nguy cơ mô hình chỉ học lại luật gán nhãn. Bốn chính sách được so sánh:

| Chính sách | Dữ liệu huấn luyện | Trọng số | Che đặc trưng |
| :--- | :--- | :--- | :--- |
| A | Chỉ entry thủ công khớp | Như nhau | – |
| B(ρ) | Thủ công + tự động khớp | Tổng trọng số tự động = ρ × tổng thủ công | `arxiv_id_in_fields` ở entry do luật `arxiv_in_url` gán |
| C | Như B với ρ = 1 | Tổng trọng số hai nguồn bằng nhau | Như B |
| D | Như C | Như C | Như B, thêm 4 đặc trưng tiêu đề ở entry do luật tiêu đề gán |

Mỗi entry tự động có trọng số `ρ · N_manual / N_auto`. Việc che đặc trưng (đặt NaN) ở đúng các entry được gán bởi luật dựa trên chính đặc trưng đó buộc mô hình học từ các tín hiệu khác. So sánh D với C cho biết mô hình có phụ thuộc vào luật tiêu đề hay không.

#### 5.3.7. Mô hình hóa

| Mô hình | Kiểu học | Ý tưởng |
| :--- | :--- | :--- |
| Naive baseline | Không học | Xếp theo `title_lev_sim` |
| Logistic Regression (`logreg`) | Pointwise | Phân loại từng cặp đúng/sai, cân bằng trọng số lớp |
| Conditional Logit (`cond_logit`) | Listwise | Softmax trên tập ứng viên của từng entry, phạt L2 |
| Pairwise Logistic (`pairwise_lr`) | Pairwise | Học trên hiệu đặc trưng giữa đáp án và từng ứng viên sai |
| Random Forest (`rf`) | Pointwise | Tập hợp cây quyết định, bắt được quan hệ phi tuyến giữa các đặc trưng |
| LightGBM (`lgbm`) | Pointwise | Gradient boosting trên cây, xử lý trực tiếp giá trị thiếu |
| LightGBM LambdaRank (`lgbm_rank`) | Listwise | Cùng nền LightGBM, tối ưu trực tiếp mục tiêu xếp hạng |
| Rank Fusion (`fusion`) | Kết hợp | Reciprocal rank fusion của `logreg` và `lgbm_rank` |

Nhóm dùng các mô hình tuyến tính và mô hình cây thay cho mô hình pretrained/LLM để kết quả giải thích được qua hệ số và độ quan trọng đặc trưng, đồng thời chạy được trên Google Colab CPU.

#### 5.3.8. Chọn mô hình & Đánh giá

* **Tập chọn mô hình không dùng Test:** gồm các bài Train-thủ công được chấm qua GroupKFold theo bài, hợp với toàn bộ Valid. Mọi cấu hình (mô hình × chính sách) được chấm trên cùng tập entry.
* **So sánh có kiểm định:** chênh lệch MRR giữa hai cấu hình được ước lượng bằng bootstrap lấy mẫu lại theo bài, vì các entry trong cùng bài tương quan với nhau.
* **Quy tắc 1-SE:** trong các cấu hình cách cấu hình tốt nhất không quá một sai số chuẩn, chọn cấu hình đơn giản nhất (chính sách A < B < C < D; mô hình `logreg` < `cond_logit` < `pairwise_lr` < `rf` < `lgbm` < `lgbm_rank` < `fusion`). Mô hình cuối phải thắng Naive baseline với khoảng tin cậy của chênh lệch nằm hoàn toàn trên 0.
* **Độ đo:** MRR@5 = (1/|Q|) · Σ 1/rank_i, với rank_i là vị trí của đáp án trong top-5 (ngoài top-5 tính 0). Chỉ các entry `matched` được dùng để huấn luyện và được tính vào |Q|. Kết quả được báo cáo riêng cho bài thủ công (kết luận chính), bài tự động, các entry không ghi arXiv ID (`no_id`, `manual_no_id`, nơi cần khớp mờ thực sự), và một phép thử che `arxiv_id_in_fields` (`masked_manual`).
* **Xuất kết quả:** mô hình cuối dự đoán top-5 cho mọi entry của mọi bài Train/Valid/Test và ghi bảng `predictions`; các entry Valid/Test có đáp án không đứng hạng 1 được ghi vào `errors.csv` để phân tích lỗi.

---

## 6. Đặc tả nhãn (Label Specification)
Mỗi bài có nhãn được lưu trong một file `data/labels/<yymm-nnnnn>.json`:

```json
{
  "arxiv_id": "2410.13025",
  "label_source": "auto",
  "labels": [
    {"citation_key": "yadav2023tiesmerging", "groundtruth_arxiv_id": "2306.01708",
     "label_status": "matched", "annotator": null, "rule": "title_lev_compact>=1.00|any", "note": ""},
    {"citation_key": "some2020key", "groundtruth_arxiv_id": null,
     "label_status": "unresolved", "annotator": null, "rule": null, "note": ""}
  ]
}
```

| Trường | Ý nghĩa |
| :--- | :--- |
| `label_source` | `manual` (gán thủ công) hoặc `auto` (gán bằng luật) |
| `citation_key` | Khóa của entry trong bảng `bibtex` của bài |
| `groundtruth_arxiv_id` | arXiv ID của reference đúng, thuộc `references` của chính bài; `null` nếu không có |
| `label_status` | `matched` · `no_match_confirmed` (thủ công xác nhận không có reference đúng) · `unresolved` (luật tự động chưa quyết định được) |
| `annotator` / `rule` | Người gán (thủ công) / tên luật đã gán (tự động) |

**Biểu diễn dưới dạng ma trận ứng viên.** Với mỗi bài, ma trận nhãn có kích thước (số entry × số reference):

* entry `matched`: hàng có đúng một ô "yes" tại cột `groundtruth_arxiv_id`, các ô còn lại "no";
* entry `no_match_confirmed`: toàn bộ hàng là "no";
* entry `unresolved`: hàng không được gán nhãn và không dùng cho huấn luyện hay đánh giá.

---
## 7. Đặc trưng (Features)

> Các tham chiếu dạng "mục N" hoặc "mục N.M" trong phần này chỉ các tiểu mục 7.N, 7.M tương ứng của chính phần 7. ĐĐịnh nghĩa 11 đặc trưng nằm ở [mục 7.2](#7.2-danh-mục-11-feature-và-ý-tưởng).

### Tóm tắt

Bộ 11 feature đưa Logistic Regression lên MRR@5 = 0,9946 trên 778 entry manual (CV theo bài trên Train-manual ∪ Valid), so với 0,8747 của baseline Naive (`title_lev_sim`) và 0,081 của xếp ngẫu nhiên. Chỉ hai nhóm chứng minh được đóng góp riêng: tác giả và tiêu đề.

- **Tác giả và tiêu đề gánh gần như toàn bộ tín hiệu.** Bỏ nhóm tác giả làm MRR giảm 0,048 (CI90 \[−0,088; −0,018\]); bỏ nhóm tiêu đề giảm 0,024 (CI90 \[−0,048; −0,008\]). Riêng bốn feature tiêu đề chỉ đạt 0,866, thấp hơn Naive: lợi ích đến từ việc kết hợp với tác giả.
- **ID arXiv chính xác tuyệt đối nhưng phủ hẹp.** Khi entry ghi sẵn ID (24,7% entry manual), ID đúng ở 100% trường hợp. Feature này trùng với luật sinh nhãn auto nên bị che khi huấn luyện.
- **Năm, và ba feature ngữ cảnh từ cây M2, chưa chứng minh được đóng góp.** CI90 của Δ đều chứa 0. Các feature này vẫn có lý do tồn tại (đáp án đúng chênh năm ≤ 1 ở 94,4% cặp so với 33,2% cặp sai; `temporal_feasible` giữ 100% đáp án), nhưng với cỡ mẫu hiện có, báo cáo không khẳng định chúng cải thiện MRR.
- **Giới hạn cần nói rõ.** Kết luận chính dựa trên 778 entry manual của 30 bài (nhãn auto do luật sinh nên dễ hơn thật). MRR@5 trên Valid đã chạm 1,0 nên phân tích lỗi không có ca lỗi nào để rút ra feature mới.

Phạm vi: chỉ dùng partition `train` và `valid`; 10 bài `test` bị loại trước khi nạp dữ liệu.

### 7.1. Đóng khung bài toán và dữ liệu phân tích

Bài toán được đóng khung là **xếp hạng theo danh sách ứng viên**: mỗi entry BibTeX là một query, `n` reference cùng bài là danh sách ứng viên, và mỗi hàng của ma trận `m × n` có tối đa một ô đúng. Đầu vào của mô hình là tensor `(m, n, 11)`: một vector 11 feature cho mỗi cặp (entry, ứng viên). Điểm số chỉ được so sánh trong cùng một hàng rồi lấy top-5, đúng với MRR@5 mà đề dùng để chấm.

Cách chọn này quyết định cách phân tích feature:

1. Lớp cực lệch (khoảng 2% cặp là dương), nên không dùng accuracy; dùng AUC và MRR.
2. Feature tốt không nhất thiết tách hai histogram toàn cục; nó phải đặt đáp án đúng cao hơn các ứng viên sai **của cùng entry**. Vì vậy mục 5 đo thêm tỉ lệ thắng trong cùng hàng và MRR@5 khi xếp chỉ bằng một feature.
3. Hai cột TF-IDF học idf trên pool của chính bài, nên giá trị chỉ so sánh được trong một bài.

#### Dữ liệu

Notebook chỉ dùng partition `train` và `valid`: 3.035 bài có nhãn, giữ 3.025 bài, **bỏ 10 bài test trước khi nạp bảng và dựng tensor**, nên test không thể lọt vào việc chọn feature.

| Partition | Nguồn nhãn | Số bài | Entry | Matched | No-match | Unresolved | Pool TB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | auto | 2.990 | 161.106 | 66.861 | 0 | 94.245 | 24,9 |
| train | manual | 25 | 864 | 649 | 215 | 0 | 28,7 |
| valid | auto | 5 | 271 | 161 | 0 | 110 | 33,0 |
| valid | manual | 5 | 190 | 129 | 61 | 0 | 27,8 |

Tập phân tích (dev) gồm **67.800 entry matched** và 3.343.187 cặp, trong đó 67.800 cặp đúng (2,03%). Entry no-match và unresolved không nằm trong |Q|.

| Nhóm | Entry | Cặp | Tỉ lệ cặp dương | Pool TB | MRR@5 ngẫu nhiên |
| --- | --- | --- | --- | --- | --- |
| manual | 778 | 22.228 | 3,50% | 28,6 | 0,0810 |
| auto | 67.022 | 3.320.959 | 2,02% | 49,6 | 0,0844 |
| manual, không ghi ID (`manual_no_id`) | 586 | 16.796 | 3,49% | 28,7 | 0,0809 |
| tất cả, không ghi ID (`no_id`) | 40.599 | 1.738.528 | 2,34% | 42,8 | 0,0929 |

Nhãn auto do luật sinh ra: 39.554 entry từ luật `title_lev_compact >= 1.00`, 27.013 từ `arxiv_in_url`, 455 từ luật tiêu đề Levenshtein ≥ 0,90. Vì vậy entry auto luôn “dễ” với feature tiêu đề và ID. **Mọi kết luận chính trong báo cáo dựa trên nhóm manual (778 entry)**; nhóm auto chỉ để đối chiếu.

### 7.2. Danh mục 11 feature và ý tưởng

Bốn nhóm tín hiệu: định danh (ID), văn bản (tiêu đề, tác giả, năm) và ngữ cảnh trích dẫn lấy từ cây phân cấp M2. Giá trị điền khi thiếu được chọn theo ý nghĩa của feature, không dùng median.

| Feature | Nhóm | Ý tưởng | Điền khi thiếu |
| --- | --- | --- | --- |
| `arxiv_id_in_fields` | id | ID arXiv của ứng viên xuất hiện trong url / journal / doi / chuỗi thô của entry (1.0 trùng; 0.0 khi entry có ID nhưng toàn ID khác) | 0.0 |
| `title_lev_sim` | title | Levenshtein chuẩn hóa trên tiêu đề đã làm sạch; cũng là Naive baseline | 0.0 |
| `title_char3_jaccard` | title | Jaccard trên tập trigram ký tự | 0.0 |
| `title_containment` | title | `partial_ratio / 100`: tiêu đề ngắn nằm trọn trong tiêu đề dài | 0.0 |
| `title_tfidf_cos` | title | Cosine TF-IDF, idf học trên pool của chính bài | 0.0 |
| `first_author_match` | author | Họ của tác giả đầu trùng nhau (so theo họ, sau khi bỏ dấu và mã LaTeX) | 0.0 |
| `author_surname_jaccard` | author | Jaccard trên tập họ tác giả hai bên | 0.0 |
| `year_diff` | year | \|chênh năm\| chuẩn hóa về 0..1 (chặn ở 5 năm); càng nhỏ càng tốt | 0.5 |
| `ctx_title_tfidf` | context | Cosine TF-IDF giữa các câu có `\cite{key}` (cây M2) và tiêu đề ứng viên | 0.0 |
| `ctx_author_in_text` | context | Họ tác giả đầu của ứng viên có xuất hiện trong các câu cite | 0.0 |
| `temporal_feasible` | context | Ngày nộp của ứng viên không muộn hơn ngày version đầu tiên cite entry (dung sai 1 ngày) | 0.5 |

### 7.3. Insight từ dữ liệu theo từng nhóm feature

Mỗi mục kiểm tra xem dữ liệu thật có đúng với giả thuyết ở danh mục hay không. Số liệu lấy từ nhóm manual trừ khi nêu khác.

#### 7.3.1 `arxiv_id_in_fields`: ID có sẵn trong entry

Giả thuyết: nhiều entry ghi sẵn `arXiv:2306.01708` hoặc url `arxiv.org/abs`, là bằng chứng gần như tuyệt đối. Dữ liệu xác nhận độ chính xác nhưng cho thấy độ phủ thấp.

| Nhóm | Entry | Có ID | ID đúng trên đáp án | Precision cặp có feature = 1 | Cặp sai có feature = 1 |
| --- | --- | --- | --- | --- | --- |
| manual | 778 | 24,7% | 100% | 100% | 0 |
| auto | 67.022 | 40,3% | 99,7% | 99,9% | 36 |

Lưu ý rò rỉ nhãn: 40,3% entry auto được gán bởi luật `arxiv_in_url`, chính là định nghĩa của feature này, nên khi huấn luyện feature bị che ở các entry đó (`RULE_MASK_FEATURES`). Phần 75% entry manual còn lại không có ID, feature là NaN và mô hình phải dựa vào các feature khác.

#### 7.3.2 Bốn feature tiêu đề: vì sao cần nhiều hơn Levenshtein

Giả thuyết: tiêu đề trong BibTeX hay bị rút gọn, cắt cụt, thêm subtitle hoặc dính mã LaTeX, nên Levenshtein đơn lẻ bỏ sót cặp đúng. Ba feature còn lại được thêm để cứu các ca đó.

| Chỉ số trên đáp án đúng | manual | auto |
| --- | --- | --- |
| Entry thiếu tiêu đề | 6,4% | 1,2% |
| Entry rút gọn (tỉ lệ độ dài < 0,8) | 6,7% | 1,1% |
| `title_lev_sim` < 0,8 | 8,4% | 2,4% |
| Trong số đó, `containment` ≥ 0,9 | 10,8% | 16,6% |
| Trong số đó, `char3` ≥ 0,5 | 9,2% | 16,4% |
| Trong số đó, `tfidf` ≥ 0,5 | 12,3% | 26,7% |
| Trong số đó, ít nhất một trong ba | 12,3% | 28,8% |

Ví dụ đúng mà Levenshtein thấp (0,08–0,18) còn containment ≥ 0,98: entry “OSSOS. XI. No active centaurs…” với đáp án “OSSOS”; “Euclid preparation. III…” với “Euclid preparation”; “Quantum rainbow codes” với tiêu đề đầy đủ có phụ đề dài; và tiêu đề chứa MathML (“The H0 Olympics…”).

Kết luận số liệu: 8,4% đáp án manual có `title_lev_sim` < 0,8, và chỉ 12,3% trong số đó được ít nhất một feature khác nhận ra. Nửa số là giả thuyết về “tiêu đề bị cắt” được xác nhận (ca cứu được là có thật), nhưng phần lớn đáp án Levenshtein thấp có thể chỉ đơn giản là entry thiếu tiêu đề (6,4%, gần bằng 8,4%), mà không feature tiêu đề nào cứu được. Đây là suy luận từ hai con số; notebook không tách riêng hai trường hợp.

#### 7.3.3 Hai feature tác giả: so theo họ, không so cả chuỗi tên

Giả thuyết: BibTeX hay viết tắt (`A. Vaswani`, `Vaswani, A.`) còn Semantic Scholar trả tên đầy đủ, nên phải so theo họ. Dữ liệu ủng hộ: 43,5% entry BibTeX và 76,2% reference viết tên tắt.

| Chỉ số | manual | auto |
| --- | --- | --- |
| Họ tác giả đầu trùng ở đáp án | 93,4% | 97,4% |
| Họ tác giả đầu trùng ở ứng viên sai | 1,2% | 1,4% |
| Entry có ít nhất 1 ứng viên sai cùng họ | 23,8% | 31,4% |
| Jaccard họ, đáp án so với ứng viên sai | 0,840 so với 0,023 | 0,913 so với 0,023 |

Hai nguồn lỗi của `first_author_match` = 0 trên đáp án đúng: reference đứng đầu bằng tên tổ chức hoặc tác giả khác (GPT-4 bắt đầu bằng “OpenAI”, Llama 3 bắt đầu bằng “Aaron Grattafiori”), và lỗi parse tên (“J. Velasco Jr”). Đây là lý do cần thêm `author_surname_jaccard`, chịu được thiếu, thừa và đổi thứ tự.

Kết luận số liệu: họ tác giả đầu loại được hầu hết ứng viên sai, nhưng gần 1/4 entry có ít nhất một ứng viên sai cùng họ, nên feature này thu hẹp danh sách chứ chưa chốt được đáp án.

#### 7.3.4 `year_diff`: preprint và bản xuất bản lệch nhau vài năm

Giả thuyết: năm trong BibTeX là năm xuất bản còn Semantic Scholar cho năm nộp arXiv, nên đáp án đúng có chênh nhỏ nhưng không nhất thiết bằng 0. Dữ liệu: thiếu năm ở 1,0% cặp đúng; chênh ≤ 1 năm ở **94,4% cặp đúng so với 33,2% cặp sai**. Chênh có dấu trung vị trên cặp đúng là 0 năm, nên phần “preprint sớm hơn 0–2 năm” chỉ đúng một phần. Một năm chênh là bình thường, nên feature chỉ nên là tín hiệu mềm, không phải luật cứng.

#### 7.3.5 Ba feature ngữ cảnh từ cây M2

Đề cho phép dùng cây phân cấp của M2. Câu chứa `\cite{key}` cho từ khóa, tên tác giả quanh trích dẫn, và ngày version đầu tiên cite entry (để loại ứng viên chưa tồn tại lúc đó).

| Chỉ số | manual | auto |
| --- | --- | --- |
| Entry có câu cite | 99,0% | 99,3% |
| Entry có ngày cite | 100% | 100% |
| Đáp án khả thi theo `temporal_feasible` | 100% | 99,9% |
| Ứng viên sai bị loại | 0,5% | 0,8% |
| Họ tác giả có trong câu cite: đáp án so với ứng viên sai | 1,2% so với 0,1% | 3,4% so với 0,2% |
| `ctx_title_tfidf` trung bình: đáp án so với ứng viên sai | 0,222 so với 0,070 | 0,209 so với 0,055 |

Ngữ cảnh phủ gần như mọi entry và `ctx_title_tfidf` tách được cặp đúng/sai (gấp 3 lần về giá trị trung bình), nhưng `ctx_author_in_text` chỉ bật ở 1,2% đáp án manual, còn `temporal_feasible` chỉ loại được 0,5% ứng viên sai. Trên toàn dev có 72 đáp án bị `temporal_feasible` = 0 (có ca ngày cite 2024 nhưng ngày nộp của đáp án là 2026), nên luật này có thể loại nhầm hoặc ngày trong dữ liệu bị sai; vì thế nó được dùng như feature mềm cho mô hình, không phải bộ lọc cứng.

### 7.4. Tỉ lệ thiếu và cách điền

Thiếu dữ liệu xảy ra ở hai mức: mức entry (cả hàng NaN vì entry thiếu trường) và mức ứng viên (chỉ một số cột NaN vì reference thiếu tiêu đề, tác giả hoặc ngày). Tensor giữ NaN thô để phân tích; bước điền chỉ xảy ra khi huấn luyện. Giá trị điền theo ý nghĩa: thiếu không được giả là “rung giống” hay “chắc chắn khả thi”.

| Feature | Điền | NaN ở đáp án (manual) | NaN ở cặp sai (manual) | NaN ở đáp án (auto) | Hàng NaN hoàn toàn (entry, toàn dev) | Hàng NaN một phần (ứng viên) |
| --- | --- | --- | --- | --- | --- | --- |
| `arxiv_id_in_fields` | 0.0 | 75,3% | 75,6% | 59,7% | 59,9% | 0% |
| 4 feature tiêu đề | 0.0 | 6,4% | 6,2% | 1,2% | 1,2% | 0% |
| 2 feature tác giả | 0.0 | 0,3% | 0,2% | 0,2% | 0,2% | 0% |
| `year_diff` | 0.5 | 1,0% | 1,0% | 1,2% | 0,9% | 10,1% |
| `ctx_title_tfidf`, `ctx_author_in_text` | 0.0 | 1,3% | 1,2% | 0,8% | 0,8% | 0% |
| `temporal_feasible` | 0.5 | 0,3% | 0,2% | 0,3% | 0,0% | 10,2% |

Hai quan sát: (1) ngoài `arxiv_id_in_fields`, tỉ lệ NaN giữa đáp án và cặp sai gần bằng nhau trên manual, nên việc “thiếu” bản thân nó không phân biệt đúng/sai; (2) `year_diff` và `temporal_feasible` thiếu ở mức ứng viên (khoảng 10% hàng có ít nhất một ứng viên thiếu năm hoặc ngày), nên hai feature này điền 0.5 để không phạt cũng không thưởng ứng viên thiếu. Feature thiếu nhiều nhất trên cặp đúng là `arxiv_id_in_fields` (75%), rồi đến tiêu đề (6%). Mục 8 kiểm tra lựa chọn điền này bằng thực nghiệm.

### 7.5. Sức phân biệt của từng feature

Trên các cặp không NaN của nhóm manual (|Q| = 778; mốc ngẫu nhiên MRR@5 = 0,0810). `win_rate` là tỉ lệ ứng viên sai mà đáp án đánh bại **trong cùng một hàng** (AUC đúng theo bài toán xếp hạng); `MRR@5_alone` xếp ứng viên chỉ bằng feature đó, NaN xếp cuối, hòa điểm tính bi quan. `year_diff` đảo chiều theo định nghĩa (càng nhỏ càng tốt), nên AUC 0,138 tương đương 0,862 ở chiều đúng.

| Feature | Nhóm | AUC | Cohen d | Win rate | Win cov | MRR@5 đơn lẻ | hit@1 | NaN ở đáp án |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `author_surname_jaccard` | author | 0,967 | 8,24 | 0,973 | 0,997 | **0,912** | 0,883 | 0,3% |
| `title_lev_sim` | title | 0,927 | 6,84 | 0,961 | 0,936 | 0,867 | 0,862 | 6,4% |
| `title_char3_jaccard` | title | 0,929 | 8,18 | 0,961 | 0,936 | 0,864 | 0,862 | 6,4% |
| `title_tfidf_cos` | title | 0,945 | 8,82 | 0,961 | 0,936 | 0,863 | 0,862 | 6,4% |
| `title_containment` | title | 0,953 | 4,56 | 0,959 | 0,936 | 0,856 | 0,847 | 6,4% |
| `first_author_match` | author | 0,961 | 7,82 | 0,961 | 0,997 | 0,799 | 0,695 | 0,3% |
| `ctx_title_tfidf` | context | 0,744 | 1,35 | 0,745 | 0,987 | 0,348 | 0,247 | 1,3% |
| `arxiv_id_in_fields` | id | 1,000 | n/a | 1,000 | 0,247 | 0,247 | 0,247 | 75,3% |
| `year_diff` | year | 0,138 | −1,28 | 0,870 | 0,990 | 0,232 | 0,090 | 1,0% |
| `ctx_author_in_text` | context | 0,505 | 0,33 | 0,505 | 0,987 | 0,011 | 0,010 | 1,3% |
| `temporal_feasible` | context | 0,502 | 0,07 | 0,503 | 0,997 | 0,000 | 0,000 | 0,3% |

- `author_surname_jaccard` là feature đơn lẻ mạnh nhất (0,912), vượt Naive `title_lev_sim` (0,867). Bốn feature tiêu đề gần như bằng nhau (0,856–0,867): chuỗi biến thể trên thêm bộ đo độ giống tiêu đề không nâng đơn lẻ lên được.
- `arxiv_id_in_fields` hoàn hảo khi có (AUC 1,000, win rate 1,000) nhưng MRR đơn lẻ chỉ 0,247 vì chỉ 24,7% entry có ID.
- `year_diff` thắng ứng viên sai trong cùng hàng ở 87% cặp nhưng MRR đơn lẻ chỉ 0,232 vì nhiều ứng viên cùng năm (hòa bi quan): nó lọc ứng viên chứ không chốt đáp án.
- Trong nhóm ngữ cảnh, chỉ `ctx_title_tfidf` có sức xếp hạng đơn lẻ (AUC 0,744; MRR 0,348). `ctx_author_in_text` và `temporal_feasible` có AUC ≈ 0,5 và MRR ≈ 0: chúng không tự xếp hạng được.
- Đối chiếu nhóm auto (nhãn do luật sinh): các feature tiêu đề đạt MRR đơn lẻ 0,960–0,972, cao hơn hẳn manual (0,856–0,867), đúng như dự đo rằng nhãn auto dễ hơn thật.

### 7.6. Tương quan giữa các feature

Mục này kiểm tra xem 11 feature có đo trùng nhau không, để biết nhóm nào có thể thừa. Hệ số dùng là Spearman, tính trên một mẫu 200.000 cặp lấy từ toàn bộ tập dev (67.800 entry matched, 3.343.187 cặp), giữ nguyên mọi cặp đúng và lấy ngẫu nhiên phần còn lại là cặp sai. Hình ma trận đầy đủ nằm ở `reports/figures/m3_feat_correlation.png`.

Mẫu này có hai đặc điểm quyết định cách đọc kết quả, nên nói trước khi đọc số.

1. **Tỉ lệ dương trong mẫu là khoảng 34%** (67.800 trên 200.000), không phải 2% như dữ liệu thật. Với cách lấy mẫu này, một feature phân biệt đúng/sai tốt sẽ tương quan cao với feature khác cũng phân biệt tốt, chỉ vì cả hai đều bám theo nhãn, kể cả khi hai feature đo những thứ khác nhau.
2. **Mẫu lấy trên toàn bộ dev nên chủ yếu là entry auto** (67.022 trên 67.800 entry matched, tức khoảng 99%), trong khi các kết luận khác của báo cáo dựa trên nhóm manual. Notebook không tính riêng tương quan cho nhóm manual. Ngoài ra tensor giữ NaN thô, nên mỗi hệ số được tính trên các cặp mà cả hai feature đều có giá trị (cách tính mặc định của `DataFrame.corr` trong pandas). Riêng `arxiv_id_in_fields` bị NaN ở khoảng 60% entry (mục 4), nên các hệ số liên quan đến nó chỉ phản ánh những entry có ghi sẵn ID.

#### Kết quả

Có bốn cặp với |ρ| > 0,9:

| Feature A | Feature B | Spearman |
| --- | --- | --- |
| `arxiv_id_in_fields` | `first_author_match` | 0,948 |
| `title_char3_jaccard` | `title_containment` | 0,936 |
| `title_char3_jaccard` | `title_tfidf_cos` | 0,921 |
| `first_author_match` | `author_surname_jaccard` | 0,907 |

Mười bảy cặp còn lại nằm trong khoảng 0,7 đến 0,9. Theo từng loại cặp, các hệ số này là:

| Loại cặp | Số cặp | Khoảng Spearman | Ghi chú |
| --- | --- | --- | --- |
| tiêu đề với tiêu đề | 6 | 0,832 đến 0,936 | hai trong sáu cặp vượt 0,9 (bảng trên); thấp nhất là `title_lev_sim` với `title_tfidf_cos` (0,832) |
| tiêu đề với tác giả | 8 | 0,755 đến 0,809 | không cặp nào vượt 0,81 |
| tác giả với tác giả | 1 | 0,907 | `first_author_match` với `author_surname_jaccard` |
| `arxiv_id_in_fields` với tiêu đề | 4 | 0,745 đến 0,790 | |
| `arxiv_id_in_fields` với tác giả | 2 | 0,871 và 0,948 | cặp 0,948 là cặp cao nhất toàn bảng |

Không cặp nào chứa `year_diff`, ba feature ngữ cảnh (`ctx_title_tfidf`, `ctx_author_in_text`, `temporal_feasible`) vượt 0,7, nên các feature này không trùng thông tin với những feature còn lại.

#### Nhận xét

**Nhóm tiêu đề đo gần cùng một thứ.** Cả sáu cặp trong nhóm đều có |ρ| từ 0,83 trở lên, và `title_char3_jaccard` với hai feature kia vượt 0,9. Điều này khớp với kết quả ở mục 5, nơi bốn feature tiêu đề đạt MRR@5 đơn lẻ gần như bằng nhau (0,856 đến 0,867).

**Cặp `arxiv_id_in_fields` và `first_author_match` (0,948) chủ yếu phản ánh nhãn, không phải sự trùng nội dung.** Trong những entry có ghi ID, feature ID bằng 1 gần như chỉ ở cặp đúng (precision 100% trên manual, mục 3.1) và họ tác giả đầu trùng ở 93,4% đáp án manual so với 1,2% ứng viên sai (mục 3.3). Cả hai feature nên cùng bám theo nhãn trong mẫu có 34% cặp dương, và hệ số cao là hệ quả. Đây là cách đọc hợp lý từ các số liệu trên, notebook không kiểm tra trực tiếp.

**Hai feature tác giả (0,907) có thể trùng một phần vì cách định nghĩa.** `first_author_match` là cờ nhị phân, còn `author_surname_jaccard` thường đã cao khi họ đầu trùng. Nhưng mục 3.3 cho thấy hai feature khác nhau ở những ca tổ chức đứng đầu hoặc lỗi parse tên, nên hệ số 0,907 chưa đủ để kết luận có thể bỏ một trong hai.

#### Giới hạn và hệ quả cho ablation

Tương quan cao chỉ cho biết hai feature tăng giảm cùng nhau, không cho biết bỏ một feature có làm MRR giảm hay không. Báo cáo chưa kiểm tra điều đó: ablation ở mục 7 chỉ bỏ theo nhóm, không bỏ riêng từng feature trong một cặp trùng. Vì vậy mục này chỉ cho phép nói rằng bốn feature tiêu đề và hai feature tác giả có khả năng dư thừa một phần, chưa đủ để đề xuất bỏ feature nào.

Vì mẫu chủ yếu là entry auto và tỉ lệ dương bị đẩy lên 34%, các hệ số ở trên có thể cao hơn mức thật. Cách kiểm tra chắc chắn hơn, chưa làm trong notebook, là tính lại tương quan riêng cho 778 entry manual và trên phân phối tự nhiên (không giữ lại toàn bộ cặp đúng).

### 7.7. Ablation: đóng góp của từng nhóm

Mô hình đo là Logistic Regression (mô hình cuối của pipeline) với chính sách huấn luyện C, đo trên CV theo bài của Train-manual cộng toàn bộ Valid, tức 778 entry manual. Khoảng tin cậy là bootstrap lấy mẫu lại theo bài, vì các entry trong cùng một bài tương quan nhau. Δ là hiệu MRR@5 của cấu hình so với Full (âm nghĩa là bỏ đi thì tệ hơn), CI90 là khoảng 90% của Δ.

| Cấu hình | Số feature | MRR@5 manual | MRR@5 Valid-manual | Δ so với Full \[CI90\] |
| --- | --- | --- | --- | --- |
| Full (che feature trùng luật) | 11 | 0,9946 | 1,000 | n/a |
| Full, không che luật | 11 | 0,9953 | 1,000 | +0,0006 \[0,000; +0,0019\] |
| Full, chính sách A | 11 | 0,9937 | 1,000 | −0,0010 \[−0,0032; +0,0013\] |
| Full, chính sách D | 11 | 0,9953 | 1,000 | +0,0006 \[0,000; +0,0019\] |
| − nhóm id | 10 | 0,9934 | 1,000 | −0,0013 \[−0,0038; 0,000\] |
| **− nhóm title** | 7 | 0,9708 | 0,9787 | **−0,0238 \[−0,0480; −0,0083\]** |
| **− nhóm author** | 9 | 0,9465 | 0,9832 | **−0,0482 \[−0,0881; −0,0179\]** |
| − nhóm year | 10 | 0,9911 | 1,000 | −0,0035 \[−0,0086; +0,0004\] |
| − nhóm context | 8 | 0,9946 | 1,000 | 0,0000 \[−0,0013; +0,0013\] |
| Chỉ nhóm title | 4 | 0,8659 | 0,9832 | −0,1287 \[−0,2223; −0,0561\] |
| Naive (`title_lev_sim` đơn lẻ) | 1 | 0,8747 | 1,000 | −0,1200 \[−0,2147; −0,0460\] |

**Hai nhóm có đóng góp riêng.** Chỉ nhóm tác giả và nhóm tiêu đề có CI90 của Δ nằm hẳn dưới 0. Bỏ tác giả làm MRR giảm 0,048, gấp đôi mức giảm khi bỏ tiêu đề (0,024). Điều này khớp với mục 5, nơi `author_surname_jaccard` là feature đơn lẻ mạnh nhất.

**Tiêu đề đứng một mình không thắng được Naive.** Bốn feature tiêu đề đạt 0,8659, thấp hơn nhẹ so với Naive 0,8747, nên việc thêm ba độ đo giống tiêu đề không cải thiện gì khi tách khỏi tác giả. Khoảng cách từ 0,87 lên 0,99 đến từ việc kết hợp tiêu đề với tác giả. Mục 6 đã dự đoán điều này: bốn feature tiêu đề tương quan 0,875–0,936 nên cùng đo một thứ.

**Ba nhóm chưa chứng minh được đóng góp.** CI90 của nhóm id, year và context đều chứa 0 hoặc chạm sát 0 (năm: \[−0,009; +0,0004\]; id: cận trên đúng bằng 0). Với `context`, Δ bằng 0,0000, dù `ctx_title_tfidf` có sức xếp hạng đơn lẻ (MRR 0,348, mục 5). Một cách giải thích hợp lý là tín hiệu này đã được tiêu đề và tác giả bao phủ. Notebook không kiểm tra giả thuyết đó trực tiếp, nên báo cáo chỉ nói "chưa chứng minh được", không nói "vô ích". Nhóm id không giúp thêm cũng dễ hiểu: chỉ 24,7% entry manual có ID, và đúng ở những entry đó tiêu đề với tác giả cũng đã đủ tốt.

**Không có dấu hiệu rò rỉ nhãn.** Bỏ việc che feature trùng luật (`arxiv_id_in_fields`) chỉ đổi MRR manual +0,0006 \[0,000; +0,0019\], tức mô hình không đọc lại luật gán nhãn auto. Hai chính sách huấn luyện khác (A và D) cho chênh lệch trong khoảng sai số (−0,0010 và +0,0006), nên việc chọn chính sách C không ảnh hưởng đáng kể đến kết quả.

**Cách đọc.** MRR Valid-manual đã chạm 1,000 ở hầu hết cấu hình, và Naive cũng đạt 1,000 trên tập này. Vì vậy Valid không phân biệt được các cấu hình, và phần chênh giữa Full với Naive (+0,120) đến từ CV trên Train-manual. Ablation chỉ đo theo nhóm, không bỏ từng feature, nên đóng góp riêng của từng feature trong một nhóm (ví dụ `first_author_match` so với `author_surname_jaccard`) chưa tách được.

### 7.8. Độ nhạy giá trị điền thiếu

Câu hỏi của đề là vì sao điền 0,0 mà không phải 0,5, và ngược lại với `year_diff`, `temporal_feasible`. Mỗi lần đổi giá trị điền của đúng một feature, giữ nguyên mọi thứ khác, rồi đo lại MRR@5 manual bằng Logistic Regression (mô hình cây nhận NaN thô nên không phụ thuộc giá trị điền).

| Feature | Giá trị đã thử | Giá trị hiện tại | MRR@5 manual | MRR@5 Valid-manual |
| --- | --- | --- | --- | --- |
| `year_diff` | 0,0 / 0,5 / 1,0 | 0,5 | 0,9946 ở cả ba | 1,000 |
| `temporal_feasible` | 0,0 / 0,5 / 1,0 | 0,5 | 0,9946 ở cả ba | 1,000 |
| `title_lev_sim` | 0,0 / 0,5 | 0,0 | 0,9946 ở cả hai | 1,000 |
| `first_author_match` | 0,0 / 0,5 | 0,0 | 0,9946 ở cả hai | 1,000 |

Kết quả giống nhau đến chữ số thập phân thứ tư ở mọi giá trị, chênh lệch so với cấu hình hiện tại là +0,0000. Với dữ liệu hiện có, giá trị điền không ảnh hưởng đến MRR của Logistic Regression, nên chọn 0,0 hay 0,5 không làm kết quả tốt hay xấu đi. Vì vậy việc chọn giá trị điền theo ý nghĩa (thiếu không được giả là "giống" hay "chắc chắn khả thi", mục 4) là hợp lý, và báo cáo không cần dựa vào thực nghiệm để bảo vệ nó.

Có ba điểm cần nói thẳng. Thứ nhất, MRR đã sát 1,0 nên phép đo này không đủ nhạy để thấy chênh lệch nhỏ: một entry đổi từ hạng 1 xuống hạng 2 chỉ làm MRR giảm khoảng 0,0006. Thứ hai, ba trong bốn feature đã thử (`year_diff`, `temporal_feasible`, và phần nào hai feature tác giả/tiêu đề) có tỉ lệ thiếu rất thấp trên đáp án (0,3–1,0%, mục 4), nên khó kỳ vọng chúng tạo khác biệt. Thứ ba, `arxiv_id_in_fields` có tỉ lệ thiếu cao nhất (75%) nhưng không nằm trong các feature được thử; feature này lại bị che ở entry auto khi huấn luyện, nên kết luận về nó không suy ra được từ mục này.

### 7.9. Phân tích lỗi

Mô hình Full được huấn luyện trên Train rồi xếp hạng 290 entry matched của Valid. **Không có entry nào có đáp án đúng ngoài hạng 1** (0/290). Bảng loại lỗi do notebook sinh ra rỗng, nên báo cáo không có ca lỗi cụ thể nào để phân loại, và không thể rút ra feature mới từ chính các ca sai như đề gợi ý.

Phần lỗi còn lại nằm ở CV trên Train-manual. MRR manual toàn tập là 0,9946, tức mất 0,0054 × 778 ≈ 4,2 đơn vị nghịch đảo hạng. Một entry xếp đáp án ở hạng 2 đã mất 0,5 đơn vị, nên tổng cộng có tối đa khoảng 8 entry (khoảng 1%) bị xếp sai hạng 1 (con số này suy ra từ MRR, notebook không in ra). Ô phân tích lỗi hiện chỉ chạy trên Valid nên chưa thấy các ca này; chạy lại trên dự đoán out-of-fold của CV sẽ cho khoảng 8 ca thật để phân loại.

Trong lúc chờ có các ca đó, những nguồn lỗi tiềm năng chỉ có thể suy ra từ mục 3, và là giả thuyết cần kiểm chứng: 6,4% entry manual không có tiêu đề; 23,8% entry có ít nhất một ứng viên sai cùng họ tác giả đầu; và 8,4% đáp án có `title_lev_sim` < 0,8 mà chỉ 12,3% trong số đó được feature khác cứu. Notebook không đo xem lỗi thực tế thuộc dạng nào trong các dạng này.

### 7.10. Hạn chế và hướng bổ sung

#### Hạn chế

- **Cỡ mẫu nhỏ.** Kết luận chính dựa trên 778 entry manual của 30 bài, nên CI rộng (nhóm author: \[−0,088; −0,018\]). Ablation chỉ đo theo nhóm, và các kết luận "chưa chứng minh được" của id, year, context là giới hạn của dữ liệu, không phải bằng chứng các feature này vô dụng.
- **Valid đã bão hòa.** MRR@5 trên Valid-manual bằng 1,0 ở hầu hết cấu hình, kể cả Naive, nên Valid không phân biệt được các mô hình và không có ca lỗi để phân tích. Điểm này cũng có nghĩa 0,9946 trên CV chưa chắc giữ được ở Test.
- **Nhãn auto dễ hơn nhãn thật.** Nhãn auto do luật (ID, tiêu đề) sinh ra nên dễ với feature tiêu đề và ID; vì vậy mọi kết luận chính dựa trên nhóm manual. Ở chính sách C, feature trùng luật ID được che khi huấn luyện, nhưng feature tiêu đề trùng luật tiêu đề thì không (`mask_title_rules=False`), nên phép kiểm tra rò rỉ ở mục 7 chỉ phủ phần ID.
- **Tương quan bị thổi phồng.** Mẫu tính Spearman giữ mọi cặp đúng nên tỉ lệ dương khoảng 34% thay vì 2% (mục 6), làm hệ số cao hơn thực tế.
- **Phép đo độ nhạy yếu.** Mục 8 chỉ chạy với Logistic Regression và ở mức MRR gần trần, nên không phân biệt được các giá trị điền chênh nhỏ.
- **Feature ngữ cảnh phụ thuộc cây M2.** `ctx_author_in_text` chỉ bật ở 1,2% đáp án manual, và 72 đáp án trên toàn dev bị `temporal_feasible` = 0 (có ca ngày cite 2024 nhưng ngày nộp đáp án là 2026), nên có thể dữ liệu ngày bị sai.

#### Hướng bổ sung

Hai việc nên làm dựa trên bằng chứng ở mục 3 (chưa dựa trên ca lỗi quan sát được, vì chưa có):

1. **Làm sạch tiêu đề.** Bỏ mã LaTeX/MathML và xử lý tiêu đề có tiền tố hoặc phụ đề, như "OSSOS. XI. …" so với "OSSOS" hoặc "Euclid preparation. III…". Các ca này có Levenshtein thấp (0,08–0,18) nhưng containment ≥ 0,98 (mục 3.2).
2. **Chuẩn hóa tên tác giả.** Xử lý reference mở đầu bằng tên tổ chức (như "OpenAI") hoặc tác giả khác, và lỗi parse hậu tố như "Jr" — hai nguồn khiến `first_author_match` = 0 trên đáp án đúng (mục 3.3).

Sau khi chạy lại phân tích lỗi trên các ca CV, hai hướng này nên được xác nhận hoặc thay thế bằng loại lỗi thực sự gặp. Nếu dùng embedding hoặc LLM làm feature mới, cần ghi rõ trên poster rằng đề chấm theo thang riêng.

---

## 8. Kết quả thu được (Outcomes)

* **Milestone 1:** Corpus thô của toàn bộ bài báo trong các dải ID được giao, tổ chức theo từng bài: mã nguồn `.tex`/`.bib` của mọi phiên bản (phiên bản chỉ có PDF được ghi nhận là rỗng), metadata bài báo và toàn bộ danh sách tài liệu tham khảo từ Semantic Scholar. Kèm theo là các file thống kê hiệu năng (thời gian, RAM, dung lượng đĩa) phục vụ báo cáo Chương 1.
* **Milestone 2:** Với mỗi bài, một cây phân cấp đã chuẩn hóa và khử trùng lặp giữa các phiên bản (`hierarchy.json`) cùng một tập BibTeX hợp nhất (`refs.bib`) với các lệnh `\cite{}` đã đồng bộ khóa. Đây là đầu vào trực tiếp của M3 và nguồn của các bảng `elements`, `hierarchy`, `bibtex`.
* **Milestone 3:**
  * Tập nhãn gồm nhóm bài gán thủ công (mỗi thành viên ít nhất 5 bài, mỗi bài ít nhất 20 entry khớp) và nhóm bài gán tự động bằng chuỗi luật đã kiểm định trên nhãn thủ công.
  * Một pipeline chạy bằng một lệnh, đi qua đầy đủ các bước nạp dữ liệu, chia tập, làm sạch, trích xuất đặc trưng, huấn luyện lưới mô hình × chính sách nhãn, chọn mô hình, đánh giá và xuất kết quả.
  * Mô hình cuối được chọn bằng quy trình không dùng Test và được đối chiếu với Naive baseline; kết quả MRR@5 và hit@1 được báo cáo theo từng nhóm entry.
  * Bảng `predictions` chứa top-5 ứng viên cho mọi entry của các bài Train/Valid/Test, cùng các bảng phân tích đi kèm: độ quan trọng đặc trưng, kết quả theo từng bài và danh sách lỗi xếp hạng.
* **Tổng kết:** Dataset 6 bảng Parquet phẳng, chia shard, công bố trên Hugging Face, và poster A2 tổng hợp đặc trưng, mô hình và kết quả của nhóm.

---

## 9. Đặc tả dữ liệu đầu ra (Output Data Schema)

Dataset trên Hugging Face gồm 6 bảng Parquet chia shard, mọi cột ở dạng phẳng (kiểu nguyên thủy hoặc danh sách chuỗi), được khai báo trong dataset card bằng các mục cấu hình YAML trỏ tới `data/<table>/*.parquet`. Schema được định nghĩa một lần trong `src/schemas.py` (Pydantic để kiểm tra dữ liệu, PyArrow để ghi Parquet).

| Bảng | Một dòng là | Các cột |
| :--- | :--- | :--- |
| `papers` | Một bài báo | `arxiv_id`, `title`, `authors` (list), `submission_date`, `revised_dates` (list), `venue` |
| `references` | Một reference có arXiv ID của một bài | `arxiv_id`, `ref_arxiv_id`, `ref_title`, `ref_authors` (list), `ref_submission_date`, `ref_s2_id` |
| `elements` | Một element riêng biệt sau khử trùng lặp | `element_id` (ví dụ `2410-13025#s12`), `arxiv_id`, `kind`, `content` |
| `hierarchy` | Một cạnh element–cha trong một phiên bản | `arxiv_id`, `version`, `element_id`, `parent_id` |
| `bibtex` | Một entry BibTeX đã hợp nhất | `arxiv_id`, `citation_key`, `entry_type`, `title`, `authors` (list), `year`, `doi`, `journal`, `url` |
| `predictions` | Một entry BibTeX của bài Train/Valid/Test | `arxiv_id`, `partition`, `citation_key`, `groundtruth_arxiv_id`, `cand_1` … `cand_5` |

Ràng buộc của bảng `predictions`: `partition` thuộc {`train`, `valid`, `test`}; các ứng viên liền mạch từ `cand_1` (không có ô trống xen giữa) và không trùng nhau.

---

## 10. Hướng dẫn cài đặt & Thực thi (Installation & Usage)

### 10.1. Cài đặt môi trường

Yêu cầu hệ thống: Python `3.11+` (mã nguồn dùng `enum.StrEnum` và `typing.Self`).

```bash
# 1. Clone repository
git clone https://github.com/tkiet06-us/Intro2DS---ArXiv-Project.git
cd Intro2DS---ArXiv-Project

# 2a. Môi trường ảo với venv
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2b. Hoặc với conda
conda create -n arxiv-ds python=3.11 -y
conda activate arxiv-ds

# 3. Cài đặt thư viện
pip install -r src/requirements.txt
```

Các thư viện chính: `arxiv`, `requests`, `feedparser`, `sickle` (thu thập); `pandas`, `numpy`, `pyarrow`, `pydantic` (dữ liệu); `bibtexparser` (BibTeX); `scikit-learn`, `lightgbm`, `rapidfuzz` (học máy); `psutil` (đo hiệu năng); `openpyxl` (phiếu gán nhãn); `huggingface_hub` (xuất dữ liệu).

### 10.2. Biến môi trường

```bash
cp .env.example .env
```

| Biến | Mô tả |
| :--- | :--- |
| `S2_API_KEY` | Khóa Semantic Scholar API |
| `ARXIV_USER_AGENT` | Chuỗi định danh gửi kèm request tới arXiv, có email liên hệ |
| `HF_TOKEN` | Token Hugging Face có quyền ghi, dùng khi tải dataset lên |

### 10.3. Tệp cấu hình

Các tham số không bí mật nằm trong `configs/config.yaml`:

| Mục | Tham số chính |
| :--- | :--- |
| `crawler` | `delay_seconds`, `max_retries`, `timeout_read`, `extract_workers`, `max_spool_gb` |
| `s2_api` | `delay_seconds`, `max_retries` |
| `paths` | `data/raw`, `data/processed`, `data/labels`, `data/sources`, `reports` |
| `m2` | `n_workers`, `paper_timeout_s`, `max_tex_bytes`, `max_tex_bytes_skip`, `max_include_depth` |
| `m3_labeling.members` | Dải ID của từng thành viên, dùng khi chọn bài gán nhãn và chia tập |
| `ml` | `top_k`, `seed` |

### 10.4. Hướng dẫn chạy từng giai đoạn

Mọi lệnh chạy từ thư mục gốc của repository, sau khi kích hoạt môi trường ảo.

**Milestone 1 — Thu thập dữ liệu** (ví dụ với một dải ID):

```bash
python -m src.main --stage m1 --id_start 2410.13025 --id_end 2410.18024 \
    --name kiet --kaggle_json data/kaggle.json
```

**Milestone 2 — Phân tích cấu trúc & chuẩn hóa:**

```bash
python -m src.main --stage m2 --id_start 2410.13025 --id_end 2410.18024 --name kiet --workers 4
```

| Tham số | Ý nghĩa |
| :--- | :--- |
| `--stage` | `m1`, `m2` hoặc `all` (`all` chỉ chạy thử trên vài bài đầu) |
| `--id_start`, `--id_end` | Dải arXiv ID cần xử lý (tính cả hai đầu) |
| `--name` | Tên bộ dữ liệu, dùng để đặt tên file thống kê `reports/summary_stats_<name>.json` |
| `--limit` | Chỉ xử lý N bài đầu |
| `--no_resume` | Bỏ qua checkpoint, chạy lại từ đầu |
| `--workers` | Số tiến trình song song của M2 |

Cả hai stage ghi checkpoint sau mỗi bài; chạy lại đúng lệnh cũ sẽ tiếp tục từ bài đang dở.

**Milestone 3 — Gán nhãn:**

```bash
# Gán nhãn thủ công: chọn bài, tạo phiếu Excel, nhập phiếu đã điền thành file nhãn JSON
python -m src.m3_matching.labeling.manual_label select --per-member 5
python -m src.m3_matching.labeling.manual_label export
python -m src.m3_matching.labeling.manual_label import

# Gán nhãn tự động: chọn 10% bài ngoài nhóm thủ công, áp dụng chuỗi luật
python -m src.m3_matching.labeling.manual_label auto-pool --fraction 0.10
python -m src.m3_matching.labeling.auto_label label --ids-file data/labels/auto_ids.txt
```

**Milestone 3 — Huấn luyện, chọn mô hình, đánh giá và xuất `predictions`:**

```bash
python -m src.m3_matching.pipeline.run_m3 \
    --raw-dir data/processed --labels data/labels --out-dir outputs/m3 --workers 2
```

| Tham số | Ý nghĩa |
| :--- | :--- |
| `--models` | Danh sách mô hình cần thử (các mô hình ở mục 5.3.7; baseline luôn chạy) |
| `--auto-share` | ρ của chính sách B |
| `--trees` | Số cây LightGBM |
| `--cv-folds` | Số fold GroupKFold trên Train-thủ công (`0` = chỉ dùng Valid) |
| `--n-boot` | Số lần bootstrap theo bài |
| `--seed` | Seed cho chia tập, CV, bootstrap và mô hình |
| `--require-beat` | Dừng nếu không mô hình nào thắng Naive baseline |

Đầu ra chính trong `--out-dir`: `predictions.parquet`, `metrics.json`, `results.csv`, `selection.csv`, `feature_stats.csv`, `feature_importance.csv`, `errors.csv`, `split.json` và `run.log`. Quy trình tương đương có thể chạy từng bước trên Google Colab bằng `src/m3_matching/notebooks/pipeline_matching.ipynb`.

### 10.5. Kiểm thử

```bash
python tests/make_mock.py      # sinh dữ liệu giả vào tests/mock_data/
pytest -q                      # chạy toàn bộ unit test M1, M2, M3
```

---

## 11. Tài liệu tham khảo & Quy định trích dẫn (References & Citations)

> Nhóm cam kết tuân thủ quy định trung thực học thuật của môn học. Mọi thư viện, công cụ và tài liệu tham khảo bên ngoài đều được liệt kê đầy đủ dưới đây.

1. **Nguồn dữ liệu & API:**
   * Đặc tả đồ án môn Nhập môn Khoa học Dữ liệu — <https://hcmus-cs-ta.github.io/lab-book/intro-ds/statement/>
   * arXiv API User Manual — <https://info.arxiv.org/help/api/user-manual.html>
   * arXiv Bulk Data Access — <https://info.arxiv.org/help/bulk_data.html>
   * Cornell University, *arXiv Dataset* (Kaggle) — <https://www.kaggle.com/datasets/Cornell-University/arxiv>
   * Semantic Scholar Academic Graph API — <https://api.semanticscholar.org/api-docs/>
2. **Thư viện phân tích LaTeX & xử lý văn bản:**
   * bibtexparser — <https://github.com/sciunto-org/python-bibtexparser>
   * RapidFuzz — <https://github.com/rapidfuzz/RapidFuzz>
   * Python `re` (regular expressions) — <https://docs.python.org/3/library/re.html>
3. **Thư viện học máy & dữ liệu:**
   * scikit-learn — Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830. <https://scikit-learn.org>
   * LightGBM — Ke, G. et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *NeurIPS 2017*. <https://github.com/microsoft/LightGBM>
   * pandas — <https://pandas.pydata.org>; Apache Arrow / PyArrow — <https://arrow.apache.org>
   * Pydantic — <https://docs.pydantic.dev>
   * Hugging Face Datasets — <https://huggingface.co/docs/datasets/>
   * Jupyter Book — <https://jupyterbook.org>
4. **Bài báo & tài liệu kỹ thuật tham khảo:**
   * Levenshtein, V. I. (1966). Binary codes capable of correcting deletions, insertions and reversals. *Soviet Physics Doklady*, 10(8), 707–710.
   * Jaccard, P. (1912). The distribution of the flora in the alpine zone. *New Phytologist*, 11(2), 37–50.
   * Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management*, 24(5), 513–523.
   * Burges, C. J. C. (2010). From RankNet to LambdaRank to LambdaMART: An Overview. *Microsoft Research Technical Report MSR-TR-2010-82*.
   * McFadden, D. (1974). Conditional logit analysis of qualitative choice behavior. In P. Zarembka (Ed.), *Frontiers in Econometrics*, 105–142.
   * Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *SIGIR 2009*, 758–759.
   * Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
   * Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
   * Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.), mục 7.10 (quy tắc một sai số chuẩn). Springer.
   * Voorhees, E. M. (1999). The TREC-8 Question Answering Track Report. *TREC-8* (độ đo Mean Reciprocal Rank).



   