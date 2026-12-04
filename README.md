# arXiv Pipeline: Crawl – Parse – Match — arXiv Project (Introduction to Data Science)

> **Tóm tắt:** Dự án xây dựng một luồng xử lý dữ liệu hoàn chỉnh trên tập bài báo arXiv. Hệ thống thu thập mã nguồn LaTeX của mọi phiên bản cùng metadata bài báo và metadata tài liệu tham khảo, sau đó phân tích mã nguồn thành cây phân cấp đã chuẩn hóa và hợp nhất BibTeX giữa các phiên bản. Cuối cùng, một pipeline học máy xếp hạng các tài liệu tham khảo ứng viên cho từng mục BibTeX và được đánh giá bằng độ đo MRR@5.

---

## Mục lục

1. [Giới thiệu tổng quan đồ án (Project Overview)](#1-giới-thiệu-tổng-quan-đồ-án-project-overview)
2. [Thông tin nhóm & Phân công công việc (Team & Contributions)](#2-thông-tin-nhóm--phân-công-công-việc-team--contributions)
3. [Tài nguyên & Liên kết nộp bài (Project Artifacts & Links)](#3-tài-nguyên--liên-kết-nộp-bài-project-artifacts--links)
4. [Cấu trúc thư mục mã nguồn (Repository Structure)](#4-cấu-trúc-thư-mục-mã-nguồn-repository-structure)
5. [Ý tưởng & Phương pháp tiếp cận từng Milestone (Methodology & Ideas per Milestone)](#5-ý-tưởng--phương-pháp-tiếp-cận-từng-milestone-methodology--ideas-per-milestone)
   - [5.1. Milestone 1 — Data Crawling](#5.1-milestone-1--data-crawling)
   - [5.2. Milestone 2 — Hierarchical Parsing & Standardization](#5.2-milestone-2--hierarchical-parsing--standardization)
   - [5.3. Milestone 3 — Reference Matching Pipeline](#5.3-milestone-3--reference-matching-pipeline)
6. [Đặc tả nhãn & đặc trưng (Label & Feature Specification)](#6-đặc-tả-nhãn--đặc-trưng-label--feature-specification)
   - [6.1. Định dạng nhãn](#6.1-định-dạng-nhãn)
   - [6.2. Danh mục đặc trưng và cơ sở lựa chọn](#6.2-danh-mục-đặc-trưng-và-cơ-sở-lựa-chọn)
7. [Kết quả thu được (Outcomes)](#7-kết-quả-thu-được-outcomes)
8. [Đặc tả dữ liệu đầu ra (Output Data Schema)](#8-đặc-tả-dữ-liệu-đầu-ra-output-data-schema)
9. [Hướng dẫn cài đặt & Thực thi (Installation & Usage)](#9-hướng-dẫn-cài-đặt--thực-thi-installation--usage)
   - [9.1. Cài đặt môi trường](#9.1-cài-đặt-môi-trường)
   - [9.2. Biến môi trường](#9.2-biến-môi-trường)
   - [9.3. Tệp cấu hình](#9.3-tệp-cấu-hình)
   - [9.4. Hướng dẫn chạy từng giai đoạn](#9.4-hướng-dẫn-chạy-từng-giai-đoạn)
   - [9.5. Kiểm thử](#9.5-kiểm-thử)
10. [Tài liệu tham khảo & Quy định trích dẫn (References & Citations)](#10-tài-liệu-tham-khảo--quy-định-trích-dẫn-references--citations)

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

11 đặc trưng được tính cho mỗi cặp (entry, ứng viên), chia thành 5 nhóm. Định nghĩa đầy đủ và lý do lựa chọn nằm ở [mục 6.2](#6.2-danh-mục-đặc-trưng-và-cơ-sở-lựa-chọn).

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

## 6. Đặc tả nhãn & đặc trưng (Label & Feature Specification)

### 6.1. Định dạng nhãn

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

### 6.2. Danh mục đặc trưng và cơ sở lựa chọn

| Nhóm | Đặc trưng | Định nghĩa | Lý do lựa chọn |
| :--- | :--- | :--- | :--- |
| Định danh | `arxiv_id_in_fields` | arXiv ID của ứng viên xuất hiện trong `url`/`journal`/`doi`/chuỗi thô của entry (1 = trùng, 0 = entry có ID nhưng khác, NaN = entry không ghi ID) | Khi entry ghi sẵn arXiv ID, đây gần như là bằng chứng chắc chắn; tuy nhiên chỉ một phần entry có thông tin này, nên cần các đặc trưng khác cho phần còn lại. |
| Tiêu đề | `title_lev_sim` | Levenshtein chuẩn hóa trên tiêu đề đã làm sạch | Tiêu đề là trường đặc trưng nhất của một công trình; đặc trưng này đồng thời là Naive baseline. |
| Tiêu đề | `title_char3_jaccard` | Jaccard trên tập trigram ký tự | Chịu được lỗi chính tả và mã LaTeX còn sót trong tiêu đề, những trường hợp làm Levenshtein giảm mạnh. |
| Tiêu đề | `title_containment` | Partial ratio giữa hai tiêu đề | Bắt được trường hợp tiêu đề trong BibTeX bị rút gọn hoặc thiếu phụ đề so với tiêu đề đầy đủ. |
| Tiêu đề | `title_tfidf_cos` | Cosine TF-IDF, idf học trên tập ứng viên của chính bài | Giảm trọng số các từ chung của lĩnh vực, tăng trọng số từ hiếm mang tính phân biệt. |
| Tác giả | `first_author_match` | Trùng họ tác giả đầu | Tín hiệu mạnh để loại ứng viên sai; chưa đủ để chốt đáp án vì nhiều ứng viên có thể trùng họ. |
| Tác giả | `author_surname_jaccard` | Jaccard trên tập họ tác giả | BibTeX thường viết tắt tên còn Semantic Scholar ghi tên đầy đủ, nên so theo họ ổn định hơn so cả chuỗi tên. |
| Thời gian | `year_diff` | Chênh lệch năm tuyệt đối, chuẩn hóa về [0, 1] | Năm trong BibTeX thường là năm xuất bản còn Semantic Scholar cho năm nộp arXiv; chênh lệch nhỏ là bình thường nên đặc trưng được dùng như tín hiệu mềm. |
| Ngữ cảnh M2 | `ctx_title_tfidf` | Cosine TF-IDF giữa các câu chứa `\cite{key}` và tiêu đề ứng viên | Câu trích dẫn thường nhắc tới chủ đề hoặc tên phương pháp của công trình được trích. |
| Ngữ cảnh M2 | `ctx_author_in_text` | Họ tác giả đầu của ứng viên xuất hiện trong câu trích dẫn | Bắt kiểu trích dẫn "Vaswani et al. [12]"; tín hiệu hiếm nhưng ít khi sai. |
| Ngữ cảnh M2 | `temporal_feasible` | 1 nếu ứng viên được nộp không muộn hơn ngày phiên bản đầu tiên trích dẫn entry | Loại các ứng viên không thể được trích dẫn vì xuất hiện sau thời điểm trích dẫn. |

Phân bố của từng đặc trưng trên cặp đúng và cặp sai, tỉ lệ thiếu, tương quan giữa các đặc trưng và ablation theo nhóm được trình bày trong `src/m3_matching/notebooks/feature_analysis.ipynb`. Một số cặp đặc trưng tiêu đề và tác giả tương quan cao nhưng vẫn được giữ, vì chúng khác nhau chính ở các trường hợp khó như tiêu đề rút gọn hay tác giả đổi thứ tự.

---

## 7. Kết quả thu được (Outcomes)

* **Milestone 1:** Corpus thô của toàn bộ bài báo trong các dải ID được giao, tổ chức theo từng bài: mã nguồn `.tex`/`.bib` của mọi phiên bản (phiên bản chỉ có PDF được ghi nhận là rỗng), metadata bài báo và toàn bộ danh sách tài liệu tham khảo từ Semantic Scholar. Kèm theo là các file thống kê hiệu năng (thời gian, RAM, dung lượng đĩa) phục vụ báo cáo Chương 1.
* **Milestone 2:** Với mỗi bài, một cây phân cấp đã chuẩn hóa và khử trùng lặp giữa các phiên bản (`hierarchy.json`) cùng một tập BibTeX hợp nhất (`refs.bib`) với các lệnh `\cite{}` đã đồng bộ khóa. Đây là đầu vào trực tiếp của M3 và nguồn của các bảng `elements`, `hierarchy`, `bibtex`.
* **Milestone 3:**
  * Tập nhãn gồm nhóm bài gán thủ công (mỗi thành viên ít nhất 5 bài, mỗi bài ít nhất 20 entry khớp) và nhóm bài gán tự động bằng chuỗi luật đã kiểm định trên nhãn thủ công.
  * Một pipeline chạy bằng một lệnh, đi qua đầy đủ các bước nạp dữ liệu, chia tập, làm sạch, trích xuất đặc trưng, huấn luyện lưới mô hình × chính sách nhãn, chọn mô hình, đánh giá và xuất kết quả.
  * Mô hình cuối được chọn bằng quy trình không dùng Test và được đối chiếu với Naive baseline; kết quả MRR@5 và hit@1 được báo cáo theo từng nhóm entry.
  * Bảng `predictions` chứa top-5 ứng viên cho mọi entry của các bài Train/Valid/Test, cùng các bảng phân tích đi kèm: độ quan trọng đặc trưng, kết quả theo từng bài và danh sách lỗi xếp hạng.
* **Tổng kết:** Dataset 6 bảng Parquet phẳng, chia shard, công bố trên Hugging Face, và poster A2 tổng hợp đặc trưng, mô hình và kết quả của nhóm.

---

## 8. Đặc tả dữ liệu đầu ra (Output Data Schema)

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

## 9. Hướng dẫn cài đặt & Thực thi (Installation & Usage)

### 9.1. Cài đặt môi trường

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

### 9.2. Biến môi trường

```bash
cp .env.example .env
```

| Biến | Mô tả |
| :--- | :--- |
| `S2_API_KEY` | Khóa Semantic Scholar API |
| `ARXIV_USER_AGENT` | Chuỗi định danh gửi kèm request tới arXiv, có email liên hệ |
| `HF_TOKEN` | Token Hugging Face có quyền ghi, dùng khi tải dataset lên |

### 9.3. Tệp cấu hình

Các tham số không bí mật nằm trong `configs/config.yaml`:

| Mục | Tham số chính |
| :--- | :--- |
| `crawler` | `delay_seconds`, `max_retries`, `timeout_read`, `extract_workers`, `max_spool_gb` |
| `s2_api` | `delay_seconds`, `max_retries` |
| `paths` | `data/raw`, `data/processed`, `data/labels`, `data/sources`, `reports` |
| `m2` | `n_workers`, `paper_timeout_s`, `max_tex_bytes`, `max_tex_bytes_skip`, `max_include_depth` |
| `m3_labeling.members` | Dải ID của từng thành viên, dùng khi chọn bài gán nhãn và chia tập |
| `ml` | `top_k`, `seed` |

### 9.4. Hướng dẫn chạy từng giai đoạn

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

### 9.5. Kiểm thử

```bash
python tests/make_mock.py      # sinh dữ liệu giả vào tests/mock_data/
pytest -q                      # chạy toàn bộ unit test M1, M2, M3
```

---

## 10. Tài liệu tham khảo & Quy định trích dẫn (References & Citations)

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