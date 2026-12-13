# Đề tài 3: Lập lộ trình xe quét rác đường phố đi qua mọi đoạn đường đúng một lần

> **Học phần:** Cấu trúc rời rạc (CTRR) — Trường Đại học Giao thông Vận tải TP.HCM (UTH)  
> **Chủ đề:** Chương 6 (Chu trình / Đường đi Euler & Thuật toán Hierholzer) kết hợp Chương 8 (Đường đi ngắn nhất Dijkstra / Floyd-Warshall & Bài toán Người đưa thư Trung Hoa — Chinese Postman Problem)  
> **Chuẩn đầu ra:** CLO1, CLO2, CLO3 — Rubric A5.4

**Link chạy trực tiếp trên web (GitHub Pages):** [Mở giao diện mô phỏng (web_demo.html)](https://nt0529221-maker.github.io/De03_Euler_StreetSweeper/web_demo.html)

---

## 1. Cấu trúc thư mục dự án

```text
De03_Euler_StreetSweeper/
├── main.py                      # CLI: --all, --benchmark, --interactive, --sync-web, --algo, --closed
├── index.html                   # Tự động chuyển hướng sang web_demo.html khi mở link GitHub Pages
├── web_demo.html                # Giao diện trực quan chạy ĐỘC LẬP trên trình duyệt (hỗ trợ Bitmask DP, xuất CSV)
├── README.md                    # Hướng dẫn cài đặt và vận hành
├── requirements.txt             # Thư viện tùy chọn (đối chiếu NetworkX & Edmonds' Blossom O(k^3) khi k > 20)
├── src/
│   ├── __init__.py              # Xuất gọn các API công khai của gói src
│   ├── models.py                # Node, RoadEdge (edge_id, is_duplicated), MultiGraph (BFS O(|V|+|E|))
│   ├── datasets.py              # 2 ví dụ đề bài (A–D, Infographic A–F) + Kịch bản 1 (Euler) + Kịch bản 2 (6 lẻ)
│   ├── euler.py                 # Kiểm tra liên thông BFS, phân loại Euler, Hierholzer O(|V|+|E|) + vết delta O(|E|)
│   ├── chinese_postman.py       # Dijkstra (Min-Heap), Floyd-Warshall, liệt kê 3/15 ghép cặp, Bitmask DP O(k·2^k), Blossom O(k^3)
│   └── benchmark.py             # Đối chứng duyệt đơn giản vs Hierholzer & đo hiệu năng (Hierholzer, Dijkstra vs FW, Vét cạn vs DP)
├── tests/
│   └── test_all.py              # 19 Unit Tests tự động (ví dụ đề, Hierholzer delta replay, CPP, Bitmask DP, Blossom, đồng bộ web)
├── data/                        # Dữ liệu xuất CSV (UTF-8-SIG) & JSON cho 4 bộ dữ liệu
└── output/                      # Bảng ghép cặp CSV, tổng hợp kết quả JSON & kết quả benchmark JSON
```

---

## 2. Yêu cầu môi trường & Cài đặt

- **Python 3.10+**: toàn bộ mã nguồn lõi (`main.py`, `src/*`, `tests/test_all.py`) chạy trực tiếp bằng **thư viện chuẩn Python**, không cần cài gói ngoài.
- Nếu muốn bật thêm bước đối chiếu chéo với `NetworkX` trong `tests/test_all.py`:

```bash
pip install -r requirements.txt
```

---

## 3. Hướng dẫn chạy chương trình

Di chuyển vào thư mục `De03_Euler_StreetSweeper` và chạy các lệnh sau:

### 3.1. Chạy bộ kiểm thử tự động (19 Unit Tests)
```bash
python tests/test_all.py
```

### 3.2. Chạy kiểm chứng toàn bộ 4 bộ dữ liệu, đối chứng duyệt đơn giản & xuất CSV/JSON
```bash
python main.py --all
python main.py --sync-web   # Đồng bộ lại dữ liệu DATASETS từ src/datasets.py sang web_demo.html
```

### 3.3. Chạy đối chứng với Floyd-Warshall hoặc chế độ bắt buộc khép kín chu trình (`--closed`)
```bash
python main.py --all --algo floyd_warshall
python main.py --all --closed
```

### 3.4. Chạy bộ đo hiệu năng thực nghiệm & đối chứng Rubric A5.4
```bash
python main.py --benchmark
```

### 3.5. Chế độ tương tác dòng lệnh (chọn kịch bản, đỉnh xuất phát, xem vết chạy Hierholzer)
```bash
python main.py --interactive
```

### 3.6. Mở giao diện trực quan trên trình duyệt (không cần máy chủ)
Mở trực tiếp tệp **`web_demo.html`** bằng Chrome, Edge hoặc Firefox để:
- Chuyển đổi trực tiếp giữa 2 ví dụ đề bài và 2 kịch bản 20 đỉnh (Bắc Bình Thạnh – UTH).
- Quan sát mô phỏng **Hộp trắng (White-box)** từng bước chạy thuật toán Hierholzer (Stack, Circuit, điểm ghép chu trình con) kèm chuyển động xe quét rác trên bản đồ.
- Thử bật tùy chọn **Bắt buộc quay về điểm xuất phát (CPP khép kín)** với đồ thị 2 đỉnh lẻ (Ví dụ 1).
- Xem bảng so sánh đầy đủ **3 cách (Infographic)** và **15 cách ghép cặp (Kịch bản 2)**, nhấp từng dòng để đối chiếu trực tiếp cạnh nhân đôi trên bản đồ.
- Xuất trực tiếp bảng lộ trình sang tệp **CSV (UTF-8-SIG cho Excel)** hoàn toàn offline bằng nút **`Tải lộ trình (.csv)`**.
- Xem **Tổng quan thuật toán & Đối chứng hiệu năng** trực tiếp trên đồ thị đang chọn (so sánh duyệt đơn giản vs Hierholzer, chiến lược ghép cặp tối ưu vs tham lam, và bảng độ phức tạp).

---

## 4. Tóm tắt kết quả thực nghiệm chính

| Bộ dữ liệu | Quy mô (`\|V\|`, `\|E\|`) | Số đỉnh lẻ | Phân loại Euler | Số cách ghép cặp | Quãng đường gốc (Lý tưởng) | Quãng đường đi lặp | Tổng thực tế | % đi lặp lại |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ví dụ 1** (Trích đoạn bảng đề) | 4 đỉnh, 4 cạnh | 2 (`B, D`) | Đường đi Euler | 0 | 4 đoạn | 0 đoạn | 4 đoạn | **0,00%** |
| **Ví dụ 2** (Infographic trang 9) | 6 đỉnh, 9 cạnh | 4 (`A, B, C, E`) | Không thỏa (CPP) | **3 cách** | 9 đoạn | 2 đoạn | 11 đoạn | **22,22%** |
| **Kịch bản 1** (Bắc Bình Thạnh chuẩn) | **20 đỉnh, 30 cạnh** | **0** | **Chu trình Euler** | 0 | **12.360 m** | **0 m** | **12.360 m** | **0,00%** |
| **Kịch bản 2** (Bắc Bình Thạnh thực tế) | **20 đỉnh, 29 cạnh** | **6** (`N06,N07,N08,N09,N12,N14`) | Không thỏa (CPP) | **15 cách** | **12.040 m** | **1.320 m** (4 đoạn) | **13.360 m** | **10,96%** |

> **Điểm nhấn Rubric A5.4:**
> - **Hierholzer vs Duyệt đơn giản (Câu hỏi vấn đáp 2):** Trên Kịch bản 1 (`N01`), thuật toán duyệt tham lam đơn giản bị kẹt ngay sau **4/30 đoạn (13,3%)** (bỏ sót 26 đoạn), còn Hierholzer ghép 3 chu trình con đi trọn **30/30 đoạn (100%)**.
> - **Ghép cặp MWPM vs Tham lam (Câu hỏi vấn đáp 3):** Trên Kịch bản 2, phương án tối ưu duy nhất (`#1/15`: `(N06,N07) + (N08,N09) + (N12,N14)`) chỉ lặp **1.320 m**, thấp hơn phương án **Tham lam** (`#4/15`: `1.580 m`, tiết kiệm **260 m**) và giảm hơn **50%** so với phương án ghép tùy ý tệ nhất (`#12–15/15`: `2.690 m`, `22,34%`).
