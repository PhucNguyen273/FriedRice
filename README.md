# Castle5000 Retrieval

Hệ thống tìm kiếm ảnh từ văn bản (Text-to-Image Retrieval) hỗ trợ **Tiếng Việt & Tiếng Anh**, phục vụ khoảng 40 người dùng đồng thời và nộp kết quả trực tiếp lên hệ thống chấm điểm [DRES](https://github.com/dres-dev/DRES) cho cả hai dạng bài **KIS** (Known-Item Search) và **QA** (Question & Answer).

## Thành viên nhóm

| STT | Họ và tên | MSSV | Vai trò / Phụ trách |
| :-: | :--- | :--- | :--- |
| 1 | `<Điền họ tên thành viên 1>` | `<MSSV>` | Backend, DRES Gateway, Search Engine |
| 2 | `<Điền họ tên thành viên 2>` | `<MSSV>` | Frontend UI, Đóng gói & Kiểm thử |
| 3 | `<Điền họ tên thành viên 3>` | `<MSSV>` | Index Pipeline, Metadata (YOLO/BLIP) |

## Mô tả ngắn

- **Tìm kiếm lai (Hybrid Retrieval)**: Kết hợp tìm kiếm ngữ nghĩa (Dense Retrieval bằng `open_clip` + FAISS `IndexFlatIP`) và tìm kiếm từ khóa (Sparse Retrieval bằng `BM25` trên mô tả ảnh BLIP & nhãn đối tượng YOLOv8) thông qua thuật toán **RRF (Reciprocal Rank Fusion)**.
- **Hỗ trợ đa ngôn ngữ**: Tự động phát hiện truy vấn tiếng Việt, dịch offline sang tiếng Anh bằng `Helsinki-NLP/opus-mt-vi-en` và mở rộng truy vấn (Query Expansion).
- **Tối ưu hóa xếp hạng**: Hỗ trợ tùy chọn Reranker giai đoạn 2 (`data/embeddings_rerank.npy`), tìm ảnh tương tự (`/api/similar/{id}`), và duyệt chuỗi khung hình liền kề theo thời gian (`/api/neighbors/{id}`).
- **Tích hợp DRES an toàn**: Đóng vai trò gateway trung gian giữa trình duyệt và DRES API v2, quản lý phiên bằng cookie HttpOnly đã ký (`SESSION_SECRET`), không lưu mật khẩu người dùng, hỗ trợ giới hạn tốc độ (rate limit) và ghi log nộp bài (`logs/submissions_report.csv`).

## Yêu cầu môi trường

- **Hệ điều hành**: Linux, macOS, hoặc Windows (khuyến nghị WSL2 nếu dùng trên Windows).
- **Python**: `3.11` (khuyến nghị dùng Python 3.11 vì `faiss`/`torch` có thể chưa có wheel tương thích trên các bản Python quá mới như 3.14).
- **Phần cứng**: CPU tối thiểu 4GB RAM (có hỗ trợ GPU `CUDA` hoặc Apple Silicon `MPS` để tăng tốc quá trình tạo index).
- **Công cụ tùy chọn**:
  - Docker & Docker Compose (nếu chạy bằng container).
  - [k6](https://k6.io/) (nếu chạy kiểm thử tải `loadtest.js`).
- **Trình duyệt**: Chrome, Firefox hoặc Edge (không khuyến nghị Safari khi dùng với DRES).

## Lệnh cài đặt

1. **Tạo và kích hoạt môi trường ảo (virtual environment):**
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate        # Trên Windows: .venv\Scripts\activate
   ```

2. **Cài đặt các thư viện cần thiết:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Cấu hình biến môi trường (`.env`):**
   Sao chép file mẫu `.env.example` thành `.env`:
   ```bash
   cp .env.example .env
   ```
   Cập nhật các giá trị trong `.env` (file `.env` đã nằm trong `.gitignore`, **tuyệt đối không commit secret/credential thật lên Git**):

   | Biến môi trường | Ý nghĩa | Giá trị mẫu (Dev/Mock) |
   | :--- | :--- | :--- |
   | `DRES_BASE_URL` | Đường dẫn gốc của server DRES | `http://localhost:8090/api/v2` |
   | `DRES_EVALUATION_ID` | ID của evaluation/run đang chạy trên DRES | `mock-eval` |
   | `SESSION_SECRET` | Chuỗi bí mật để ký session cookie của app | `<random-secret-string>` |
   | `SESSION_COOKIE_SECURE` | `true` khi chạy HTTPS (production), `false` khi chạy HTTP local | `false` |
   | `MOCK_DRES_TASK_GROUP` | Chế độ mock task (`KIS` hoặc `QA`) | `KIS` |
   | `MAX_K` | Số kết quả tối đa mỗi lần truy vấn (mặc định `100`) | `100` |
   | `RATE_LIMIT_PER_MIN` | Giới hạn request/phút/người dùng (mặc định `30`) | `30` |

## Cách tải và chuẩn bị dữ liệu

Dữ liệu ảnh và index (`data/`) không được lưu trên Git (đã khai báo trong `.gitignore`).

1. Tải bộ dữ liệu ảnh **Castle_5000** (5.000 ảnh định dạng `.jpg`, ví dụ `08_1002.jpg`) từ nguồn của giảng viên/môn học và giải nén vào một thư mục trên máy (ví dụ: `/path/to/Castle_5000`).
2. Tạo thư mục `data/` và liên kết (symlink) thư mục ảnh gốc vào `data/images` để không tốn dung lượng copy:
   ```bash
   mkdir -p data
   ln -s /path/to/Castle_5000 data/images
   ```
   *(Lưu ý: Trên Windows PowerShell dùng `New-Item -ItemType SymbolicLink -Path data\images -Target C:\path\to\Castle_5000` hoặc copy trực tiếp ảnh vào `data/images`.)*

## Lệnh chạy

### 1. Tạo Index và Metadata (chạy offline một lần)

- **Build FAISS index, `ids.json`, embeddings và thumbnails:**
  ```bash
  python tools/build_index.py --images-dir data/images --out-dir data
  ```
  > *Lưu ý*: Model mặc định trong `tools/build_index.py` là `ViT-B-32` (`laion2b_s34b_b79k`), trong khi `backend/app/config.py` mặc định `ViT-B-16-SigLIP-384` (`webli`). Hãy truyền cờ `--model` và `--pretrained` cho khớp nhau khi build index (hoặc chỉnh `EMBED_MODEL_NAME` / `EMBED_PRETRAINED` trong `.env`):
  > ```bash
  > python tools/build_index.py \
  >   --images-dir data/images \
  >   --out-dir data \
  >   --model ViT-B-16-SigLIP-384 \
  >   --pretrained webli
  > ```

- *(Tùy chọn)* **Build embedding cho 2nd-stage Reranker:**
  ```bash
  python tools/build_index.py \
    --images-dir data/images \
    --out-dir data \
    --rerank-only \
    --rerank-model ViT-B-16 \
    --rerank-pretrained laion2b_s34b_b88k
  ```

- *(Tùy chọn)* **Sinh metadata đối tượng (YOLOv8) và mô tả ảnh (BLIP) cho BM25:**
  ```bash
  python tools/generate_metadata.py --images-dir data/images --out-csv data/metadata.csv
  python tools/generate_captions.py
  ```

### 2. Chạy Demo (Web App)

- **Cách A: Chạy local với Mock DRES (không cần server DRES thật)**
  ```bash
  source .venv/bin/activate
  uvicorn tools.mock_dres:app --port 8090 &
  uvicorn backend.app.main:app --app-dir . --port 8000
  ```
  Mở trình duyệt tại `http://127.0.0.1:8000/` và đăng nhập bằng tài khoản mock: `student` / `student`.

- **Cách B: Chạy local kết nối DRES thật**
  Cập nhật `DRES_BASE_URL` và `DRES_EVALUATION_ID` trong `.env`, sau đó chạy:
  ```bash
  source .venv/bin/activate
  uvicorn backend.app.main:app --app-dir . --port 8000
  ```
  *(Lưu ý: Trên macOS, nên dùng cổng `8000` thay vì `5000` để tránh xung đột với AirPlay Receiver.)*

- **Cách C: Chạy bằng Docker Compose**
  ```bash
  docker compose build
  docker compose up -d
  ```

### 3. Truy vấn (qua API / CLI)

Sau khi server đang chạy ở `http://127.0.0.1:8000`, bạn có thể truy vấn trực tiếp qua giao diện web hoặc bằng `curl`:

```bash
# 1. Đăng nhập và lưu session cookie
curl -s -c cookies.txt -X POST [http://127.0.0.1:8000/api/login](http://127.0.0.1:8000/api/login) \
  -H "Content-Type: application/json" \
  -d '{"username": "student", "password": "student"}'

# 2. Tìm kiếm ảnh (hỗ trợ tiếng Việt và tiếng Anh)
curl -s -b cookies.txt -X POST [http://127.0.0.1:8000/api/search](http://127.0.0.1:8000/api/search) \
  -H "Content-Type: application/json" \
  -d '{"query": "người đàn ông nấu ăn trong bếp", "k": 5}'

# 3. Nộp kết quả KIS (bằng ID ảnh)
curl -s -b cookies.txt -X POST [http://127.0.0.1:8000/api/submit](http://127.0.0.1:8000/api/submit) \
  -H "Content-Type: application/json" \
  -d '{"id": "08_1002.jpg"}'

# 4. Nộp kết quả QA (bằng văn bản)
curl -s -b cookies.txt -X POST [http://127.0.0.1:8000/api/submit-text](http://127.0.0.1:8000/api/submit-text) \
  -H "Content-Type: application/json" \
  -d '{"text": "A person is cooking in the kitchen."}'
```

### 4. Đánh giá và Kiểm thử

- **Chạy unit test (pytest):**
  ```bash
  pytest
  ```
- **Đối chiếu `ids.json` với media collection trên DRES thật:**
  ```bash
  python tools/check_ids.py \
    --dres-base-url http://localhost:8088 \
    --username admin \
    --collection-name Castle5000 \
    --ids-path data/ids.json
  ```
- **Kiểm thử tải (Load test) bằng k6:**
  ```bash
  k6 run tools/loadtest.js --env BASE_URL=[http://127.0.0.1:8000](http://127.0.0.1:8000) --env VUS=10 --env DURATION=1m
  ```

## Ví dụ Đầu vào / Đầu ra

### 1. Tìm kiếm ảnh (`POST /api/search`)

- **Đầu vào (Request JSON):**
  ```json
  {
    "query": "người đàn ông nấu ăn trong bếp",
    "k": 3
  }
  ```

- **Đầu ra (Response JSON):**
  ```json
  {
    "results": [
      {
        "id": "08_1002.jpg",
        "score": 0.9421,
        "thumb": "/thumbs/08_1002.jpg"
      },
      {
        "id": "08_1010.jpg",
        "score": 0.8754,
        "thumb": "/thumbs/08_1010.jpg"
      },
      {
        "id": "09_1205.jpg",
        "score": 0.8112,
        "thumb": "/thumbs/09_1205.jpg"
      }
    ],
    "took_ms": 145,
    "translated_query": "man cooking in the kitchen"
  }
  ```

### 2. Nộp kết quả KIS (`POST /api/submit`)

- **Đầu vào (Request JSON):**
  ```json
  {
    "id": "08_1002.jpg"
  }
  ```

- **Đầu ra (Response JSON):**
  ```json
  {
    "verdict": "correct",
    "message": "correct"
  }
  ```
  *(Các giá trị `verdict` có thể nhận: `correct`, `wrong`, `pending`, `rejected`, `error`.)*

## Cấu trúc thư mục

```text
backend/
  app/                FastAPI backend (main, search, query_pipeline, dres_client, gateway, ...)
  tests/              Unit tests (test_dres_client, test_gateway, test_search)
  Dockerfile          Cấu hình Docker cho backend + frontend tĩnh
frontend/             Giao diện web tĩnh (index.html, app.js, style.css)
tools/
  build_index.py      Tạo FAISS index, ids.json, thumbnails và rerank embeddings
  generate_metadata.py Sinh metadata đối tượng bằng YOLOv8
  generate_captions.py Sinh mô tả ảnh bằng BLIP
  check_ids.py        Kiểm tra khớp ID giữa ids.json và DRES
  mock_dres.py        Server DRES giả lập để test KIS/QA
  loadtest.js         Script k6 kiểm thử tải đồng thời
.env.example          File cấu hình môi trường mẫu (không chứa secret thật)
docker-compose.yml    Cấu hình triển khai container
requirements.txt      Danh sách thư viện Python
```
````[cite: 30]
