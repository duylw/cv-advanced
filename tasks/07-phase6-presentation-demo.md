# Pha 6 — Web Demo Trực Quan Cho Buổi Thuyết Trình (EC2 T4)

- **Mục tiêu:** Xây dựng giao diện web đơn giản (`demo_app.py`) chạy trực tiếp trên **EC2 T4 (`g4dn.xlarge`)** cho buổi thuyết trình ngày mai: upload ảnh + nhập tên class (text) → trả về **số lượng đếm** và **hiển thị trực quan qua các bước của pipeline** (`Stage 1: DAE` → `Stage 2: DGE` → `Stage 3: FCE` → `Final Density & Count`), hỗ trợ so sánh nhanh **Baseline vs. Ours (`SDES + SAM-MSC`)**.
- **Luồng triển khai:** Code & kiểm tra cú pháp trên Windows local → `git push` lên GitHub → `git pull` & chạy server trên EC2 T4.
- **Trạng thái:** `READY_FOR_EC2_TEST` (Đã code xong `demo_app.py` và cập nhật `requirements.txt`; chờ push GitHub → pull & chạy trên EC2 T4)

---

## Kế hoạch 3 Task Chính

- [x] **6.1. Tầng suy luận & Render 4 bước trực quan cho Demo (trong [demo_app.py](../demo_app.py))**
  - Giữ toàn bộ model (`SAM ViT-H`, `GroundingDINO`, `CLIP`, `AnyUp`, `Counter`) trên GPU VRAM sau 1 lần khởi động; hỗ trợ lazy-swap Counter (`DSALVANet` ↔ `CounTR`) với `_GPU_LOCK` an toàn luồng.
  - Chuẩn hóa input demo (`_prepare_temp_image`): lưu ảnh tạm, giới hạn cạnh dài `<= 1024px` (tránh OOM trên T4), dọn file tạm trong `finally`, và bắt lỗi an toàn nếu detector không tìm thấy object.
  - Render 4 ảnh từng bước rõ nét (`_render_step_images`) từ `dbg` của `run_countzes_on_image(..., return_debug=True)`:
    1. **Bước 1 — DAE (Stage 1):** CLIP similarity overlay + các box GroundingDINO & exemplar `DAE` (xanh lá).
    2. **Bước 2 — DGE (Stage 2):** Density map từ `DAE` + điểm mồi `P2P` + lọc `SDES` (`pre → post`) & exemplar `DGE` (xanh dương).
    3. **Bước 3 — FCE (Stage 3):** Density map từ `DGE` + lọc hình thái `SAM-MSC` + phân cụm 2-Means & exemplar `FCE` (đỏ).
    4. **Bước 4 — Final Output:** Density overlay cuối cùng với `[DAE, DGE, FCE]` (hoặc fallback `DGE` khi `SAM-MSC` kích hoạt) + **Số đếm dự đoán**.

- [x] **6.2. Xây dựng Giao diện Web Gradio ([demo_app.py](../demo_app.py)) & Ảnh mẫu tự động**
  - Giao diện 2 cột gọn sạch: Upload ảnh, nhập `Class Name`, chọn mode (`Ours: SDES + SAM-MSC` [mặc định], `Baseline`, `Compare Both`), dropdown `Counter` (`DSALVANet` [mặc định], `CounTR`), Gallery 2×2 hiển thị 4 bước + tóm tắt số liệu từng bước.
  - Tự động nạp ảnh mẫu (`_discover_demo_examples`) từ `data/FSC-147/images_384_VarV2` và `data/mbm/Images/blood cells` nếu có mặt trên EC2.
  - Hỗ trợ CLI `--host`, `--port` (mặc định `7860`), `--share` (tạo link `*.gradio.live`), `--fsoc`, `--countr_ckpt`, `--max_side`.

- [ ] **6.3. Push GitHub & Smoke Test trên EC2 T4**
  - Kiểm tra cú pháp `py_compile` trên local và push lên GitHub.
  - Trên EC2: `git pull`, `pip install gradio` trong `/opt/pytorch`, chạy `python demo_app.py --share` trong `tmux`.
  - Test thực tế 2 đường truy cập cho laptop thuyết trình: `https://xxxx.gradio.live` (cờ `--share`) và `ssh -L 7860:localhost:7860` (dự phòng), xác nhận inference `~8–10s/ảnh` và Peak VRAM `< 10 GB / 15 GB`.

---

## Tiêu chí hoàn thành cho buổi Demo
- Khởi động server 1 lần trên EC2 T4, các lượt suy luận tiếp theo phản hồi trong **~8–12 giây/ảnh** (không reload lại SAM/GDINO/CLIP/AnyUp).
- Upload ảnh bất kỳ + nhập text tiếng Anh → trả về đúng con số dự đoán + hiển thị rõ 4 bước trực quan, không crash nếu ảnh kích thước lớn hoặc khó detect.
- Có sẵn nút chạy thử ảnh mẫu dự phòng ngay trên giao diện.
