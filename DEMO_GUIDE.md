# Hướng Dẫn Khởi Động Web Demo (`demo_app.py`)

Hướng dẫn từng bước để chạy giao diện web trực quan [`demo_app.py`](demo_app.py) (Gradio) minh họa 4 bước xử lý và so sánh **Baseline vs. Ours (`SDES + SAM-MSC`)**.

---

## 0. Chạy nhanh trên máy Local (có CUDA GPU ≥ 8 GB VRAM)

Sau khi đã cài đặt môi trường và tải đủ trọng số theo [README.md](README.md):

```bash
pip install -q "gradio>=4.0.0"
python demo_app.py
```

Mở trình duyệt tại **`http://localhost:7860`**. (Nếu muốn khởi chạy mặc định bằng `CounTR` cho ảnh tế bào `MBM`, thêm `--fsoc countr`.)

---

## 1. Triển khai trên Máy chủ GPU từ xa (ví dụ AWS EC2 `g4dn.xlarge` / T4)
1. Khởi động máy chủ GPU (ví dụ trên AWS EC2 Console → Start instance `g4dn.xlarge`), chờ **Status checks = `2/2 checks passed`**.
2. Kiểm tra **Security Group → Inbound rules**: đảm bảo cổng **SSH (`TCP 22`)** đang mở và dùng khóa `.pem` bảo vệ kết nối.
3. Lấy địa chỉ **Public IPv4** mới của máy chủ nếu IP thay đổi.

---

## 2. Kết nối SSH & Kéo code mới nhất
```powershell
ssh <user>@<server-ip>
```
Trên máy chủ GPU, kiểm tra và đồng bộ code:
```bash
cd ~/cv-advanced && git pull
```

---

## 3. Chạy Demo Server trong `tmux` (tránh rớt khi đóng terminal)
Mở hoặc quay lại phiên `tmux`:
```bash
tmux new -s demo
# (Hoặc nếu đã có sẵn session: tmux attach -t demo)
```

Kích hoạt môi trường PyTorch và khởi chạy server:
```bash
source /opt/pytorch/bin/activate
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
pip install -q "gradio>=4.0.0"   # Chỉ cần chạy lần đầu nếu chưa cài
python demo_app.py --share
```

> **Lưu ý:** Lần đầu khởi động mất khoảng **20–30 giây** để nạp `SAM ViT-H`, `GroundingDINO`, `CLIP`, `AnyUp`, `DSALVANet` lên GPU (~8 GB VRAM). Khi thấy thông báo:
> - `Running on local URL: http://0.0.0.0:7860`
> - `Running on public URL: https://xxxx.gradio.live`
>
> Bạn bấm **`Ctrl+B` rồi `D`** để detach `tmux` (server vẫn chạy ngầm liên tục).

---

## 4. Mở giao diện Demo trên Laptop thuyết trình
- **Cách 1 (Khuyên dùng — không bị WiFi trường chặn):** Mở trực tiếp link **`https://xxxx.gradio.live`** trên trình duyệt.
- **Cách 2 (Dự phòng qua SSH Tunnel nếu mạng `gradio.live` chậm):**
  Trên laptop mở PowerShell mới chạy:
  ```powershell
  ssh -N -L 7860:localhost:7860 <user>@<server-ip>
  ```
  Sau đó mở trình duyệt tại **`http://localhost:7860`**.

---

## 5. Tùy chọn hay dùng khi thuyết trình
- Chạy mặc định (`DSALVANet` + `Ours: SDES + SAM-MSC`): **`~8–10 giây/ảnh`**.
- Có thể đổi trực tiếp trên UI sang **`Compare Both`** để đối chiếu `Baseline` vs `Ours`, hoặc đổi sang **`countr`** (khi cần test ảnh tế bào `MBM`).
- Nếu muốn mở sẵn bằng `CounTR` ngay lúc khởi động:
  ```bash
  python demo_app.py --share --fsoc countr
  ```

---

## 6. Tắt Server & Stop EC2 sau khi thuyết trình xong (tránh tốn tiền)
1. Quay lại `tmux attach -t demo`, bấm **`Ctrl+C`** để dừng server.
2. Vào **AWS EC2 Console → Instance state → Stop instance** (không Terminate).
