# CountZES+ (SDES & SAM-MSC) — Đồ án Môn học CS331.R11 (UIT)

[![Code License: PolyForm Noncommercial](https://img.shields.io/badge/Code%20License-PolyForm%20Noncommercial%201.0.0-orange.svg)](LICENSE)

> **Thông báo Bản quyền & Tác phẩm Phái sinh (Derivative Work & License Notice):**  
> Repository này là sản phẩm **đồ án môn học Thị giác Máy tính Nâng cao (`CS331.R11`)** tại Trường Đại học Công nghệ Thông tin (UIT — ĐHQG-HCM), được xây dựng cho mục đích **học thuật và nghiên cứu phi thương mại** dựa trên mã nguồn gốc **[CountZES](https://github.com/Muhammad-Ibraheem-Siddiqui/CountZES)** (*Siddiqui & Khan, WACV 2027 / [arXiv:2512.16415](https://arxiv.org/abs/2512.16415)*).  
> Toàn bộ mã nguồn gốc và các phần sửa đổi/mở rộng trong repository này tiếp tục tuân thủ nguyên vẹn giấy phép **[PolyForm Noncommercial License 1.0.0](LICENSE)** (<https://polyformproject.org/licenses/noncommercial/1.0.0>) và giấy phép đi kèm của các thư viện thành phần (bao gồm [CounTR/LICENSE](CounTR/LICENSE)).

---

## 1. Tổng quan & Đóng góp so với Repo Gốc

### Kế thừa từ CountZES gốc
- Framework đếm đối tượng không cần huấn luyện lại (**training-free / inference-only Zero-Shot Object Counting**) gồm 3 giai đoạn nối tiếp: **DAE** (*Detection-Anchored Exemplar*) → **DGE** (*Density-Guided Exemplar*) → **FCE** (*Feature-Consensus Exemplar*).
- Các mô hình nền tảng đóng băng: **CLIP** (`ViT-B/32`), **GroundingDINO** (`Swin-T OGC`), **SAM** (`ViT-H`), **AnyUp**, và hai bộ đếm few-shot **DSALVANet** & **CounTR**.

### Những thay đổi và mở rộng của nhóm
1. **Tái cấu trúc lõi & sửa lỗi tương thích (`countzes_core.py`, `DSALVANet/`, `CounTR/`, `GroundingDINO/`):**
   - Hợp nhất logic suy luận của 5 benchmark vào lõi dùng chung [`countzes_core.py`](countzes_core.py) với giao diện CLI thống nhất, bật/tắt cải tiến dạng *opt-in* (mặc định giữ nguyên hành vi Baseline gốc).
   - Chuẩn hóa chuyển đổi hệ tọa độ giữa nhánh phát hiện/phân đoạn (`xyxy`) và nhánh bộ đếm (`yxyx`), vá lỗi tương thích `PyTorch` / `transformers`, bổ sung lưu tự động chỉ số chẩn đoán từng ảnh (`summary.json`, `predictions.csv`, lưới ảnh 8 bước `stage_samples/`).
2. **Đề xuất 1 — SDES (`--sdes`, *Spatial-Scale Diverse Exemplar Selection*):**
   - Lọc ứng viên chồng lấn bằng Spatial NMS trước KDE ở Giai đoạn 2 ($\tau_{\text{IoU}} = 0.55,\; K_{\max} = 15$), giảm trung bình số ứng viên thừa đi vào bước đếm thử.
   - Phạt chồng lấn không gian ($\lambda_{\text{IoU}} = 0.60$) khi chọn $b_{\text{DGE}}, b_{\text{FCE}}$ và thưởng bổ trợ đa dạng tỷ lệ log-scale ($\lambda_{\text{scale}} = 0.15$) ở Giai đoạn 3 để tránh bộ 3 mẫu bị trùng lặp cùng một vùng/kích thước.
3. **Đề xuất 2 — SAM-MSC (`--sam_msc`, *SAM Mask Scale & Consistency*):**
   - Lọc hình thái ứng viên SAM ở Giai đoạn 3 quanh chuẩn kích thước của $b_{\text{DGE}}$ ($\rho_{\text{area}} = 2.5,\; \rho_{\text{side}} = 0.75$) nhằm loại bỏ các mask cắt gộp nền rộng hoặc cắt thiếu mảnh vụn nhỏ.
   - Kiểm định tự nhất quán mật độ đơn vị cuối cùng trên 3 mẫu $[b_{\text{DAE}}, b_{\text{DGE}}, b_{\text{FCE}}]$ trong khoảng $[0.5, 2.5]$, tự động fallback an toàn về $b_{\text{DGE}}$ khi phát hiện mẫu suy biến, đồng thời tái sử dụng SAM feature cache.
4. **Giao diện Web Demo trực quan ([`demo_app.py`](demo_app.py)):**
   - Ứng dụng Gradio cho phép tải ảnh bất kỳ, nhập tên lớp đối tượng, quan sát từng giai đoạn `DAE → DGE → FCE → Final`, và chạy chế độ đối chứng trực tiếp **Baseline vs. Ours (`SDES + SAM-MSC`)**.

---

## 2. Kết quả Thực nghiệm Chính (Ablation Study)

Thực nghiệm đánh giá trên **100% tập kiểm thử `FSC-147 test`** (1,190 ảnh, 29 lớp mới, bộ đếm `DSALVANet` in-domain) và **100% tập `MBM`** (44 ảnh hiển vi tế bào tủy xương, bộ đếm `CounTR` cross-domain huấn luyện trên `FSC-147`) với cùng bộ tham số nền cố định (`box_threshold=0.20`, `text_threshold=0.15`, `sses_start_percentile=80`, `--github_sses_inversion`):

| Cấu hình | FSC-147 MAE ↓ | FSC-147 RMSE ↓ | MBM MAE ↓ | MBM RMSE ↓ |
| :--- | :---: | :---: | :---: | :---: |
| CountZES Baseline (tái lập) | 16.70 | 90.63 | 19.59 | 37.11 |
| **+ SDES** *(Đề xuất 1)* | **16.35** | **87.88** | 24.46 | 39.24 |
| **+ SAM-MSC** *(Đề xuất 2)* | 16.67 | 91.02 | 11.80 | 18.73 |
| **+ SDES + SAM-MSC** *(Kết hợp)* | 16.46 | 89.66 | **11.66** | **18.68** |

- **Trên ảnh tự nhiên đa tỷ lệ (`FSC-147`):** `SDES` cải thiện rõ cả MAE (`16.70 → 16.35`) lẫn RMSE (`90.63 → 87.88`); bản kết hợp `SDES + SAM-MSC` tiếp tục vượt Baseline đồng thời giảm thời gian suy luận trên Tesla T4 từ `12.92s` xuống **`7.87s/ảnh`** (nhanh hơn ~39%).
- **Trên ảnh y khoa mật độ dày cross-domain (`MBM`):** `SAM-MSC` khắc phục mạnh lỗi cắt gộp/cắt mảnh của SAM 1 điểm mồi, và khi kết hợp `SDES + SAM-MSC` giúp giảm **40.5% MAE** (`19.59 → 11.66`) và **49.7% RMSE** (`37.11 → 18.68`).

---

## 3. Cấu trúc Repository & Tài liệu

```text
.
├── countzes_core.py           # Lõi suy luận 3 giai đoạn (Baseline, --sdes, --sam_msc)
├── countzes_fsc147.py         # Entrypoint benchmark FSC-147 (test/val)
├── countzes_mbm.py            # Entrypoint benchmark MBM (tế bào tủy xương)
├── countzes_carpk.py          # Entrypoint benchmark CARPK (gốc)
├── countzes_persense_D.py     # Entrypoint benchmark PerSense-D (gốc)
├── countzes_vgg.py            # Entrypoint benchmark VGG Cells (gốc)
├── demo_app.py                # Web Demo trực quan (Gradio) đối chứng Baseline vs. Ours
├── show.py                    # Hàm vẽ mask / bounding box trực quan hóa
├── resource_monitor.py        # Đo tài nguyên CPU / RAM / GPU VRAM theo từng pha
├── colab_run_pipeline.ipynb   # Notebook Colab chạy pipeline tổng quát
├── colab_run_fsc147.ipynb     # Notebook Colab đánh giá & phân tích đa lớp trên FSC-147
├── DSALVANet/                 # Bộ đếm FSOC DSALVANet
├── CounTR/                    # Bộ đếm FSOC CounTR (kèm CounTR/LICENSE)
├── GroundingDINO/             # Bộ phát hiện đối tượng open-vocabulary
├── per_segment_anything/      # Segment Anything (SAM / MobileSAM)
├── data/                      # Metadata JSON/TXT của các dataset (ảnh tải riêng)
├── ARCHITECTURE.md            # Chi tiết kiến trúc 3 giai đoạn & 2 cải tiến
├── USAGE.md                   # Danh mục đầy đủ CLI options & các lệnh preset
├── DEMO_GUIDE.md              # Hướng dẫn khởi chạy Web Demo (Local GPU / EC2)
├── requirements.txt           # Danh sách thư viện Python
└── LICENSE                    # Giấy phép gốc PolyForm Noncommercial License 1.0.0
```

- Kiến trúc hệ thống & quy ước tọa độ: [ARCHITECTURE.md](ARCHITECTURE.md)
- Toàn bộ cờ CLI, preset & cấu trúc output: [USAGE.md](USAGE.md)
- Hướng dẫn chạy giao diện Web Demo: [DEMO_GUIDE.md](DEMO_GUIDE.md)

---

## 4. Cài đặt, Dữ liệu & Trọng số

### Cài đặt môi trường
Yêu cầu PyTorch ≥ 1.7 và TorchVision ≥ 0.8 (xem hướng dẫn cài theo CUDA tại [pytorch.org](https://pytorch.org/get-started/locally/)). Theo cấu hình chuẩn của repo gốc (tương thích `numpy==1.21.2` trong `requirements.txt`):

```bash
git clone https://github.com/duylw/cv-advanced.git
cd cv-advanced

conda create -n countzes python=3.8 -y
conda activate countzes

conda install pytorch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 pytorch-cuda=12.1 -c pytorch -c nvidia
pip install -r requirements.txt
```

> **Lưu ý trên môi trường Python 3.10+ (Google Colab / AWS Deep Learning AMI):** đã có sẵn PyTorch và NumPy mới hơn, bạn có thể dùng trực tiếp 2 notebook Colab đi kèm hoặc cài các gói bổ sung (`timm`, `einops`, `supervision`, `groundingdino-py`, `segment-anything`, `scikit-image`, `gradio>=4.0.0`) mà không cần ép hạ phiên bản `numpy==1.21.2`.

### Bộ dữ liệu (Datasets)
Tải ảnh dataset từ các nguồn chính thức (giữ nguyên cấu trúc thư mục theo repo gốc): [FSC-147](https://github.com/cvlab-stonybrook/LearningToCountEverything), [MBM](https://drive.google.com/file/d/1i54Hcw2GbCVp0Kz7jei2Lr7Cmi2DZkol/view?usp=sharing), [CARPK](https://lafi.github.io/LPN/), [PerSense-D](https://github.com/Muhammad-Ibraheem-Siddiqui/PerSense), [VGG](https://drive.google.com/file/d/1FerZjhpA1MCtsmjD-eF1byZvOWEDnwZL/view?usp=sharing).

```text
data/
├── FSC-147/
│   ├── images_384_VarV2/
│   └── gt_density_map_adaptive_384_VarV2/
├── mbm/
│   └── Images/blood cells/
├── CARPK/
│   ├── Images/
│   └── gt_density_map/
├── persenseD/
│   └── Images/
└── vgg/
    └── Images/cells/
```

### Trọng số Pretrained (Model Weights)
Tải các checkpoint đóng băng từ nguồn gốc và đặt đúng đường dẫn:
- **SAM (`ViT-H`):** [sam_vit_h_4b8939.pth](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth) → `data/sam_vit_h_4b8939.pth`
- **DSALVANet (FSC-147):** [checkpoint_200.pth](https://drive.google.com/file/d/1julzH9MJSK1xTGchb1r0CXdZ2wzF5-Kp/view?usp=sharing) → `DSALVANet/checkpoints/checkpoint_200.pth`
- **GroundingDINO:** [groundingdino_swint_ogc.pth](https://drive.google.com/file/d/13rV6dzRwWCVZYWpnmiaVwRDIDC28d82g/view?usp=sharing) → `GroundingDINO/weights/groundingdino_swint_ogc.pth`
- **CounTR (`FSC147.pth`, `CARPK.pth`):** [CounTR Repo](https://github.com/Verg-Avesta/CounTR) → `CounTR/output_allnew_dir/`
- **CLIP (`openai/clip-vit-base-patch32`)** và **AnyUp (`wimmerth/anyup`)** được tải tự động qua HuggingFace / `torch.hub` ở lần chạy đầu tiên.

---

## 5. Hướng dẫn Chạy nhanh (Quickstart)

> **Lưu ý trên PyTorch ≥ 2.6:** nếu gặp lỗi `weights_only` khi load checkpoint cũ, đặt biến môi trường `export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` (Linux/Colab) hoặc `$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1"` (Windows PowerShell).

### Đánh giá trên `FSC-147 test` (`DSALVANet`)
```bash
# Baseline (bộ nền GitHub gốc)
python countzes_fsc147.py --data ./data --split test --fsoc DSALVANet \
  --box_threshold 0.20 --text_threshold 0.15 --sses_start_percentile 80 \
  --github_sses_inversion --outdir baseline_fsc147

# + SDES (Đề xuất 1)
python countzes_fsc147.py --data ./data --split test --fsoc DSALVANet \
  --box_threshold 0.20 --text_threshold 0.15 --sses_start_percentile 80 \
  --github_sses_inversion --sdes --outdir ours_fsc147_sdes

# + SDES + SAM-MSC (Kết hợp)
python countzes_fsc147.py --data ./data --split test --fsoc DSALVANet \
  --box_threshold 0.20 --text_threshold 0.15 --sses_start_percentile 80 \
  --github_sses_inversion --sdes --sam_msc --outdir ours_fsc147_sdes_sammsc
```

### Đánh giá trên `MBM` (`CounTR` cross-domain)
```bash
# Baseline
python countzes_mbm.py --data ./data --fsoc countr \
  --countr_ckpt ./CounTR/output_allnew_dir/FSC147.pth \
  --box_threshold 0.20 --text_threshold 0.15 --sses_start_percentile 80 \
  --github_sses_inversion --outdir baseline_mbm

# + SDES + SAM-MSC (Kết hợp)
python countzes_mbm.py --data ./data --fsoc countr \
  --countr_ckpt ./CounTR/output_allnew_dir/FSC147.pth \
  --box_threshold 0.20 --text_threshold 0.15 --sses_start_percentile 80 \
  --github_sses_inversion --sdes --sam_msc --outdir ours_mbm_sdes_sammsc
```

### Khởi chạy Web Demo trực quan (Gradio)
```bash
python demo_app.py
# Hoặc thêm --share để tạo public link khi chạy trên máy chủ từ xa / Colab
```
Xem chi tiết tất cả tham số CLI tại [USAGE.md](USAGE.md) và hướng dẫn triển khai Demo tại [DEMO_GUIDE.md](DEMO_GUIDE.md). Trên Google Colab, bạn có thể mở trực tiếp [colab_run_pipeline.ipynb](colab_run_pipeline.ipynb) hoặc [colab_run_fsc147.ipynb](colab_run_fsc147.ipynb).

---

## 6. License, Acknowledgements & Citation

### License
[![Code License: PolyForm Noncommercial](https://img.shields.io/badge/Code%20License-PolyForm%20Noncommercial%201.0.0-orange.svg)](LICENSE)

Mã nguồn này được phân phối theo **[PolyForm Noncommercial License 1.0.0](LICENSE)** (<https://polyformproject.org/licenses/noncommercial/1.0.0>), kế thừa trực tiếp từ tác phẩm gốc [CountZES](https://github.com/Muhammad-Ibraheem-Siddiqui/CountZES). **Chỉ được phép sử dụng cho mục đích nghiên cứu, học thuật và phi thương mại.** Các mô-đun bên thứ ba đi kèm (`CounTR`, `DSALVANet`, `GroundingDINO`, `SAM`) giữ nguyên giấy phép gốc của tác giả tương ứng (xem thêm [CounTR/LICENSE](CounTR/LICENSE)).

### Acknowledgements
Dự án kế thừa trực tiếp từ mã nguồn **[CountZES](https://github.com/Muhammad-Ibraheem-Siddiqui/CountZES)** của Muhammad Ibraheem Siddiqui & Muhammad Haris Khan, cùng các công trình nền tảng: [SAM](https://github.com/facebookresearch/segment-anything), [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO), [CLIP](https://github.com/openai/CLIP), [AnyUp](https://github.com/wimmerth/anyup), [PerSense](https://github.com/muhammad-ibraheem-siddiqui/persense), [DSALVANet](https://github.com/kadvinj/DSALVANet) và [CounTR](https://verg-avesta.github.io/CounTR_Webpage/).

### Citation
Nếu bạn tham khảo hoặc sử dụng lại nền tảng CountZES, vui lòng trích dẫn bài báo gốc của tác giả:

```bibtex
@article{siddiqui2025countzes,
  title={CountZES: Counting via Zero-Shot Exemplar Discovery and Selection},
  author={Siddiqui, Muhammad Ibraheem and Khan, Muhammad Haris},
  journal={arXiv preprint arXiv:2512.16415},
  year={2025}
}
```
