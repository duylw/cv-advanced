# Design Document: Báo cáo Tổng kết Đồ án Môn Thị giác Máy tính Nâng cao (`CS331.R11`)

**Ngày thiết kế:** 2026-12-26  
**Môn học:** Thị giác máy tính nâng cao — Mã lớp: `CS331.R11`  
**Đơn vị:** Trường Đại học Công nghệ Thông tin — ĐHQG TP.HCM (UIT)  
**Đề tài:** Đếm đối tượng không cần mẫu gán nhãn sẵn dựa trên CountZES và cải tiến đa dạng hóa – kiểm soát kích thước mẫu (`SDES` & `SAM-MSC`)  
**Đầu ra mục tiêu:** Bản báo cáo tổng kết hoàn chỉnh định dạng PDF biên dịch bằng `XeLaTeX` tại `report/main.pdf` (kèm toàn bộ mã nguồn LaTeX trong `report/`).

---

## 1. Mục đích & Bối cảnh (Intent & Why)

Nhóm đã hoàn thành quá trình nghiên cứu, cài đặt, chạy thực nghiệm 100% tập kiểm thử và báo cáo thuyết trình trên lớp cho đồ án môn **Thị giác máy tính nâng cao (`CS331.R11`)**. Bước cuối cùng theo yêu cầu môn học (`des.txt`) là nộp **báo cáo tổng kết định dạng PDF hoặc DOCX** kèm mã nguồn và slide trình bày.

Báo cáo cần phản ánh trung thực, mạch lạc và chặt chẽ đúng câu chuyện kỹ thuật mà nhóm đã bảo vệ trên lớp: đi từ kiến trúc gốc **CountZES Baseline** → chẩn đoán **2 hạn chế cốt lõi** → đề xuất **2 cải tiến không cần huấn luyện lại (`SDES` và `SAM-MSC`)** → kiểm chứng định lượng & định tính trên toàn bộ **FSC-147 test (`1,190` ảnh)** và **MBM (`44` ảnh)** → đánh giá ưu/nhược điểm khách quan.

---

## 2. Mục tiêu, Phạm vi loại trừ & Anti-Goals

### Mục tiêu (Goals)
1. **Đáp ứng đủ 7 nội dung bắt buộc trong `des.txt`:**
   - Thông tin thành viên và đánh giá mức độ hoàn thành (dùng placeholder rõ ràng).
   - Lý do chọn đề tài và tầm quan trọng của bài toán.
   - Phát biểu bài toán (Input, Output).
   - Phương pháp giải quyết (`CountZES Baseline` + 2 đề xuất cải tiến `SDES`, `SAM-MSC`).
   - Kết quả thực nghiệm (bộ dữ liệu, độ đo, thiết lập/tham số, tổ chức lập trình, kết quả định lượng và định tính).
   - Đánh giá, nhận xét ưu điểm và hạn chế (kèm kết luận đóng góp chính).
   - Tài liệu tham khảo chuẩn học thuật (BibTeX).
2. **Chất lượng trình bày học thuật cao:** Dàn trang chuẩn báo cáo đồ án UIT bằng `XeLaTeX`, tiếng Việt Unicode sắc nét, công thức toán chuẩn LaTeX, hình minh họa độ phân giải cao (`220+ DPI`), đánh số hình/bảng/công thức/trích dẫn tự động, không lỗi tràn lề (`Overfull \hbox`), không vỡ trang xấu.
3. **Số liệu 100% trung thực, đối khớp `outputs/*/predictions.csv` và `run_config.json`:** Mọi chỉ số `MAE`, `RMSE`, tỷ lệ trùng lặp, số lượng box S2 và từng ảnh định tính (`1053.jpg`, `1123.jpg`, `02.png`, `37.png`) đều khớp hoàn toàn với kết quả thực nghiệm đã lưu trong repo.

### Ngoài phạm vi (Non-Goals)
- **Không** đưa các thử nghiệm phụ đã bị loại (`CLIP Fix`, `MD-FCE`, `SMDF`) hay quá trình sửa bug repo gốc (`bertwarper.py`, `fix_sses_inversion`) vào báo cáo — giữ đúng phạm vi tinh gọn như slide đã báo cáo.
- **Không** chạy lại inference hay huấn luyện lại bất kỳ mô hình nào.
- **Không** điền thông tin cá nhân thật của thành viên hoặc giảng viên hướng dẫn (dùng placeholder chuẩn để nhóm tự thay).

### Anti-Goals (Những lỗi tuyệt đối tránh)
- **Không nhắc đến tốc độ chạy (`giây/ảnh`, `s/img`, `T4`, `L4`), `cache` (`sam_cache`), `GitHub`, hay ký hiệu nội bộ của code/markdown (`2a/2b/2c`, `3a/3b`, `S1b/S2b`, `GGES`, `FRES`)** — trình bày hoàn toàn ở mức khái niệm và thuật ngữ bài báo.
- **Không dùng văn phong kiểu AI hoặc từ ngữ nặng nề gây hiểu nhầm:** tránh `cầu chì tự kiểm định`, `khóa cỡ`, `thước chuẩn hình thái`, `bù trừ hoàn hảo`, `nút thắt cổ chai`, `chuyển miền` (khi diễn đạt tự nhiên được), `Morphological` trong tên mở rộng `SAM-MSC` (dùng **`SAM Mask Scale & Consistency`**), và không nhầm lẫn *"nhân tế bào"* với *"tế bào"* khi mô tả lỗi cắt thiếu trên MBM.
- **Không để số liệu lệch giữa chữ, bảng và hình** (đặc biệt kiểm tra kỹ `FSC-147 1123.jpg`: Baseline `863`, SDES + SAM-MSC `866`, Thực tế `3,701`).

---

## 3. Các hướng tiếp cận đã cân nhắc (Approaches)

Ba phương án soạn báo cáo đã được đặt lên bàn cân:
1. **Cách 1 — Soạn bằng LaTeX (`XeLaTeX` + `BibTeX` → xuất thẳng `report/main.pdf`)** *(Được chọn)*:
   - *Ưu điểm:* Chất lượng trình bày học thuật cao nhất, công thức toán (`J_DGE^SDES`, `S_FCE`, `Φ_spatial`, `Φ_scale`, `c̄_final`) và bảng ablation sắc nét, đánh số hình/bảng/tài liệu tham khảo tự động, có thể biên dịch và kiểm tra trực quan từng trang PDF ngay trên máy (`xelatex` đã cài sẵn).
   - *Đánh đổi:* Thành viên không quen LaTeX khó chỉnh tay trực tiếp trên Word; khắc phục bằng cách tách file theo chương (`report/sections/*.tex`) và gom toàn bộ placeholder thông tin nhóm vào một khối macro rõ ràng ở đầu `report/main.tex`.
2. **Cách 2 — Sinh file Word (`.docx`) bằng `python-docx`**:
   - *Ưu điểm:* Dễ mở chỉnh bằng Word.
   - *Đánh đổi:* Dàn trang, căn lề công thức toán và quản lý trích dẫn/mục lục kém ổn định hơn LaTeX.
3. **Cách 3 — Viết trực tiếp trên Google Docs rồi xuất PDF/DOCX**:
   - *Ưu điểm:* Tiện cộng tác trực tuyến.
   - *Đánh đổi:* Công thức toán và dàn trang PDF chuẩn học thuật tốn nhiều công chỉnh tay.

---

## 4. Kiến trúc Báo cáo & Nội dung từng Chương

### 4.1. Cấu trúc thư mục LaTeX (`report/`)
```text
report/
├── main.tex                   # Preamble, macro placeholder nhóm/GVHD, trang bìa UIT, TOC/LOF/LOT, \input các chương
├── references.bib             # BibTeX chuẩn IEEE cho tất cả tài liệu tham khảo
├── figures/                   # Toàn bộ hình PNG/PDF độ phân giải cao (220+ DPI) dùng trong báo cáo
├── scripts/
│   └── build_report_figs.py   # Script tái tạo/chuẩn hóa các hình bổ sung cho báo cáo (dataset samples, ablation chart, pipeline)
└── sections/
    ├── 01_members.tex         # Chương 1: Thông tin nhóm & Đánh giá mức độ hoàn thành
    ├── 02_motivation.tex      # Chương 2: Lý do chọn đề tài & Tầm quan trọng của bài toán
    ├── 03_problem.tex         # Chương 3: Phát biểu bài toán (Input / Output & Thách thức)
    ├── 04_method.tex          # Chương 4: Phương pháp giải quyết (Baseline, 2 hạn chế, SDES, SAM-MSC)
    ├── 05_experiments.tex     # Chương 5: Thực nghiệm & Kết quả (Dataset, Thiết lập, Lập trình, Định lượng, Định tính)
    └── 06_evaluation.tex      # Chương 6: Đánh giá tổng quan (Ưu điểm, Hạn chế & Kết luận)
```
*(Chương 7 — Tài liệu tham khảo được sinh tự động từ `references.bib` bằng `bibliographystyle{IEEEtran}` ngay sau Chương 6.)*

### 4.2. Thiết lập trình bày LaTeX (Typography & Layout)
- **Document class:** `\documentclass[12pt, a4paper]{report}` (hoặc `article` với `\section` lớn — khuyến nghị `article` 1 cột để không tạo trang trắng thừa giữa các chương ngắn, giữ độ dài gọn đẹp **16–22 trang**).
- **Trình biên dịch:** `XeLaTeX` + `BibTeX` (dùng `fontspec` + `polyglossia` hoặc `babel` tiếng Việt, font hệ thống Windows hỗ trợ tiếng Việt đầy đủ như `Times New Roman` / `Cambria` hoặc `DejaVu Serif` — builder kiểm tra font sẵn có trên máy trước khi chốt).
- **Lề & giãn dòng:** Khổ A4, lề trái `3.0 cm`, lề phải `2.0 cm`, trên/dưới `2.5 cm`, giãn dòng `1.3` (`\onehalfspacing` hoặc `\linespread{1.25}`), header/footer gọn có số trang (`fancyhdr`).
- **Trang bìa UIT:** Khung viền đôi chuẩn đồ án môn học UIT gồm:
  - `ĐẠI HỌC QUỐC GIA TP. HỒ CHÍ MINH` / `TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN`
  - Logo UIT (tải/trích sẵn hoặc vẽ khung trang bìa chuẩn)
  - `BÁO CÁO ĐỒ ÁN MÔN HỌC`
  - Môn học: **Thị giác máy tính nâng cao** — Mã lớp: **`CS331.R11`**
  - Tên đề tài tiếng Việt & tiếng Anh
  - Giảng viên hướng dẫn: `[Họ và tên Giảng viên hướng dẫn]`
  - Sinh viên thực hiện: bảng/danh sách placeholder `[Họ và tên thành viên 1..N]` — `[MSSV 1..N]`
  - `TP. HỒ CHÍ MINH — 2026`
- **Quản lý Placeholder tập trung:** Gom toàn bộ placeholder thành macro `\newcommand` ngay đầu `report/main.tex` (ví dụ `\MemberOneName`, `\MemberOneID`, `\AdvisorName`,...) để nhóm chỉ cần sửa đúng 1 chỗ ở đầu `main.tex` là cập nhật cả trang bìa lẫn bảng phân công Chương 1.

### 4.3. Chi tiết nội dung từng phần (khớp 1–1 với `des.txt`)

1. **Mục 1 — Thông tin các thành viên và đánh giá mức độ hoàn thành (`01_members.tex`)**
   - Bảng chuẩn gồm các cột: STT | Họ và tên | MSSV | Vai trò & Nhiệm vụ phụ trách | Mức độ hoàn thành (%).
   - Mặc định tạo 3 hàng mẫu với placeholder rõ ràng (dễ thêm/bớt hàng), kèm chú thích ngắn hướng dẫn nhóm điền trước khi nộp.

2. **Mục 2 — Lý do chọn đề tài & Tầm quan trọng của bài toán (`02_motivation.tex`)**
   - Tầm quan trọng thực tiễn của đếm đối tượng (nông nghiệp, y sinh – đếm tế bào tủy xương, quản lý tồn kho, giao thông).
   - Tiến hóa từ *Class-Specific Counting* → *Few-Shot Object Counting (FSOC)* (cần người dùng vẽ 3 hộp mẫu thủ công cho từng ảnh mới) → *Zero-Shot Object Counting (ZSC)* (chỉ cần nhập tên lớp bằng văn bản).
   - Giới thiệu bài báo **CountZES** (CVPR/arXiv 2025): cách tiếp cận *training-free* kết hợp các mô hình nền tảng (`CLIP`, `GroundingDINO`, `SAM`, `AnyUp`) để tự động phát hiện 3 exemplar cho bộ đếm `FSOC` đóng băng (`DSALVANet` / `CounTR`), và động lực thực tế của nhóm: giải quyết hai lỗi hình học – phân đoạn cốt lõi khi áp dụng CountZES mà không cần huấn luyện lại mô hình.

3. **Mục 3 — Phát biểu bài toán (`03_problem.tex`)**
   - Định nghĩa hình thức:
     - **Input:** Ảnh màu RGB $I \in \mathbb{R}^{H \times W \times 3}$ và chuỗi mô tả tên lớp mục tiêu $T$ (ví dụ `"sheep"`, `"markers"`, `"blood cells"`), **không** cung cấp hộp mẫu (exemplar bounding boxes) tại thời điểm suy luận.
     - **Output:** Tổng số lượng đối tượng ước lượng $\hat{N} \in \mathbb{R}_{\ge 0}$ kèm bản đồ mật độ dự đoán $D_{\text{final}} \in \mathbb{R}^{H \times W}_{\ge 0}$ thỏa $\hat{N} = \sum_{x,y} D_{\text{final}}(x, y)$ (và tập 3 hộp mẫu đại diện tự động tìm được $\mathcal{E} = \{b_{\text{DAE}}, b_{\text{DGE}}, b_{\text{FCE}}\}$).
   - Các thách thức chính: cảnh vật thể đa kích thước (gần–xa), che khuất/chồng lấn, mật độ siêu dày hàng nghìn cá thể, và ảnh hiển vi y khoa có cấu trúc mô nền phức tạp.

4. **Mục 4 — Phương pháp giải quyết (`04_method.tex`)**
   - **4.1. Tổng quan kiến trúc CountZES Baseline:**
     - Trình bày ngắn gọn, rõ ràng luồng 3 giai đoạn đồng bộ thuật ngữ với slide:
       - *Giai đoạn 1 (`DAE`):* `CLIP` tạo bản đồ tương đồng ngữ nghĩa + `GroundingDINO` đề xuất hộp ứng viên → chọn hộp đầu theo tổ hợp độ tin cậy và entropy thấp (`20` bins) → tinh chỉnh bằng `SAM` (`SSES`) thu được $b_{\text{DAE}}$.
       - *Giai đoạn 2 (`DGE`):* Đếm thử với $b_{\text{DAE}}$ → trích đỉnh mật độ (`P2P`, ngưỡng $\mu + 2\sigma$) → `SAM` sinh ứng viên và lọc đơn cá thể ($B_{\text{single}}$, $1 < c < 2$) → đếm thử từng ứng viên & ước lượng mật độ hạt nhân (`KDE`) tìm $c_{\text{pseudo}}$ → chấm điểm $J_{\text{DGE}}(b_i)$ chọn $b_{\text{DGE}}$.
       - *Giai đoạn 3 (`FCE`):* Đếm thử với $b_{\text{DGE}}$ → `SAM` sinh ứng viên mới, loại hộp lồng nhau và lọc đơn cá thể → `AnyUp` phóng đặc trưng SAM lên $256 \times 256$ → phân cụm `Cosine K-means` ($k=2$) lấy cụm đa số $C_{\text{maj}}$ và tâm $\mu_{\text{maj}}$ → chọn $b_{\text{FCE}}$ → ghép bộ 3 mẫu $\{b_{\text{DAE}}, b_{\text{DGE}}, b_{\text{FCE}}\}$ cho bộ đếm 3-Shot tạo $D_{\text{final}}$.
     - Kèm **Hình 1**: Sơ đồ tổng quan pipeline 3 giai đoạn và đánh dấu rõ các điểm can thiệp của `SDES` và `SAM-MSC`.
   - **4.2. Phân tích hai hạn chế cốt lõi của Baseline:**
     - *Hạn chế 1 — Ứng viên dư thừa và mẫu trùng lặp:* Trung bình `31.11` hộp/ảnh (`FSC-147`) chồng lấn nhau ở Giai đoạn 2 làm lệch phân phối đồng thuận KDE; `18.66%` ảnh `FSC-147` có cặp mẫu cuối chồng lấn ($\text{IoU} \ge 0.5$), làm mất tính bổ trợ của 3-Shot (ví dụ `1053.jpg`: chỉ đếm `22/207`).
     - *Hạn chế 2 — Mask sai kích thước từ SAM 1 điểm mồi:* Do SAM ở Giai đoạn 2–3 chỉ nhận 1 điểm mồi nên dễ sinh 2 dạng lỗi đối nghịch: (a) *cắt gộp vùng rộng* ôm cả mảng mô chứa nhiều cá thể làm tụt mạnh số đếm (ví dụ `MBM 02.png`: `33.2/152`), hoặc (b) *cắt thiếu một mảnh nhỏ* bên trong vật thể/đốm nhiễu làm bộ đếm ước lượng vọt lên cao (ví dụ `MBM 27.png`: `260.1/139`).
   - **4.3. Đề xuất 1 — SDES (*Spatial-Scale Diverse Exemplar Selection*):**
     - *Can thiệp tại Giai đoạn 2:* (1) Lọc trùng lặp không gian (NMS) ngay sau bước lọc đơn cá thể $B_{\text{single}}$: sắp xếp ứng viên theo độ gần 1 cá thể $|\hat{c}(b_i) - 1|$ tăng dần, loại hộp có $\text{IoU} \ge \tau_{\text{IoU}}$ (`0.55`), giữ tối đa $K_{\max}$ (`15`) hộp độc lập; (2) Phạt chồng lấn với $b_{\text{DAE}}$ khi chấm điểm chọn $b_{\text{DGE}}$:
       $$J_{\text{DGE}}^{\text{SDES}}(b_i) = J_{\text{DGE}}(b_i) \cdot \Phi_{\text{spatial}}(b_i, \{b_{\text{DAE}}\}), \quad \Phi_{\text{spatial}}(b_i, \mathcal{E}) = \max\!\left(0.1,\; 1 - \lambda_{\text{IoU}} \max_{e \in \mathcal{E}} \text{IoU}(b_i, e)\right)$$
     - *Can thiệp tại Giai đoạn 3:* Chấm điểm đa dạng hóa chọn $b_{\text{FCE}}$ ngay sau `Cosine K-means` ($k=2$):
       $$S_{\text{FCE}}(b_i) = \max\!\big(0,\; s(v_i, \mu_{\text{maj}})\big) \cdot \Phi_{\text{spatial}}(b_i, \mathcal{E}) \cdot \Phi_{\text{scale}}(b_i, \mathcal{E})$$
       $$\Phi_{\text{scale}}(b_i, \mathcal{E}) = 1 + \lambda_{\text{scale}} \min\!\left(1,\; \min_{e \in \mathcal{E}} \left|\ln \frac{\text{Area}(b_i)}{\text{Area}(e)}\right|\right)$$
     - Giải thích ngắn sự đánh đổi ở miền $r < 1$ của $|\ln r|$ trên ảnh vật thể đồng đều kích thước → dẫn tự nhiên sang `SAM-MSC`.
     - Kèm **Hình 2** (`fig_sdes1_nms_push.png`) và **Hình 3** (`fig_sdes2_scale.png`).
   - **4.4. Đề xuất 2 — SAM-MSC (*SAM Mask Scale & Consistency*):**
     - *Bước 1 — Lọc kích thước ứng viên ở Giai đoạn 3 theo mẫu chuẩn $b_{\text{DGE}}$:* Chèn sau lọc đơn cá thể và trước `AnyUp & K-means`, chỉ giữ ứng viên thỏa:
       $$\frac{1}{\rho_{\text{area}}} \le \frac{\text{Area}(b_i)}{\text{Area}(b_{\text{DGE}})} \le \rho_{\text{area}} \quad \text{và} \quad \min(w_i, h_i) \ge \rho_{\text{side}} \cdot \min(w_{\text{DGE}}, h_{\text{DGE}})$$
       (với cơ chế an toàn giữ lại tập cũ nếu lọc hết).
     - *Bước 2 — Kiểm tra mật độ 3 mẫu cuối và cơ chế dùng lại `DGE`:* Tính mật độ trung bình bên trong 3 hộp mẫu trên $D_{\text{final}}$:
       $$\bar{c}_{\text{final}} = \frac{1}{3} \sum_{b \in \{b_{\text{DAE}}, b_{\text{DGE}}, b_{\text{FCE}}\}} \sum_{(x,y) \in b} D_{\text{final}}(x, y)$$
       Nếu $\bar{c}_{\text{final}} \in [u_{\min}, u_{\max}]$, giữ kết quả 3-Shot; nếu nằm ngoài khoảng hợp lệ và $b_{\text{DGE}}$ gọn cùng độ lệch $|C_{\text{DGE}} - c_{\text{pseudo}}| / c_{\text{pseudo}} \le 25\%$, dùng $C_{\text{DGE}}$ làm kết quả cuối.
     - Kèm **Hình 4** (`fig_msc1_zoom.png` bản đã căn chuẩn `506×505`) và **Hình 5** (`fig_msc2_walkthrough.png`).

5. **Mục 5 — Kết quả thực nghiệm (`05_experiments.tex`)**
   - **5.1. Bộ dữ liệu thực nghiệm:**
     - **FSC-147 (Test Split):** `1,190` ảnh thuộc `29` phân lớp hoàn toàn mới (trích từ `6,135` ảnh / `147` lớp, không trùng lớp khi huấn luyện); đa dạng cảnh thực tế, chênh lệch tỷ lệ gần–xa, chồng lấn và mật độ siêu dày.
     - **MBM (Modified Bone Marrow):** `44` ảnh hiển vi tế bào tủy xương (`600 × 600` px); kiểm chứng khả năng áp dụng trực tiếp sang ảnh y khoa mật độ dày có nền mô rộng mà không huấn luyện lại.
     - Kèm **Hình 6**: Ảnh mẫu minh họa hai bộ dữ liệu (`FSC-147` và `MBM`).
   - **5.2. Thiết lập thực nghiệm, siêu tham số & độ đo:**
     - **Mô hình nền đóng băng:** `GroundingDINO (Swin-T OGC)`, `SAM (ViT-H)`, `CLIP (ViT-B/32)`, `AnyUp`, bộ đếm `DSALVANet` cho `FSC-147` và `CounTR` (`FSC147.pth`) cho `MBM`.
     - **Tham số nền cố định của Baseline:** `box_threshold = 0.20`, `text_threshold = 0.15`, `SSES` bắt đầu ở phân vị `80%`, ngưỡng trích đỉnh mật độ `P2P` $\mu + 2\sigma$, lọc đơn cá thể $1 < c < 2$, `AnyUp` $256 \times 256$, `K-means` $k = 2$.
     - **Siêu tham số đề xuất (được nhóm tinh chỉnh qua thực nghiệm trước khi cố định cho đánh giá toàn bộ):**
       - `SDES`: $\tau_{\text{IoU}} = 0.55$, $K_{\max} = 15$, $\lambda_{\text{IoU}} = 0.6$, $\lambda_{\text{scale}} = 0.15$.
       - `SAM-MSC`: $\rho_{\text{area}} = 2.5$ (dải $[0.4, 2.5]$), $\rho_{\text{side}} = 0.75$, $[u_{\min}, u_{\max}] = [0.5, 2.5]$, ngưỡng lệch fallback $\le 25\%$.
     - **Độ đo đánh giá:** Công thức tường minh của **MAE** và **RMSE**.
   - **5.3. Tổ chức mã nguồn & lập trình:**
     - Bảng tóm tắt kiến trúc mã nguồn theo `ARCHITECTURE.md` (`countzes_core.py`, các script chạy đánh giá `countzes_fsc147.py` / `countzes_mbm.py`, tích hợp các module `GroundingDINO`, `SAM`, `DSALVANet`, `CounTR`, `AnyUp`, và ứng dụng minh họa trực quan `demo_app.py`), quy ước chuyển đổi hệ tọa độ `xyxy` ↔ `yxyx`, và cờ kích hoạt độc lập từng cải tiến để đối chứng sạch.
   - **5.4. Kết quả định lượng (Ablation Study):**
     - **Bảng kết quả chính** trên 100% `FSC-147 test` (`1,190` ảnh) và `MBM` (`44` ảnh) — 4 cấu hình chuẩn xác (không cột tốc độ):
       | Cấu hình | FSC-147 MAE ↓ | FSC-147 RMSE ↓ | MBM MAE ↓ | MBM RMSE ↓ |
       | :--- | :---: | :---: | :---: | :---: |
       | Baseline | `16.70` | `90.63` | `19.59` | `37.11` |
       | + SDES | **`16.35`** | **`87.88`** | `24.46` | `39.24` |
       | + SAM-MSC | `16.67` | `91.02` | `11.80` | `18.73` |
       | + SDES + SAM-MSC | `16.46` | `89.66` | **`11.66`** | **`18.68`** |
     - **Bảng chỉ số chẩn đoán cơ chế** (từ `ablation-tables.md`): số hộp ứng viên đi vào Giai đoạn 2 (`FSC-147: 31.11 → 9.99`, `MBM: 27.86 → 13.45`) và tỷ lệ ảnh có exemplar trùng lặp $\text{IoU} \ge 0.5$ (`FSC-147: 18.66% → 6.64%` / `7.98%`).
     - **Hình 7**: Biểu đồ cột trực quan so sánh `MAE` & `RMSE` giữa 4 cấu hình trên `FSC-147` và `MBM` (tự sinh bằng `matplotlib`).
     - Phân tích sâu 3 phát hiện: (1) `SDES` cải thiện rõ `FSC-147` nhưng dùng đơn lẻ trên `MBM` tăng sai số lên `24.46` do đặc tính dốc ở miền $r < 1$ của $|\ln r|$; (2) `SAM-MSC` giảm `40.5%` MAE và gần `50%` RMSE trên `MBM`; (3) Tổ hợp `SDES + SAM-MSC` khắc phục xung đột và vượt `Baseline` đồng thời trên cả hai tập.
   - **5.5. Phân tích định tính (Good & Bad Examples):**
     - **Good Examples:**
       - `FSC-147 1053.jpg` (`sheep`): Baseline `22` → `SDES + SAM-MSC` `182` (Thực tế `207`) — **Hình 8** (`fig_good_fsc_1053.png`).
       - `MBM 02.png` (`blood cells`): Baseline `33.2` → `SDES + SAM-MSC` `161.1` (Thực tế `152`) — **Hình 9** (`fig_good_mbm_02.png`).
     - **Bad Examples:**
       - `FSC-147 1123.jpg` (`markers`): Baseline `863` → `SDES + SAM-MSC` `866` (Thực tế `3,701`) — **Hình 10** (`fig_bad_fsc_1123.png`).
       - `MBM 37.png` (`blood cells`): Baseline `203.9` → `SDES + SAM-MSC` `203.2` (Thực tế `111`) — **Hình 11** (`fig_bad_mbm_37.png`).

6. **Mục 6 — Đánh giá tổng quan: Ưu điểm, Hạn chế & Kết luận (`06_evaluation.tex`)**
   - **Ưu điểm:** Không cần huấn luyện lại (*training-free*), dễ tích hợp vào pipeline sẵn có, cải thiện đồng thời cả dữ liệu tự nhiên đa tỷ lệ (`FSC-147`) và ảnh hiển vi mật độ dày (`MBM`), giải quyết triệt để hai điểm yếu cốt lõi của Baseline.
   - **Hạn chế còn tồn tại:** (1) Giới hạn độ phân giải đặc trưng của bộ đếm đóng băng khi gặp cảnh siêu dày đặc trên vài nghìn vật thể li ti (`1123.jpg`); (2) Lỗi dây chuyền khi cả mẫu `DAE` và `DGE` cùng hỏng ngay từ Giai đoạn 1–2 trên ảnh có nền mô loãng (`MBM 37.png`), khiến bước kiểm tra sau không còn mẫu chuẩn để khôi phục.
   - **Kết luận đóng góp chính:** Tóm tắt 3 đóng góp cốt lõi ngắn gọn, mạch lạc.

7. **Mục 7 — Tài liệu tham khảo (`references.bib`)**
   - Trích dẫn đầy đủ, chuẩn xác các công trình nền tảng đã sử dụng trong hệ thống: CountZES, SAM (Kirillov et al., ICCV 2023), GroundingDINO (Liu et al., ECCV 2024), CLIP (Radford et al., ICML 2021), CounTR (Liu et al., BMVC 2022), DSALVANet, AnyUp, FSC-147 (Ranjan et al., CVPR 2021), MBM (Kainz et al., 2015 / Paul Cohen et al.).

---

## 5. Danh mục Hình ảnh & Kế hoạch Nguồn Hình

> **Đường dẫn nguồn tài sản cục bộ đã xác minh (ngoài repo, sao chép vào `report/figures/` khi dựng):**
> - **8 hình phân tích đã dựng sẵn (`220 DPI`):** `C:\Users\duymi\.gemini\antigravity\brain\9e596604-c5d1-4473-8cc8-c022b31465be\scratch\v2_assets\`
> - **20 ảnh lưới giai đoạn (`2×4` stage grids) dùng để cắt trích sạch cho Hình 6:** `C:\Users\duymi\.gemini\antigravity\brain\9e596604-c5d1-4473-8cc8-c022b31465be\scratch\imgs\` (`fsc_base_1053.png`, `fsc_both_1123.png`, `mbm_base_02.png`, `mbm_sammsc_21.png`, v.v.)

| Hình | File trong `report/figures/` | Nguồn chính xác |
| :---: | :--- | :--- |
| Hình 1 | `fig_pipeline_overview.png` | **Sinh mới** bằng `report/scripts/build_report_figs.py` (sơ đồ 3 giai đoạn `DAE → DGE → FCE` + đánh dấu rõ vị trí can thiệp `SDES` & `SAM-MSC`, chữ lớn sắc nét `220 DPI`) |
| Hình 2 | `fig_sdes1_nms_push.png` | **Sao chép** từ `...\scratch\v2_assets\fig_sdes1_nms_push.png` |
| Hình 3 | `fig_sdes2_scale.png` | **Sao chép** từ `...\scratch\v2_assets\fig_sdes2_scale.png` |
| Hình 4 | `fig_msc1_zoom.png` | **Sao chép** từ `...\scratch\v2_assets\fig_msc1_zoom.png` *(bản đã căn chuẩn `506×505`)* |
| Hình 5 | `fig_msc2_walkthrough.png` | **Sao chép** từ `...\scratch\v2_assets\fig_msc2_walkthrough.png` |
| Hình 6 | `fig_datasets_samples.png` | **Sinh mới** bằng `report/scripts/build_report_figs.py`: trích ô `S1b` (ít khung đè nhất) từ `...\scratch\imgs\fsc_base_1053.png` (hoặc `fsc_base_1050.png`), `fsc_both_1123.png` và vùng mô sạch không overlay từ `mbm_sammsc_21.png` / `mbm_base_02.png` để minh họa 2 bộ dữ liệu `FSC-147` & `MBM` |
| Hình 7 | `fig_ablation_chart.png` | **Sinh mới** bằng `report/scripts/build_report_figs.py` (biểu đồ cột đôi `MAE` & `RMSE` trên `FSC-147` và `MBM` cho 4 cấu hình) |
| Hình 8 | `fig_good_fsc_1053.png` | **Sao chép** từ `...\scratch\v2_assets\fig_good_fsc_1053.png` |
| Hình 9 | `fig_good_mbm_02.png` | **Sao chép** từ `...\scratch\v2_assets\fig_good_mbm_02.png` |
| Hình 10 | `fig_bad_fsc_1123.png` | **Sao chép** từ `...\scratch\v2_assets\fig_bad_fsc_1123.png` *(tiêu đề đã chuẩn `866 / 3,701`)* |
| Hình 11 | `fig_bad_mbm_37.png` | **Sao chép** từ `...\scratch\v2_assets\fig_bad_mbm_37.png` |

---

## 6. Tiêu chí Kiểm chứng & Bàn giao (Verification)

1. Biên dịch thành công không lỗi nghiêm trọng bằng chuỗi lệnh `xelatex → bibtex → xelatex → xelatex` tạo ra `report/main.pdf`.
2. Kiểm tra log biên dịch: không có trích dẫn chưa định nghĩa (`?`), không có tham chiếu chéo hỏng (`??`), không có cảnh báo `Overfull \hbox` nghiêm trọng làm tràn lề trang.
3. Chuyển các trang PDF sang ảnh PNG (dùng `pypdfium2` hoặc `pymupdf` qua `uv run`) và kiểm tra trực quan từng trang bằng `read_file` để đảm bảo:
   - Trang bìa UIT căn cân đối, tiếng Việt hiển thị chuẩn dấu.
   - Mọi công thức, bảng số liệu và hình ảnh rõ nét, không bị cắt xén hay đẩy trôi sang trang trống vô lý.
   - Toàn bộ báo cáo không chứa bất kỳ từ cấm nào (`giây/ảnh`, `s/img`, `cache`, `GitHub`, `T4`, `L4`, `2a/2b`, `GGES`, `FRES`, `Morphological`).

---

## 7. Những quyết định để lại cho Builder

- Chọn font hệ thống Windows cài sẵn tương thích tốt nhất với `XeLaTeX` tiếng Việt (`Times New Roman` hoặc `Cambria` / `DejaVu Serif`) và xác minh hiển thị đầy đủ dấu tiếng Việt + ký hiệu toán học (`\Phi`, `\bar{c}`, `\text{IoU}`).
- Tinh chỉnh khoảng cách hình/bảng (`[htbp]`, `width=0.92\textwidth`, `\FloatBarrier`) để tránh trang bị trống nhiều.
- Chọn cách xử lý logo UIT trên trang bìa (chèn ảnh logo nếu có file cục bộ sẵn, hoặc bố cục quốc hiệu – tên trường chuẩn UIT không lỗi thiếu ảnh).
- Kiểm tra chính xác thông tin BibTeX (năm xuất bản, tác giả, hội nghị) từ `countzes.pdf` có sẵn trong thư mục gốc của repo nếu cần đối chiếu nguồn gốc của CountZES và DSALVANet.
