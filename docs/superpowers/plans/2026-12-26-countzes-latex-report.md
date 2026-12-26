# CountZES Final Report (LaTeX → PDF) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a complete, publication-grade Vietnamese LaTeX final project report (`report/main.pdf`) for the course *Thị giác máy tính nâng cao (`CS331.R11`)* at UIT covering all 7 required sections in `des.txt`.

**Architecture:** Modular `XeLaTeX` (`article`, 1-column A4) document in `report/` with centralized placeholder macros in `report/main.tex`, six chapter files in `report/sections/*.tex`, IEEEtran bibliography in `report/references.bib`, and 11 high-DPI figures (`report/figures/`) combining 8 verified pre-built diagrams with 3 newly generated figures from `report/scripts/build_report_figs.py`.

**Tech Stack:** `XeLaTeX`, `BibTeX` (`IEEEtran.bst`), `fontspec`, `polyglossia`, `booktabs`, `amsmath`/`amssymb`, `placeins`, `fancyhdr`, `hyperref`, Python (`uv run --with matplotlib --with pillow --with numpy --with pypdfium2`).

**Spec:** [docs/superpowers/specs/2026-12-26-countzes-report-design.md](file:///d:/UIT/CV/CountZES/docs/superpowers/specs/2026-12-26-countzes-report-design.md)

## Global Constraints

- Course metadata: `Thị giác máy tính nâng cao`, class code `CS331.R11`, `Trường Đại học Công nghệ Thông tin — ĐHQG TP.HCM (UIT)`.
- Scope locked to defended slides: `CountZES Baseline` → 2 core limitations → `SDES` + `SAM-MSC` → 100% `FSC-147 test` (`1,190` images / `29` classes) & `MBM` (`44` images) → Good/Bad Examples & Evaluation. Exclude dropped experiments (`CLIP Fix`, `MD-FCE`, `SMDF`) and repo bug-fix history.
- Member names, student IDs (MSSV), roles/tasks, completion percentages, and advisor name MUST remain clear placeholders centralized in `report/main.tex`.
- Expansion of `SAM-MSC` MUST be **`SAM Mask Scale & Consistency`** (never `Morphological`).
- Proposal hyperparameters (`SDES`: $\tau_{\text{IoU}}=0.55$, $K_{\max}=15$, $\lambda_{\text{IoU}}=0.6$, $\lambda_{\text{scale}}=0.15$; `SAM-MSC`: $\rho_{\text{area}}=2.5$, $\rho_{\text{side}}=0.75$, $[u_{\min}, u_{\max}]=[0.5, 2.5]$, fallback deviation $\le 25\%$) MUST be described as tuned empirically by the team before freezing for full-dataset evaluation; Baseline parameters remain fixed (`box_threshold=0.20`, `text_threshold=0.15`, `SSES` start `80%`, `P2P` $\mu+2\sigma$, `1 < c < 2`, `AnyUp 256×256`, `K-means k=2`).
- Zero banned terms anywhere in prose, tables, captions, or newly generated figures: `giây/ảnh`, `s/img`, `cache`, `sam_cache`, `GitHub`, `T4`, `L4`, `2a`, `2b`, `2c`, `3a`, `3b`, `S1b`, `S2b`, `GGES`, `FRES`, `Morphological`, `nhân tế bào`, `cầu chì`, `khóa cỡ`, `thước chuẩn hình thái`, `bù trừ hoàn hảo`, `nút thắt cổ chai`.
- Verified ground-truth metrics (must match verbatim):
  - `Baseline`: FSC-147 `16.70 / 90.63`, MBM `19.59 / 37.11`
  - `+ SDES`: FSC-147 `16.35 / 87.88`, MBM `24.46 / 39.24`
  - `+ SAM-MSC`: FSC-147 `16.67 / 91.02`, MBM `11.80 / 18.73`
  - `+ SDES + SAM-MSC`: FSC-147 `16.46 / 89.66`, MBM `11.66 / 18.68`
  - Diagnostics: S2 boxes `31.11 → 9.99` (FSC-147), `27.86 → 13.45` (MBM); overlap `IoU ≥ 0.5`: `18.66% → 6.64%` (`+SDES`) / `7.98%` (`+SDES+SAM-MSC`).
  - Qualitative: `1053.jpg` (`22 → 182 / 207`), `MBM 02.png` (`33.2 → 161.1 / 152`), `1123.jpg` (`863 → 866 / 3,701`), `MBM 37.png` (`203.9 → 203.2 / 111`).
- Windows PowerShell 5.1 shell rule: never chain commands with `&&` or `||`; use `;` with `$LASTEXITCODE` checks.

## Review Focus

1. **Missing Vietnamese/math glyphs in `XeLaTeX`:** Choosing a font lacking full Vietnamese diacritics (`ư, ơ, ệ, ễ, ỹ, đ`) or putting raw Unicode math arrows (`→`, `↓`, `×`) in `.tex` text can render empty boxes in PDF. *Pinned in Task 2 & Task 5 via `xelatex` log check (`Missing character`) + visual page check.*
2. **Broken or inconsistent placeholder macros:** Hardcoding member names or advisor strings in two places causes drift when the student edits them, and unescaped underscores inside macros break compilation. *Pinned in Task 2 via macro-only reference test across `main.tex` and `01_members.tex`.*
3. **Float drift & margin overflow (`Overfull \hbox`):** Wide 5-column tables or large figures without `\FloatBarrier` / `\textwidth` scaling can overflow margins or leave awkward half-blank pages. *Pinned in Task 4 & Task 5 via `.log` `Overfull \hbox` threshold check + visual PDF inspection.*
4. **Banned-term or stale-number leakage:** Accidentally carrying over `530/547`, `giây/ảnh`, `cache`, `GGES`, `FRES`, `Morphological`, or `nhân tế bào` into `.tex` prose or generated chart labels. *Pinned in Task 1 (figure script check) and Task 4 (automated regex lint across all `report/**/*.tex` and `report/scripts/*.py`).*
5. **LaTeX build artifact pollution in Git:** Compiling `main.tex` generates `.aux`, `.log`, `.out`, `.toc`, `.lof`, `.lot`, `.bbl`, `.blg` files that should not be tracked in commits. *Pinned in Task 2 (`report/.gitignore`) and Task 5 (`git status` clean-tree verification).*

---

### Task 1: Collect Verified Figures & Build Report-Specific Figures

**Files:**
- Create: `report/scripts/build_report_figs.py`
- Create: `report/figures/fig_pipeline_overview.png`
- Create: `report/figures/fig_datasets_samples.png`
- Create: `report/figures/fig_ablation_chart.png`
- Copy into `report/figures/`: `fig_sdes1_nms_push.png`, `fig_sdes2_scale.png`, `fig_msc1_zoom.png`, `fig_msc2_walkthrough.png`, `fig_good_fsc_1053.png`, `fig_good_mbm_02.png`, `fig_bad_fsc_1123.png`, `fig_bad_mbm_37.png` (from `C:\Users\duymi\.gemini\antigravity\brain\9e596604-c5d1-4473-8cc8-c022b31465be\scratch\v2_assets\`)

**Interfaces:**
- Consumes:
  - Pre-built PNGs at `C:\Users\duymi\.gemini\antigravity\brain\9e596604-c5d1-4473-8cc8-c022b31465be\scratch\v2_assets\`
  - Stage grid PNGs at `C:\Users\duymi\.gemini\antigravity\brain\9e596604-c5d1-4473-8cc8-c022b31465be\scratch\imgs\` (`fsc_base_1053.png`, `fsc_both_1123.png`, `mbm_sammsc_21.png`, `mbm_base_02.png`)
- Produces: 11 validated `220 DPI` PNG files in `report/figures/` consumed by `\includegraphics` in Tasks 3–4.

- [ ] **Step 1: Copy the 8 verified figures into `report/figures/`**

Create `report/figures/` and copy the 8 verified PNGs from `C:\Users\duymi\.gemini\antigravity\brain\9e596604-c5d1-4473-8cc8-c022b31465be\scratch\v2_assets\`. Verify all 8 exist and have non-zero size.

- [ ] **Step 2: Write `report/scripts/build_report_figs.py` to generate the 3 new report figures (`220 DPI`)**

Implement 3 functions in `report/scripts/build_report_figs.py`:
- `build_pipeline_overview()`: Clean horizontal 3-stage architecture diagram (`Input (Ảnh RGB + Text Prompt)` → `Giai đoạn 1: DAE` → `Giai đoạn 2: DGE` → `Giai đoạn 3: FCE` → `Đếm 3-Shot (D_final)`), with color-coded callout badges showing exact intervention points for **SDES** (NMS sau `B_single` + Phạt đè `DAE` ở GĐ2; Chấm điểm đa dạng `Φ_spatial · Φ_scale` ở GĐ3) and **SAM-MSC** (Lọc kích thước theo `DGE` ở GĐ3; Kiểm tra mật độ 3 mẫu `c̄_final` & dùng lại `DGE` ở cuối). Zero banned labels (`GGES`, `FRES`, `S1b`, `S2b`, `cache`).
- `build_datasets_samples()`: 3-panel clean visual figure introducing the two datasets: (a) `FSC-147 — Cảnh đa tỷ lệ (1053.jpg, 'sheep', GT=207)`, (b) `FSC-147 — Cảnh mật độ siêu dày (1123.jpg, 'markers', GT=3,701)`, (c) `MBM — Ảnh hiển vi tế bào tủy xương (02.png, 'blood cells', GT=152)` extracted cleanly using exact tissue/panel cropping from `...\scratch\imgs\` (`fsc_base_1053.png`, `fsc_both_1123.png`, clean upper tissue crop from `mbm_base_02.png` or `mbm_sammsc_21.png`).
- `build_ablation_chart()`: Clean 2×2 or 1×2 side-by-side grouped bar chart comparing `Baseline`, `+ SDES`, `+ SAM-MSC`, and `+ SDES + SAM-MSC` on `FSC-147` (`MAE: 16.70, 16.35, 16.67, 16.46`; `RMSE: 90.63, 87.88, 91.02, 89.66`) and `MBM` (`MAE: 19.59, 24.46, 11.80, 11.66`; `RMSE: 37.11, 39.24, 18.73, 18.68`) with exact numeric labels above each bar and best bars highlighted.

- [ ] **Step 3: Run `build_report_figs.py` and run automated asset integrity + banned-term check**

Run:
```powershell
uv run --with matplotlib --with pillow --with numpy python report/scripts/build_report_figs.py
```
Then verify all 11 PNGs exist in `report/figures/` with width `>= 1000 px`, and check `build_report_figs.py` contains zero banned terms.
Expected: All 11 PNGs pass resolution check; 0 banned-term hits.

- [ ] **Step 4: Visually inspect the 3 newly generated PNGs via `read_file`**

Call `read_file` on `report/figures/fig_pipeline_overview.png`, `report/figures/fig_datasets_samples.png`, and `report/figures/fig_ablation_chart.png`. Confirm zero text overlap, crisp Vietnamese diacritics, clean margins, and accurate numbers. Fix and re-verify if any defect appears.

- [ ] **Step 5: Commit Task 1**

```powershell
git add -- report/scripts/build_report_figs.py report/figures/
git commit -m "docs(report): add 11 high-DPI figures and figure generation script"
```

---

### Task 2: LaTeX Scaffold, UIT Cover, Centralized Placeholders, BibTeX & Chapter 1

**Files:**
- Create: `report/.gitignore`
- Create: `report/main.tex`
- Create: `report/references.bib`
- Create: `report/sections/01_members.tex`
- Create temporary minimal stubs for `report/sections/02_motivation.tex`..`06_evaluation.tex` (only `\section{...}` placeholder lines so `xelatex` compiles end-to-end cleanly in Task 2)

**Interfaces:**
- Produces:
  - Placeholder macros in `report/main.tex`: `\CourseName`, `\CourseCode`, `\AdvisorName`, `\MemberOneName`, `\MemberOneID`, `\MemberOneRole`, `\MemberOnePct`, `\MemberTwoName`, `\MemberTwoID`, `\MemberTwoRole`, `\MemberTwoPct`, `\MemberThreeName`, `\MemberThreeID`, `\MemberThreeRole`, `\MemberThreePct`.
  - Citation keys in `report/references.bib`: `siddiqui2025countzes`, `kirillov2023sam`, `liu2024groundingdino`, `radford2021clip`, `liu2022countr`, `dsalvanet`, `wimmer2025anyup`, `ranjan2021fsc147`, `kainz2015mbm`.
  - `\graphicspath{{figures/}}` configured in `report/main.tex` so section files reference figures by basename (`fig_pipeline_overview.png`).

- [ ] **Step 1: Create `report/.gitignore`**

Ignore LaTeX auxiliary files (`*.aux`, `*.log`, `*.out`, `*.toc`, `*.lof`, `*.lot`, `*.bbl`, `*.blg`, `*.fls`, `*.fdb_latexmk`, `*.synctex.gz`) while keeping `*.tex`, `*.bib`, `*.pdf`, `figures/*.png`, `scripts/*.py` tracked.

- [ ] **Step 2: Create `report/references.bib`**

Write clean IEEEtran BibTeX entries for all 9 references verified against `countzes.pdf` and standard CV literature:
- `siddiqui2025countzes` (Muhammad Ibraheem Siddiqui, Muhammad Haris Khan — *CountZES: Counting via Zero-Shot Exemplar Discovery and Selection*, arXiv:2512.16415)
- `kirillov2023sam` (SAM, ICCV 2023)
- `liu2024groundingdino` (GroundingDINO, ECCV 2024)
- `radford2021clip` (CLIP, ICML 2021)
- `liu2022countr` (CounTR, BMVC 2022)
- `dsalvanet` (DSALVANet — verify exact authors/year from `countzes.pdf` reference list before finalizing entry!)
- `wimmer2025anyup` (AnyUp — verify exact authors/year from `countzes.pdf` reference list!)
- `ranjan2021fsc147` (FSC-147 / FamNet, CVPR 2021)
- `kainz2015mbm` (MBM Bone Marrow dataset — verify exact citation from `countzes.pdf` reference list!)

- [ ] **Step 3: Create `report/main.tex` and `report/sections/01_members.tex` (+ minimal stubs for `02`–`06`)**

Configure `report/main.tex`:
- `\documentclass[12pt, a4paper]{article}`
- `fontspec` using `Times New Roman` (fallback `Cambria` if needed — verify with `xelatex` zero `Missing character` warnings on `ư, ơ, ệ, ễ, ỹ, đ`), `polyglossia` (`\setmainlanguage{vietnamese}`), `geometry` (`left=3cm, right=2cm, top=2.5cm, bottom=2.5cm`), `setspace` (`\onehalfspacing`), `amsmath`, `amssymb`, `graphicx`, `booktabs`, `array`, `tabularx`, `placeins`, `fancyhdr`, `tikz`, `hyperref` (clean navy link colors, no garish red boxes).
- Centralized `\newcommand` block at the very top of `main.tex` for all member/advisor placeholders.
- Formal UIT double-border title page (drawn cleanly with `tikz` overlay on `titlepage`) showing `ĐẠI HỌC QUỐC GIA TP. HỒ CHÍ MINH`, `TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN`, `BÁO CÁO ĐỒ ÁN MÔN HỌC`, `Thị giác máy tính nâng cao (CS331.R11)`, Vietnamese + English project title, Advisor placeholder, Student placeholder table, `TP. HỒ CHÍ MINH — 2026`.
- `\tableofcontents`, `\listoffigures`, `\listoftables`, then `\input{sections/01_members}` through `\input{sections/06_evaluation}`, followed by `\bibliographystyle{IEEEtran}` and `\bibliography{references}`.
- Write `report/sections/01_members.tex` with a clean `booktabs`/`tabularx` table consuming ONLY the centralized macros from `main.tex` + a brief note explaining how to fill in real values before submission.

- [ ] **Step 4: Compile skeleton with `xelatex` and check for missing Vietnamese glyphs & macro consistency**

Run from `report/`:
```powershell
Push-Location report; xelatex -interaction=nonstopmode main.tex; $rc = $LASTEXITCODE; Pop-Location; exit $rc
```
Check `report/main.log` for zero `Missing character` warnings and zero LaTeX errors; verify `01_members.tex` uses only the `\Member...` macros rather than hardcoded names.

- [ ] **Step 5: Commit Task 2**

```powershell
git add -- report/.gitignore report/main.tex report/references.bib report/sections/
git commit -m "docs(report): scaffold XeLaTeX UIT report, BibTeX, and member table"
```

---

### Task 3: Write Chapters 2, 3, and 4 (Motivation, Problem Statement & Methodology)

**Files:**
- Modify: `report/sections/02_motivation.tex`
- Modify: `report/sections/03_problem.tex`
- Modify: `report/sections/04_method.tex`

**Interfaces:**
- Consumes: Figures 1–5 (`fig_pipeline_overview.png`, `fig_sdes1_nms_push.png`, `fig_sdes2_scale.png`, `fig_msc1_zoom.png`, `fig_msc2_walkthrough.png`) from Task 1; BibTeX keys from Task 2.
- Produces: Section labels `\label{sec:motivation}`, `\label{sec:problem}`, `\label{sec:method}`, `\label{sec:sdes}`, `\label{sec:sammsc}`, equation labels `\label{eq:sdes_dge}`, `\label{eq:sdes_fce}`, `\label{eq:msc_gate}`, `\label{eq:msc_unit}`, and figure labels `\label{fig:pipeline}`, `\label{fig:sdes1}`, `\label{fig:sdes2}`, `\label{fig:msc1}`, `\label{fig:msc2}` referenced by Tasks 4–5.

- [ ] **Step 1: Write `report/sections/02_motivation.tex`**

Cover practical importance of object counting (agriculture, biomedical microscopy, retail/inventory), paradigm progression (`Class-Specific` → `FSOC` → `ZSC`), CountZES training-free paradigm (`\cite{siddiqui2025countzes}`), and team motivation for improving exemplar selection & mask consistency without retraining.

- [ ] **Step 2: Write `report/sections/03_problem.tex`**

Formalize Input ($I \in \mathbb{R}^{H \times W \times 3}$, text class prompt $T$, zero annotated exemplar boxes at inference) and Output ($\hat{N} = \sum_{x,y} D_{\text{final}}(x, y)$, density map $D_{\text{final}}$, discovered exemplar set $\mathcal{E} = \{b_{\text{DAE}}, b_{\text{DGE}}, b_{\text{FCE}}\}$), plus key real-world challenges (multi-scale perspective, occlusion/overlap, ultra-dense scenes, complex histology tissue backgrounds).

- [ ] **Step 3: Write `report/sections/04_method.tex`**

Write all 4 subsections cleanly with `\FloatBarrier` between major subsections:
- **4.1 Tổng quan CountZES Baseline:** 3-stage pipeline (`DAE` → `DGE` → `FCE` → `3-Shot`) with `\cite` to `CLIP`, `GroundingDINO`, `SAM`, `AnyUp`, `DSALVANet`, `CounTR`, embedding `fig_pipeline_overview.png` (`\label{fig:pipeline}`).
- **4.2 Hai hạn chế cốt lõi của Baseline:** (1) Ứng viên dư thừa & trùng lặp mẫu (`31.11` box/ảnh ở GĐ2, `18.66%` ảnh trùng lặp $\text{IoU} \ge 0.5$ trên FSC-147, ví dụ `1053.jpg` `22/207`); (2) Mask sai kích thước từ SAM 1 điểm mồi — cắt gộp vùng rộng (`MBM 02.png` `33.2/152`) và cắt thiếu một mảnh nhỏ bên trong vật thể (`MBM 27.png` `260.1/139`).
- **4.3 Đề xuất 1 — SDES (*Spatial-Scale Diverse Exemplar Selection*):** NMS GĐ2 ($\tau_{\text{IoU}}$, $K_{\max}$) + phạt chồng lấn `DAE` (`\label{eq:sdes_dge}`) + chấm điểm đa dạng `FCE` với $\Phi_{\text{spatial}}$ và $\Phi_{\text{scale}}$ (`\label{eq:sdes_fce}`), phân tích ngắn độ dốc của $|\ln r|$ ở miền $r < 1$ trên ảnh tế bào đồng đều kích thước; nhúng `fig_sdes1_nms_push.png` và `fig_sdes2_scale.png`.
- **4.4 Đề xuất 2 — SAM-MSC (*SAM Mask Scale & Consistency*):** Bước 1 lọc kích thước ứng viên GĐ3 theo mẫu chuẩn `DGE` (`\label{eq:msc_gate}`, cơ chế giữ tập cũ nếu lọc hết); Bước 2 kiểm tra mật độ trung bình 3 mẫu cuối $\bar{c}_{\text{final}}$ (`\label{eq:msc_unit}`) và cơ chế dùng lại `DGE` khi lệch $\le 25\%$ so với $c_{\text{pseudo}}$; nhúng `fig_msc1_zoom.png` và `fig_msc2_walkthrough.png`.

- [ ] **Step 4: Compile with `xelatex` + `bibtex` and verify Chapters 1–4**

Run `xelatex` → `bibtex` → `xelatex` inside `report/`. Verify zero LaTeX errors, zero missing glyphs, and all equations/figures in Chapters 2–4 resolve cleanly.

- [ ] **Step 5: Commit Task 3**

```powershell
git add -- report/sections/02_motivation.tex report/sections/03_problem.tex report/sections/04_method.tex
git commit -m "docs(report): write motivation, problem formulation, and methodology chapters"
```

---

### Task 4: Write Chapters 5 & 6 (Experiments, Programming, Quantitative/Qualitative Analysis & Evaluation)

**Files:**
- Modify: `report/sections/05_experiments.tex`
- Modify: `report/sections/06_evaluation.tex`

**Interfaces:**
- Consumes: Figures 6–11 (`fig_datasets_samples.png`, `fig_ablation_chart.png`, `fig_good_fsc_1053.png`, `fig_good_mbm_02.png`, `fig_bad_fsc_1123.png`, `fig_bad_mbm_37.png`) from Task 1; section & equation labels from Task 3; BibTeX keys from Task 2.
- Produces: Complete compilable report covering all 7 `des.txt` requirements.

- [ ] **Step 1: Write `report/sections/05_experiments.tex`**

Write all 5 subsections cleanly:
- **5.1 Bộ dữ liệu thực nghiệm:** `FSC-147 test` (`1,190` ảnh, `29` lớp mới chưa thấy lúc huấn luyện) và `MBM` (`44` ảnh hiển vi tế bào tủy xương `600×600`), nhúng `fig_datasets_samples.png`.
- **5.2 Thiết lập thực nghiệm, siêu tham số & độ đo:**
  - Mô hình nền đóng băng (`GroundingDINO Swin-T OGC`, `SAM ViT-H`, `CLIP ViT-B/32`, `AnyUp`, `DSALVANet` cho `FSC-147`, `CounTR` cho `MBM`).
  - Tham số nền cố định của Baseline (`box_threshold=0.20`, `text_threshold=0.15`, `SSES` từ phân vị `80%`, `P2P` $\mu + 2\sigma$, lọc đơn cá thể $1 < c < 2$, `AnyUp` $256 \times 256$, `K-means` $k=2$).
  - Bảng siêu tham số đề xuất (nêu rõ được nhóm tinh chỉnh/tune qua thực nghiệm trước khi cố định cho đánh giá toàn bộ): `SDES` ($\tau_{\text{IoU}}=0.55$, $K_{\max}=15$, $\lambda_{\text{IoU}}=0.6$, $\lambda_{\text{scale}}=0.15$) và `SAM-MSC` ($\rho_{\text{area}}=2.5$, $\rho_{\text{side}}=0.75$, $[u_{\min}, u_{\max}]=[0.5, 2.5]$, ngưỡng lệch $\le 25\%$).
  - Công thức tường minh của **MAE** và **RMSE**.
- **5.3 Tổ chức mã nguồn & lập trình:** Tóm tắt kiến trúc module từ `ARCHITECTURE.md` (`countzes_core.py`, script đánh giá `countzes_fsc147.py`, `countzes_mbm.py`, các bộ đếm `DSALVANet` / `CounTR`, ứng dụng minh họa `demo_app.py`), chuẩn hóa tọa độ `xyxy` ↔ `yxyx`, và cờ kích hoạt độc lập từng đề xuất giúp đối chứng công bằng.
- **5.4 Kết quả định lượng (Ablation Study):**
  - Bảng Ablation 4 cấu hình trên 100% `FSC-147` & `MBM` (khớp chính xác từng chữ số trong Global Constraints, không có cột tốc độ).
  - Bảng chỉ số chẩn đoán cơ chế (số box GĐ2 `31.11 → 9.99` / `27.86 → 13.45` và tỷ lệ trùng lặp `18.66% → 6.64%` / `7.98%`).
  - Nhúng `fig_ablation_chart.png` + phân tích 3 phát hiện chính (ưu thế `SDES` trên `FSC-147` & đánh đổi `24.46` trên `MBM`, hiệu quả giảm `40.5%` MAE / gần `50%` RMSE của `SAM-MSC`, và tác dụng bổ trợ của tổ hợp `SDES + SAM-MSC`).
- **5.5 Phân tích định tính (Good & Bad Examples):**
  - Good: `FSC-147 1053.jpg` (`22 → 182 / 207`, `fig_good_fsc_1053.png`) và `MBM 02.png` (`33.2 → 161.1 / 152`, `fig_good_mbm_02.png`).
  - Bad: `FSC-147 1123.jpg` (`863 → 866 / 3,701`, `fig_bad_fsc_1123.png`) và `MBM 37.png` (`203.9 → 203.2 / 111`, `fig_bad_mbm_37.png`).

- [ ] **Step 2: Write `report/sections/06_evaluation.tex`**

Write concise, honest synthesis:
- **6.1 Ưu điểm của giải pháp đề xuất:** *Training-free*, dễ tích hợp, cải thiện đồng thời cả cảnh tự nhiên đa tỷ lệ (`FSC-147`) và ảnh y khoa mật độ dày (`MBM`), giải thích chặt chẽ bằng cả định lượng lẫn định tính.
- **6.2 Hạn chế còn tồn tại:** (1) Giới hạn độ phân giải đặc trưng của bộ đếm khi gặp ảnh siêu dày vài nghìn cá thể li ti (`1123.jpg`); (2) Lỗi dây chuyền khi cả `DAE` và `DGE` đều hỏng từ Giai đoạn 1–2 trên nền mô loãng (`MBM 37.png`).
- **6.3 Kết luận:** Tóm gọn 3 đóng góp chính của nhóm.

- [ ] **Step 3: Full 4-pass compile (`xelatex → bibtex → xelatex → xelatex`) and automated lint checks**

Run full build inside `report/`:
```powershell
Push-Location report; xelatex -interaction=nonstopmode main.tex; bibtex main; xelatex -interaction=nonstopmode main.tex; xelatex -interaction=nonstopmode main.tex; $rc = $LASTEXITCODE; Pop-Location; exit $rc
```
Run automated Python audit across `report/main.tex`, `report/sections/*.tex`, `report/references.bib`, `report/scripts/build_report_figs.py`, and `report/main.log`:
1. Zero banned terms (`giây/ảnh`, `s/img`, `cache`, `GitHub`, `\bT4\b`, `\bL4\b`, `\bGGES\b`, `\bFRES\b`, `Morphological`, `nhân tế bào`, `cầu chì`, `khóa cỡ`, `bù trừ hoàn hảo`, `nút thắt cổ chai`, `530`, `547`).
2. Zero `LaTeX Warning: Reference .* undefined`, zero `LaTeX Warning: Citation .* undefined`, zero `Missing character` in `report/main.log`.
3. Report any `Overfull \hbox` wider than `10pt` so it is fixed immediately.

- [ ] **Step 4: Commit Task 4**

```powershell
git add -- report/sections/05_experiments.tex report/sections/06_evaluation.tex
git commit -m "docs(report): write experiments, qualitative analysis, and evaluation chapters"
```

---

### Task 5: Page-by-Page Visual PDF Verification, Polish & Final Commit

**Files:**
- Modify (if visual polish needed): `report/main.tex`, `report/sections/*.tex`, `report/scripts/build_report_figs.py`
- Verify & Commit: `report/main.pdf`

**Interfaces:**
- Consumes: Compiled `report/main.pdf` from Task 4.
- Produces: Visually verified final deliverable `report/main.pdf` ready for course submission.

- [ ] **Step 1: Render every page of `report/main.pdf` to PNG for visual QA**

Run a one-off Python script via `uv run --with pypdfium2 --with pillow` to render all pages of `report/main.pdf` into `C:\Users\duymi\.gemini\antigravity\brain\9e596604-c5d1-4473-8cc8-c022b31465be\scratch\report_pages\page_01.png`..`page_NN.png` (`scale=1.5`) and print total page count.

- [ ] **Step 2: Inspect rendered pages via `read_file`**

Inspect all rendered pages in parallel batches using `read_file`, checking specifically:
- Page 1 (UIT Cover): balanced double border, exact course name `Thị giác máy tính nâng cao — CS331.R11`, clean Vietnamese diacritics, neat placeholders.
- TOC / LOF / LOT & Chapter 1 table: proper Vietnamese labels (`Mục lục`, `Danh mục hình vẽ`, `Danh mục bảng biểu`), clean column wrapping.
- Chapters 2–6 & References: crisp equations, readable figures (`1`–`11`), zero clipped tables, zero giant awkward whitespace, clean IEEEtran reference formatting.

- [ ] **Step 3: Fix any layout/typography flaws found during visual QA and recompile**

Apply targeted fixes to `.tex` (e.g., figure widths, `\FloatBarrier`, column widths, line breaks), re-run the 4-pass `xelatex → bibtex → xelatex → xelatex` build, re-render affected pages, and re-verify via `read_file`.

- [ ] **Step 4: Verify clean Git tree (no auxiliary LaTeX junk) and commit final `report/main.pdf`**

Run `git status --short report/` to confirm `.gitignore` excludes all `.aux/.log/.out/.toc/.lof/.lot/.bbl/.blg` files, then commit:
```powershell
git add -- report/
git commit -m "docs(report): finalize and verify compiled CS331.R11 PDF report"
```
