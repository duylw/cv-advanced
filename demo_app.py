"""Interactive Gradio Web Demo for CountZES / CountZES+ (SDES + SAM-MSC)."""

import argparse
import html
import os
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import cv2
import gradio as gr
import numpy as np
import torch

from CounTR import models_mae_cross
from DSALVANet.utils.model_helper import build_model
from countzes_core import (
    load_class_map,
    load_pipeline_models,
    run_countzes_on_image,
)

_GPU_LOCK = threading.Lock()
_MODELS: Optional[Dict[str, object]] = None
_ACTIVE_FSOC: Optional[str] = None
_CONFIG: Dict[str, object] = {}

_CUSTOM_CSS = """
<style>
.cz-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #1d4ed8 100%);
    color: #f8fafc;
    padding: 18px 24px;
    border-radius: 14px;
    margin-bottom: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.16);
}
.cz-title {
    font-size: 1.65rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0;
    color: #ffffff;
}
.cz-sub {
    font-size: 0.92rem;
    color: #cbd5e1;
    margin-top: 4px;
}
.cz-badges {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
}
.cz-badge {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.22);
    color: #f1f5f9;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}
.cz-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
    margin-bottom: 10px;
}
.cz-kpi-card {
    background: #111827 !important;
    border: 1px solid #334155 !important;
    border-radius: 14px;
    padding: 16px 20px;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
}
.cz-kpi-card.ours {
    border-left: 5px solid #3b82f6 !important;
    background: linear-gradient(135deg, #0f172a 0%, #172554 100%) !important;
}
.cz-kpi-card.base {
    border-left: 5px solid #94a3b8 !important;
    background: #1e293b !important;
}
.cz-kpi-label {
    font-size: 0.78rem !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8 !important;
    margin-bottom: 4px;
}
.cz-kpi-value-row {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
}
.cz-kpi-value {
    font-size: 2.7rem !important;
    font-weight: 800 !important;
    line-height: 1.05;
    color: #f8fafc !important;
}
.cz-kpi-card.ours .cz-kpi-value {
    color: #60a5fa !important;
}
.cz-kpi-time {
    font-size: 0.84rem !important;
    font-weight: 600 !important;
    color: #e2e8f0 !important;
    background: rgba(255, 255, 255, 0.12) !important;
    border: 1px solid rgba(255, 255, 255, 0.16);
    padding: 3px 11px;
    border-radius: 999px;
}
.cz-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 10px;
}
.cz-pill {
    font-size: 0.76rem !important;
    font-weight: 600 !important;
    color: #e2e8f0 !important;
    background: rgba(255, 255, 255, 0.10) !important;
    border: 1px solid rgba(255, 255, 255, 0.14);
    padding: 3px 9px;
    border-radius: 8px;
}
.cz-pill.accent {
    background: rgba(59, 130, 246, 0.28) !important;
    border-color: rgba(96, 165, 250, 0.45) !important;
    color: #bfdbfe !important;
}
.cz-error {
    background: #fef2f2;
    border: 1px solid #fecaca;
    color: #991b1b;
    padding: 14px 18px;
    border-radius: 12px;
    font-size: 0.92rem;
}
</style>
"""

_HEADER_HTML = (
    _CUSTOM_CSS
    + """
<div class="cz-header">
  <div>
    <div class="cz-title">CountZES+</div>
    <div class="cz-sub">Zero-Shot Object Counting &nbsp;·&nbsp; DAE → DGE → FCE</div>
  </div>
  <div class="cz-badges">
    <span class="cz-badge">Training-Free</span>
    <span class="cz-badge">SDES + SAM-MSC</span>
  </div>
</div>
"""
)

_EMPTY_KPI_HTML = """
<div class="cz-kpi-grid">
  <div class="cz-kpi-card ours">
    <div class="cz-kpi-label">Predicted Count</div>
    <div class="cz-kpi-value-row">
      <div class="cz-kpi-value">—</div>
      <div class="cz-kpi-time">Ready</div>
    </div>
  </div>
</div>
"""


def _build_demo_args(
    fsoc: str,
    sdes: bool,
    sam_msc: bool,
    sam_type: str = "vit_h",
    ckpt: Optional[str] = None,
    weight: str = "./DSALVANet/checkpoints/checkpoint_200.pth",
    countr_ckpt: str = "./CounTR/output_allnew_dir/FSC147.pth",
) -> SimpleNamespace:
    """Create an args namespace matching the GitHub Base / CountZES+ configuration."""
    return SimpleNamespace(
        data="./data",
        outdir="demo",
        ckpt=ckpt,
        sam_type=sam_type,
        ref_idx="00",
        visualize=False,
        fsoc=fsoc,
        weight=weight,
        countr_ckpt=countr_ckpt,
        box_threshold=0.20,
        text_threshold=0.15,
        sses_start_percentile=80,
        fix_sses_inversion=False,
        single_instance_mode="paper",
        clip_sim_mode="raw",
        clip_no_crop=False,
        max_images=0,
        sample_mode="first",
        sample_seed=42,
        stage_samples=0,
        sdes=sdes,
        sdes_iou_thr=0.55,
        sdes_max_keep=15,
        sdes_lambda_iou=0.6,
        sdes_lambda_scale=0.15,
        md_fce=False,
        md_fce_gamma=1.0,
        smdf=False,
        smdf_sigma_u=0.5,
        smdf_priors=[0.20, 0.25, 0.55],
        sam_msc=sam_msc,
        sam_msc_area_ratio=2.5,
        sam_msc_min_side_ratio=0.75,
        sam_msc_unit_range=[0.50, 2.50],
    )


def _ensure_counter_loaded(fsoc: str) -> None:
    """Lazy-swap the counter model on GPU if the user switches DSALVANet <-> CounTR."""
    global _MODELS, _ACTIVE_FSOC
    if _MODELS is None:
        init_args = _build_demo_args(
            fsoc=fsoc,
            sdes=True,
            sam_msc=True,
            sam_type=str(_CONFIG["sam_type"]),
            ckpt=_CONFIG["ckpt"],
            weight=str(_CONFIG["weight"]),
            countr_ckpt=str(_CONFIG["countr_ckpt"]),
        )
        _MODELS = load_pipeline_models(init_args)
        _ACTIVE_FSOC = fsoc
        return

    if _ACTIVE_FSOC == fsoc:
        return

    device = _MODELS["device"]
    old_counter = _MODELS.get("counter")
    if old_counter is not None:
        del old_counter
        _MODELS["counter"] = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"======> Switching Counter Backend: {_ACTIVE_FSOC} -> {fsoc}")
    if fsoc == "countr":
        counter_model = models_mae_cross.__dict__["mae_vit_base_patch16"](
            norm_pix_loss="store_true"
        )
        counter_model.to(device)
        checkpoint = torch.load(str(_CONFIG["countr_ckpt"]), map_location="cpu")
        counter_model.load_state_dict(checkpoint["model"], strict=False)
        counter_model.eval()
    elif fsoc == "DSALVANet":
        counter_model = build_model(str(_CONFIG["weight"]), device)
    else:
        raise ValueError(f"Unsupported counter backend: {fsoc}")

    _MODELS["counter"] = counter_model
    _ACTIVE_FSOC = fsoc


def _draw_box(
    img: np.ndarray,
    box,
    color: Tuple[int, int, int],
    label: Optional[str] = None,
    thickness: int = 2,
) -> None:
    if box is None or len(box) != 4:
        return
    h_img, w_img = img.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0 = max(0, min(w_img - 1, x0)), max(0, min(h_img - 1, y0))
    x1, y1 = max(0, min(w_img - 1, x1)), max(0, min(h_img - 1, y1))
    cv2.rectangle(img, (x0, y0), (x1, y1), color, thickness)
    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.50
        (tw, th), baseline = cv2.getTextSize(label, font, scale, 1)
        ty_top = y0 - th - 6
        if ty_top < 0:
            ty_top = min(h_img - th - 6, y0 + 2)
        tx_left = min(max(0, x0), max(0, w_img - tw - 6))
        cv2.rectangle(
            img,
            (tx_left, ty_top),
            (tx_left + tw + 6, ty_top + th + baseline + 4),
            color,
            -1,
        )
        # Pick dark text on bright colors, white text on dark colors
        lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
        txt_col = (15, 23, 42) if lum > 150 else (255, 255, 255)
        cv2.putText(
            img,
            label,
            (tx_left + 3, ty_top + th + 2),
            font,
            scale,
            txt_col,
            1,
            cv2.LINE_AA,
        )


def _draw_points(img: np.ndarray, points, color: Tuple[int, int, int] = (255, 255, 255)) -> None:
    for pt in points or []:
        px, py = int(pt[0]), int(pt[1])
        cv2.circle(img, (px, py), 4, color, -1)
        cv2.circle(img, (px, py), 5, (0, 0, 0), 1)


def _overlay_heatmap(
    img_rgb: np.ndarray, scalar_map: Optional[np.ndarray], alpha: float = 0.45
) -> np.ndarray:
    if scalar_map is None:
        return img_rgb.copy()
    m = scalar_map.astype(np.float32)
    m_min, m_max = float(m.min()), float(m.max())
    m_norm = (m - m_min) / (m_max - m_min) if m_max > m_min else np.zeros_like(m)
    if m_norm.shape[:2] != img_rgb.shape[:2]:
        m_norm = cv2.resize(
            m_norm, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_LINEAR
        )
    heat_bgr = cv2.applyColorMap((m_norm * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * img_rgb.astype(np.float32) + alpha * heat_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def _render_step_images(
    dbg: Dict[str, object],
    vis_output_bgr: np.ndarray,
    pred_count,
) -> List[Tuple[np.ndarray, str]]:
    """Build 4 full-context RGB step images: raw candidates -> filtered/clustered -> 3 labeled exemplars."""
    img_rgb: np.ndarray = dbg["img_rgb"]

    # Step 1: Stage 1 (DAE) - CLIP similarity + ALL GDINO proposals (yellow) + SAM mask & DAE (green)
    s1_vis = _overlay_heatmap(img_rgb, dbg.get("sim_clip"), alpha=0.35)
    if dbg.get("dae_mask") is not None:
        mask_bool = np.asarray(dbg["dae_mask"], dtype=bool)
        if mask_bool.shape[:2] == s1_vis.shape[:2]:
            s1_vis[mask_bool] = (
                0.60 * s1_vis[mask_bool] + 0.40 * np.array([0, 255, 100])
            ).astype(np.uint8)
    for b in dbg.get("gdino_boxes", []):
        _draw_box(s1_vis, b, (255, 220, 0), None, 1)
    _draw_box(s1_vis, dbg.get("initial_box"), (255, 140, 0), "init", 2)
    _draw_box(s1_vis, dbg.get("dae"), (0, 230, 118), "DAE", 3)
    s1_cap = f"1. DAE · {len(dbg.get('gdino_boxes', []))} GDINO cands → DAE (green)"

    # Step 2: Stage 2 (DGE) - Density(DAE) + P2P peaks + ALL raw cands (gray) + SDES kept (cyan) + DGE (blue)
    s2_vis = _overlay_heatmap(img_rgb, dbg.get("density_stage2"), alpha=0.40)
    for b in dbg.get("box_list_stage2", []):
        _draw_box(s2_vis, b, (180, 180, 180), None, 1)
    for b in dbg.get("single_instance_boxes1", []):
        _draw_box(s2_vis, b, (0, 229, 255), None, 2)
    _draw_points(s2_vis, dbg.get("point_prompts_stage2"))
    _draw_box(s2_vis, dbg.get("dge"), (59, 130, 246), "DGE", 3)
    raw_n = len(dbg.get("box_list_stage2", []))
    pre_n = dbg.get("single1_pre_sdes_n", len(dbg.get("single_instance_boxes1", [])))
    post_n = len(dbg.get("single_instance_boxes1", []))
    s2_tag = f"SDES {pre_n}→{post_n}" if dbg.get("sdes", False) else f"{post_n}/{raw_n} kept"
    s2_cap = f"2. DGE · {s2_tag} (gray=raw, cyan=kept) · KDE={dbg.get('pseudo_gt_count')}"

    # Step 3: Stage 3 (FCE) - Density(DGE) + filtered cands (gray) + 2-Means clusters (orange/magenta) + FCE (red)
    s3_vis = _overlay_heatmap(img_rgb, dbg.get("density_stage3"), alpha=0.40)
    for b in dbg.get("filtered_boxes", []):
        _draw_box(s3_vis, b, (180, 180, 180), None, 1)
    for b, lbl in zip(dbg.get("single_instance_boxes", []), dbg.get("kmeans_labels", [])):
        col = (255, 165, 0) if lbl == 0 else (232, 121, 249)
        _draw_box(s3_vis, b, col, f"c{lbl}", 2)
    _draw_points(s3_vis, dbg.get("point_prompts_stage3"))
    _draw_box(s3_vis, dbg.get("fce"), (239, 68, 68), "FCE", 3)
    filt_n = len(dbg.get("filtered_boxes", []))
    s3_n = len(dbg.get("single_instance_boxes", []))
    s3_cap = f"3. FCE · {s3_n}/{filt_n} in 2-Means (c0/c1) → FCE (red)"

    # Step 4: Final Density Output - Show density + ALL 3 color-coded & labeled exemplars [DAE, DGE, FCE]
    # Re-render clean density overlay without identical yellow boxes so each exemplar keeps its identity color
    s4_vis = cv2.cvtColor(vis_output_bgr, cv2.COLOR_BGR2RGB)
    # Draw clean labeled boxes on top matching Step 1-3 colors
    if dbg.get("sam_msc_fallback", False):
        _draw_box(s4_vis, dbg.get("dae"), (160, 160, 160), "DAE(skip)", 1)
        _draw_box(s4_vis, dbg.get("fce"), (160, 160, 160), "FCE(skip)", 1)
        _draw_box(s4_vis, dbg.get("dge"), (59, 130, 246), "DGE (SAM-MSC)", 3)
        s4_cap = f"4. Final · SAM-MSC fallback → DGE | Pred = {pred_count}"
    else:
        _draw_box(s4_vis, dbg.get("dae"), (0, 230, 118), "DAE", 2)
        _draw_box(s4_vis, dbg.get("dge"), (59, 130, 246), "DGE", 2)
        _draw_box(s4_vis, dbg.get("fce"), (239, 68, 68), "FCE", 2)
        s4_cap = f"4. Final · [DAE, DGE, FCE] | Pred = {pred_count}"

    return [
        (s1_vis, s1_cap),
        (s2_vis, s2_cap),
        (s3_vis, s3_cap),
        (s4_vis, s4_cap),
    ]


def _prepare_temp_image(image_pil, max_side: int = 1024) -> Tuple[str, Tuple[int, int]]:
    """Save uploaded PIL image to a temporary PNG, capping longest side to avoid OOM on T4."""
    img_rgb = image_pil.convert("RGB")
    w, h = img_rgb.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        img_rgb = img_rgb.resize((new_w, new_h))
    fd, tmp_path = tempfile.mkstemp(prefix="countzes_demo_", suffix=".png")
    os.close(fd)
    img_rgb.save(tmp_path)
    return tmp_path, img_rgb.size


def _format_count_display(val) -> str:
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    try:
        f = float(val)
        return str(int(f)) if f.is_integer() else f"{f:.1f}"
    except (TypeError, ValueError):
        return html.escape(str(val))


def _render_kpi_card(
    title: str,
    card_cls: str,
    dbg: Dict[str, object],
    count,
    elapsed: float,
) -> str:
    pre_n = dbg.get("single1_pre_sdes_n", len(dbg.get("single_instance_boxes1", [])))
    post_n = len(dbg.get("single_instance_boxes1", []))
    max_iou = dbg.get("exemplar_max_iou", "-")
    fallback = dbg.get("sam_msc_fallback", False)

    pills = [
        f'<span class="cz-pill">S2→KDE→S3: {_format_count_display(dbg.get("count_stage2"))} → {_format_count_display(dbg.get("pseudo_gt_count"))} → {_format_count_display(dbg.get("count_stage3"))}</span>',
        f'<span class="cz-pill">Cands: {pre_n}→{post_n}</span>',
        f'<span class="cz-pill">IoU: {max_iou}</span>',
    ]
    if fallback:
        pills.append('<span class="cz-pill accent">SAM-MSC Fallback</span>')

    return (
        f'<div class="cz-kpi-card {card_cls}">'
        f'  <div class="cz-kpi-label">{html.escape(title)}</div>'
        f'  <div class="cz-kpi-value-row">'
        f'    <div class="cz-kpi-value">{_format_count_display(count)}</div>'
        f'    <div class="cz-kpi-time">{elapsed:.2f}s</div>'
        f'  </div>'
        f'  <div class="cz-pills">{"".join(pills)}</div>'
        f'</div>'
    )


def _format_diag_row(label: str, dbg: Dict[str, object], count, elapsed: float) -> str:
    pre_n = dbg.get("single1_pre_sdes_n", len(dbg.get("single_instance_boxes1", [])))
    post_n = len(dbg.get("single_instance_boxes1", []))
    return (
        f"| {label} | **{_format_count_display(count)}** | {elapsed:.2f}s | "
        f"{_format_count_display(dbg.get('count_stage2'))} / {_format_count_display(dbg.get('pseudo_gt_count'))} / {_format_count_display(dbg.get('count_stage3'))} | "
        f"{pre_n} → {post_n} | {dbg.get('exemplar_max_iou', '-')} | {dbg.get('ex_unit_final_raw', '-')} | "
        f"{'Yes' if dbg.get('sam_msc_fallback') else 'No'} |"
    )


def _build_details_table(rows: List[str], w: int, h: int, fsoc: str, class_name: str) -> str:
    header = (
        f"`{w}×{h}` · `{fsoc}` · `\"{class_name}\"`\n\n"
        "| Mode | Pred | Time | S2 / KDE / S3 | Cands | Max IoU | Unit Dens | Fallback |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n"
    )
    return header + "\n".join(rows)


def run_demo_inference(image_pil, class_name: str, mode: str, fsoc: str):
    """Gradio callback: run Baseline, Ours (SDES + SAM-MSC), or Compare Both."""
    if image_pil is None:
        return '<div class="cz-error">Please upload an image first.</div>', [], ""
    clean_class = (class_name or "").strip()
    if not clean_class:
        return '<div class="cz-error">Please enter a class name (e.g. apples, cars, blood cells).</div>', [], ""

    tmp_path = None
    try:
        tmp_path, (w, h) = _prepare_temp_image(image_pil, max_side=int(_CONFIG["max_side"]))
        with _GPU_LOCK:
            _ensure_counter_loaded(fsoc)
            assert _MODELS is not None

            if mode == "Compare Both":
                base_args = _build_demo_args(
                    fsoc=fsoc,
                    sdes=False,
                    sam_msc=False,
                    sam_type=str(_CONFIG["sam_type"]),
                    ckpt=_CONFIG["ckpt"],
                    weight=str(_CONFIG["weight"]),
                    countr_ckpt=str(_CONFIG["countr_ckpt"]),
                )
                t0 = time.perf_counter()
                vis_base, cnt_base, dbg_base = run_countzes_on_image(
                    tmp_path, os.path.basename(tmp_path), clean_class, _MODELS, base_args, return_debug=True
                )
                t_base = time.perf_counter() - t0

                ours_args = _build_demo_args(
                    fsoc=fsoc,
                    sdes=True,
                    sam_msc=True,
                    sam_type=str(_CONFIG["sam_type"]),
                    ckpt=_CONFIG["ckpt"],
                    weight=str(_CONFIG["weight"]),
                    countr_ckpt=str(_CONFIG["countr_ckpt"]),
                )
                t1 = time.perf_counter()
                vis_ours, cnt_ours, dbg_ours = run_countzes_on_image(
                    tmp_path, os.path.basename(tmp_path), clean_class, _MODELS, ours_args, return_debug=True
                )
                t_ours = time.perf_counter() - t1

                kpi_html = (
                    '<div class="cz-kpi-grid">'
                    + _render_kpi_card("Ours (SDES + SAM-MSC)", "ours", dbg_ours, cnt_ours, t_ours)
                    + _render_kpi_card("Baseline (CountZES)", "base", dbg_base, cnt_base, t_base)
                    + "</div>"
                )
                steps = _render_step_images(dbg_ours, vis_ours, _format_count_display(cnt_ours))
                base_final_rgb = cv2.cvtColor(vis_base, cv2.COLOR_BGR2RGB)
                steps.append((base_final_rgb, f"Baseline Final · {_format_count_display(cnt_base)}"))
                details = _build_details_table(
                    [
                        _format_diag_row("Ours", dbg_ours, cnt_ours, t_ours),
                        _format_diag_row("Baseline", dbg_base, cnt_base, t_base),
                    ],
                    w,
                    h,
                    fsoc,
                    clean_class,
                )
                return kpi_html, steps, details

            use_ours = mode.startswith("Ours")
            run_args = _build_demo_args(
                fsoc=fsoc,
                sdes=use_ours,
                sam_msc=use_ours,
                sam_type=str(_CONFIG["sam_type"]),
                ckpt=_CONFIG["ckpt"],
                weight=str(_CONFIG["weight"]),
                countr_ckpt=str(_CONFIG["countr_ckpt"]),
            )
            t0 = time.perf_counter()
            vis_out, cnt, dbg = run_countzes_on_image(
                tmp_path, os.path.basename(tmp_path), clean_class, _MODELS, run_args, return_debug=True
            )
            elapsed = time.perf_counter() - t0

            title = "Ours (SDES + SAM-MSC)" if use_ours else "Baseline (CountZES)"
            card_cls = "ours" if use_ours else "base"
            kpi_html = (
                '<div class="cz-kpi-grid">'
                + _render_kpi_card(title, card_cls, dbg, cnt, elapsed)
                + "</div>"
            )
            steps = _render_step_images(dbg, vis_out, _format_count_display(cnt))
            details = _build_details_table(
                [_format_diag_row("Ours" if use_ours else "Baseline", dbg, cnt, elapsed)],
                w,
                h,
                fsoc,
                clean_class,
            )
            return kpi_html, steps, details

    except Exception as exc:
        err_html = f'<div class="cz-error"><b>{html.escape(type(exc).__name__)}:</b> {html.escape(str(exc))}</div>'
        return err_html, [], ""
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _discover_demo_examples() -> List[List[str]]:
    """Auto-discover lightweight sample images on EC2 (FSC-147 / MBM) if present."""
    examples: List[List[str]] = []
    fsc_img_dir = os.path.join("data", "FSC-147", "images_384_VarV2")
    fsc_cls_file = os.path.join("data", "FSC-147", "ImageClasses_FSC147.txt")
    if os.path.isdir(fsc_img_dir) and os.path.isfile(fsc_cls_file):
        cls_map = load_class_map(fsc_cls_file)
        preferred = ["2204.jpg", "4062.jpg", "2243.jpg"]
        picked = set()
        for fn in preferred:
            p = os.path.join(fsc_img_dir, fn)
            if os.path.isfile(p) and fn in cls_map:
                examples.append([p, cls_map[fn], "Ours (SDES + SAM-MSC)", "DSALVANet"])
                picked.add(fn)
        if len(examples) < 3:
            for fn in sorted(os.listdir(fsc_img_dir)):
                if fn in picked or not fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                if fn in cls_map:
                    examples.append([os.path.join(fsc_img_dir, fn), cls_map[fn], "Ours (SDES + SAM-MSC)", "DSALVANet"])
                if len(examples) >= 3:
                    break

    mbm_dir = os.path.join("data", "mbm", "Images", "blood cells")
    if os.path.isdir(mbm_dir):
        for fn in ["02.png", "34.png"]:
            p = os.path.join(mbm_dir, fn)
            if os.path.isfile(p):
                examples.append([p, "blood cells", "Ours (SDES + SAM-MSC)", "countr"])
                break
    return examples


def build_gradio_app() -> gr.Blocks:
    examples = _discover_demo_examples()
    with gr.Blocks(title="CountZES+ Demo") as demo:
        gr.HTML(_HEADER_HTML)
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=320):
                in_img = gr.Image(type="pil", label="Image", height=320)
                in_text = gr.Textbox(
                    label="Target Class",
                    placeholder="apples, cars, sheep, blood cells...",
                )
                with gr.Row():
                    in_mode = gr.Dropdown(
                        choices=[
                            "Ours (SDES + SAM-MSC)",
                            "Baseline (CountZES)",
                            "Compare Both",
                        ],
                        value="Ours (SDES + SAM-MSC)",
                        label="Method",
                    )
                    in_fsoc = gr.Dropdown(
                        choices=["DSALVANet", "countr"],
                        value=str(_CONFIG.get("fsoc", "DSALVANet")),
                        label="Counter",
                    )
                run_btn = gr.Button("Count Objects", variant="primary", size="lg")

            with gr.Column(scale=7, min_width=480):
                out_kpi = gr.HTML(_EMPTY_KPI_HTML)
                out_gallery = gr.Gallery(
                    label="Pipeline Stages",
                    show_label=False,
                    columns=2,
                    height="auto",
                    object_fit="contain",
                )
                with gr.Accordion("Details", open=False):
                    out_details = gr.Markdown()

        run_btn.click(
            fn=run_demo_inference,
            inputs=[in_img, in_text, in_mode, in_fsoc],
            outputs=[out_kpi, out_gallery, out_details],
        )

        if examples:
            gr.Examples(
                examples=examples,
                inputs=[in_img, in_text, in_mode, in_fsoc],
                label="Samples",
            )
    return demo


def parse_args():
    parser = argparse.ArgumentParser(description="Gradio Web Demo for CountZES / CountZES+")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    parser.add_argument("--fsoc", type=str, default="DSALVANet", choices=["DSALVANet", "countr"])
    parser.add_argument("--sam_type", type=str, default="vit_h", choices=["vit_h", "vit_l", "vit_b", "vit_t"])
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("-w", "--weight", type=str, default="./DSALVANet/checkpoints/checkpoint_200.pth")
    parser.add_argument("--countr_ckpt", type=str, default="./CounTR/output_allnew_dir/FSC147.pth")
    parser.add_argument("--max_side", type=int, default=1024, help="Resize uploaded images if longest side exceeds this.")
    return parser.parse_args()


def main():
    args = parse_args()
    _CONFIG.update(
        {
            "fsoc": args.fsoc,
            "sam_type": args.sam_type,
            "ckpt": args.ckpt,
            "weight": args.weight,
            "countr_ckpt": args.countr_ckpt,
            "max_side": args.max_side,
        }
    )
    print("======> Preloading CountZES+ models onto GPU...")
    _ensure_counter_loaded(args.fsoc)
    print("======> Models ready! Starting Gradio server...")
    app = build_gradio_app()
    app.queue(max_size=8).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
