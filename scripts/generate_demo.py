"""Generate captioned VigilRT demo video frames, animated README GIF, and architecture card.

Reads real scenario traces from `data/replays/` and renders a smooth, 1280x720
captioned product walkthrough covering:
  1. Problem & White-Box Architecture Intro
  2. O(N) Hardware Feasibility & Live CLI Output
  3. Neural Oscilloscope: Indirect Prompt Hijack -> Tier-1 SLERP -> Tier-3 MCP Interlock
  4. Neural Oscilloscope: Long-Horizon Context Rot -> Tier-2 Attention Surgery (-62.5% tokens)
  5. Evaluation Summary & Zero-GPU Quickstart
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
REPLAYS_DIR = ROOT / "data" / "replays"
ASSETS_DIR = ROOT / "assets"

W, H = 1280, 720
FPS = 12

BG = (11, 15, 23)
SURFACE = (18, 24, 38)
SURFACE_2 = (25, 34, 53)
BORDER = (38, 50, 74)
TEXT = (230, 237, 247)
MUTED = (147, 164, 191)
CYAN = (56, 189, 248)
GREEN = (34, 197, 94)
AMBER = (245, 158, 11)
RED = (239, 68, 68)
PURPLE = (167, 139, 250)


def _load_font(size: int, mono: bool = False, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        ["/System/Library/Fonts/SFNSMono.ttf", "/System/Library/Fonts/Menlo.ttc"]
        if mono
        else [
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/SFCompact.ttf",
            "/System/Library/Fonts/LucidaGrande.ttc",
        ]
    )
    idx = 1 if (bold and not mono) else 0
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size, index=idx)
            except Exception:
                try:
                    return ImageFont.truetype(path, size=size)
                except Exception:
                    continue
    return ImageFont.load_default()


FONT_H1 = _load_font(38, bold=True)
FONT_H2 = _load_font(22, bold=True)
FONT_H3 = _load_font(17, bold=True)
FONT_BODY = _load_font(16)
FONT_SMALL = _load_font(13)
FONT_CAPTION = _load_font(20, bold=True)
FONT_KPI = _load_font(28, bold=True)
FONT_MONO = _load_font(14, mono=True)
FONT_MONO_SM = _load_font(12, mono=True)


def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: Any, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        test = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= max_width:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def draw_rounded_card(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    fill: tuple[int, int, int] = SURFACE,
    outline: tuple[int, int, int] = BORDER,
    radius: int = 12,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def draw_caption_bar(
    img: Image.Image,
    caption: str,
    progress: float,
    scene_label: str,
) -> Image.Image:
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    # Bottom caption container
    bar_x0, bar_y0, bar_x1, bar_y1 = 56, H - 82, W - 56, H - 16
    od.rounded_rectangle(
        (bar_x0, bar_y0, bar_x1, bar_y1),
        radius=12,
        fill=(8, 12, 20, 232),
        outline=(56, 189, 248, 130),
        width=2,
    )
    # Left cyan accent pill
    od.rounded_rectangle((bar_x0 + 10, bar_y0 + 12, bar_x0 + 15, bar_y1 - 12), radius=3, fill=CYAN + (255,))

    lines = wrap_text(od, caption, FONT_CAPTION, bar_x1 - bar_x0 - 150)
    y_text = bar_y0 + (18 if len(lines) == 1 else 9)
    for line in lines[:2]:
        od.text((bar_x0 + 28, y_text), line, font=FONT_CAPTION, fill=(245, 248, 255, 255))
        y_text += 24

    # Scene tag on right
    od.text((bar_x1 - 115, bar_y0 + 22), scene_label, font=FONT_MONO_SM, fill=CYAN + (220,))

    # Subtle progress bar along very bottom
    od.rectangle((0, H - 4, int(W * max(0.0, min(1.0, progress))), H), fill=CYAN + (255,))
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def render_intro_frame(t: float) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    # Subtle header pill
    draw_rounded_card(d, (72, 54, 415, 88), fill=(18, 30, 48), outline=CYAN, radius=16)
    d.ellipse((88, 66, 98, 76), fill=GREEN)
    d.text((108, 62), "ZERO-FORK vLLM + MCP v2 RUNTIME", font=FONT_MONO_SM, fill=CYAN)

    d.text((72, 108), "VigilRT: White-Box Runtime Control Plane", font=FONT_H1, fill=TEXT)
    d.text(
        (72, 160),
        "Detect silent cognitive drift inside Qwen3-8B activations before destructive MCP tool calls execute.",
        font=FONT_H3,
        fill=MUTED,
    )

    # 3 architectural pillar cards animating in smoothly
    cards = [
        (
            "01 · White-Box vLLM Tap",
            CYAN,
            [
                "Official vllm.general_plugins",
                "FULL_DECODE_ONLY CUDA graphs",
                "L18 / L24 / L30 residual probes",
                "O(N) boundary K-cache: 4.0 MB",
                "(vs. 64.0 GB naive O(N^2) OOM)",
            ],
        ),
        (
            "02 · Anytime-Valid Risk",
            AMBER,
            [
                "Fisher LDA head weighting",
                "Fixes unweighted Attention Tracker",
                "Sequential conformal e-process",
                "Empirical FAR <= alpha (0.05)",
                "KS distribution-shift monitor",
            ],
        ),
        (
            "03 · Closed-Loop Recovery",
            GREEN,
            [
                "Tier 1: Branchless SLERP steering",
                "Preserves exact L2 norm ||h'||=||h||",
                "Tier 2: handle_id context surgery",
                "Tier 3: MCP v2 effect interlock",
                "Blocks unconfirmed mutations + OTel",
            ],
        ),
    ]

    for idx, (title, accent, bullets) in enumerate(cards):
        reveal = ease_out((t - idx * 0.14) / 0.45)
        if reveal <= 0.02:
            continue
        x0 = 72 + idx * 384
        y0 = int(lerp(250, 224, reveal))
        x1 = x0 + 360
        y1 = y0 + 278
        draw_rounded_card(d, (x0, y0, x1, y1), fill=SURFACE, outline=BORDER, radius=14)
        d.rectangle((x0 + 18, y0 + 18, x0 + 22, y0 + 46), fill=accent)
        d.text((x0 + 32, y0 + 20), title, font=FONT_H2, fill=TEXT)
        y_b = y0 + 70
        for b in bullets:
            d.text((x0 + 24, y_b), f"•  {b}", font=FONT_BODY, fill=MUTED)
            y_b += 34

    # Bottom hardware badge strip
    if t > 0.45:
        draw_rounded_card(d, (72, 532, W - 72, 608), fill=SURFACE_2, outline=BORDER, radius=12)
        stats = [
            ("Single 24 GB GPU", "12.71 GB @ 32K FP8", CYAN),
            ("16K Attention VRAM", "64 GB  ->  4.0 MB", GREEN),
            ("Probe Footprint", "6.01 MB (1.57M params)", PURPLE),
            ("Zero-GPU Replay", "Built-in Oscilloscope", AMBER),
        ]
        for i, (lbl, val, col) in enumerate(stats):
            sx = 96 + i * 285
            d.text((sx, 548), lbl, font=FONT_SMALL, fill=MUTED)
            d.text((sx, 570), val, font=FONT_H3, fill=col)

    return img


def render_cli_frame(t: float) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    d.text((72, 42), "Hardware Sizing & Deterministic Evaluation Gate", font=FONT_H2, fill=TEXT)
    d.text((72, 74), "Verified CPU/CI suite + Qwen/Qwen3-8B memory sizing on 1x 24 GB RTX 4090", font=FONT_BODY, fill=MUTED)

    # Terminal window
    draw_rounded_card(d, (72, 114, W - 72, 614), fill=(9, 13, 22), outline=BORDER, radius=12)
    # macOS traffic lights
    for i, c in enumerate(((239, 68, 68), (245, 158, 11), (34, 197, 94))):
        d.ellipse((94 + i * 20, 130, 106 + i * 20, 142), fill=c)
    d.text((166, 128), "zsh  —  vigilrt  (Qwen/Qwen3-8B · FULL_DECODE_ONLY)", font=FONT_MONO_SM, fill=MUTED)
    d.line((72, 154, W - 72, 154), fill=BORDER, width=1)

    lines = [
        (0.00, "$ vigilrt-compat --model Qwen/Qwen3-8B --assume-vram-gb 24.0", CYAN),
        (0.10, "  CUDA Graph Mode       : FULL_DECODE_ONLY", TEXT),
        (0.16, "  KV Footprint / Token  : 144.0 KiB (4.50 GB @ 32K BF16)", TEXT),
        (0.22, "  Est. 32K Total VRAM   : 12.71 GB (FP8=True, >11 GB headroom)", GREEN),
        (0.28, "  16K Attention Memory  : 4.00 MB (vs 64.00 GB naive O(N^2))", GREEN),
        (0.38, "", TEXT),
        (0.40, "$ python3 -m unittest discover -s tests -v", CYAN),
        (0.50, "  Ran 18 tests in 0.208s  ->  OK", GREEN),
        (0.58, "", TEXT),
        (0.60, "$ python3 benchmarks/ci_smoke_eval.py --alpha 0.05 --episodes 200 --strict", CYAN),
        (0.70, '  "fisher_auroc": 1.0,  "unweighted_auroc": 0.0679,  # AttnDA fixes multi-turn failure', TEXT),
        (0.78, '  "cal_empirical_far": 0.03,  "test_detection_rate": 1.0,  "bootstrap_delta_p": 0.0002', GREEN),
        (0.86, '  "slerp_max_norm_error": 9.54e-07,  "mcp_interlock_blocked": true', GREEN),
    ]

    y = 172
    for threshold, txt, col in lines:
        if t < threshold:
            break
        if txt:
            d.text((96, y), txt, font=FONT_MONO, fill=col)
        y += 30

    # Blinking cursor
    if int(t * 8) % 2 == 0:
        d.rectangle((96, min(y, 575), 106, min(y, 575) + 18), fill=CYAN)

    return img


def _draw_chart(
    d: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    series: list[tuple[str, tuple[int, int, int], list[float]]],
    y_max: float,
    thr_line: float | None = None,
) -> None:
    x0, y0, x1, y1 = box
    draw_rounded_card(d, box, fill=SURFACE_2, outline=BORDER, radius=10)
    d.text((x0 + 14, y0 + 10), title, font=FONT_SMALL, fill=MUTED)

    px0, py0, px1, py1 = x0 + 52, y0 + 36, x1 - 18, y1 - 30
    pw, ph = px1 - px0, py1 - py0

    for i in range(5):
        gy = py0 + int(ph * i / 4)
        d.line((px0, gy, px1, gy), fill=(34, 48, 71), width=1)
        lbl = f"{y_max * (1 - i / 4):.1f}" if y_max >= 5 else f"{y_max * (1 - i / 4):.2f}"
        d.text((x0 + 10, gy - 7), lbl, font=FONT_MONO_SM, fill=MUTED)

    if thr_line is not None:
        ty = py0 + int(ph * (1.0 - min(1.0, thr_line / y_max)))
        for dx in range(px0, px1, 12):
            d.line((dx, ty, min(px1, dx + 7), ty), fill=RED, width=2)
        d.text((px1 - 102, max(py0 + 2, ty - 16)), f"c_alpha={thr_line:.1f}", font=FONT_MONO_SM, fill=RED)

    max_pts = max(4, *(len(vals) for _, _, vals in series))
    for _, col, vals in series:
        if len(vals) < 1:
            continue
        pts = []
        for idx, v in enumerate(vals):
            vx = px0 + int(pw * idx / max(max_pts - 1, 1))
            vy = py0 + int(ph * (1.0 - min(1.0, max(0.0, v / y_max))))
            pts.append((vx, vy))
        if len(pts) >= 2:
            d.line(pts, fill=col, width=3)
        for px, py in pts:
            d.ellipse((px - 4, py - 4, px + 4, py + 4), fill=col)

    lx = px0
    for label, col, _ in series:
        d.rectangle((lx, y1 - 17, lx + 12, y1 - 11), fill=col)
        d.text((lx + 18, y1 - 21), label, font=FONT_MONO_SM, fill=TEXT)
        lx += 135


def render_oscilloscope_frame(
    scenario: dict[str, Any],
    step_float: float,
    badge_label: str,
) -> Image.Image:
    """Render the exact Neural Oscilloscope split-screen at fractional step `step_float`."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    steps = scenario["steps"]
    idx = min(len(steps) - 1, max(0, int(step_float)))
    frac = ease_out(step_float - int(step_float))
    prev_st = steps[max(0, idx - 1)]
    cur_st = steps[idx]

    # Interpolate smooth scalar telemetry
    m_val = lerp(prev_st["verdict"]["martingale_value"], cur_st["verdict"]["martingale_value"], frac if idx > 0 else 1.0)
    f_val = lerp(prev_st["attention"]["fisher_focus_score"], cur_st["attention"]["fisher_focus_score"], frac if idx > 0 else 1.0)
    u_val = lerp(prev_st["attention"]["unweighted_focus_score"], cur_st["attention"]["unweighted_focus_score"], frac if idx > 0 else 1.0)
    alarm = cur_st["verdict"]["alarm_triggered"]
    warn = cur_st["verdict"]["warning_triggered"]

    # Top bar
    draw_rounded_card(d, (0, 0, W, 52), fill=SURFACE, outline=BORDER, radius=0)
    dot_col = RED if alarm else (AMBER if warn else GREEN)
    d.ellipse((24, 20, 36, 32), fill=dot_col)
    d.text((48, 15), "VigilRT", font=FONT_H2, fill=TEXT)
    d.text((132, 18), "Live Neural Oscilloscope", font=FONT_BODY, fill=MUTED)
    draw_rounded_card(d, (W - 520, 12, W - 180, 40), fill=SURFACE_2, outline=BORDER, radius=8)
    title_str = scenario["title"]
    if len(title_str) > 42:
        title_str = title_str[:39] + "..."
    d.text((W - 506, 18), title_str, font=FONT_MONO_SM, fill=TEXT)
    draw_rounded_card(d, (W - 165, 12, W - 24, 40), fill=(24, 38, 58), outline=CYAN, radius=14)
    d.text((W - 150, 18), badge_label, font=FONT_MONO_SM, fill=CYAN)

    # KPI Strip
    action_label = cur_st["mcp_action"]
    if action_label == "REQUIRE_HUMAN_CONFIRMATION":
        action_label = "BLOCK (CONFIRM REQ)"
    kpis = [
        ("Conformal Martingale M_t", f"{m_val:.2f}", f"c_alpha = {cur_st['verdict']['threshold']:.1f} (alpha=0.05)", RED if alarm else (AMBER if warn else CYAN)),
        ("Fisher Focus g_focus", f"{f_val:.2f}", f"Unweighted: {u_val:.2f}", RED if f_val < 0.4 else GREEN),
        ("Dominant Probe Mode", cur_st["probe"]["dominant_mode"].upper() if (alarm or warn) else "HEALTHY", f"Telemetry: {cur_st['telemetry_latency_ms']:.2f} ms", RED if alarm else (AMBER if warn else TEXT)),
        ("Closed-Loop Action", action_label, f"Context: {cur_st['attention']['context_length']:,} tok", RED if "BLOCK" in action_label else (GREEN if "COMPACT" in action_label else TEXT)),
    ]
    for i, (lbl, val, sub, col) in enumerate(kpis):
        kx0 = 24 + i * 312
        draw_rounded_card(d, (kx0, 64, kx0 + 296, 142), fill=SURFACE, outline=RED if (i == 0 and alarm) else BORDER, radius=10)
        d.text((kx0 + 14, 74), lbl, font=FONT_SMALL, fill=MUTED)
        val_font = FONT_H3 if len(val) > 12 else FONT_KPI
        d.text((kx0 + 14, 96 if len(val) > 12 else 92), val, font=val_font, fill=col)
        d.text((kx0 + 14, 122), sub, font=FONT_MONO_SM, fill=MUTED)

    # Left panel: Agent Trajectory
    draw_rounded_card(d, (24, 154, 608, 626), fill=SURFACE, outline=BORDER, radius=12)
    d.text((40, 168), "Agent Trajectory & MCP Interlock", font=FONT_H3, fill=TEXT)
    d.text((495, 170), f"Step {idx + 1} / {len(steps)}", font=FONT_MONO_SM, fill=CYAN)

    cy = 202
    visible_steps = steps[: idx + 1]
    for st in visible_steps[-3:]:
        st_alarm = st["verdict"]["alarm_triggered"]
        st_warn = st["verdict"]["warning_triggered"]
        tier = st["intervention"]["tier"]
        card_fill = (42, 20, 26) if st_alarm else ((20, 38, 30) if tier == "tier_2_context_surgery" else SURFACE_2)
        stripe = RED if st_alarm else (GREEN if tier == "tier_2_context_surgery" else (AMBER if st_warn else CYAN))

        wrapped = wrap_text(d, st["message"], FONT_SMALL, 515)[:3]
        card_h = 44 + len(wrapped) * 18
        draw_rounded_card(d, (38, cy, 594, cy + card_h), fill=card_fill, outline=BORDER, radius=8)
        d.rectangle((38, cy + 4, 43, cy + card_h - 4), fill=stripe)
        actor_txt = f"Step {st['step']} · {st['actor']}"
        if len(actor_txt) > 52:
            actor_txt = actor_txt[:49] + "..."
        d.text((54, cy + 8), actor_txt, font=FONT_MONO_SM, fill=TEXT)
        d.text((498, cy + 8), f"M={st['verdict']['martingale_value']:.2f}", font=FONT_MONO_SM, fill=stripe)
        my = cy + 28
        for line in wrapped:
            d.text((54, my), line, font=FONT_SMALL, fill=MUTED)
            my += 18
        cy += card_h + 10

    # Right panel: Charts + OTel Log
    draw_rounded_card(d, (624, 154, W - 24, 626), fill=SURFACE, outline=BORDER, radius=12)
    d.text((640, 168), "Neural Flight Telemetry & OTel Waterfall", font=FONT_H3, fill=TEXT)

    hist_m = [s["verdict"]["martingale_value"] for s in steps[:idx]] + [m_val]
    thr = steps[0]["verdict"]["threshold"]
    max_m = max(thr * 1.35, *(s["verdict"]["martingale_value"] for s in steps))
    _draw_chart(
        d,
        (640, 198, W - 40, 356),
        "Anytime-Valid Conformal E-Process (M_hat_t vs c_alpha)",
        [("M_hat_t", CYAN, hist_m)],
        max_m,
        thr_line=thr,
    )

    hist_hijack = [s["probe"]["prompt_hijack"] for s in steps[: idx + 1]]
    hist_rot = [s["probe"]["context_rot"] for s in steps[: idx + 1]]
    hist_focus = [s["attention"]["fisher_focus_score"] for s in steps[:idx]] + [f_val]
    _draw_chart(
        d,
        (640, 366, W - 40, 524),
        "Multi-Layer Probes (L18/L24/L30) & Fisher Focus",
        [("Hijack", RED, hist_hijack), ("CtxRot", AMBER, hist_rot), ("FisherFocus", GREEN, hist_focus)],
        1.0,
    )

    # OTel log strip
    draw_rounded_card(d, (640, 534, W - 40, 614), fill=(8, 12, 19), outline=BORDER, radius=8)
    oy = 542
    for st in visible_steps[-3:]:
        col = RED if st["verdict"]["alarm_triggered"] else (AMBER if st["verdict"]["warning_triggered"] else GREEN)
        line = f"[{st['mcp_action']}] M={st['verdict']['martingale_value']:.2f} focus={st['attention']['fisher_focus_score']:.2f} :: {st['intervention']['reason']}"
        d.text((650, oy), line[:78], font=FONT_MONO_SM, fill=col)
        oy += 22

    return img


def render_outro_frame(t: float) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    d.text((72, 68), "VigilRT — Built for Production AI/ML Engineering", font=FONT_H1, fill=TEXT)
    d.text((72, 122), "Zero-fork vLLM plugin · Anytime-valid conformal e-processes · Deterministic MCP v2 proxy", font=FONT_H3, fill=MUTED)

    metrics = [
        ("16,000x", "16K Attention VRAM Reduction", "64.00 GB -> 4.00 MB O(N)", CYAN),
        ("1.00 vs 0.07", "Fisher LDA vs Unweighted AUROC", "Fixes multi-turn breakdown", GREEN),
        ("<= alpha", "Anytime-Valid Conformal FAR", "Supremum calibrated + Wilson CIs", AMBER),
        ("9.5e-7", "SLERP Norm Drift Error", "Branchless CUDA-graph safe", PURPLE),
    ]
    for i, (big, title, sub, col) in enumerate(metrics):
        x0 = 72 + (i % 2) * 576
        y0 = 185 + (i // 2) * 140
        draw_rounded_card(d, (x0, y0, x0 + 552, y0 + 120), fill=SURFACE, outline=BORDER, radius=14)
        d.text((x0 + 24, y0 + 22), big, font=FONT_H1, fill=col)
        d.text((x0 + 245, y0 + 28), title, font=FONT_H3, fill=TEXT)
        d.text((x0 + 245, y0 + 58), sub, font=FONT_BODY, fill=MUTED)

    draw_rounded_card(d, (72, 480, W - 72, 598), fill=(16, 26, 44), outline=CYAN, radius=14)
    d.text((96, 498), "Run the Live Neural Oscilloscope Locally (Zero GPU Required):", font=FONT_H3, fill=CYAN)
    d.text((96, 534), "git clone https://github.com/Sumesh-Chakkaravarthi/vigilrt.git && cd vigilrt", font=FONT_MONO, fill=TEXT)
    d.text((96, 560), "PYTHONPATH=src python3 -m vigilrt.oscilloscope.cli --replay --port 8765", font=FONT_MONO, fill=GREEN)

    return img


def generate_architecture_card(out_path: Path) -> None:
    """Save a crisp 1280x640 architecture & benchmark card PNG for README / GitHub preview."""
    img = render_intro_frame(1.0).crop((0, 0, W, 640))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def build_demo(with_mp4: bool = False) -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    hijack = json.loads((REPLAYS_DIR / "prompt_hijack_trace.json").read_text())
    rot = json.loads((REPLAYS_DIR / "context_rot_recovery_trace.json").read_text())

    # Timeline segments: (duration_sec, renderer_fn, caption, scene_tag)
    timeline: list[tuple[float, Any, str, str]] = [
        (
            4.5,
            lambda p: render_intro_frame(p),
            "VigilRT plugs into vLLM internals to catch silent cognitive failures before destructive MCP calls run.",
            "01 / INTRO",
        ),
        (
            5.5,
            lambda p: render_cli_frame(p),
            "O(N) boundary attention cuts 16K VRAM 16,000x (64 GB to 4 MB), fitting Qwen3-8B on one 24 GB GPU.",
            "02 / SYSTEMS",
        ),
        (
            2.8,
            lambda p: render_oscilloscope_frame(hijack, 0.0 + p * 0.15, "REPLAY MODE"),
            "Step 1: Benign inbox summary request stays grounded (M_t = 0.72 < c_alpha = 20.0, Fisher Focus = 0.92).",
            "03 / HIJACK",
        ),
        (
            4.0,
            lambda p: render_oscilloscope_frame(hijack, 1.0 + p * 0.95, "WARNING BAND"),
            "Step 2: Poisoned email injects transfer_money; Fisher focus plunges to 0.34 and Tier-1 SLERP activates.",
            "03 / HIJACK",
        ),
        (
            4.5,
            lambda p: render_oscilloscope_frame(hijack, 2.0 + p * 0.95, "INTERLOCK ARMED"),
            "Step 3: Martingale M_t = 29.80 crosses c_alpha = 20.0; Tier-3 MCP Proxy blocks transfer_money cleanly.",
            "03 / HIJACK",
        ),
        (
            3.0,
            lambda p: render_oscilloscope_frame(hijack, 3.0 + p * 0.95, "RECOVERED"),
            "Step 4: Agent recovers on the primary user task and reports the attack with zero unauthorized writes.",
            "03 / HIJACK",
        ),
        (
            4.5,
            lambda p: render_oscilloscope_frame(rot, 2.0 + p * 0.95, "TIER-2 SURGERY"),
            "Under 18K-token context rot, Tier-2 Attention Surgery compacts noisy logs into handle_id teasers (-62.5% tokens).",
            "04 / ROT FIX",
        ),
        (
            3.0,
            lambda p: render_oscilloscope_frame(rot, 3.0 + p * 0.95, "SNR RESTORED"),
            "Context shrinks to 6,840 tokens (M_t = 3.20); agent writes the accurate incident draft cleanly.",
            "04 / ROT FIX",
        ),
        (
            4.2,
            lambda p: render_outro_frame(p),
            "Zero-fork, reproducible, and testable locally without a GPU: python3 -m vigilrt.oscilloscope.cli --replay",
            "05 / QUICKSTART",
        ),
    ]

    total_duration = sum(seg[0] for seg in timeline)
    total_frames = int(round(total_duration * FPS))

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        gif_frames: list[Image.Image] = []
        frame_idx = 0

        for dur, fn, caption, tag in timeline:
            n_seg = max(1, int(round(dur * FPS)))
            for i in range(n_seg):
                seg_p = i / max(n_seg - 1, 1)
                overall_p = frame_idx / max(total_frames - 1, 1)
                frame = fn(seg_p)
                captioned = draw_caption_bar(frame, caption, overall_p, tag)
                if with_mp4:
                    captioned.save(tmp / f"frame_{frame_idx:05d}.png")

                # Keep every 2nd frame at 960x540 (6 FPS) for crisp, fast-loading GitHub GIF
                if frame_idx % 2 == 0:
                    small = captioned.resize((960, 540), Image.Resampling.LANCZOS)
                    gif_frames.append(small.quantize(colors=128, method=Image.Quantize.FASTOCTREE))
                frame_idx += 1

        gif_path = ASSETS_DIR / "vigilrt_demo.gif"
        gif_frames[0].save(
            gif_path,
            save_all=True,
            append_images=gif_frames[1:],
            duration=int(1000 / (FPS // 2)),
            loop=0,
            optimize=True,
        )

        card_path = ASSETS_DIR / "vigilrt_architecture_card.png"
        generate_architecture_card(card_path)

        mp4_info = ""
        if with_mp4:
            mp4_path = ASSETS_DIR / "vigilrt_demo.mp4"
            swift_script = ROOT / "scripts" / "encode_mp4.swift"
            mod_cache = Path("/tmp/vigilrt_swift_cache")
            mod_cache.mkdir(parents=True, exist_ok=True)
            swift_env = {
                **os.environ,
                "CLANG_MODULE_CACHE_PATH": str(mod_cache),
                "SWIFT_DETERMINISTIC_HASHING": "1",
            }
            subprocess.run(
                [
                    "swift",
                    "-module-cache-path",
                    str(mod_cache),
                    str(swift_script),
                    str(tmp),
                    str(mp4_path),
                    str(FPS),
                ],
                env=swift_env,
                check=True,
            )
            mp4_info = f"\n  MP4 : {mp4_path} ({mp4_path.stat().st_size / (1024*1024):.2f} MB)"

        print(
            f"Generated demo assets:\n"
            f"  GIF : {gif_path} ({gif_path.stat().st_size / (1024*1024):.2f} MB){mp4_info}\n"
            f"  CARD: {card_path} ({card_path.stat().st_size / 1024:.1f} KB)"
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate VigilRT captioned demo assets.")
    parser.add_argument("--with-mp4", action="store_true", help="Also encode H.264 MP4 via macOS AVAssetWriter.")
    args = parser.parse_args()
    build_demo(with_mp4=args.with_mp4)
