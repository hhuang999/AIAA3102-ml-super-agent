"""Generate two publication-grade native W3C SVG architecture diagrams for the
AIAA 3102 SuperAgent Final Project Report and render high-DPI (440+ DPI) PNGs
via macOS WebKit (qlmanage) for crisp XeLaTeX inclusion.

Revision 2 (per layout-reviewer audit):
- Compact 1040px viewBox with larger 13.0–15.5px typography (~6.0–7.2pt printed on A4)
- True Unicode arrows & operators (→, ↔, ≤, ≥)
- Clean continuous left feedback rail at x=18 with generous margin to Box 1 (x=42)
"""
from __future__ import annotations

import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Restrained HKUST academic color palette
NAVY = "#003366"
NAVY_MID = "#1B4378"
BLUE = "#1E5699"
TEAL = "#0F6B6B"
GOLD = "#9A6700"
CRIMSON = "#9B2C2C"
SLATE = "#334155"
MUTED = "#475569"

BG_NAVY = "#F1F5FA"
BG_BLUE = "#F4F8FD"
BG_TEAL = "#F1FAF9"
BG_GOLD = "#FDF9EF"
BG_RED = "#FDF4F4"
BG_GRAY = "#F8FAFC"

COMMON_DEFS = f"""
  <defs>
    <filter id="sh" x="-3%" y="-4%" width="106%" height="112%">
      <feDropShadow dx="0" dy="1.8" stdDeviation="2.5" flood-color="#0F172A" flood-opacity="0.06"/>
    </filter>
    <marker id="arrNavy" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="{NAVY}"/>
    </marker>
    <marker id="arrSlate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="{SLATE}"/>
    </marker>
    <marker id="arrTeal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="{TEAL}"/>
    </marker>
    <marker id="arrGold" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="{GOLD}"/>
    </marker>
    <marker id="arrRed" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="{CRIMSON}"/>
    </marker>
    <style>
      text {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }}
      .mono {{ font-family: "Courier New", Menlo, monospace; }}
    </style>
  </defs>
"""


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_svg(name: str, w: int, h: int, body: str, px_size: int = 3000) -> tuple[Path, Path]:
    clean_svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
        f"{COMMON_DEFS}\n"
        f'  <rect width="{w}" height="{h}" fill="#FFFFFF"/>\n'
        f"{body}\n"
        f"</svg>\n"
    )
    ET.fromstring(clean_svg)
    svg_path = FIG_DIR / f"{name}.svg"
    svg_path.write_text(clean_svg, encoding="utf-8")

    # Render crisp Retina PNG using macOS WebKit (qlmanage); keep wk_w <= 700pt to avoid QuickLook clipping
    wk_w = 700.0
    wk_h = wk_w * h / w
    wk_svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{wk_w:.3f}" height="{wk_h:.3f}" viewBox="0 0 {w} {h}">\n'
        f"{COMMON_DEFS}\n"
        f'  <rect width="{w}" height="{h}" fill="#FFFFFF"/>\n'
        f"{body}\n"
        f"</svg>\n"
    )
    with tempfile.TemporaryDirectory() as td:
        tmp_svg = Path(td) / f"{name}.svg"
        tmp_svg.write_text(wk_svg, encoding="utf-8")
        subprocess.run(
            ["qlmanage", "-t", "-s", str(px_size), "-o", td, str(tmp_svg)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        im = Image.open(Path(td) / f"{name}.svg.png").convert("RGB")
        crop_h = round(im.width * h / w)
        if crop_h <= im.height:
            im = im.crop((0, 0, im.width, crop_h))
        out_png = FIG_DIR / f"{name}.png"
        im.save(out_png, optimize=True)
    print(f"Rendered {svg_path.name} -> {out_png.name} ({im.width}x{im.height})")
    return svg_path, out_png


def box(
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[tuple[str, str]],
    hdr_fill: str,
    bg: str,
    stroke: str,
    hdr_h: float = 34,
    title_fs: float = 14.2,
    body_fs: float = 12.6,
    line_h: float = 19.0,
) -> str:
    r = 8
    out = [
        '  <g filter="url(#sh)">',
        f'    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{bg}" stroke="{stroke}" stroke-width="1.5"/>',
        f'    <path d="M {x} {y+r} Q {x} {y} {x+r} {y} L {x+w-r} {y} Q {x+w} {y} {x+w} {y+r} '
        f'L {x+w} {y+hdr_h} L {x} {y+hdr_h} Z" fill="{hdr_fill}"/>',
        f'    <text x="{x+11}" y="{y+hdr_h*0.68:.1f}" fill="#FFFFFF" font-size="{title_fs}" font-weight="700">{esc(title)}</text>',
    ]
    cy = y + hdr_h + 21
    for txt, kind in lines:
        if kind == "mono":
            out.append(
                f'    <text x="{x+11}" y="{cy:.1f}" class="mono" fill="{NAVY}" font-size="{body_fs - 0.8}" font-weight="700">{esc(txt)}</text>'
            )
        elif kind == "bold":
            out.append(
                f'    <text x="{x+11}" y="{cy:.1f}" fill="#0F172A" font-size="{body_fs}" font-weight="700">{esc(txt)}</text>'
            )
        elif kind == "muted":
            out.append(
                f'    <text x="{x+11}" y="{cy:.1f}" fill="{MUTED}" font-size="{body_fs - 0.5}">{esc(txt)}</text>'
            )
        else:
            out.append(
                f'    <text x="{x+11}" y="{cy:.1f}" fill="#1E293B" font-size="{body_fs}">{esc(txt)}</text>'
            )
        cy += line_h
    out.append("  </g>")
    return "\n".join(out)


def build_arch_system() -> None:
    """Diagram 1: Two-Layer Adapter–Core 1.1 Contract, Zero-Leakage Isolation, and Budget Ledger.
    Compact 1040px viewBox so printed body text is ~5.9–6.2pt and headers ~6.8pt on A4.
    """
    W, H = 1040, 598
    parts: list[str] = []

    # Zone 1: Course Adapter Input (Left: x=14..264, w=250)
    parts.append(
        f'  <rect x="14" y="14" width="248" height="540" rx="10" fill="{BG_GRAY}" stroke="{NAVY}" stroke-width="1.6" stroke-dasharray="6,4"/>\n'
        f'  <text x="26" y="36" fill="{NAVY}" font-size="13.8" font-weight="700">LAYER 1A · ADAPTER (INPUT)</text>\n'
        f'  <text x="26" y="53" class="mono" fill="{MUTED}" font-size="11.2">adapter/superagent_adapter/</text>'
    )

    # Zone 2: SuperAgent Core 1.1 (Center: x=286..776, w=490)
    parts.append(
        f'  <rect x="286" y="14" width="494" height="540" rx="10" fill="#FAFCFF" stroke="{BLUE}" stroke-width="1.8"/>\n'
        f'  <text x="299" y="36" fill="{BLUE}" font-size="13.8" font-weight="700">LAYER 2 · SUPERAGENT CORE 1.1 (TASK-AGNOSTIC)</text>\n'
        f'  <text x="299" y="53" class="mono" fill="{MUTED}" font-size="11.2">core/superagent/ · Contract v1.1 · Filesystem-Only</text>'
    )

    # Zone 3: Audit & Grading (Right: x=804..1026, w=222)
    parts.append(
        f'  <rect x="804" y="14" width="222" height="540" rx="10" fill="{BG_GRAY}" stroke="{TEAL}" stroke-width="1.6" stroke-dasharray="6,4"/>\n'
        f'  <text x="816" y="36" fill="{TEAL}" font-size="13.8" font-weight="700">LAYER 1B · AUDIT</text>\n'
        f'  <text x="816" y="53" class="mono" fill="{MUTED}" font-size="11.2">course/back/core11.py</text>'
    )

    # --- Zone 1 cards ---
    parts.append(
        box(
            26, 68, 224, 124,
            "1. Raw Task & Spec",
            [
                ("course_spec_writer (1 call)", "mono"),
                ("Ingests CSV / NPY / images", "text"),
                ("Emits canonical spec.json", "text"),
                ("Entry: course_ui.sh", "muted"),
            ],
            NAVY, BG_NAVY, NAVY_MID,
            title_fs=13.8, body_fs=12.4, line_h=19.0,
        )
    )
    parts.append(
        box(
            26, 218, 224, 140,
            "2. Public task/ (RO)",
            [
                ("description.md + data/", "mono"),
                ("train.csv, val.csv (fixed)", "text"),
                ("test.csv (labels stripped)", "text"),
                ("sample_predictions.csv", "text"),
                ("4-point isolation + SHA-256", "bold"),
            ],
            NAVY_MID, "#FFFFFF", NAVY_MID,
            title_fs=13.8, body_fs=12.4, line_h=18.5,
        )
    )
    parts.append(
        box(
            26, 390, 224, 150,
            "Sealed Physical Firewall",
            [
                ("private/test_labels.csv", "mono"),
                ("Physically outside task_dir", "bold"),
                ("Unmounted in bwrap sandbox", "text"),
                ("Never read in search/tuning", "text"),
                ("Evaluated 1× post-freeze", "bold"),
            ],
            CRIMSON, BG_RED, CRIMSON,
            title_fs=13.8, body_fs=12.4, line_h=19.2,
        )
    )

    # Arrow 1 -> 2 + Firewall dashed divider
    parts.append(f'  <line x1="138" y1="192" x2="138" y2="215" stroke="{NAVY}" stroke-width="2" marker-end="url(#arrNavy)"/>')
    parts.append(
        f'  <line x1="26" y1="374" x2="250" y2="374" stroke="{CRIMSON}" stroke-width="1.8" stroke-dasharray="5,4"/>\n'
        f'  <rect x="52" y="363" width="172" height="21" rx="4" fill="#FFFFFF" stroke="{CRIMSON}" stroke-width="1.2"/>\n'
        f'  <text x="138" y="378" text-anchor="middle" fill="{CRIMSON}" font-size="11.0" font-weight="700">ZERO-LEAKAGE BOUNDARY</text>'
    )

    # --- Zone 2 cards (Core 1.1) ---
    parts.append(
        box(
            298, 68, 232, 148,
            "AdaptiveController & Search",
            [
                ("adaptive.py · selection.py", "mono"),
                ("Value-density & UCT ↔ Elite", "text"),
                ("6 LLM ops + zero-LLM promote", "text"),
                ("Root-draft repair boost (1.15)", "bold"),
                ("Slot-scaled kill ceiling", "muted"),
            ],
            BLUE, BG_BLUE, BLUE,
            title_fs=13.5, body_fs=12.2, line_h=19.2,
        )
    )
    parts.append(
        box(
            540, 68, 228, 148,
            "Gateway & Cost Ledger",
            [
                ("gateway.py · operations.sqlite", "mono"),
                ("DeepSeek-V4.1-Flash (SSE)", "text"),
                ("Undiscounted 1/1/4 CNY cap", "bold"),
                ("limit=¥20 · warn=95% stop", "text"),
                ("Compat thinking-off (0 CoT)", "bold"),
            ],
            GOLD, BG_GOLD, GOLD,
            title_fs=13.5, body_fs=12.2, line_h=19.2,
        )
    )
    parts.append(
        box(
            298, 234, 232, 146,
            "Memory & Offline Catalog",
            [
                ("experience.py · catalog.yaml", "mono"),
                ("CPU Qwen3-Embedding (¥0)", "bold"),
                ("CamelCase BM25 + Cosine RRF", "text"),
                ("Injects Top-2 (+1) & (-1)", "text"),
                ("HF .float() fp32 guard", "bold"),
            ],
            NAVY_MID, BG_NAVY, NAVY_MID,
            title_fs=13.5, body_fs=12.2, line_h=19.0,
        )
    )
    parts.append(
        box(
            540, 234, 228, 146,
            "4× GPU bwrap Sandbox",
            [
                ("isolation.py · executor.py", "mono"),
                ("4 parallel GPU worker slots", "text"),
                ("bwrap: /sys + /dev/nvidia*", "bold"),
                ("Recursive uv symlink mount", "bold"),
                ("200-row SMOKE=1 pre-gate", "muted"),
            ],
            TEAL, BG_TEAL, TEAL,
            title_fs=13.5, body_fs=12.2, line_h=19.0,
        )
    )
    parts.append(
        box(
            298, 398, 470, 142,
            "Assessment, Retention, Dedup & Two-Half Finalization",
            [
                ("assessment.py · bookkeeping.py · metrics.py · final.py", "mono"),
                ("• 5 Hard Checks + Complementarity + failed/non-top checkpoint pruning", "text"),
                ("• PredSignature Dedup: agree ≥ 0.995, prob_MAD < 0.005, rel_MAD ≤ 1e-3", "bold"),
                ("• stratified_halves OOS Gate: dual-half gain ≥ 1e-4 else Single", "bold"),
                ("• Frozen output: final/predictions.csv, combine.py, artifacts/", "muted"),
            ],
            NAVY, "#FFFFFF", NAVY,
            title_fs=13.5, body_fs=12.0, line_h=18.8,
        )
    )

    # Internal Core arrows
    parts.append(f'  <line x1="530" y1="142" x2="537" y2="142" stroke="{GOLD}" stroke-width="2" marker-end="url(#arrGold)"/>')
    parts.append(f'  <line x1="414" y1="216" x2="414" y2="231" stroke="{NAVY}" stroke-width="1.8" marker-end="url(#arrNavy)"/>')
    parts.append(f'  <line x1="654" y1="216" x2="654" y2="231" stroke="{TEAL}" stroke-width="1.8" marker-end="url(#arrTeal)"/>')
    parts.append(f'  <line x1="530" y1="307" x2="537" y2="307" stroke="{SLATE}" stroke-width="1.8" marker-end="url(#arrSlate)"/>')
    parts.append(f'  <line x1="414" y1="380" x2="414" y2="395" stroke="{NAVY}" stroke-width="1.8" marker-end="url(#arrNavy)"/>')
    parts.append(f'  <line x1="654" y1="380" x2="654" y2="395" stroke="{TEAL}" stroke-width="1.8" marker-end="url(#arrTeal)"/>')

    # Cross-layer arrow Layer 1A -> Layer 2
    parts.append(
        f'  <path d="M 250 286 L 274 286 L 274 142 L 295 142" fill="none" stroke="{NAVY}" stroke-width="2.1" marker-end="url(#arrNavy)"/>\n'
        f'  <rect x="256" y="198" width="36" height="34" rx="4" fill="#FFFFFF" stroke="{NAVY}" stroke-width="1.2"/>\n'
        f'  <text x="274" y="213" text-anchor="middle" fill="{NAVY}" font-size="10.8" font-weight="700">RO</text>\n'
        f'  <text x="274" y="226" text-anchor="middle" fill="{NAVY}" font-size="10.8" font-weight="700">CLI</text>'
    )

    # --- Zone 3 cards (Audit & Grading) ---
    parts.append(
        box(
            814, 68, 202, 146,
            "1. Zero-Core Replay",
            [
                ("course/back/core11.py", "mono"),
                ("0 imports from Core", "bold"),
                ("Re-runs --predict-only", "text"),
                ("SHA-256 byte-exact:", "bold"),
                ("3232/3232 & 2537/2537", "muted"),
            ],
            TEAL, BG_TEAL, TEAL,
            title_fs=13.5, body_fs=12.1, line_h=19.0,
        )
    )
    parts.append(
        box(
            814, 234, 202, 146,
            "2. Strict Cost Audit",
            [
                ("front + core JSONL", "mono"),
                ("Recomputes 1/1/4 CNY", "bold"),
                ("No cache discounts", "text"),
                ("Logs retries & local CPU", "text"),
                ("Verifies spend < ¥20", "muted"),
            ],
            GOLD, BG_GOLD, GOLD,
            title_fs=13.5, body_fs=12.1, line_h=19.0,
        )
    )
    parts.append(
        box(
            814, 398, 202, 142,
            "3. Sealed Grading",
            [
                ("outcome.json", "mono"),
                ("Joins frozen CSV with", "text"),
                ("private/test_labels", "bold"),
                ("Headlines: 77.54% ¥16.1", "bold"),
                ("Coupon:    77.26% ¥17.4", "bold"),
            ],
            NAVY, BG_NAVY, NAVY,
            title_fs=13.5, body_fs=12.0, line_h=18.8,
        )
    )

    # Layer 2 Finalization -> Layer 1B Replay
    parts.append(
        f'  <path d="M 768 468 L 792 468 L 792 142 L 811 142" fill="none" stroke="{TEAL}" stroke-width="2.1" marker-end="url(#arrTeal)"/>'
    )
    parts.append(f'  <line x1="915" y1="214" x2="915" y2="231" stroke="{GOLD}" stroke-width="2" marker-end="url(#arrGold)"/>')
    parts.append(f'  <line x1="915" y1="380" x2="915" y2="395" stroke="{NAVY}" stroke-width="2" marker-end="url(#arrNavy)"/>')

    # Bottom red firewall bypass arrow
    parts.append(
        f'  <path d="M 138 540 L 138 576 L 915 576 L 915 543" fill="none" stroke="{CRIMSON}" stroke-width="1.9" stroke-dasharray="6,4" marker-end="url(#arrRed)"/>\n'
        f'  <rect x="330" y="563" width="396" height="24" rx="4" fill="#FFFFFF" stroke="{CRIMSON}" stroke-width="1.2"/>\n'
        f'  <text x="528" y="579" text-anchor="middle" fill="{CRIMSON}" font-size="11.8" font-weight="700">Sealed test_labels.csv bypasses Core 1.1 entirely (1× post-freeze)</text>'
    )

    render_svg("arch_system", W, H, "\n".join(parts))


def build_arch_evolution_loop() -> None:
    """Diagram 2: Adaptive Value-Density Evolutionary Tree Search, 6+1 Operators, RRF Memory & Stratified OOS Gate.
    Compact 1040px viewBox with clean x=18 continuous feedback rail and Box 1 starting at x=42.
    """
    W, H = 1040, 594
    parts: list[str] = []

    # Top banner
    parts.append(
        f'  <rect x="42" y="12" width="984" height="34" rx="6" fill="{NAVY}"/>\n'
        f'  <text x="534" y="34" text-anchor="middle" fill="#FFFFFF" font-size="13.8" font-weight="700">'
        f'Core 1.1 Autonomous Search Cycle: Value-Density Admission  →  6+1 Operators  →  Contrastive RRF  →  Stratified Gate</text>'
    )

    # Row 1: y=62..262 (h=200)
    # Box 1 (x=42..294, w=252)
    parts.append(
        box(
            42, 62, 252, 200,
            "1. Orthogonal Seeding",
            [
                ("Root → ≤5 diverse branches", "bold"),
                ("3-stage draft synthesis:", "text"),
                ("data_prep → model_def", "mono"),
                ("→ train_eval → integrator", "mono"),
                (".float() fp32 catalog guard", "bold"),
                ("Local no_gain_count +", "muted"),
                ("_after_best_finished filter", "muted"),
            ],
            NAVY, BG_NAVY, NAVY_MID,
            title_fs=13.6, body_fs=12.1, line_h=19.2,
        )
    )
    # Box 2 (x=316..654, w=338)
    parts.append(
        box(
            316, 62, 338, 200,
            "2. Value-Density & UCT ↔ Elite",
            [
                ("priority = s(n,a)·P_ok / (need·ψ)", "mono"),
                ("merit = 0.2 + str + nov + min(0.5,comp)", "mono"),
                ("• comp = mean((best ≠ y) ∧ (cand = y))", "bold"),
                ("• Root-draft repair boost: 1.15 (≤2 tries)", "bold"),
                ("• UCT c(t): 1.414 → 0.50; p ∈ [0.5, 0.7]", "text"),
                ("• Smooth step_reward ∈ [-1, 1.5]", "text"),
                ("• Decoupled slot_share kill ceiling", "muted"),
            ],
            BLUE, BG_BLUE, BLUE,
            title_fs=13.6, body_fs=12.1, line_h=19.2,
        )
    )
    # Box 3 (x=676..1026, w=350)
    parts.append(
        box(
            676, 62, 350, 200,
            "3. 6 LLM Operators + Promote",
            [
                ("Exploitation & Local Recovery:", "bold"),
                ("refine — AST-scoped lineage patch", "text"),
                ("repair — error-indexed fix (Thk OFF)", "text"),
                ("promote — zero-LLM checkpoint resume", "bold"),
                ("Plateau Escape & Recombination:", "bold"),
                ("retrospect — escalated reflection", "text"),
                ("borrow / synthesis — cross-branch", "text"),
            ],
            NAVY_MID, "#FFFFFF", NAVY_MID,
            title_fs=13.6, body_fs=12.1, line_h=19.2,
        )
    )

    # Row 1 arrows
    parts.append(f'  <line x1="294" y1="162" x2="313" y2="162" stroke="{NAVY}" stroke-width="2.1" marker-end="url(#arrNavy)"/>')
    parts.append(f'  <line x1="654" y1="162" x2="673" y2="162" stroke="{BLUE}" stroke-width="2.1" marker-end="url(#arrNavy)"/>')

    # Row 2: y=296..518 (h=222)
    # Box 4 (x=42..346, w=304)
    parts.append(
        box(
            42, 296, 304, 222,
            "4. Contrastive Hybrid RRF Store",
            [
                ("experience.py · effect ∈ {+1, 0, -1}", "mono"),
                ("• Dense: CPU Qwen3-Embedding-0.6B", "bold"),
                ("  1024-d cosine ≥ 0.35 (¥0 API cost)", "text"),
                ("• Sparse: CamelCase + CJK BM25", "bold"),
                ("  k1=1.5, b=0.75 (splits identifiers)", "text"),
                ("• RRF(i)=0.5/(60+r_kw)+0.5/(60+r_vec)", "mono"),
                ("• Top-2 (+1) gains + Top-2 (-1) fails", "text"),
                ("  (prioritizing direct failed children)", "muted"),
            ],
            GOLD, BG_GOLD, GOLD,
            title_fs=13.6, body_fs=12.0, line_h=19.2,
        )
    )
    # Box 5 (x=368..686, w=318)
    parts.append(
        box(
            368, 296, 318, 222,
            "5. Codegen, AST Patch & Smoke",
            [
                ("planner → patch_coder / script_coder", "mono"),
                ("• Role-stratified thinking:", "bold"),
                ("  ON: planner/draft | OFF: patch/repair", "text"),
                ("• AST-scoped SEARCH/REPLACE:", "bold"),
                ("  3-tier indent match; locks val split", "text"),
                ("• Pre-run risk reviewer (anti-snoop)", "text"),
                ("• 200-row SMOKE=1 cheap pre-filter", "bold"),
                ("  (caught 21 + 11 crashes in seconds)", "muted"),
            ],
            NAVY_MID, BG_NAVY, NAVY_MID,
            title_fs=13.6, body_fs=12.0, line_h=19.2,
        )
    )
    # Box 6 (x=708..1026, w=318)
    parts.append(
        box(
            708, 296, 318, 222,
            "6. Dedup & Stratified OOS Gate",
            [
                ("metrics.py · bookkeeping.py · final.py", "mono"),
                ("• PredSignature Clone Dedup:", "bold"),
                ("  rows ≥ 20, overlap ≥ 0.90, agree ≥ 0.995", "text"),
                ("  prob_MAD < 0.005, rel_MAD ≤ 1e-3", "text"),
                ("• Auto Metric ID (26-metric library)", "text"),
                ("• stratified_halves(rows, y): A ↔ B", "bold"),
                ("• Dual-half gain ≥ 1e-4 (or Δlogloss", "bold"),
                ("  < -0.001) else Zero-Harm Single", "muted"),
            ],
            TEAL, BG_TEAL, TEAL,
            title_fs=13.6, body_fs=12.0, line_h=19.2,
        )
    )

    # Clean orthogonal bus between Row 1 (y=262) and Row 2 (y=296)
    parts.append(
        f'  <path d="M 851 262 L 851 279 L 527 279 L 527 293" fill="none" stroke="{SLATE}" stroke-width="2.1" marker-end="url(#arrSlate)"/>\n'
        f'  <line x1="346" y1="407" x2="365" y2="407" stroke="{GOLD}" stroke-width="2.1" marker-end="url(#arrGold)"/>\n'
        f'  <line x1="686" y1="407" x2="705" y2="407" stroke="{TEAL}" stroke-width="2.1" marker-end="url(#arrTeal)"/>'
    )

    # Clean continuous navy feedback trunk along bottom (y=564) -> branches up into Box 4 (x=194) AND runs straight up left rail at x=18 into Box 1 (y=162)
    parts.append(
        f'  <path d="M 527 518 L 527 564 L 18 564 L 18 162 L 39 162" fill="none" stroke="{NAVY}" stroke-width="2.1" marker-end="url(#arrNavy)"/>\n'
        f'  <line x1="194" y1="564" x2="194" y2="521" stroke="{NAVY}" stroke-width="2.1" marker-end="url(#arrNavy)"/>\n'
        f'  <rect x="220" y="551" width="446" height="25" rx="5" fill="#FFFFFF" stroke="{NAVY}" stroke-width="1.3"/>\n'
        f'  <text x="443" y="568" text-anchor="middle" fill="{NAVY}" font-size="11.8" font-weight="700">'
        f'Feedback: step_reward, complementarity, experience index &amp; pruning</text>'
    )

    # Delivery badge bottom right
    parts.append(
        f'  <rect x="708" y="547" width="318" height="32" rx="6" fill="{BG_TEAL}" stroke="{TEAL}" stroke-width="1.4"/>\n'
        f'  <text x="867" y="568" text-anchor="middle" fill="{TEAL}" font-size="12.2" font-weight="700">'
        f'Verified Delivery → final/predictions.csv</text>\n'
        f'  <line x1="867" y1="518" x2="867" y2="544" stroke="{TEAL}" stroke-width="2.1" marker-end="url(#arrTeal)"/>'
    )

    render_svg("arch_evolution_loop", W, H, "\n".join(parts))


if __name__ == "__main__":
    build_arch_system()
    build_arch_evolution_loop()
