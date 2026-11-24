"""Actual 2-Sided Cutout PDF Extractor & Duplex Registration Verifier (`popup_engine`).

Reads the ACTUAL generated 1:1 printable 2-sided A4 PDF (`build/cutouts/<Card>_A4_Print_Kit.pdf`),
rasterizes EVERY page at 300 DPI via `pdftoppm`, audits 2-sided duplex invariants (uniform Portrait A4,
even FRONT/BACK page count, corner registration crosshairs, and back-side ink coverage on every part),
and extracts the ACTUAL physical 2D cut mask (`solid_mask`) + ACTUAL Front & Back RGB artwork directly
from the PDF pixels — ZERO shortcut synthesis from manifest polygons/slots!

Downstream consumers (`assembly_verifier.py`, `assembly_video.py`, `render_pipeline.py`, `validator.py`)
build MuJoCo solid-collision bodies and double-sided textured 3D meshes DIRECTLY from these extracted
PDF cutouts so any defect in the printable PDF immediately fails physical simulation & `CHECK_12`!
"""

import hashlib
import math
import os
import subprocess
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from popup_engine.schema import CardPaths

PDF_DPI = 300


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def rasterize_pdf_pages(pdf_path: str, cache_dir: str, dpi: int = PDF_DPI) -> List[str]:
    """Rasterize every page of `pdf_path` at `dpi` using `pdftoppm`, cached strictly by PDF SHA-256."""
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"Cutout PDF not found: {pdf_path}. Run `popup_cli.py cutouts` first.")
    os.makedirs(cache_dir, exist_ok=True)
    digest = _sha256_file(pdf_path)
    hash_file = os.path.join(cache_dir, "pdf_sha256.txt")
    prefix = os.path.join(cache_dir, "page")

    def _existing_pages() -> List[str]:
        return sorted(
            os.path.join(cache_dir, fn)
            for fn in os.listdir(cache_dir)
            if fn.startswith("page-") and fn.endswith(".png")
        )

    if os.path.isfile(hash_file):
        with open(hash_file) as f:
            if f.read().strip() == f"{digest}:{dpi}":
                pages = _existing_pages()
                if pages:
                    return pages

    # Stale or missing cache -> clean old pages and rasterize fresh from actual PDF!
    for p in _existing_pages():
        os.remove(p)
    cmd = ["pdftoppm", "-png", "-r", str(dpi), pdf_path, prefix]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"pdftoppm failed on {pdf_path}: {res.stderr}")
    pages = _existing_pages()
    if not pages:
        raise RuntimeError(f"pdftoppm produced 0 pages for {pdf_path}")
    with open(hash_file, "w") as f:
        f.write(f"{digest}:{dpi}\n")
    return pages


def _classify_pdf_ink(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Classify exact cut ink pixels directly from a 300-DPI rasterized PDF RGB image (tight L1 color matching)."""
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    # Exact L1 matching around COL_CUT=(204,24,24), COL_SLOT=(145,14,14), COL_HSLOT=(180,20,120) -> zero overlap with pink/red artwork!
    d_cut = np.abs(r - 204) + np.abs(g - 24) + np.abs(b - 24)
    d_slot = np.abs(r - 145) + np.abs(g - 14) + np.abs(b - 14)
    d_hslot = np.abs(r - 180) + np.abs(g - 20) + np.abs(b - 120)
    # Classify dark-red COL_SLOT=(145,14,14) FIRST (nearest-color vs COL_CUT=(204,24,24)) so slots are NEVER absorbed into red_cut!
    is_dark_slot = (d_slot <= 48) & (d_slot < d_cut) & ((r - g) > 85) & ((r - b) > 85)
    is_red_cut = (d_cut <= 82) & (~is_dark_slot) & ((r - g) > 95) & ((r - b) > 95)
    is_magenta_hslot = (d_hslot <= 44) & (d_hslot < d_cut)
    # Pure white paper background (255, 255, 255)
    is_white_bg = (r > 248) & (g > 248) & (b > 248)
    return is_red_cut, is_dark_slot, is_magenta_hslot, is_white_bg


def _segment_part_from_pdf_crop(
    crop_rgb: np.ndarray,
    px_per_mm_x: float,
    px_per_mm_y: float,
    full_sheet_solid: bool = False,
) -> np.ndarray:
    """Extract the ACTUAL physical 2D cut mask (`bool`) of a part directly from its rasterized PDF FRONT crop."""
    H, W, _ = crop_rgb.shape
    is_red_cut, is_dark_slot, is_magenta_hslot, is_white_bg = _classify_pdf_ink(crop_rgb)
    slot_union = is_dark_slot | is_magenta_hslot

    if full_sheet_solid:
        # Sheet 2 spans the entire 297 x 210 mm A4 page; only its dark-red border lock slots are cut out!
        slot_plus_rim = slot_union | (is_red_cut & ndimage.binary_dilation(slot_union, iterations=2))
        return ~slot_plus_rim

    # 1. Flood-fill exterior paper background from crop border stopping at closed red cut lines & slot ink!
    barrier = ndimage.binary_closing(is_red_cut | slot_union, structure=np.ones((3, 3), dtype=bool))
    # Pad by 1px empty border so 4-connected flood-fill from (0, 0) reaches all 4 crop edges cleanly
    padded_open = np.ones((H + 2, W + 2), dtype=bool)
    padded_open[1:-1, 1:-1] = ~barrier
    lbl, _ = ndimage.label(padded_open)  # 4-connectivity (watertight against 3px red strokes!)
    outside = (lbl[1:-1, 1:-1] == lbl[0, 0])
    enclosed = ~outside

    # 2. Detect REAL interior cutout holes (e.g., Temple archways completely surrounded by red COL_CUT lines!)
    interior_holes = np.zeros((H, W), dtype=bool)
    inner_white = enclosed & is_white_bg & (~barrier)
    if inner_white.any():
        w_lbl, n_w = ndimage.label(inner_white)
        min_hole_px = int(round(3.0 * px_per_mm_x * px_per_mm_y))
        if n_w > 0:
            counts = np.bincount(w_lbl.ravel())
            counts[0] = 0
            cand_ids = np.where(counts >= min_hole_px)[0]
            if len(cand_ids) > 0:
                cut_dil = ndimage.binary_dilation(is_red_cut, iterations=3)
                for cid in cand_ids:
                    comp = (w_lbl == cid)
                    # A genuine interior cutout hole is surrounded on ALL sides (>= 75% of its perimeter) by red COL_CUT!
                    filled = ndimage.binary_fill_holes(comp)
                    perim = ndimage.binary_dilation(filled, iterations=1) & (~filled)
                    if perim.any() and (float((perim & cut_dil).sum()) / float(perim.sum())) >= 0.75:
                        interior_holes |= filled

    # 3. Subtract dark-red slots, magenta half-slots/slit-locks/notches, interior holes & exterior red stroke half-width!
    void_base = outside | slot_union | interior_holes
    # Remove the 1-2px red COL_CUT outline bordering any cut edge/slot/hole so physical cut size matches exact cut centerline!
    red_on_cut_edge = is_red_cut & ndimage.binary_dilation(void_base, iterations=2)
    solid = enclosed & (~slot_union) & (~interior_holes) & (~red_on_cut_edge)

    # 4. Keep largest connected component (drops any stray callout text or leader-line dashes in the waste margin!)
    s_lbl, n_s = ndimage.label(solid)
    if n_s == 0:
        return solid
    counts = np.bincount(s_lbl.ravel())
    counts[0] = 0
    best_id = int(np.argmax(counts))
    return (s_lbl == best_id)


def _check_corner_crosshairs(page_rgb: np.ndarray, pw_mm: float = 210.0, ph_mm: float = 297.0, inset_mm: float = 5.5) -> bool:
    """Verify all 4 duplex corner registration crosshairs exist on a rasterized PDF page."""
    H, W, _ = page_rgb.shape
    px_x, px_y = W / pw_mm, H / ph_mm
    for cx_m, cy_m in (
        (inset_mm, inset_mm),
        (pw_mm - inset_mm, inset_mm),
        (inset_mm, ph_mm - inset_mm),
        (pw_mm - inset_mm, ph_mm - inset_mm),
    ):
        cx, cy = int(round(cx_m * px_x)), int(round(cy_m * px_y))
        r = max(12, int(round(3.5 * px_x)))
        patch = page_rgb[max(0, cy - r) : min(H, cy + r), max(0, cx - r) : min(W, cx + r)]
        if patch.size == 0:
            return False
        # Crosshair has visible contrast against its local corner background
        if float(patch.max()) - float(patch.min()) < 35.0:
            return False
    return True


def _measure_duplex_back_coverage(solid_mask: np.ndarray, back_crop_rgb: np.ndarray, px_per_mm: float) -> float:
    """Measure % of a part's eroded interior that has non-white printed ink/lining on the mirrored PDF BACK page."""
    erode_px = max(2, int(round(0.5 * px_per_mm)))
    interior = ndimage.binary_erosion(solid_mask, iterations=erode_px)
    if not interior.any():
        interior = solid_mask
    if not interior.any():
        return 0.0
    r = back_crop_rgb[:, :, 0]
    g = back_crop_rgb[:, :, 1]
    b = back_crop_rgb[:, :, 2]
    non_white = ~((r > 249) & (g > 249) & (b > 249))
    return 100.0 * float((interior & non_white).sum()) / float(interior.sum())


def extract_all_pdf_cutouts(manifest: dict, paths: CardPaths) -> dict:
    """Rasterize the ACTUAL 2-sided PDF at 300 DPI, verify duplex registration & extract every part's actual cut mask!"""
    rp = manifest["render_profile"]
    env = manifest["envelope"]
    pdf_path = os.path.join(paths.cutouts_dir, rp["pdf_filename"])
    cache_dir = os.path.join(paths.build_dir, "pdf_extracted")
    page_paths = rasterize_pdf_pages(pdf_path, cache_dir, dpi=PDF_DPI)

    total_sheets = 2 + len(manifest["sheets"])
    expected_pages = 2 * total_sheets
    pw_mm = float(env["sheet_portrait_w_mm"])
    ph_mm = float(env["sheet_portrait_h_mm"])
    open_w = float(env["open_w_mm"])
    open_h = float(env["open_h_mm"])
    half_w, half_h = 0.5 * open_w, 0.5 * open_h

    duplex_errors: List[str] = []
    if len(page_paths) != expected_pages:
        duplex_errors.append(f"Expected {expected_pages} duplex PDF pages (2x{total_sheets} sheets), got {len(page_paths)}")

    # Load every rasterized PDF page and verify uniform Portrait A4 + corner crosshairs
    front_pages_P: Dict[int, np.ndarray] = {}
    back_pages_P_unmirrored: Dict[int, np.ndarray] = {}
    for snum in range(1, total_sheets + 1):
        idx_f = 2 * (snum - 1)
        idx_b = 2 * (snum - 1) + 1
        if idx_b >= len(page_paths):
            duplex_errors.append(f"Sheet {snum} missing BACK page in PDF!")
            continue
        im_f = Image.open(page_paths[idx_f]).convert("RGB")
        im_b = Image.open(page_paths[idx_b]).convert("RGB")
        wf, hf = im_f.size
        wb, hb = im_b.size
        if not (wf < hf and abs(wf - wb) <= 2 and abs(hf - hb) <= 2):
            duplex_errors.append(f"Sheet {snum} non-uniform/non-Portrait A4 pages: FRONT={wf}x{hf}, BACK={wb}x{hb}")
        arr_f = np.array(im_f)
        arr_b = np.array(im_b)
        inset = 2.8 if snum <= 2 else 5.5
        if not _check_corner_crosshairs(arr_f, pw_mm, ph_mm, inset_mm=inset):
            duplex_errors.append(f"Sheet {snum} FRONT missing duplex corner registration crosshairs!")
        if not _check_corner_crosshairs(arr_b, pw_mm, ph_mm, inset_mm=inset):
            duplex_errors.append(f"Sheet {snum} BACK missing duplex corner registration crosshairs!")
        front_pages_P[snum] = arr_f
        # Physically flip BACK around long edge (horizontal mirror) to align pixel-for-pixel with FRONT!
        back_pages_P_unmirrored[snum] = np.array(ImageOps.mirror(im_b))

    extracted_parts: Dict[str, dict] = {}
    part_coverage: Dict[str, float] = {}

    # 1. Extract Physical Sheet 1 (Pages 1 & 2, rotated -90 from Portrait back to 297 x 210 mm landscape)
    s1_f_L = np.array(Image.fromarray(front_pages_P[1]).rotate(-90, expand=True))
    s1_b_L = np.array(Image.fromarray(back_pages_P_unmirrored[1]).rotate(-90, expand=True))
    Hs1, Ws1, _ = s1_f_L.shape
    px_s1_x, px_s1_y = Ws1 / open_w, Hs1 / open_h
    s1_mask = _segment_part_from_pdf_crop(s1_f_L, px_s1_x, px_s1_y, full_sheet_solid=False)
    # Map Sheet 1 landscape (px = half_w - x_w, py = half_h + y_w) directly into MuJoCo world (x_w, y_w) where col->+x_w, row->+y_w:
    # Flip horizontally so col=0 is x_w = -half_w and col=W-1 is x_w = +half_w; row=0 is y_w = -half_h and row=H-1 is y_w = +half_h!
    s1_cov = _measure_duplex_back_coverage(s1_mask, s1_b_L, px_s1_x)
    part_coverage["sheet1_base_spread"] = round(s1_cov, 2)
    if s1_cov < 95.0:
        duplex_errors.append(f"sheet1_base_spread BACK duplex coverage too low: {s1_cov:.1f}%")
    extracted_parts["sheet1_base_spread"] = {
        "solid_mask_world": s1_mask[:, ::-1].copy(),   # col -> x_w in [-half_w, +half_w], row -> y_w in [-half_h, +half_h]
        "front_rgb_world": s1_f_L[:, ::-1, :].copy(),
        "back_rgb_world": s1_b_L[:, ::-1, :].copy(),
        "x0_mm": -half_w,
        "y0_mm": -half_h,
        "px_per_mm_x": px_s1_x,
        "px_per_mm_y": px_s1_y,
        "y_axis_down": True,  # row increases with +y_w!
        "duplex_coverage_pct": round(s1_cov, 2),
    }

    # 2. Extract Physical Sheet 2 (Pages 3 & 4, rotated -90 from Portrait back to 297 x 210 mm landscape)
    s2_f_L = np.array(Image.fromarray(front_pages_P[2]).rotate(-90, expand=True))
    s2_b_L = np.array(Image.fromarray(back_pages_P_unmirrored[2]).rotate(-90, expand=True))
    Hs2, Ws2, _ = s2_f_L.shape
    px_s2_x, px_s2_y = Ws2 / open_w, Hs2 / open_h
    s2_mask = _segment_part_from_pdf_crop(s2_f_L, px_s2_x, px_s2_y, full_sheet_solid=True)
    # On Sheet 2 FRONT (flipped L<->R beneath Sheet 1): px_s2 = half_w + x_w, py_s2 = half_h + y_w -> ALREADY col->+x_w, row->+y_w!
    s2_cov = _measure_duplex_back_coverage(s2_mask, s2_b_L, px_s2_x)
    part_coverage["sheet2_outer_cover"] = round(s2_cov, 2)
    if s2_cov < 95.0:
        duplex_errors.append(f"sheet2_outer_cover BACK duplex coverage too low: {s2_cov:.1f}%")
    extracted_parts["sheet2_outer_cover"] = {
        "solid_mask_world": s2_mask.copy(),
        "front_rgb_world": s2_f_L.copy(),  # Outside cover artwork (faces -Z)
        "back_rgb_world": s2_b_L.copy(),   # Colored interior cover lining (faces +Z)
        "x0_mm": -half_w,
        "y0_mm": -half_h,
        "px_per_mm_x": px_s2_x,
        "px_per_mm_y": px_s2_y,
        "y_axis_down": True,
        "duplex_coverage_pct": round(s2_cov, 2),
    }

    # 3. Extract EVERY Part on Physical Sheets 3..N directly from the rasterized Portrait PDF pages!
    for p in manifest["parts"]:
        if p.get("is_base_sheet"):
            continue
        pid = p["id"]
        snum = int(p["sheet_num"])
        pf = front_pages_P[snum]
        pb = back_pages_P_unmirrored[snum]
        Hp, Wp, _ = pf.shape
        px_x, px_y = Wp / pw_mm, Hp / ph_mm
        pkind = p.get("part_kind", "slice")

        # Determine tight waste-margin crop box around this part on the PDF page (never clipping tabs, never hitting neighbor!)
        if pkind == "circular_disc":
            cx, cy = float(p["sheet_center_mm"][0]), float(p["sheet_center_mm"][1])
            R = float(p["radius_mm"])
            ear_d = max((float(t["depth_mm"]) for t in p.get("tabs", [])), default=0.0)
            pad = 2.0
            bx0 = max(0.0, cx - R - ear_d - pad)
            bx1 = min(pw_mm, cx + R + ear_d + pad)
            by0 = max(0.0, cy - R - pad)
            by1 = min(ph_mm, cy + R + pad)
            local_ox, local_oy = cx, cy  # disc local (0, 0) at (cx, cy) with +y upward (-row)
        else:
            sx0, sy0 = float(p["sheet_origin_mm"][0]), float(p["sheet_origin_mm"][1])
            s_start = float(p.get("s_start_mm", 0.0))
            corb_ext = float(p.get("corbel_ext_mm", 0.0))
            s_min = s_start - corb_ext
            full_w = float(p["length_mm"]) + corb_ext
            max_h = float(p["max_height_mm"])
            bot_tab_d = max((float(t["depth_mm"]) for t in p.get("tabs", []) if t.get("edge", "bottom") != "top"), default=0.0)
            top_tab_d = max((float(t["depth_mm"]) for t in p.get("tabs", []) if t.get("edge", "bottom") == "top"), default=0.0)
            pad_x = 1.8
            pad_top = 1.6
            pad_bot = 1.8
            bx0 = max(0.0, sx0 + s_min - pad_x)
            bx1 = min(pw_mm, sx0 + s_min + full_w + pad_x)
            by0 = max(0.0, sy0 - top_tab_d - pad_top)
            by1 = min(ph_mm, sy0 + max_h + bot_tab_d + pad_bot)
            local_ox, local_oy = sx0, sy0 + max_h  # slice/band local (s=0, z=0) at (sx0, sy0 + max_h) with +z upward (-row)

        c0 = max(0, int(math.floor(bx0 * px_x)))
        c1 = min(Wp, int(math.ceil(bx1 * px_x)))
        r0 = max(0, int(math.floor(by0 * px_y)))
        r1 = min(Hp, int(math.ceil(by1 * px_y)))
        crop_f = pf[r0:r1, c0:c1, :].copy()
        crop_b = pb[r0:r1, c0:c1, :].copy()

        mask = _segment_part_from_pdf_crop(crop_f, px_x, px_y, full_sheet_solid=False)
        cov = _measure_duplex_back_coverage(mask, crop_b, px_x)
        part_coverage[pid] = round(cov, 2)
        if cov < 95.0:
            duplex_errors.append(f"{pid} BACK duplex artwork coverage too low: {cov:.1f}%")
        if int(mask.sum()) < 50:
            duplex_errors.append(f"{pid} failed PDF cutout extraction (empty mask!)")

        # Local coordinates of crop pixel (row=0, col=0):
        # x_local(col) = (c0 + col)/px_x - local_ox
        # y_local(row) = local_oy - (r0 + row)/px_y   (so +y_local = +z for slices/bands, +y for discs!)
        extracted_parts[pid] = {
            "solid_mask": mask,
            "front_rgb": crop_f,
            "back_rgb": crop_b,
            "x_col0_mm": (c0 / px_x) - local_ox,
            "y_row0_mm": local_oy - (r0 / px_y),
            "px_per_mm_x": px_x,
            "px_per_mm_y": px_y,
            "area_mm2": round(float(mask.sum()) / (px_x * px_y), 2),
            "duplex_coverage_pct": round(cov, 2),
        }

    return {
        "pdf_path": pdf_path,
        "pdf_sha256": _sha256_file(pdf_path),
        "n_pages": len(page_paths),
        "expected_pages": expected_pages,
        "duplex_ok": len(duplex_errors) == 0,
        "duplex_errors": duplex_errors,
        "min_back_coverage_pct": round(min(part_coverage.values()), 2) if part_coverage else 0.0,
        "part_back_coverage_pct": part_coverage,
        "parts": extracted_parts,
    }


def mask_to_merged_boxes_mm(
    mask: np.ndarray,
    x_col0_mm: float,
    y_row0_mm: float,
    px_per_mm_x: float,
    px_per_mm_y: float,
    y_axis_down: bool = False,
    slope_tol_px: int = 1,
    min_span_mm: float = 0.08,
) -> List[Tuple[float, float, float, float]]:
    """Decompose an extracted 2D PDF boolean mask into exact minimal axis-aligned rectangles `(xa, xb, ya, yb)` in mm.

    - Exact 1-pixel precision on all vertical slot/tab/notch walls (`slope_tol_px=1` keeps smooth curves compact
      while NEVER merging across a slot opening or step edge!).
    - Uses conservative inner intersection `(max(c0), min(c1))` across merged curved rows so circular discs stay
      strictly within their cut radius with zero staircase bloat!
    """
    H, W = mask.shape
    if not mask.any():
        return []

    # Extract horizontal True runs per row
    row_runs: List[List[Tuple[int, int]]] = []
    for r in range(H):
        row = mask[r]
        if not row.any():
            row_runs.append([])
            continue
        padded = np.empty(W + 2, dtype=np.int8)
        padded[0] = 0
        padded[-1] = 0
        padded[1:-1] = row
        diff = np.diff(padded)
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        row_runs.append([(int(s), int(e)) for s, e in zip(starts, ends)])

    boxes: List[Tuple[float, float, float, float]] = []
    r = 0
    while r < H:
        runs0 = row_runs[r]
        if not runs0:
            r += 1
            continue
        r_end = r + 1
        cur_runs = list(runs0)
        while r_end < H:
            nxt = row_runs[r_end]
            if len(nxt) != len(runs0):
                break
            ok = True
            for (s0, e0), (sn, en) in zip(runs0, nxt):
                if abs(sn - s0) > slope_tol_px or abs(en - e0) > slope_tol_px:
                    ok = False
                    break
            if not ok:
                break
            # Conservative intersection across merged sloped rows (exact for straight vertical walls!)
            cur_runs = [(max(sc, sn), min(ec, en)) for (sc, ec), (sn, en) in zip(cur_runs, nxt)]
            r_end += 1

        if y_axis_down:
            ya = y_row0_mm + r / px_per_mm_y
            yb = y_row0_mm + r_end / px_per_mm_y
        else:
            yb = y_row0_mm - r / px_per_mm_y
            ya = y_row0_mm - r_end / px_per_mm_y

        if yb - ya >= min_span_mm:
            for sc, ec in cur_runs:
                xa = x_col0_mm + sc / px_per_mm_x
                xb = x_col0_mm + ec / px_per_mm_x
                if xb - xa >= min_span_mm:
                    boxes.append((xa, xb, ya, yb))
        r = r_end

    return boxes


def rotate_mask_45_uv(
    s1_info: dict,
    origin_y_mm: float,
) -> Tuple[np.ndarray, float, float, float, float]:
    """Sample Sheet 1's ACTUAL PDF-extracted world mask directly in the exact 45-deg (+u, -v) frame!

    Local frame at `(0, origin_y_mm)` with `euler="0 0 135"`:
      world_x = u * (-s2) - v * (+s2) = -s2 * (u + v)
      world_y = origin_y + u * (+s2) - v * (+s2) = origin_y + s2 * (u - v)
    Returns `(uv_mask, u_col0_mm, v_row0_mm, px_per_mm, px_per_mm)` with `y_axis_down=True`!
    """
    s1_mask = s1_info["solid_mask_world"]
    H, W = s1_mask.shape
    x0 = s1_info["x0_mm"]
    y0 = s1_info["y0_mm"]
    px_x = s1_info["px_per_mm_x"]
    px_y = s1_info["px_per_mm_y"]
    s2 = math.sqrt(0.5)

    # Active 45-deg footprint covering all Sheet 1 base slots & walls (excluding outer perimeter tabs which live on Sheet 1 world frame!)
    u_min, u_max = -45.0, 135.0
    v_min, v_max = -135.0, 45.0
    res = 8.0  # 8 px/mm = 0.125 mm exact resolution for 45-deg slot alignment
    nu = int(round((u_max - u_min) * res))
    nv = int(round((v_max - v_min) * res))
    us = u_min + (np.arange(nu) + 0.5) / res
    vs = v_min + (np.arange(nv) + 0.5) / res
    UU, VV = np.meshgrid(us, vs)
    WX = -s2 * (UU + VV)
    WY = origin_y_mm + s2 * (UU - VV)

    cols = np.round((WX - x0) * px_x).astype(np.int32)
    rows = np.round((WY - y0) * px_y).astype(np.int32)
    # Exclude Sheet 1's outer perimeter tabs (|x_w| > 136.85) which live on their own dual-hinged bodies!
    valid = (cols >= 0) & (cols < W) & (rows >= 0) & (rows < H) & (np.abs(WX) <= 136.85)
    uv_mask = np.zeros((nv, nu), dtype=bool)
    uv_mask[valid] = s1_mask[rows[valid], cols[valid]]
    return uv_mask, u_min, v_min, res, res


def slice_mask_region(
    mask: np.ndarray,
    x_col0_mm: float,
    y_row0_mm: float,
    px_per_mm_x: float,
    px_per_mm_y: float,
    y_axis_down: bool,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> np.ndarray:
    """Return a copy of `mask` keeping ONLY pixels whose mm center lies inside `[x_min, x_max] x [y_min, y_max]`."""
    H, W = mask.shape
    xs = x_col0_mm + (np.arange(W) + 0.5) / px_per_mm_x
    if y_axis_down:
        ys = y_row0_mm + (np.arange(H) + 0.5) / px_per_mm_y
    else:
        ys = y_row0_mm - (np.arange(H) + 0.5) / px_per_mm_y
    col_ok = (xs >= x_min) & (xs <= x_max)
    row_ok = (ys >= y_min) & (ys <= y_max)
    out = np.zeros_like(mask, dtype=bool)
    out[np.ix_(row_ok, col_ok)] = mask[np.ix_(row_ok, col_ok)]
    return out


def extract_band_pdf_segments(
    band_pdf: dict,
    L_band: float,
    H_mm: float,
    R_mm: float,
    extra_s_breaks: List[float],
    max_arc_deg: float = 4.5,
) -> Tuple[List[Tuple[float, float, List[Tuple[float, float]]]], List[Tuple[float, float, List[Tuple[float, float]]]]]:
    """Detect all chute/channel/slit-lock s-breakpoints & vertical (za, zb) solid spans DIRECTLY from the band's PDF mask!"""
    msk = band_pdf["solid_mask"]
    H_px, W_px = msk.shape
    x0 = band_pdf["x_col0_mm"]
    y0 = band_pdf["y_row0_mm"]
    px_x = band_pdf["px_per_mm_x"]
    px_y = band_pdf["px_per_mm_y"]
    s_mid = 0.5 * L_band

    xs = x0 + (np.arange(W_px) + 0.5) / px_x
    zs = y0 - (np.arange(H_px) + 0.5) / px_y
    z_ok = (zs >= 0.05) & (zs <= H_mm - 0.05)
    c_ok = (xs >= 0.0) & (xs <= L_band)
    sub = msk[np.ix_(z_ok, c_ok)]
    zs_sub = zs[z_ok]
    xs_sub = xs[c_ok]

    # Detect exact column transitions in the PDF mask (chutes, horizontal channels, vertical slit-locks!)
    s_breaks = {0.0, s_mid, L_band}
    for sb in extra_s_breaks:
        if 0.0 < sb < L_band:
            s_breaks.add(float(sb))
    if sub.shape[1] > 2:
        col_diff = np.abs(np.diff(sub.astype(np.int8), axis=1)).sum(axis=0)
        trans_cols = np.where(col_diff >= 3)[0]
        # Cluster nearby transition columns (1-2px antialias) to crisp breakpoints
        prev_c = -10
        for tc in trans_cols:
            if tc - prev_c > 2:
                s_breaks.add(float(xs_sub[tc]))
            prev_c = int(tc)

    max_arc = max(0.8, R_mm * math.radians(max_arc_deg))

    def _split_wing(pts_raw: List[float]) -> List[Tuple[float, float]]:
        pts = sorted(pts_raw)
        # Merge breakpoints closer than 0.20 mm so tiny 1px slivers don't create degenerate boxes
        merged = [pts[0]]
        for p in pts[1:]:
            if p - merged[-1] >= 0.20 or abs(p - L_band) < 1e-4 or abs(p - s_mid) < 1e-4:
                merged.append(p)
        dense = [merged[0]]
        for a, b in zip(merged[:-1], merged[1:]):
            n = max(1, int(math.ceil((b - a) / max_arc)))
            for k in range(1, n + 1):
                dense.append(a + (b - a) * k / n)
        return [(a, b) for a, b in zip(dense[:-1], dense[1:]) if b - a >= 0.12]

    def _z_spans_for_seg(sa: float, sb: float) -> List[Tuple[float, float]]:
        cmask = (xs_sub >= sa + 0.05) & (xs_sub <= sb - 0.05)
        if not cmask.any():
            cmask = (xs_sub >= sa) & (xs_sub <= sb)
        if not cmask.any():
            return []
        # Majority vote across segment columns (>= 50% solid) preserves exact chutes/channels/slits straight from PDF!
        col_frac = sub[:, cmask].mean(axis=1) >= 0.5
        if not col_frac.any():
            return []
        # zs_sub is descending (top row = high z -> bottom row = low z)
        padded = np.empty(len(col_frac) + 2, dtype=np.int8)
        padded[0] = 0
        padded[-1] = 0
        padded[1:-1] = col_frac
        diff = np.diff(padded)
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        spans = []
        for r0, r1 in zip(starts, ends):
            zb = float(zs_sub[r0])
            za = float(zs_sub[r1 - 1])
            if zb - za >= 0.12:
                spans.append((max(0.0, za), min(H_mm, zb)))
        return spans

    pos_raw = _split_wing([s for s in s_breaks if s >= s_mid - 1e-6])
    neg_raw = list(reversed(_split_wing([s for s in s_breaks if s <= s_mid + 1e-6])))
    pos_out = [(sa, sb, _z_spans_for_seg(sa, sb)) for (sa, sb) in pos_raw]
    neg_out = [(sa, sb, _z_spans_for_seg(sa, sb)) for (sa, sb) in neg_raw]
    return pos_out, neg_out


def write_pdf_double_sided_obj(
    obj_path: str,
    atlas_png_path: str,
    solid_mask: np.ndarray,
    front_rgb: np.ndarray,
    back_rgb: np.ndarray,
    x_col0_mm: float,
    y_row0_mm: float,
    px_per_mm_x: float,
    px_per_mm_y: float,
    paper_thick_mm: float = 0.35,
    plane: str = "XZ",
    y_axis_down: bool = False,
    flip_back_u: bool = False,
    slope_tol_px: int = 2,
):
    """Build a crisp double-sided textured 3D OBJ directly from ACTUAL PDF FRONT & BACK pages + PDF `solid_mask`!

    Packs `[front_rgb | back_rgb]` into `atlas_png_path` (`u in [0, 0.5]` = PDF FRONT, `u in [0.5, 1.0]` = PDF BACK).
    `plane`:
      - `"XZ"`: slice/flame vertical plate (local X = mask X, local Z = mask Y, thickness along Y in [-t/2, +t/2])
      - `"XY"`: horizontal sheet/disc (local X = mask X, local Y = mask Y, thickness along Z in [-t/2, +t/2])
    """
    H, W = solid_mask.shape
    # Build side-by-side Front | Back atlas PNG (dilated slightly on edges so zero red cut bleed shows on borders)
    f_im = Image.fromarray(front_rgb)
    b_im = Image.fromarray(back_rgb)
    # Resize atlas to crisp <= 1024 px per side for fast MuJoCo OpenGL loading
    scale = min(1.0, 960.0 / max(W, H))
    tw, th = max(16, int(round(W * scale))), max(16, int(round(H * scale)))
    atlas = Image.new("RGB", (2 * tw, th))
    atlas.paste(f_im.resize((tw, th), Image.Resampling.LANCZOS), (0, 0))
    atlas.paste(b_im.resize((tw, th), Image.Resampling.LANCZOS), (tw, 0))
    atlas.save(atlas_png_path)

    boxes = mask_to_merged_boxes_mm(
        solid_mask, x_col0_mm, y_row0_mm, px_per_mm_x, px_per_mm_y,
        y_axis_down=y_axis_down, slope_tol_px=slope_tol_px, min_span_mm=0.10,
    )

    x_span = W / px_per_mm_x
    y_span = H / px_per_mm_y
    ht = (paper_thick_mm / 1000.0) * 0.5

    def uv_f(xm: float, ym: float) -> Tuple[float, float]:
        u = max(0.0, min(1.0, (xm - x_col0_mm) / max(1e-6, x_span)))
        if y_axis_down:
            v = 1.0 - max(0.0, min(1.0, (ym - y_row0_mm) / max(1e-6, y_span)))
        else:
            v = 1.0 - max(0.0, min(1.0, (y_row0_mm - ym) / max(1e-6, y_span)))
        return (0.5 * u, v)

    def uv_b(xm: float, ym: float) -> Tuple[float, float]:
        u = max(0.0, min(1.0, (xm - x_col0_mm) / max(1e-6, x_span)))
        if flip_back_u:
            u = 1.0 - u
        if y_axis_down:
            v = 1.0 - max(0.0, min(1.0, (ym - y_row0_mm) / max(1e-6, y_span)))
        else:
            v = 1.0 - max(0.0, min(1.0, (y_row0_mm - ym) / max(1e-6, y_span)))
        return (0.5 + 0.5 * u, v)

    verts: List[Tuple[float, float, float]] = []
    uvs: List[Tuple[float, float]] = []
    faces: List[Tuple[int, int, int, int]] = []  # (a, b, c, vn_idx)

    if plane == "XZ":
        vns = [
            (0.0, +1.0, 0.0),   # 1: +Y front
            (0.0, -1.0, 0.0),   # 2: -Y back
            (-1.0, 0.0, 0.0),   # 3: -X edge
            (+1.0, 0.0, 0.0),   # 4: +X edge
            (0.0, 0.0, -1.0),   # 5: -Z edge
            (0.0, 0.0, +1.0),   # 6: +Z edge
        ]
    else:
        vns = [
            (0.0, 0.0, +1.0),   # 1: +Z top
            (0.0, 0.0, -1.0),   # 2: -Z bottom
            (0.0, -1.0, 0.0),   # 3: -Y edge
            (+1.0, 0.0, 0.0),   # 4: +X edge
            (0.0, +1.0, 0.0),   # 5: +Y edge
            (-1.0, 0.0, 0.0),   # 6: -X edge
        ]

    for xa, xb, ya, yb in boxes:
        x0, x1 = xa / 1000.0, xb / 1000.0
        y0, y1 = ya / 1000.0, yb / 1000.0
        base = len(verts) + 1
        if plane == "XZ":
            # Front (+Y), Back (-Y)
            verts.extend([
                (x0, +ht, y0), (x1, +ht, y0), (x1, +ht, y1), (x0, +ht, y1),
                (x0, -ht, y0), (x1, -ht, y0), (x1, -ht, y1), (x0, -ht, y1),
            ])
        else:
            # Front (+Z), Back (-Z)
            verts.extend([
                (x0, y0, +ht), (x1, y0, +ht), (x1, y1, +ht), (x0, y1, +ht),
                (x0, y0, -ht), (x1, y0, -ht), (x1, y1, -ht), (x0, y1, -ht),
            ])
        uvs.extend([
            uv_f(xa, ya), uv_f(xb, ya), uv_f(xb, yb), uv_f(xa, yb),
            uv_b(xa, ya), uv_b(xb, ya), uv_b(xb, yb), uv_b(xa, yb),
        ])
        f0, f1, f2, f3 = base, base + 1, base + 2, base + 3
        b0, b1, b2, b3 = base + 4, base + 5, base + 6, base + 7
        if plane == "XZ":
            faces.extend([
                (f0, f3, f2, 1), (f0, f2, f1, 1),
                (b0, b1, b2, 2), (b0, b2, b3, 2),
                (b0, b3, f3, 3), (b0, f3, f0, 3),
                (f1, f2, b2, 4), (f1, b2, b1, 4),
                (b0, f0, f1, 5), (b0, f1, b1, 5),
                (f3, b3, b2, 6), (f3, b2, f2, 6),
            ])
        else:
            faces.extend([
                (f0, f1, f2, 1), (f0, f2, f3, 1),
                (b0, b2, b1, 2), (b0, b3, b2, 2),
                (f0, b0, b1, 3), (f0, b1, f1, 3),
                (f1, b1, b2, 4), (f1, b2, f2, 4),
                (f2, b2, b3, 5), (f2, b3, f3, 5),
                (f3, b3, b0, 6), (f3, b0, f0, 6),
            ])

    with open(obj_path, "w") as f:
        for x, y, z in verts:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, v in uvs:
            f.write(f"vt {u:.5f} {v:.5f}\n")
        for nx, ny, nz in vns:
            f.write(f"vn {nx:.1f} {ny:.1f} {nz:.1f}\n")
        for a, b, c, n in faces:
            f.write(f"f {a}/{a}/{n} {b}/{b}/{n} {c}/{c}/{n}\n")
    return len(boxes)
