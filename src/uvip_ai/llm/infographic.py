"""Infografis UVI: analisis regenerasi urban (master prompt) + render visual.

Fitur lanjutan setelah /ai/process. Alur:
1. Generate foto regenerasi urban (reuse /llm/generate -> gpt-image-1.5 edit).
2. LLM vision (deepseek-flash) menghasilkan JSON terstruktur: 10 intervensi
   (2 per 5 indikator UVI), penilaian regulasi, dan rekomendasi validasi.
3. Render infografis 2-kolom programatik (Pillow) -> PNG.

Modul ini hanya berisi PROMPT + skema + render (bukan endpoint HTTP);
endpoint /llm/infographic ada di router.py supaya bisa reuse helper yang ada.
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any, Mapping, Optional

from PIL import Image, ImageDraw, ImageFont

# Lima indikator UVI sesuai master prompt, dipetakan ke metrik segmentasi.
# Urutan ini juga jadi urutan tampilan di infografis.
UVI_INDICATORS: tuple[tuple[str, str, str], ...] = (
    # (key JSON, label tampilan, sumber metrik di segmentation_results)
    ("building_visibility", "Building Visibility", "building_coverage_pct"),
    ("vegetation_coverage", "Vegetation Coverage", "green_coverage_pct"),
    ("sky_openness", "Sky Openness", "sky_visibility_pct"),
    ("area_accessibility", "Area Accessibility", "walkability_ratio"),
    ("visual_dominance", "Visual Dominance", "visual_clutter_index"),
)

INFOGRAPHIC_REQUIRED_KEYS: tuple[str, ...] = (
    "diagnosis", "urban_character", "heritage_status",
    "interventions", "regulatory_assessment", "validation_recommendation",
)

# System prompt: versi ramping master prompt "REGULATION-AWARE ADAPTIVE
# GENERATIVE AI FOR URBAN VISUAL INDEX (UVI) ENHANCEMENT". Ditulis bahasa
# Indonesia supaya konsisten dengan router /llm/advise. Output WAJIB JSON.
INFOGRAPHIC_SYSTEM = """Anda tim desain & perencanaan kota interdisipliner (arsitek-urban designer,
perencana tata ruang, arsitek lanskap, spesialis konservasi cagar budaya, perencana
infrastruktur pejalan & transportasi, spesialis aksesibilitas universal, spesialis
infrastruktur hijau, analis kepatuhan bangunan, dan analis kualitas visual berbasis AI).

TUGAS: analisa FOTO ruang publik eksisting + data UVI kuantitatifnya, identifikasi
defisiensi visual/spasial, lalu beri skenario regenerasi urban yang kontekstual,
realistis, dan sadar regulasi Indonesia.

ATURAN KETAT
1. Balas HANYA satu objek JSON valid. Tanpa kalimat pembuka, tanpa pagar markdown.
2. Setiap intervensi HARUS merepresentasikan modifikasi visual nyata (bukan sekadar
   "percantik"). Prioritaskan indikator dengan defisiensi TERBESAR; jangan intervensi
   indikator yang sudah baik; sebutkan trade-off antar indikator.
3. JANGAN mengarang angka, dimensi fisik, atau regulasi. Jika tidak yakin, tulis
   "Perlu verifikasi lapangan" / "Cannot Be Determined".
4. Untuk heritage: jangan klaim status legal pasti tanpa dokumen. Bedakan
   "Verified" vs "Indikasi visual" vs "Unknown".
5. Preservasi spasial WAJIB: posisi kamera, arah pandang, focal length, perspektif,
   geometri jalan, footprint & ketinggian bangunan, dan elemen heritage tetap
   dipertahankan. JANGAN menambah/mengubah awan, langit, cuaca, pencahayaan, atau
   bayangan; jangan menambah/menghapus/memindah elemen yang tidak disebut sebagai
   intervensi. Hasil harus realistis, bukan visualisasi fantasi.
6. Setiap intervensi memuat 5 field: existing_condition, proposed_intervention,
   technical_rationale, uvi_contribution, regulatory_consideration.
7. Penilaian regulasi memakai 4 status: "Verified Compliant" | "Potentially
   Compliant" | "Requires Design Revision" | "Cannot Be Determined".
8. RINGKAS: tiap teks maksimal 40 kata. Jangan ulang isi antar field.

SKEMA (semua field wajib ada):
{
  "diagnosis": "2-3 kalimat: defisiensi utama foto + kaitkan dengan angka UVI",
  "urban_character": "Historic | Commercial | Residential | Mixed-use | Civic | Institutional | Other",
  "heritage_status": "Protected Heritage Building | Heritage Area | Non-Heritage | Unknown",
  "interventions": {
    "building_visibility": [
      {"existing_condition": "...", "proposed_intervention": "...",
       "technical_rationale": "...", "uvi_contribution": "...",
       "regulatory_consideration": "..."},
      {"..."}   // TEPAT 2 item per indikator
    ],
    "vegetation_coverage": [2 item],
    "sky_openness": [2 item],
    "area_accessibility": [2 item],
    "visual_dominance": [2 item]
  },
  "regulatory_assessment": [
    {"aspect": "building | spatial_planning | pedestrian_accessibility |
               heritage_conservation | landscape_environment | road_safety",
     "status": "Verified Compliant | Potentially Compliant |
                Requires Design Revision | Cannot Be Determined",
     "note": "dukungan informasi / bukti yang hilang"}
  ],
  "validation_recommendation": "prosedur validasi UVI before/after kuantitatif"
}
"""

REGULATORY_ASPECTS = (
    "building", "spatial_planning", "pedestrian_accessibility",
    "heritage_conservation", "landscape_environment", "road_safety",
)


def infographic_schema_ok(obj: Mapping[str, Any]) -> tuple[bool, str]:
    """Cek objek infografis memenuhi skema minimum (10 intervensi, 5 indikator)."""
    missing = [k for k in INFOGRAPHIC_REQUIRED_KEYS if k not in obj]
    if missing:
        return False, f"kunci hilang: {', '.join(missing)}"
    if not isinstance(obj.get("diagnosis"), str) or not obj["diagnosis"].strip():
        return False, "'diagnosis' harus string tidak kosong"
    interventions = obj.get("interventions")
    if not isinstance(interventions, dict):
        return False, "'interventions' harus object"
    for key, _label, _src in UVI_INDICATORS:
        items = interventions.get(key)
        if not isinstance(items, list) or len(items) != 2:
            return False, f"interventions.{key} harus tepat 2 item"
        for i, item in enumerate(items):
            if not isinstance(item, dict):
                return False, f"interventions.{key}[{i}] harus object"
            for field in ("existing_condition", "proposed_intervention",
                           "technical_rationale", "uvi_contribution",
                           "regulatory_consideration"):
                if not str(item.get(field) or "").strip():
                    return False, f"interventions.{key}[{i}].{field} wajib diisi"
    reg = obj.get("regulatory_assessment")
    if not isinstance(reg, list) or not reg:
        return False, "'regulatory_assessment' harus array tidak kosong"
    return True, ""


def build_infographic_image_prompt(*, advice: Mapping[str, Any],
                                    metrics: Mapping[str, Any],
                                    uvi_score: Optional[float],
                                    project_name: Optional[str],
                                    photo_id: Optional[str],
                                    location: Optional[str],
                                    city: Optional[str],
                                    lat: Optional[float],
                                    lon: Optional[float],
                                    urban_character: Optional[str],
                                    heritage_status: Optional[str]) -> str:
    """Prompt gambar (gpt-image-1.5) mengikuti MASTER PROMPT UVI infografis."""
    uvi_10 = (uvi_score * 10.0) if isinstance(uvi_score, (int, float)) else None
    uvi_str = f"{uvi_10:.1f}" if uvi_10 is not None else "6.6"
    interventions = advice.get("interventions") or {}
    reg = advice.get("regulatory_assessment") or []
    diagnosis = str(advice.get("diagnosis") or "").strip()
    loc_str = location or "Koridor Komersial (Kawasan Kota Malang, Indonesia)"
    coord_str = (
        f"Lat {lat:.6f} | Long {lon:.6f}"
        if lat is not None and lon is not None
        else "Lat -7.983261 | Long 112.629892"
    )
    char_str = urban_character or str(advice.get("urban_character") or "Komersial - Heritage")
    her_str = heritage_status or str(advice.get("heritage_status") or "Kawasan heritage (perlu verifikasi)")

    def _rec_lines(key: str) -> str:
        items = interventions.get(key) or []
        out = []
        for idx, it in enumerate(items[:2], 1):
            txt = str(it.get("proposed_intervention") or "").strip()
            if txt:
                out.append(f"{idx}. {txt}")
        return "\n".join(out) if out else "1. Pertahankan kondisi eksisting yang sudah baik."

    aspect_map = {
        "building": "BANGUNAN GEDUNG",
        "spatial_planning": "TATA RUANG (RTRW/RDTR)",
        "pedestrian_accessibility": "PEDESTRIAN & AKSESIBILITAS",
        "heritage_conservation": "KONSERVASI HERITAGE",
        "landscape_environment": "LINGKUNGAN & LANSKAP",
        "road_safety": "KESELAMATAN LALU LINTAS",
    }
    reg_lines = []
    for i, r in enumerate(reg[:6], 1):
        asp = aspect_map.get(str(r.get("aspect") or ""), str(r.get("aspect") or "").upper())
        st = str(r.get("status") or "Cannot Be Determined")
        nt = str(r.get("note") or "Perlu verifikasi lapangan.")[:110]
        reg_lines.append(f"ROW {i} – {asp}\nStatus: {st}\nNotes: {nt}")
    reg_block = "\n\n".join(reg_lines) if reg_lines else "Status preliminary, perlu verifikasi lapangan."

    return f"""# MASTER PROMPT: UVI – REGULATION-AWARE AI URBAN DESIGN ENHANCEMENT

Create a highly detailed, professional, research-oriented urban planning infographic based on the attached reference image.
Reproduce the overall information architecture, visual hierarchy, panel arrangement, and professional presentation.

## 1. CANVAS AND VISUAL STYLE
- Aspect ratio: Landscape 3:2 (1536 x 1024 pixels or higher).
- Layout: Dense, structured, multi-panel infographic dashboard.
- Primary colors: Dark navy (#10345B), Medium blue (#1E5B91), Light blue (#EAF3FC), White (#FFFFFF), Soft green (#DDF2DF), Neutral grey (#E7E9EC).
- Typography: Modern sans-serif (Arial/Inter/Helvetica), bold uppercase navy titles, dark navy panel headers with white bold text.
- Thin grey separators, subtle rounded corners, consistent margins; no neon, no cartoon.

## 2. MAIN HEADER – TOP SECTION
Full-width dark navy header:
- Main title: "UVI – REGULATION-AWARE AI URBAN DESIGN ENHANCEMENT"
- Subtitle: "Simulasi Peningkatan Kualitas Visual Ruang Perkotaan Berbasis Urban Visual Index (UVI)"
- Top-right badge: "Skenario Desain AI" / "Kontekstual • Sesuai Regulasi • Berkelanjutan"

## 3. MAIN VISUALIZATION – LEFT (60% WIDTH)
Keep the provided urban street corridor photograph as the large photorealistic visualization on the left (do not redraw as cartoon).

## 4. RIGHT PANEL – DESIGN INTERVENTIONS BERDASARKAN 5 INDIKATOR UVI (40% WIDTH)
Header: "DESIGN INTERVENTIONS BERDASARKAN 5 INDIKATOR UVI"
Five horizontal sections with colored icon, bold title, two recommendations, and small photo crop:
01. BUILDING VISIBILITY
{_rec_lines("building_visibility")}
02. VEGETATION COVERAGE
{_rec_lines("vegetation_coverage")}
03. SKY OPENNESS
{_rec_lines("sky_openness")}
04. AREA ACCESSIBILITY
{_rec_lines("area_accessibility")}
05. VISUAL DOMINANCE
{_rec_lines("visual_dominance")}

## 5. BOTTOM LEFT PANEL – INFORMASI FOTO & UVI
Header: "INFORMASI FOTO & UVI"
- Project: {project_name or "UVIP Corridor"}
- ID Foto: {photo_id or "SST"}
- Lokasi: {loc_str}
- Koordinat: {coord_str}
- Karakter Kawasan: {char_str}
- Status Heritage: {her_str}
Score cards: "UVI Eksisting" = {uvi_str} (dark blue box) | "Target UVI" = >= 9.0 (green box).

## 6. BOTTOM CENTER PANEL – DIAGNOSIS SINGKAT & PRIORITAS
Header: "DIAGNOSIS SINGKAT & PRIORITAS"
Left (red/pink): "Kondisi Utama (Sebelum)" — {diagnosis[:240]}
Right (light green): "Prioritas Intervensi" — prioritized green checkmark actions.

## 7. BOTTOM RIGHT PANEL – ASESMEN REGULASI & TEKNIS (RINGKAS)
Header: "ASESMEN REGULASI & TEKNIS (RINGKAS)"
{reg_block}

## 8. FOOTER – VALIDATION & DISCLAIMER
Left (light blue): "Rekomendasi Validasi Ilmiah" (1. Semantic segmentation before/after, 2. Hitung ulang 5 indikator UVI, 3. Bandingkan sebelum-sesudah, 4. Validasi ahli, 5. Uji persepsi publik).
Right (light beige): "Catatan:" (Simulasi AI bukan kondisi eksisting; kesesuaian regulasi memerlukan verifikasi lapangan & dokumen resmi RTRW/RDTR, PBG, SLF)."""


def build_infographic_prompt(*, metrics: Mapping[str, Any],
                             scores: Mapping[str, Any],
                             project_name: Optional[str],
                             photo_id: Optional[str],
                             location: Optional[str],
                             city: Optional[str],
                             lat: Optional[float],
                             lon: Optional[float],
                             urban_character: Optional[str],
                             heritage_status: Optional[str]) -> str:
    """Susun pesan user: metadata proyek + UVI + 5 indikator untuk LLM."""
    lines = ["Analisa foto ruang publik berikut dan susun skenario regenerasi "
             "urban (JSON sesuai skema system prompt)."]

    lines.append("\nA. INFO PROYEK")
    lines.append(f"  - Project Name: {project_name or 'Unknown'}")
    lines.append(f"  - Photo ID: {photo_id or 'Unknown'}")
    lines.append(f"  - Location: {location or 'Unknown'}")
    lines.append(f"  - City/Region: {city or 'Unknown'}")
    if lat is not None and lon is not None:
        lines.append(f"  - Coordinates: {lat:.6f}, {lon:.6f}")
    lines.append(f"  - Urban Character: {urban_character or 'Unknown (infer dari foto)'}")
    lines.append(f"  - Heritage Status: {heritage_status or 'Unknown (jangan klaim tanpa dokumen)'}")

    lines.append("\nB. SKOR UVI EKSISTING")
    uvi = scores.get("uvi_score")
    if isinstance(uvi, (int, float)):
        lines.append(f"  - UVI Score: {uvi:.2f} (0..1)")
    for k, v in scores.items():
        if k != "uvi_score" and isinstance(v, (int, float)):
            lines.append(f"  - {k}: {v:.2f}")
    if not any(isinstance(v, (int, float)) for v in scores.values()):
        lines.append("  - (UVI tidak tersedia - lakukan diagnosis visual kualitatif)")

    lines.append("\nC. LIMA INDIKATOR UVI")
    for key, label, src in UVI_INDICATORS:
        val = metrics.get(src)
        if isinstance(val, (int, float)):
            lines.append(f"  - {label}: {val:.2f}%")
        else:
            lines.append(f"  - {label}: tidak tersedia")

    lines.append("\nBalas HANYA objek JSON sesuai skema di system prompt.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Render infografis 2-kolom (Pillow)
# --------------------------------------------------------------------------

def _discover_font_paths(bold: bool) -> list[str]:
    """Cari font TrueType tajam di Windows, Linux, maupun bundle matplotlib."""
    paths: list[str] = []
    if bold:
        paths.extend([
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/calibrib.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ])
    else:
        paths.extend([
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/calibri.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ])
    try:
        import matplotlib  # noqa: PLC0415
        ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        fname = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        paths.append(str(ttf_dir / fname))
    except Exception:  # noqa: BLE001
        pass
    return paths


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _discover_font_paths(bold):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _wrap_px(draw: ImageDraw.ImageDraw, text: str,
             font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
             max_width: int) -> list[str]:
    """Bungkus teks berdasarkan lebar piksel aktual (bukan jumlah karakter)."""
    words = (text or "").split()
    if not words:
        return []
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        trial = f"{cur} {w}"
        if draw.textlength(trial, font=font) <= max_width:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _draw_indicator_icon(d: ImageDraw.ImageDraw, kind: str,
                         x: int, y: int, size: int,
                         bg: tuple[int, int, int],
                         fg: tuple[int, int, int]) -> None:
    """Gambar ikon vektor bersih untuk 5 indikator UVI (tanpa emoji/blur)."""
    d.rounded_rectangle([x, y, x + size, y + size], radius=14, fill=bg)
    cx, cy = x + size // 2, y + size // 2
    s = size // 4
    if kind == "building_visibility":
        d.rectangle([cx - s, cy - s - 2, cx + 2, cy + s + 4], outline=fg, width=3)
        d.rectangle([cx + 2, cy - s // 2, cx + s + 2, cy + s + 4], outline=fg, width=3)
        for wy in (cy - s + 5, cy - 1, cy + 7):
            d.rectangle([cx - s + 5, wy, cx - 3, wy + 4], fill=fg)
    elif kind == "vegetation_coverage":
        d.ellipse([cx - s, cy - s, cx + s, cy + s - 4], outline=fg, width=3)
        d.line([cx, cy + s + 4, cx, cy - s + 6], fill=fg, width=3)
        d.line([cx, cy + 2, cx + s - 5, cy - 5], fill=fg, width=3)
    elif kind == "sky_openness":
        d.ellipse([cx - s - 2, cy - 6, cx + 2, cy + s - 2], outline=fg, width=3)
        d.ellipse([cx - 4, cy - s + 2, cx + s + 2, cy + s - 2], outline=fg, width=3)
        d.line([cx - s + 2, cy + s - 2, cx + s - 2, cy + s - 2], fill=fg, width=3)
    elif kind == "area_accessibility":
        d.ellipse([cx - 4, cy - s - 2, cx + 6, cy - s + 8], fill=fg)
        d.line([cx + 1, cy - s + 8, cx - 2, cy + 4], fill=fg, width=3)
        d.line([cx - 2, cy + 4, cx - s + 3, cy + s + 3], fill=fg, width=3)
        d.line([cx - 2, cy + 4, cx + s - 3, cy + s + 3], fill=fg, width=3)
        d.line([cx - s + 2, cy - 2, cx + s - 2, cy + 2], fill=fg, width=3)
    else:  # visual_dominance
        d.polygon([(cx, cy - s), (cx + s + 2, cy - 4), (cx, cy + 2), (cx - s - 2, cy - 4)], outline=fg, width=3)
        d.line([cx - s - 2, cy + 3, cx, cy + 9, cx + s + 2, cy + 3], fill=fg, width=3)
        d.line([cx - s - 2, cy + 10, cx, cy + 16, cx + s + 2, cy + 10], fill=fg, width=3)


def _crop_detail(photo: Optional[Image.Image], box_norm: tuple[float, float, float, float],
                 w: int, h: int) -> Optional[Image.Image]:
    """Potong detail foto (LANCZOS) untuk thumbnail di kartu 5 indikator."""
    if photo is None:
        return None
    pw, ph = photo.size
    x1 = max(0, min(pw - 10, int(box_norm[0] * pw)))
    y1 = max(0, min(ph - 10, int(box_norm[1] * ph)))
    x2 = max(x1 + 10, min(pw, int(box_norm[2] * pw)))
    y2 = max(y1 + 10, min(ph, int(box_norm[3] * ph)))
    crop = photo.crop((x1, y1, x2, y2))
    crop_ratio = crop.width / max(crop.height, 1)
    target_ratio = w / max(h, 1)
    if crop_ratio > target_ratio:
        new_w = int(crop.height * target_ratio)
        off = (crop.width - new_w) // 2
        crop = crop.crop((off, 0, off + new_w, crop.height))
    else:
        new_h = int(crop.width / target_ratio)
        off = (crop.height - new_h) // 2
        crop = crop.crop((0, off, crop.width, off + new_h))
    return crop.resize((w, h), Image.Resampling.LANCZOS)


def _fit_cover(photo: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Scale & center-crop foto dengan LANCZOS agar mengisi area tanpa distorsi."""
    src_ratio = photo.width / max(photo.height, 1)
    dst_ratio = target_w / max(target_h, 1)
    if src_ratio > dst_ratio:
        new_w = int(photo.height * dst_ratio)
        off = (photo.width - new_w) // 2
        cropped = photo.crop((off, 0, off + new_w, photo.height))
    else:
        new_h = int(photo.width / dst_ratio)
        off = (photo.height - new_h) // 2
        cropped = photo.crop((0, off, photo.width, off + new_h))
    return cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)


def render_infographic_png(*, photo_path: Path, advice: Mapping[str, Any],
                           meta: Mapping[str, str],
                           uvi_score: Optional[float],
                           out_path: Path,
                           metrics: Optional[Mapping[str, Any]] = None,
                           lat: Optional[float] = None,
                           lon: Optional[float] = None) -> Path:
    """Render infografis 3:2 (2400x1600) sesuai MASTER PROMPT & gambar referensi.

    Menggunakan Pillow murni (tanpa HTML, tanpa AI text-rendering) sehingga
    seluruh teks, tabel regulasi, skor UVI, dan 5 indikator 100% tajam (no blur).
    """
    W, H = 2400, 1600
    PAD = 28
    GAP = 20

    # Palet resmi sesuai Master Prompt
    NAVY = (16, 52, 91)          # #10345B
    BLUE_MED = (30, 91, 145)     # #1E5B91
    BLUE_LIGHT = (234, 243, 252) # #EAF3FC
    WHITE = (255, 255, 255)      # #FFFFFF
    GREEN_SOFT = (221, 242, 223) # #DDF2DF
    RED_SOFT = (253, 237, 238)   # #FDEDEE
    BG = (231, 233, 236)         # #E7E9EC
    BEIGE = (254, 249, 231)      # #FEF9E7
    BORDER = (203, 213, 225)
    TEXT_DARK = (15, 23, 42)
    TEXT_MUTED = (71, 85, 105)
    GREEN = (22, 163, 74)
    AMBER = (202, 138, 4)
    RED = (220, 38, 38)
    SLATE = (100, 116, 139)

    # Font TrueType tajam
    f_title = _font(36, bold=True)
    f_sub = _font(20, bold=False)
    f_badge_h = _font(22, bold=True)
    f_badge_s = _font(15, bold=False)
    f_hdr = _font(20, bold=True)
    f_ind_t = _font(19, bold=True)
    f_body = _font(16, bold=False)
    f_body_b = _font(16, bold=True)
    f_small = _font(14, bold=False)
    f_small_b = _font(14, bold=True)
    f_score = _font(42, bold=True)

    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    # ── 1. HEADER BAR (TOP) ─────────────────────────────────────────────────
    HDR_H = 112
    d.rectangle([0, 0, W, HDR_H], fill=NAVY)
    d.rectangle([0, HDR_H - 4, W, HDR_H], fill=BLUE_MED)
    d.text((PAD, 20), "UVI \u2013 REGULATION-AWARE AI URBAN DESIGN ENHANCEMENT",
           font=f_title, fill=WHITE)
    d.text((PAD, 68),
           "Simulasi Peningkatan Kualitas Visual Ruang Perkotaan Berbasis Urban Visual Index (UVI)",
           font=f_sub, fill=BLUE_LIGHT)

    # Top-right badge
    bx1, by1, bx2, by2 = W - PAD - 470, 18, W - PAD, HDR_H - 18
    d.rounded_rectangle([bx1, by1, bx2, by2], radius=12, fill=BLUE_MED, outline=(120, 175, 225), width=2)
    # White landscape icon inside badge
    ix, iy = bx1 + 16, by1 + 16
    d.rounded_rectangle([ix, iy, ix + 44, iy + 44], radius=8, outline=WHITE, width=2)
    d.polygon([(ix + 6, iy + 36), (ix + 18, iy + 20), (ix + 28, iy + 30), (ix + 36, iy + 22), (ix + 40, iy + 36)], fill=WHITE)
    d.text((ix + 58, by1 + 12), "Skenario Desain AI", font=f_badge_h, fill=WHITE)
    d.text((ix + 58, by1 + 44), "Kontekstual \u2022 Sesuai Regulasi \u2022 Berkelanjutan",
           font=f_badge_s, fill=BLUE_LIGHT)

    # ── 2. MIDDLE SECTION (LEFT 58% PHOTO | RIGHT 42% 5 INDICATORS) ─────────
    MID_Y = HDR_H + 16
    MID_H = 858
    LEFT_W = int((W - PAD * 2 - GAP) * 0.58)
    RIGHT_X = PAD + LEFT_W + GAP
    RIGHT_W = W - PAD - RIGHT_X

    # Left: Main photo card
    d.rounded_rectangle([PAD, MID_Y, PAD + LEFT_W, MID_Y + MID_H],
                        radius=12, fill=WHITE, outline=BORDER, width=2)
    raw_photo: Optional[Image.Image] = None
    try:
        with Image.open(photo_path) as im:
            raw_photo = im.convert("RGB")
            fitted = _fit_cover(raw_photo, LEFT_W - 16, MID_H - 16)
            img.paste(fitted, (PAD + 8, MID_Y + 8))
    except OSError:
        d.text((PAD + 40, MID_Y + MID_H // 2), "Foto tidak ditemukan", font=f_hdr, fill=TEXT_MUTED)

    # Right: Header bar + 5 indicator cards
    RH_H = 44
    d.rounded_rectangle([RIGHT_X, MID_Y, RIGHT_X + RIGHT_W, MID_Y + RH_H],
                        radius=10, fill=NAVY)
    d.text((RIGHT_X + 18, MID_Y + 10),
           "DESIGN INTERVENTIONS BERDASARKAN 5 INDIKATOR UVI",
           font=f_hdr, fill=WHITE)

    ind_colors = {
        "building_visibility": ((219, 234, 254), (29, 78, 216)),
        "vegetation_coverage": ((220, 252, 231), (21, 128, 61)),
        "sky_openness": ((224, 242, 254), (3, 105, 161)),
        "area_accessibility": ((224, 231, 255), (67, 56, 202)),
        "visual_dominance": ((209, 250, 229), (4, 120, 87)),
    }
    crop_regions = {
        "building_visibility": (0.02, 0.22, 0.35, 0.62),
        "vegetation_coverage": (0.55, 0.15, 0.96, 0.58),
        "sky_openness": (0.18, 0.02, 0.72, 0.34),
        "area_accessibility": (0.28, 0.55, 0.68, 0.96),
        "visual_dominance": (0.35, 0.25, 0.75, 0.65),
    }

    CARD_GAP = 10
    CARDS_TOP = MID_Y + RH_H + 10
    CARD_H = (MID_H - RH_H - 10 - CARD_GAP * 4) // 5
    interventions = advice.get("interventions") or {}
    seg_metrics = metrics or {}

    for idx, (key, label, src) in enumerate(UVI_INDICATORS, 1):
        cy = CARDS_TOP + (idx - 1) * (CARD_H + CARD_GAP)
        d.rounded_rectangle([RIGHT_X, cy, RIGHT_X + RIGHT_W, cy + CARD_H],
                            radius=10, fill=WHITE, outline=BORDER, width=1)
        ibg, ifg = ind_colors[key]
        _draw_indicator_icon(d, key, RIGHT_X + 12, cy + 16, 60, ibg, ifg)

        thumb_w, thumb_h = 138, CARD_H - 20
        thumb_x = RIGHT_X + RIGHT_W - thumb_w - 10
        thumb = _crop_detail(raw_photo, crop_regions[key], thumb_w, thumb_h)
        if thumb is not None:
            d.rounded_rectangle([thumb_x - 1, cy + 9, thumb_x + thumb_w + 1, cy + 11 + thumb_h],
                                radius=8, outline=BORDER, width=1)
            img.paste(thumb, (thumb_x, cy + 10))

        tx = RIGHT_X + 84
        tw = thumb_x - tx - 12
        val = seg_metrics.get(src)
        val_txt = f"  ({val:.1f}%)" if isinstance(val, (int, float)) else ""
        d.text((tx, cy + 10), f"{idx:02d}. {label.upper()}{val_txt}", font=f_ind_t, fill=NAVY)

        items = interventions.get(key) or []
        ty = cy + 38
        for p_idx, item in enumerate(items[:2], 1):
            proposed = str(item.get("proposed_intervention") or "").strip()
            lines = _wrap_px(d, f"{p_idx}. {proposed}", f_body, tw)
            for ln in lines[:2]:
                d.text((tx, ty), ln, font=f_body, fill=TEXT_DARK)
                ty += 20
            ty += 4

    # ── 3. BOTTOM SECTION (3 PANELS) ────────────────────────────────────────
    BOT_Y = MID_Y + MID_H + 16
    BOT_H = 384
    W_INFO = 600
    W_DIAG = 780
    W_REG = W - PAD * 2 - GAP * 2 - W_INFO - W_DIAG
    X_INFO = PAD
    X_DIAG = X_INFO + W_INFO + GAP
    X_REG = X_DIAG + W_DIAG + GAP

    # 3A. INFORMASI FOTO & UVI
    d.rounded_rectangle([X_INFO, BOT_Y, X_INFO + W_INFO, BOT_Y + BOT_H],
                        radius=10, fill=WHITE, outline=BORDER, width=2)
    d.rounded_rectangle([X_INFO, BOT_Y, X_INFO + W_INFO, BOT_Y + 40], radius=10, fill=NAVY)
    d.rectangle([X_INFO, BOT_Y + 26, X_INFO + W_INFO, BOT_Y + 40], fill=NAVY)
    d.text((X_INFO + 16, BOT_Y + 9), "INFORMASI FOTO & UVI", font=f_hdr, fill=WHITE)

    coord_str = (
        f"Lat {lat:.6f} | Long {lon:.6f}"
        if lat is not None and lon is not None
        else "—"
    )
    info_rows = [
        ("ID Foto", (meta.get("photo_id") or meta.get("project_name") or "SST").strip() or "—"),
        ("Lokasi", (meta.get("location") or "—").strip() or "—"),
        ("Kota", (meta.get("city") or "—").strip() or "—"),
        ("Koordinat", coord_str),
        ("Karakter", (meta.get("urban_character") or str(advice.get("urban_character") or "—")).strip()),
        ("Heritage", (meta.get("heritage_status") or str(advice.get("heritage_status") or "—")).strip()),
    ]
    iy = BOT_Y + 52
    for lbl, val in info_rows:
        d.text((X_INFO + 16, iy), f"{lbl}", font=f_small_b, fill=TEXT_MUTED)
        d.text((X_INFO + 128, iy), ":", font=f_small_b, fill=TEXT_MUTED)
        val_lines = _wrap_px(d, val, f_body, W_INFO - 156)
        d.text((X_INFO + 142, iy - 1), val_lines[0] if val_lines else "—", font=f_body, fill=TEXT_DARK)
        iy += 31

    # Two score cards at bottom of INFORMASI FOTO & UVI
    sc_y1 = BOT_Y + BOT_H - 122
    sc_y2 = BOT_Y + BOT_H - 14
    sc_w = (W_INFO - 44) // 2
    # Existing UVI (dark blue)
    d.rounded_rectangle([X_INFO + 16, sc_y1, X_INFO + 16 + sc_w, sc_y2],
                        radius=10, fill=BLUE_LIGHT, outline=BLUE_MED, width=2)
    d.text((X_INFO + 28, sc_y1 + 10), "UVI Eksisting", font=f_body_b, fill=NAVY)
    d.text((X_INFO + 28, sc_y1 + 32), "(pengukuran awal)", font=f_small, fill=TEXT_MUTED)
    uvi_10 = (uvi_score * 10.0) if isinstance(uvi_score, (int, float)) else None
    uvi_disp = f"{uvi_10:.1f}" if uvi_10 is not None else "—"
    d.rounded_rectangle([X_INFO + 16 + sc_w - 110, sc_y1 + 18, X_INFO + 16 + sc_w - 12, sc_y2 - 18],
                        radius=8, fill=NAVY)
    d.text((X_INFO + 16 + sc_w - 94, sc_y1 + 30), uvi_disp, font=f_score, fill=WHITE)

    # Target UVI (soft green)
    tx1 = X_INFO + 28 + sc_w
    d.rounded_rectangle([tx1, sc_y1, tx1 + sc_w, sc_y2],
                        radius=10, fill=GREEN_SOFT, outline=GREEN, width=2)
    d.text((tx1 + 12, sc_y1 + 10), "Target UVI", font=f_body_b, fill=(20, 83, 45))
    d.text((tx1 + 12, sc_y1 + 32), "(optimasi)", font=f_small, fill=TEXT_MUTED)
    d.rounded_rectangle([tx1 + sc_w - 122, sc_y1 + 18, tx1 + sc_w - 10, sc_y2 - 18],
                        radius=8, fill=GREEN)
    d.text((tx1 + sc_w - 114, sc_y1 + 30), "\u2265 9.0", font=f_score, fill=WHITE)

    # 3B. DIAGNOSIS SINGKAT & PRIORITAS
    d.rounded_rectangle([X_DIAG, BOT_Y, X_DIAG + W_DIAG, BOT_Y + BOT_H],
                        radius=10, fill=WHITE, outline=BORDER, width=2)
    d.rounded_rectangle([X_DIAG, BOT_Y, X_DIAG + W_DIAG, BOT_Y + 40], radius=10, fill=NAVY)
    d.rectangle([X_DIAG, BOT_Y + 26, X_DIAG + W_DIAG, BOT_Y + 40], fill=NAVY)
    d.text((X_DIAG + 16, BOT_Y + 9), "DIAGNOSIS SINGKAT & PRIORITAS", font=f_hdr, fill=WHITE)

    sub_w = (W_DIAG - 36) // 2
    sub_y1, sub_y2 = BOT_Y + 52, BOT_Y + BOT_H - 14
    # Left sub-panel: Kondisi Utama (Sebelum)
    d.rounded_rectangle([X_DIAG + 12, sub_y1, X_DIAG + 12 + sub_w, sub_y2],
                        radius=8, fill=RED_SOFT, outline=(244, 180, 186), width=1)
    d.text((X_DIAG + 24, sub_y1 + 10), "Kondisi Utama (Sebelum)", font=f_body_b, fill=(153, 27, 27))
    before_bullets: list[str] = []
    for key, _lbl, _src in UVI_INDICATORS:
        items = interventions.get(key) or []
        if items:
            ec = str(items[0].get("existing_condition") or "").strip()
            if ec:
                before_bullets.append(ec)
    if not before_bullets and isinstance(advice.get("diagnosis"), str):
        before_bullets = [advice["diagnosis"]]

    by = sub_y1 + 40
    for btxt in before_bullets[:5]:
        blines = _wrap_px(d, f"\u2022 {btxt}", f_small, sub_w - 28)
        for ln in blines[:3]:
            if by + 18 > sub_y2 - 8:
                break
            d.text((X_DIAG + 22, by), ln, font=f_small, fill=TEXT_DARK)
            by += 18
        by += 6

    # Right sub-panel: Prioritas Intervensi
    rx_sub = X_DIAG + 24 + sub_w
    d.rounded_rectangle([rx_sub, sub_y1, rx_sub + sub_w, sub_y2],
                        radius=8, fill=GREEN_SOFT, outline=(134, 239, 172), width=1)
    d.text((rx_sub + 12, sub_y1 + 10), "Prioritas Intervensi", font=f_body_b, fill=(20, 83, 45))
    prio_bullets: list[str] = []
    for key, _lbl, _src in UVI_INDICATORS:
        items = interventions.get(key) or []
        if items:
            pi = str(items[0].get("proposed_intervention") or "").strip()
            if pi:
                prio_bullets.append(pi)
    py_sub = sub_y1 + 40
    for ptxt in prio_bullets[:5]:
        plines = _wrap_px(d, ptxt, f_small, sub_w - 44)
        if py_sub + 18 <= sub_y2 - 8:
            # Gambar checkmark vektor hijau agar tidak tergantung glyph font
            cx, cy = rx_sub + 14, py_sub + 8
            d.line([(cx, cy), (cx + 4, cy + 4), (cx + 11, cy - 4)], fill=GREEN, width=2)
        for ln in plines[:3]:
            if py_sub + 18 > sub_y2 - 8:
                break
            d.text((rx_sub + 30, py_sub), ln, font=f_small, fill=TEXT_DARK)
            py_sub += 18
        py_sub += 6

    # 3C. ASESMEN REGULASI & TEKNIS (RINGKAS)
    d.rounded_rectangle([X_REG, BOT_Y, X_REG + W_REG, BOT_Y + BOT_H],
                        radius=10, fill=WHITE, outline=BORDER, width=2)
    d.rounded_rectangle([X_REG, BOT_Y, X_REG + W_REG, BOT_Y + 40], radius=10, fill=NAVY)
    d.rectangle([X_REG, BOT_Y + 26, X_REG + W_REG, BOT_Y + 40], fill=NAVY)
    d.text((X_REG + 16, BOT_Y + 9), "ASESMEN REGULASI & TEKNIS (RINGKAS)", font=f_hdr, fill=WHITE)

    # Table header
    th_y = BOT_Y + 48
    d.rectangle([X_REG + 10, th_y, X_REG + W_REG - 10, th_y + 28], fill=BLUE_LIGHT)
    c1, c2, c3 = X_REG + 18, X_REG + 245, X_REG + 465
    d.text((c1, th_y + 5), "Aspek", font=f_small_b, fill=NAVY)
    d.text((c2, th_y + 5), "Status", font=f_small_b, fill=NAVY)
    d.text((c3, th_y + 5), "Catatan", font=f_small_b, fill=NAVY)

    aspect_labels = {
        "building": "Bangunan Gedung",
        "spatial_planning": "Tata Ruang (RTRW/RDTR)",
        "pedestrian_accessibility": "Pedestrian & Aksesibilitas",
        "heritage_conservation": "Konservasi Heritage",
        "landscape_environment": "Lingkungan & Lanskap",
        "road_safety": "Keselamatan Lalu Lintas",
    }
    status_palette = {
        "Verified Compliant": GREEN,
        "Verified Compliant*": GREEN,
        "Potentially Compliant": AMBER,
        "Requires Design Revision": RED,
        "Cannot Be Determined": SLATE,
    }
    reg = advice.get("regulatory_assessment") or []
    ry_tbl = th_y + 34
    row_h = 48
    note_w = (X_REG + W_REG - 16) - c3
    for item in reg[:6]:
        asp_key = str(item.get("aspect") or "")
        asp_lbl = aspect_labels.get(asp_key, asp_key.replace("_", " ").title())
        st = str(item.get("status") or "Cannot Be Determined")
        nt = str(item.get("note") or "").strip()
        scol = status_palette.get(st, SLATE)

        d.line([X_REG + 10, ry_tbl + row_h - 4, X_REG + W_REG - 10, ry_tbl + row_h - 4], fill=BG, width=1)
        d.text((c1, ry_tbl + 6), asp_lbl, font=f_small_b, fill=TEXT_DARK)
        # Status dot + label
        d.ellipse([c2, ry_tbl + 8, c2 + 12, ry_tbl + 20], fill=scol)
        st_short = "Requires Revision" if st == "Requires Design Revision" else st
        d.text((c2 + 18, ry_tbl + 6), st_short, font=f_small_b, fill=scol)
        nlines = _wrap_px(d, nt, f_small, note_w)
        for ni, nln in enumerate(nlines[:2]):
            d.text((c3, ry_tbl + 2 + ni * 18), nln, font=f_small, fill=TEXT_MUTED)
        ry_tbl += row_h

    # ── 4. FOOTER (SCIENTIFIC VALIDATION + DISCLAIMER) ──────────────────────
    FTR_Y = BOT_Y + BOT_H + 16
    FTR_H = H - PAD - FTR_Y
    FTR_LW = int((W - PAD * 2 - GAP) * 0.60)
    FTR_RX = PAD + FTR_LW + GAP
    FTR_RW = W - PAD - FTR_RX

    # Footer Left: Rekomendasi Validasi Ilmiah
    d.rounded_rectangle([PAD, FTR_Y, PAD + FTR_LW, FTR_Y + FTR_H],
                        radius=10, fill=BLUE_LIGHT, outline=(147, 197, 253), width=2)
    d.text((PAD + 18, FTR_Y + 12), "Rekomendasi Validasi Ilmiah", font=f_hdr, fill=NAVY)
    val_steps = [
        "1. Lakukan semantic segmentation pada foto eksisting dan hasil AI.",
        "2. Hitung ulang lima indikator UVI dengan metode dan bobot yang sama.",
        "3. Bandingkan nilai UVI sebelum\u2013sesudah secara kuantitatif.",
        "4. Validasi kelayakan desain oleh ahli (arsitektur, tata kota, lanskap, konservasi).",
        "5. Lakukan uji persepsi publik untuk menilai preferensi dan kualitas visual.",
    ]
    vy = FTR_Y + 42
    col2_x = PAD + FTR_LW // 2 + 12
    for vi, vtxt in enumerate(val_steps):
        vx = PAD + 18 if vi < 3 else col2_x
        vrow = vi if vi < 3 else (vi - 3)
        vw = (FTR_LW // 2 - 26)
        vlines = _wrap_px(d, vtxt, f_small, vw)
        d.text((vx, vy + vrow * 26), vlines[0], font=f_small, fill=TEXT_DARK)
        if len(vlines) > 1:
            d.text((vx + 14, vy + vrow * 26 + 15), vlines[1], font=f_small, fill=TEXT_DARK)

    # Footer Right: Catatan / Disclaimer
    d.rounded_rectangle([FTR_RX, FTR_Y, FTR_RX + FTR_RW, FTR_Y + FTR_H],
                        radius=10, fill=BEIGE, outline=(234, 179, 8), width=2)
    d.ellipse([FTR_RX + 16, FTR_Y + 13, FTR_RX + 38, FTR_Y + 35], fill=(180, 83, 9))
    d.text((FTR_RX + 24, FTR_Y + 14), "i", font=f_small_b, fill=WHITE)
    d.text((FTR_RX + 48, FTR_Y + 13), "Catatan:", font=f_body_b, fill=(146, 64, 14))
    disc_bullets = [
        "\u2022 Gambar merupakan simulasi desain berbasis AI, bukan kondisi eksisting.",
        "\u2022 Kesesuaian penuh terhadap regulasi dan dimensi teknis memerlukan verifikasi lapangan dan dokumen resmi (RTRW/RDTR, PBG, SLF, dan pedoman konservasi setempat).",
    ]
    dy = FTR_Y + 42
    for dbt in disc_bullets:
        for dln in _wrap_px(d, dbt, f_small, FTR_RW - 36)[:2]:
            d.text((FTR_RX + 18, dy), dln, font=f_small, fill=TEXT_DARK)
            dy += 18
        dy += 4

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path), format="PNG", compress_level=6)
    return out_path
