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


def _prepare_image_prompt_context(*, advice: Mapping[str, Any],
                                  uvi_score: Optional[float],
                                  project_name: Optional[str],
                                  photo_id: Optional[str],
                                  location: Optional[str],
                                  lat: Optional[float],
                                  lon: Optional[float],
                                  urban_character: Optional[str],
                                  heritage_status: Optional[str]) -> dict[str, Any]:
    """Siapkan data terformat untuk Master Prompt gambar (landscape & mobile portrait)."""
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
        reg_lines.append(f"ROW {i} \u2013 {asp}\nStatus: {st}\nNotes: {nt}")
    reg_block = "\n\n".join(reg_lines) if reg_lines else "Status preliminary, perlu verifikasi lapangan."

    return {
        "uvi_str": uvi_str,
        "diagnosis": diagnosis,
        "project_str": project_name or "UVIP Corridor",
        "photo_str": photo_id or "SST",
        "loc_str": loc_str,
        "coord_str": coord_str,
        "char_str": char_str,
        "her_str": her_str,
        "rec_building": _rec_lines("building_visibility"),
        "rec_vegetation": _rec_lines("vegetation_coverage"),
        "rec_sky": _rec_lines("sky_openness"),
        "rec_accessibility": _rec_lines("area_accessibility"),
        "rec_dominance": _rec_lines("visual_dominance"),
        "reg_block": reg_block,
    }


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
                                    heritage_status: Optional[str],
                                    layout: str = "landscape") -> str:
    """Prompt gambar (gpt-image-1.5) mengikuti MASTER PROMPT UVI infografis.

    layout:
    - "landscape": 3:2 (1536x1024) untuk Web Dashboard.
    - "portrait" : vertikal memanjang (1024x1536) untuk Mobile App.
    """
    if layout == "portrait":
        return build_infographic_mobile_image_prompt(
            advice=advice, metrics=metrics, uvi_score=uvi_score,
            project_name=project_name, photo_id=photo_id, location=location,
            city=city, lat=lat, lon=lon,
            urban_character=urban_character, heritage_status=heritage_status,
        )

    ctx = _prepare_image_prompt_context(
        advice=advice, uvi_score=uvi_score, project_name=project_name,
        photo_id=photo_id, location=location, lat=lat, lon=lon,
        urban_character=urban_character, heritage_status=heritage_status,
    )

    return f"""# MASTER PROMPT: UVI \u2013 REGULATION-AWARE AI URBAN DESIGN ENHANCEMENT (WEB LANDSCAPE)

Create a highly detailed, professional, research-oriented urban planning infographic based on the attached reference image.
Reproduce the overall information architecture, visual hierarchy, panel arrangement, and professional presentation.

## 1. CANVAS AND VISUAL STYLE
- Aspect ratio: Landscape 3:2 (1536 x 1024 pixels or higher).
- Layout: Dense, structured, multi-panel infographic dashboard.
- Primary colors: Dark navy (#10345B), Medium blue (#1E5B91), Light blue (#EAF3FC), White (#FFFFFF), Soft green (#DDF2DF), Neutral grey (#E7E9EC).
- Typography: Modern sans-serif (Arial/Inter/Helvetica), bold uppercase navy titles, dark navy panel headers with white bold text.
- Thin grey separators, subtle rounded corners, consistent margins; no neon, no cartoon.

## 2. MAIN HEADER \u2013 TOP SECTION
Full-width dark navy header:
- Main title: "UVI \u2013 REGULATION-AWARE AI URBAN DESIGN ENHANCEMENT"
- Subtitle: "Simulasi Peningkatan Kualitas Visual Ruang Perkotaan Berbasis Urban Visual Index (UVI)"
- Top-right badge: "Skenario Desain AI" / "Kontekstual \u2022 Sesuai Regulasi \u2022 Berkelanjutan"

## 3. MAIN VISUALIZATION \u2013 LEFT (60% WIDTH)
Keep the provided urban street corridor photograph as the large photorealistic visualization on the left (do not redraw as cartoon).

## 4. RIGHT PANEL \u2013 DESIGN INTERVENTIONS BERDASARKAN 5 INDIKATOR UVI (40% WIDTH)
Header: "DESIGN INTERVENTIONS BERDASARKAN 5 INDIKATOR UVI"
Five horizontal sections with colored icon, bold title, two recommendations, and small photo crop:
01. BUILDING VISIBILITY
{ctx["rec_building"]}
02. VEGETATION COVERAGE
{ctx["rec_vegetation"]}
03. SKY OPENNESS
{ctx["rec_sky"]}
04. AREA ACCESSIBILITY
{ctx["rec_accessibility"]}
05. VISUAL DOMINANCE
{ctx["rec_dominance"]}

## 5. BOTTOM LEFT PANEL \u2013 INFORMASI FOTO & UVI
Header: "INFORMASI FOTO & UVI"
- Project: {ctx["project_str"]}
- ID Foto: {ctx["photo_str"]}
- Lokasi: {ctx["loc_str"]}
- Koordinat: {ctx["coord_str"]}
- Karakter Kawasan: {ctx["char_str"]}
- Status Heritage: {ctx["her_str"]}
Score cards: "UVI Eksisting" = {ctx["uvi_str"]} (dark blue box) | "Target UVI" = >= 9.0 (green box).

## 6. BOTTOM CENTER PANEL \u2013 DIAGNOSIS SINGKAT & PRIORITAS
Header: "DIAGNOSIS SINGKAT & PRIORITAS"
Left (red/pink): "Kondisi Utama (Sebelum)" \u2014 {ctx["diagnosis"][:240]}
Right (light green): "Prioritas Intervensi" \u2014 prioritized green checkmark actions.

## 7. BOTTOM RIGHT PANEL \u2013 ASESMEN REGULASI & TEKNIS (RINGKAS)
Header: "ASESMEN REGULASI & TEKNIS (RINGKAS)"
{ctx["reg_block"]}

## 8. FOOTER \u2013 VALIDATION & DISCLAIMER
Left (light blue): "Rekomendasi Validasi Ilmiah" (1. Semantic segmentation before/after, 2. Hitung ulang 5 indikator UVI, 3. Bandingkan sebelum-sesudah, 4. Validasi ahli, 5. Uji persepsi publik).
Right (light beige): "Catatan:" (Simulasi AI bukan kondisi eksisting; kesesuaian regulasi memerlukan verifikasi lapangan & dokumen resmi RTRW/RDTR, PBG, SLF)."""


def build_infographic_mobile_image_prompt(*, advice: Mapping[str, Any],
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
    """Prompt gambar versi Mobile Portrait (vertikal memanjang) mengikuti MASTER PROMPT UVI."""
    ctx = _prepare_image_prompt_context(
        advice=advice, uvi_score=uvi_score, project_name=project_name,
        photo_id=photo_id, location=location, lat=lat, lon=lon,
        urban_character=urban_character, heritage_status=heritage_status,
    )

    return f"""# MASTER PROMPT: UVI \u2013 REGULATION-AWARE AI URBAN DESIGN ENHANCEMENT (MOBILE PORTRAIT)

Create a highly detailed, professional, research-oriented vertical mobile urban planning infographic.
Stack all panels in a clean single-column top-to-bottom flow optimized for mobile scrolling.

## 1. CANVAS AND VISUAL STYLE (VERTICAL MOBILE)
- Aspect ratio: Portrait / Vertical (1024 x 1536 pixels or taller single-column mobile poster).
- Layout: Single-column vertical stack with consistent padding, white cards, and thin grey borders.
- Primary colors: Dark navy (#10345B), Medium blue (#1E5B91), Light blue (#EAF3FC), White (#FFFFFF), Soft green (#DDF2DF), Soft pink (#FDEDEE), Neutral grey (#E7E9EC), Soft beige (#FEF9E7).
- Typography: Modern sans-serif (Arial/Inter/Helvetica), bold uppercase navy titles, dark navy panel headers with white bold text; no neon, no cartoon.

## 2. MAIN HEADER \u2013 TOP SECTION
Full-width dark navy header:
- Main title: "UVI \u2013 REGULATION-AWARE AI URBAN DESIGN ENHANCEMENT"
- Subtitle: "Simulasi Peningkatan Kualitas Visual Ruang Perkotaan Berbasis Urban Visual Index (UVI)"
- Full-width rounded badge below subtitle: "Skenario Desain AI" / "Kontekstual \u2022 Sesuai Regulasi \u2022 Berkelanjutan"

## 3. MAIN VISUALIZATION \u2013 FULL-WIDTH PHOTO
Full-width white rounded card containing the provided urban street corridor photograph (photorealistic, do not redraw as cartoon).

## 4. SECTION \u2013 INFORMASI FOTO & UVI
Header: "INFORMASI FOTO & UVI"
- Project: {ctx["project_str"]}
- ID Foto: {ctx["photo_str"]}
- Lokasi: {ctx["loc_str"]}
- Kota: {city or "-"}
- Koordinat: {ctx["coord_str"]}
- Karakter: {ctx["char_str"]}
- Heritage: {ctx["her_str"]}
Two side-by-side score cards at the bottom: "UVI Eksisting (pengukuran awal)" = {ctx["uvi_str"]} (dark blue box) | "Target UVI (optimasi)" = >= 9.0 (green box).

## 5. SECTION \u2013 DESIGN INTERVENTIONS BERDASARKAN 5 INDIKATOR UVI
Header: "DESIGN INTERVENTIONS BERDASARKAN 5 INDIKATOR UVI"
Five stacked vertical cards, each with colored icon on the left, bold title + metric percentage, two concise recommendations in the center, and small photo crop on the right:
01. BUILDING VISIBILITY
{ctx["rec_building"]}
02. VEGETATION COVERAGE
{ctx["rec_vegetation"]}
03. SKY OPENNESS
{ctx["rec_sky"]}
04. AREA ACCESSIBILITY
{ctx["rec_accessibility"]}
05. VISUAL DOMINANCE
{ctx["rec_dominance"]}

## 6. SECTION \u2013 DIAGNOSIS SINGKAT & PRIORITAS
Header: "DIAGNOSIS SINGKAT & PRIORITAS"
Two side-by-side sub-panels:
- Left (soft pink): "Kondisi Utama (Sebelum)" \u2014 {ctx["diagnosis"][:240]}
- Right (soft green): "Prioritas Intervensi" \u2014 prioritized green checkmark actions.

## 7. SECTION \u2013 ASESMEN REGULASI & TEKNIS (RINGKAS)
Header: "ASESMEN REGULASI & TEKNIS (RINGKAS)"
Compact 3-column table (Aspek | Status | Catatan):
{ctx["reg_block"]}

## 8. FOOTER \u2013 VALIDATION & DISCLAIMER (STACKED)
- Top card (light blue): "Rekomendasi Validasi Ilmiah" (5 numbered steps).
- Bottom card (light beige): "Catatan:" (Simulasi AI bukan kondisi eksisting; kesesuaian regulasi memerlukan verifikasi lapangan & dokumen resmi RTRW/RDTR, PBG, SLF)."""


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


# Palet resmi sesuai Master Prompt
_NAVY = (16, 52, 91)          # #10345B
_BLUE_MED = (30, 91, 145)     # #1E5B91
_BLUE_LIGHT = (234, 243, 252) # #EAF3FC
_WHITE = (255, 255, 255)      # #FFFFFF
_GREEN_SOFT = (221, 242, 223) # #DDF2DF
_RED_SOFT = (253, 237, 238)   # #FDEDEE
_BG = (231, 233, 236)         # #E7E9EC
_BEIGE = (254, 249, 231)      # #FEF9E7
_BORDER = (203, 213, 225)
_TEXT_DARK = (15, 23, 42)
_TEXT_MUTED = (71, 85, 105)
_GREEN = (22, 163, 74)
_AMBER = (202, 138, 4)
_RED = (220, 38, 38)
_SLATE = (100, 116, 139)

_IND_COLORS: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "building_visibility": ((219, 234, 254), (29, 78, 216)),
    "vegetation_coverage": ((220, 252, 231), (21, 128, 61)),
    "sky_openness": ((224, 242, 254), (3, 105, 161)),
    "area_accessibility": ((224, 231, 255), (67, 56, 202)),
    "visual_dominance": ((209, 250, 229), (4, 120, 87)),
}

_CROP_REGIONS: dict[str, tuple[float, float, float, float]] = {
    "building_visibility": (0.02, 0.22, 0.35, 0.62),
    "vegetation_coverage": (0.55, 0.15, 0.96, 0.58),
    "sky_openness": (0.18, 0.02, 0.72, 0.34),
    "area_accessibility": (0.28, 0.55, 0.68, 0.96),
    "visual_dominance": (0.35, 0.25, 0.75, 0.65),
}

_ASPECT_LABELS: dict[str, str] = {
    "building": "Bangunan Gedung",
    "spatial_planning": "Tata Ruang (RTRW/RDTR)",
    "pedestrian_accessibility": "Pedestrian & Aksesibilitas",
    "heritage_conservation": "Konservasi Heritage",
    "landscape_environment": "Lingkungan & Lanskap",
    "road_safety": "Keselamatan Lalu Lintas",
}

_STATUS_PALETTE: dict[str, tuple[int, int, int]] = {
    "Verified Compliant": _GREEN,
    "Verified Compliant*": _GREEN,
    "Potentially Compliant": _AMBER,
    "Requires Design Revision": _RED,
    "Cannot Be Determined": _SLATE,
}

_VALIDATION_STEPS: tuple[str, ...] = (
    "1. Lakukan semantic segmentation pada foto eksisting dan hasil AI.",
    "2. Hitung ulang lima indikator UVI dengan metode dan bobot yang sama.",
    "3. Bandingkan nilai UVI sebelum\u2013sesudah secara kuantitatif.",
    "4. Validasi kelayakan desain oleh ahli (arsitektur, tata kota, lanskap, konservasi).",
    "5. Lakukan uji persepsi publik untuk menilai preferensi dan kualitas visual.",
)

_DISCLAIMER_BULLETS: tuple[str, ...] = (
    "\u2022 Gambar merupakan simulasi desain berbasis AI, bukan kondisi eksisting.",
    "\u2022 Kesesuaian penuh terhadap regulasi dan dimensi teknis memerlukan verifikasi lapangan dan dokumen resmi (RTRW/RDTR, PBG, SLF, dan pedoman konservasi setempat).",
)


def _build_info_rows(meta: Mapping[str, str], advice: Mapping[str, Any],
                     lat: Optional[float], lon: Optional[float]) -> list[tuple[str, str]]:
    """Susun baris metadata untuk panel INFORMASI FOTO & UVI."""
    coord_str = (
        f"Lat {lat:.6f} | Long {lon:.6f}"
        if lat is not None and lon is not None
        else "\u2014"
    )
    return [
        ("ID Foto", (meta.get("photo_id") or meta.get("project_name") or "SST").strip() or "\u2014"),
        ("Lokasi", (meta.get("location") or "\u2014").strip() or "\u2014"),
        ("Kota", (meta.get("city") or "\u2014").strip() or "\u2014"),
        ("Koordinat", coord_str),
        ("Karakter", (meta.get("urban_character") or str(advice.get("urban_character") or "\u2014")).strip()),
        ("Heritage", (meta.get("heritage_status") or str(advice.get("heritage_status") or "\u2014")).strip()),
    ]


def _build_diagnosis_bullets(advice: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Ekstrak poin kondisi sebelum & prioritas intervensi dari JSON advice."""
    interventions = advice.get("interventions") or {}
    before_bullets: list[str] = []
    prio_bullets: list[str] = []
    for key, _lbl, _src in UVI_INDICATORS:
        items = interventions.get(key) or []
        if items:
            ec = str(items[0].get("existing_condition") or "").strip()
            if ec:
                before_bullets.append(ec)
            pi = str(items[0].get("proposed_intervention") or "").strip()
            if pi:
                prio_bullets.append(pi)
    if not before_bullets and isinstance(advice.get("diagnosis"), str):
        before_bullets = [advice["diagnosis"]]
    return before_bullets, prio_bullets


def _draw_panel_header(d: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int,
                       title: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> None:
    """Gambar header navy dengan sudut atas membulat untuk panel kartu."""
    d.rounded_rectangle([x, y, x + w, y + h], radius=10, fill=_NAVY)
    d.rectangle([x, y + h - 14, x + w, y + h], fill=_NAVY)
    d.text((x + 16, y + (h - 22) // 2), title, font=font, fill=_WHITE)


def _draw_score_cards(d: ImageDraw.ImageDraw, x: int, y1: int, y2: int, total_w: int,
                      uvi_score: Optional[float],
                      f_body_b: ImageFont.FreeTypeFont | ImageFont.ImageFont,
                      f_small: ImageFont.FreeTypeFont | ImageFont.ImageFont,
                      f_score: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> None:
    """Gambar 2 kartu skor UVI (Eksisting & Target) berdampingan."""
    gap = 12
    sc_w = (total_w - gap) // 2
    uvi_10 = (uvi_score * 10.0) if isinstance(uvi_score, (int, float)) else None
    uvi_disp = f"{uvi_10:.1f}" if uvi_10 is not None else "\u2014"

    # Existing UVI
    d.rounded_rectangle([x, y1, x + sc_w, y2],
                        radius=10, fill=_BLUE_LIGHT, outline=_BLUE_MED, width=2)
    d.text((x + 12, y1 + 10), "UVI Eksisting", font=f_body_b, fill=_NAVY)
    d.text((x + 12, y1 + 34), "(pengukuran awal)", font=f_small, fill=_TEXT_MUTED)
    d.rounded_rectangle([x + sc_w - 110, y1 + 16, x + sc_w - 12, y2 - 16],
                        radius=8, fill=_NAVY)
    d.text((x + sc_w - 94, y1 + 26), uvi_disp, font=f_score, fill=_WHITE)

    # Target UVI
    tx1 = x + sc_w + gap
    d.rounded_rectangle([tx1, y1, tx1 + sc_w, y2],
                        radius=10, fill=_GREEN_SOFT, outline=_GREEN, width=2)
    d.text((tx1 + 12, y1 + 10), "Target UVI", font=f_body_b, fill=(20, 83, 45))
    d.text((tx1 + 12, y1 + 34), "(optimasi)", font=f_small, fill=_TEXT_MUTED)
    d.rounded_rectangle([tx1 + sc_w - 122, y1 + 16, tx1 + sc_w - 10, y2 - 16],
                        radius=8, fill=_GREEN)
    d.text((tx1 + sc_w - 114, y1 + 26), "\u2265 9.0", font=f_score, fill=_WHITE)


def render_infographic_png(*, photo_path: Path, advice: Mapping[str, Any],
                           meta: Mapping[str, str],
                           uvi_score: Optional[float],
                           out_path: Path,
                           metrics: Optional[Mapping[str, Any]] = None,
                           lat: Optional[float] = None,
                           lon: Optional[float] = None,
                           layout: str = "landscape") -> Path:
    """Render infografis UVI ke PNG menggunakan Pillow murni (tanpa blur/typo).

    layout:
    - "landscape": 3:2 (2400x1600) untuk Web Dashboard.
    - "portrait" : vertikal memanjang (lebar 1080px) untuk Mobile App.
    """
    if layout == "portrait":
        return render_infographic_portrait_png(
            photo_path=photo_path, advice=advice, meta=meta,
            uvi_score=uvi_score, out_path=out_path,
            metrics=metrics, lat=lat, lon=lon,
        )

    W, H = 2400, 1600
    PAD = 28
    GAP = 20

    NAVY, BLUE_MED, BLUE_LIGHT, WHITE = _NAVY, _BLUE_MED, _BLUE_LIGHT, _WHITE
    GREEN_SOFT, RED_SOFT, BG, BEIGE = _GREEN_SOFT, _RED_SOFT, _BG, _BEIGE
    BORDER, TEXT_DARK, TEXT_MUTED = _BORDER, _TEXT_DARK, _TEXT_MUTED
    GREEN, SLATE = _GREEN, _SLATE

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

    CARD_GAP = 10
    CARDS_TOP = MID_Y + RH_H + 10
    CARD_H = (MID_H - RH_H - 10 - CARD_GAP * 4) // 5
    interventions = advice.get("interventions") or {}
    seg_metrics = metrics or {}

    for idx, (key, label, src) in enumerate(UVI_INDICATORS, 1):
        cy = CARDS_TOP + (idx - 1) * (CARD_H + CARD_GAP)
        d.rounded_rectangle([RIGHT_X, cy, RIGHT_X + RIGHT_W, cy + CARD_H],
                            radius=10, fill=WHITE, outline=BORDER, width=1)
        ibg, ifg = _IND_COLORS[key]
        _draw_indicator_icon(d, key, RIGHT_X + 12, cy + 16, 60, ibg, ifg)

        thumb_w, thumb_h = 138, CARD_H - 20
        thumb_x = RIGHT_X + RIGHT_W - thumb_w - 10
        thumb = _crop_detail(raw_photo, _CROP_REGIONS[key], thumb_w, thumb_h)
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
    _draw_panel_header(d, X_INFO, BOT_Y, W_INFO, 40, "INFORMASI FOTO & UVI", f_hdr)

    iy = BOT_Y + 52
    for lbl, val in _build_info_rows(meta, advice, lat, lon):
        d.text((X_INFO + 16, iy), f"{lbl}", font=f_small_b, fill=TEXT_MUTED)
        d.text((X_INFO + 128, iy), ":", font=f_small_b, fill=TEXT_MUTED)
        val_lines = _wrap_px(d, val, f_body, W_INFO - 156)
        d.text((X_INFO + 142, iy - 1), val_lines[0] if val_lines else "\u2014", font=f_body, fill=TEXT_DARK)
        iy += 31

    _draw_score_cards(
        d, X_INFO + 16, BOT_Y + BOT_H - 122, BOT_Y + BOT_H - 14, W_INFO - 32,
        uvi_score, f_body_b, f_small, f_score,
    )

    # 3B. DIAGNOSIS SINGKAT & PRIORITAS
    d.rounded_rectangle([X_DIAG, BOT_Y, X_DIAG + W_DIAG, BOT_Y + BOT_H],
                        radius=10, fill=WHITE, outline=BORDER, width=2)
    _draw_panel_header(d, X_DIAG, BOT_Y, W_DIAG, 40, "DIAGNOSIS SINGKAT & PRIORITAS", f_hdr)

    sub_w = (W_DIAG - 36) // 2
    sub_y1, sub_y2 = BOT_Y + 52, BOT_Y + BOT_H - 14
    d.rounded_rectangle([X_DIAG + 12, sub_y1, X_DIAG + 12 + sub_w, sub_y2],
                        radius=8, fill=RED_SOFT, outline=(244, 180, 186), width=1)
    d.text((X_DIAG + 24, sub_y1 + 10), "Kondisi Utama (Sebelum)", font=f_body_b, fill=(153, 27, 27))
    before_bullets, prio_bullets = _build_diagnosis_bullets(advice)

    by = sub_y1 + 40
    for btxt in before_bullets[:5]:
        blines = _wrap_px(d, f"\u2022 {btxt}", f_small, sub_w - 28)
        for ln in blines[:3]:
            if by + 18 > sub_y2 - 8:
                break
            d.text((X_DIAG + 22, by), ln, font=f_small, fill=TEXT_DARK)
            by += 18
        by += 6

    rx_sub = X_DIAG + 24 + sub_w
    d.rounded_rectangle([rx_sub, sub_y1, rx_sub + sub_w, sub_y2],
                        radius=8, fill=GREEN_SOFT, outline=(134, 239, 172), width=1)
    d.text((rx_sub + 12, sub_y1 + 10), "Prioritas Intervensi", font=f_body_b, fill=(20, 83, 45))
    py_sub = sub_y1 + 40
    for ptxt in prio_bullets[:5]:
        plines = _wrap_px(d, ptxt, f_small, sub_w - 44)
        if py_sub + 18 <= sub_y2 - 8:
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
    _draw_panel_header(d, X_REG, BOT_Y, W_REG, 40, "ASESMEN REGULASI & TEKNIS (RINGKAS)", f_hdr)

    th_y = BOT_Y + 48
    d.rectangle([X_REG + 10, th_y, X_REG + W_REG - 10, th_y + 28], fill=BLUE_LIGHT)
    c1, c2, c3 = X_REG + 18, X_REG + 245, X_REG + 465
    d.text((c1, th_y + 5), "Aspek", font=f_small_b, fill=NAVY)
    d.text((c2, th_y + 5), "Status", font=f_small_b, fill=NAVY)
    d.text((c3, th_y + 5), "Catatan", font=f_small_b, fill=NAVY)

    reg = advice.get("regulatory_assessment") or []
    ry_tbl = th_y + 34
    row_h = 48
    note_w = (X_REG + W_REG - 16) - c3
    for item in reg[:6]:
        asp_key = str(item.get("aspect") or "")
        asp_lbl = _ASPECT_LABELS.get(asp_key, asp_key.replace("_", " ").title())
        st = str(item.get("status") or "Cannot Be Determined")
        nt = str(item.get("note") or "").strip()
        scol = _STATUS_PALETTE.get(st, SLATE)

        d.line([X_REG + 10, ry_tbl + row_h - 4, X_REG + W_REG - 10, ry_tbl + row_h - 4], fill=BG, width=1)
        d.text((c1, ry_tbl + 6), asp_lbl, font=f_small_b, fill=TEXT_DARK)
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

    d.rounded_rectangle([PAD, FTR_Y, PAD + FTR_LW, FTR_Y + FTR_H],
                        radius=10, fill=BLUE_LIGHT, outline=(147, 197, 253), width=2)
    d.text((PAD + 18, FTR_Y + 12), "Rekomendasi Validasi Ilmiah", font=f_hdr, fill=NAVY)
    vy = FTR_Y + 42
    col2_x = PAD + FTR_LW // 2 + 12
    for vi, vtxt in enumerate(_VALIDATION_STEPS):
        vx = PAD + 18 if vi < 3 else col2_x
        vrow = vi if vi < 3 else (vi - 3)
        vw = (FTR_LW // 2 - 26)
        vlines = _wrap_px(d, vtxt, f_small, vw)
        d.text((vx, vy + vrow * 26), vlines[0], font=f_small, fill=TEXT_DARK)
        if len(vlines) > 1:
            d.text((vx + 14, vy + vrow * 26 + 15), vlines[1], font=f_small, fill=TEXT_DARK)

    d.rounded_rectangle([FTR_RX, FTR_Y, FTR_RX + FTR_RW, FTR_Y + FTR_H],
                        radius=10, fill=BEIGE, outline=(234, 179, 8), width=2)
    d.ellipse([FTR_RX + 16, FTR_Y + 13, FTR_RX + 38, FTR_Y + 35], fill=(180, 83, 9))
    d.text((FTR_RX + 24, FTR_Y + 14), "i", font=f_small_b, fill=WHITE)
    d.text((FTR_RX + 48, FTR_Y + 13), "Catatan:", font=f_body_b, fill=(146, 64, 14))
    dy = FTR_Y + 42
    for dbt in _DISCLAIMER_BULLETS:
        for dln in _wrap_px(d, dbt, f_small, FTR_RW - 36)[:2]:
            d.text((FTR_RX + 18, dy), dln, font=f_small, fill=TEXT_DARK)
            dy += 18
        dy += 4

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path), format="PNG", compress_level=6)
    return out_path


def render_infographic_portrait_png(*, photo_path: Path, advice: Mapping[str, Any],
                                    meta: Mapping[str, str],
                                    uvi_score: Optional[float],
                                    out_path: Path,
                                    metrics: Optional[Mapping[str, Any]] = None,
                                    lat: Optional[float] = None,
                                    lon: Optional[float] = None) -> Path:
    """Render infografis vertikal memanjang (lebar 1080px) untuk Mobile App.

    Menggunakan Pillow murni dengan palet, ikon vektor, dan konten yang identik
    dengan versi landscape, disusun 1-kolom vertikal agar nyaman dibaca di HP.
    """
    W = 1080
    MAX_H = 4400
    PAD = 24
    GAP = 16
    CW = W - PAD * 2

    f_title = _font(32, bold=True)
    f_sub = _font(17, bold=False)
    f_badge_h = _font(20, bold=True)
    f_badge_s = _font(15, bold=False)
    f_hdr = _font(20, bold=True)
    f_ind_t = _font(19, bold=True)
    f_body = _font(16, bold=False)
    f_body_b = _font(16, bold=True)
    f_small = _font(14, bold=False)
    f_small_b = _font(14, bold=True)
    f_score = _font(40, bold=True)

    img = Image.new("RGB", (W, MAX_H), _BG)
    d = ImageDraw.Draw(img)

    # ── 1. HEADER BAR (TOP, FULL-WIDTH WITH BADGE BELOW SUBTITLE) ───────────
    HDR_H = 228
    d.rectangle([0, 0, W, HDR_H], fill=_NAVY)
    d.rectangle([0, HDR_H - 4, W, HDR_H], fill=_BLUE_MED)
    d.text((PAD, 20), "UVI \u2013 REGULATION-AWARE AI URBAN", font=f_title, fill=_WHITE)
    d.text((PAD, 56), "DESIGN ENHANCEMENT", font=f_title, fill=_WHITE)
    d.text((PAD, 102),
           "Simulasi Peningkatan Kualitas Visual Ruang Perkotaan Berbasis Urban Visual Index (UVI)",
           font=f_sub, fill=_BLUE_LIGHT)

    bx1, by1, bx2, by2 = PAD, 138, W - PAD, HDR_H - 18
    d.rounded_rectangle([bx1, by1, bx2, by2], radius=12, fill=_BLUE_MED, outline=(120, 175, 225), width=2)
    ix, iy = bx1 + 16, by1 + 14
    d.rounded_rectangle([ix, iy, ix + 44, iy + 44], radius=8, outline=_WHITE, width=2)
    d.polygon([(ix + 6, iy + 36), (ix + 18, iy + 20), (ix + 28, iy + 30), (ix + 36, iy + 22), (ix + 40, iy + 36)], fill=_WHITE)
    d.text((ix + 58, by1 + 12), "Skenario Desain AI", font=f_badge_h, fill=_WHITE)
    d.text((ix + 58, by1 + 42), "Kontekstual \u2022 Sesuai Regulasi \u2022 Berkelanjutan",
           font=f_badge_s, fill=_BLUE_LIGHT)

    y = HDR_H + GAP

    # ── 2. MAIN PHOTO CARD (FULL WIDTH) ─────────────────────────────────────
    PHOTO_H = 560
    d.rounded_rectangle([PAD, y, PAD + CW, y + PHOTO_H],
                        radius=12, fill=_WHITE, outline=_BORDER, width=2)
    raw_photo: Optional[Image.Image] = None
    try:
        with Image.open(photo_path) as im:
            raw_photo = im.convert("RGB")
            fitted = _fit_cover(raw_photo, CW - 16, PHOTO_H - 16)
            img.paste(fitted, (PAD + 8, y + 8))
    except OSError:
        d.text((PAD + 40, y + PHOTO_H // 2), "Foto tidak ditemukan", font=f_hdr, fill=_TEXT_MUTED)
    y += PHOTO_H + GAP

    # ── 3. INFORMASI FOTO & UVI ─────────────────────────────────────────────
    info_rows = _build_info_rows(meta, advice, lat, lon)
    info_h = 44 + 14 + len(info_rows) * 30 + 14 + 102 + 16
    d.rounded_rectangle([PAD, y, PAD + CW, y + info_h],
                        radius=10, fill=_WHITE, outline=_BORDER, width=2)
    _draw_panel_header(d, PAD, y, CW, 42, "INFORMASI FOTO & UVI", f_hdr)

    iy = y + 54
    for lbl, val in info_rows:
        d.text((PAD + 18, iy), lbl, font=f_small_b, fill=_TEXT_MUTED)
        d.text((PAD + 150, iy), ":", font=f_small_b, fill=_TEXT_MUTED)
        vlines = _wrap_px(d, val, f_body, CW - 188)
        d.text((PAD + 166, iy - 1), vlines[0] if vlines else "\u2014", font=f_body, fill=_TEXT_DARK)
        iy += 30

    _draw_score_cards(
        d, PAD + 18, y + info_h - 116, y + info_h - 14, CW - 36,
        uvi_score, f_body_b, f_small, f_score,
    )
    y += info_h + GAP

    # ── 4. DESIGN INTERVENTIONS BERDASARKAN 5 INDIKATOR UVI ─────────────────
    _draw_panel_header(d, PAD, y, CW, 44, "DESIGN INTERVENTIONS BERDASARKAN 5 INDIKATOR UVI", f_hdr)
    y += 54

    interventions = advice.get("interventions") or {}
    seg_metrics = metrics or {}
    thumb_w, thumb_h = 156, 112
    for idx, (key, label, src) in enumerate(UVI_INDICATORS, 1):
        items = interventions.get(key) or []
        tx = PAD + 88
        tw = CW - 88 - thumb_w - 28
        wrapped_blocks: list[list[str]] = []
        for p_idx, item in enumerate(items[:2], 1):
            proposed = str(item.get("proposed_intervention") or "").strip()
            wrapped_blocks.append(_wrap_px(d, f"{p_idx}. {proposed}", f_body, tw)[:3])

        text_h = 36 + sum(len(b) * 21 + 6 for b in wrapped_blocks) + 10
        card_h = max(136, text_h)

        d.rounded_rectangle([PAD, y, PAD + CW, y + card_h],
                            radius=10, fill=_WHITE, outline=_BORDER, width=1)
        ibg, ifg = _IND_COLORS[key]
        _draw_indicator_icon(d, key, PAD + 14, y + (card_h - 60) // 2, 60, ibg, ifg)

        thumb_x = PAD + CW - thumb_w - 12
        thumb_y = y + (card_h - thumb_h) // 2
        thumb = _crop_detail(raw_photo, _CROP_REGIONS[key], thumb_w, thumb_h)
        if thumb is not None:
            d.rounded_rectangle([thumb_x - 1, thumb_y - 1, thumb_x + thumb_w + 1, thumb_y + thumb_h + 1],
                                radius=8, outline=_BORDER, width=1)
            img.paste(thumb, (thumb_x, thumb_y))

        val = seg_metrics.get(src)
        val_txt = f"  ({val:.1f}%)" if isinstance(val, (int, float)) else ""
        d.text((tx, y + 12), f"{idx:02d}. {label.upper()}{val_txt}", font=f_ind_t, fill=_NAVY)

        ty = y + 40
        for block in wrapped_blocks:
            for ln in block:
                d.text((tx, ty), ln, font=f_body, fill=_TEXT_DARK)
                ty += 21
            ty += 6

        y += card_h + 10
    y += GAP - 10

    # ── 5. DIAGNOSIS SINGKAT & PRIORITAS ────────────────────────────────────
    before_bullets, prio_bullets = _build_diagnosis_bullets(advice)
    sub_w = (CW - 36) // 2
    before_wrapped = [_wrap_px(d, f"\u2022 {b}", f_small, sub_w - 28)[:3] for b in before_bullets[:5]]
    prio_wrapped = [_wrap_px(d, p, f_small, sub_w - 44)[:3] for p in prio_bullets[:5]]
    left_h = 46 + sum(len(b) * 19 + 6 for b in before_wrapped) + 12
    right_h = 46 + sum(len(p) * 19 + 6 for p in prio_wrapped) + 12
    sub_h = max(220, left_h, right_h)
    diag_h = 42 + 14 + sub_h + 14

    d.rounded_rectangle([PAD, y, PAD + CW, y + diag_h],
                        radius=10, fill=_WHITE, outline=_BORDER, width=2)
    _draw_panel_header(d, PAD, y, CW, 42, "DIAGNOSIS SINGKAT & PRIORITAS", f_hdr)

    sub_y1, sub_y2 = y + 56, y + 56 + sub_h
    d.rounded_rectangle([PAD + 12, sub_y1, PAD + 12 + sub_w, sub_y2],
                        radius=8, fill=_RED_SOFT, outline=(244, 180, 186), width=1)
    d.text((PAD + 24, sub_y1 + 10), "Kondisi Utama (Sebelum)", font=f_body_b, fill=(153, 27, 27))
    by = sub_y1 + 40
    for blines in before_wrapped:
        for ln in blines:
            d.text((PAD + 22, by), ln, font=f_small, fill=_TEXT_DARK)
            by += 19
        by += 6

    rx_sub = PAD + 24 + sub_w
    d.rounded_rectangle([rx_sub, sub_y1, rx_sub + sub_w, sub_y2],
                        radius=8, fill=_GREEN_SOFT, outline=(134, 239, 172), width=1)
    d.text((rx_sub + 12, sub_y1 + 10), "Prioritas Intervensi", font=f_body_b, fill=(20, 83, 45))
    py_sub = sub_y1 + 40
    for plines in prio_wrapped:
        cx, cy = rx_sub + 14, py_sub + 8
        d.line([(cx, cy), (cx + 4, cy + 4), (cx + 11, cy - 4)], fill=_GREEN, width=2)
        for ln in plines:
            d.text((rx_sub + 30, py_sub), ln, font=f_small, fill=_TEXT_DARK)
            py_sub += 19
        py_sub += 6
    y += diag_h + GAP

    # ── 6. ASESMEN REGULASI & TEKNIS (RINGKAS) ──────────────────────────────
    reg = advice.get("regulatory_assessment") or []
    c1, c2, c3 = PAD + 18, PAD + 260, PAD + 485
    note_w = (PAD + CW - 18) - c3
    reg_rows: list[tuple[str, str, tuple[int, int, int], list[str], int]] = []
    for item in reg[:6]:
        asp_key = str(item.get("aspect") or "")
        asp_lbl = _ASPECT_LABELS.get(asp_key, asp_key.replace("_", " ").title())
        st = str(item.get("status") or "Cannot Be Determined")
        nt = str(item.get("note") or "").strip()
        scol = _STATUS_PALETTE.get(st, _SLATE)
        st_short = "Requires Revision" if st == "Requires Design Revision" else st
        nlines = _wrap_px(d, nt, f_small, note_w)[:3]
        rh = max(44, len(nlines) * 18 + 14)
        reg_rows.append((asp_lbl, st_short, scol, nlines, rh))

    reg_h = 42 + 38 + sum(r[4] for r in reg_rows) + 14
    d.rounded_rectangle([PAD, y, PAD + CW, y + reg_h],
                        radius=10, fill=_WHITE, outline=_BORDER, width=2)
    _draw_panel_header(d, PAD, y, CW, 42, "ASESMEN REGULASI & TEKNIS (RINGKAS)", f_hdr)

    th_y = y + 50
    d.rectangle([PAD + 10, th_y, PAD + CW - 10, th_y + 28], fill=_BLUE_LIGHT)
    d.text((c1, th_y + 5), "Aspek", font=f_small_b, fill=_NAVY)
    d.text((c2, th_y + 5), "Status", font=f_small_b, fill=_NAVY)
    d.text((c3, th_y + 5), "Catatan", font=f_small_b, fill=_NAVY)

    ry_tbl = th_y + 34
    for asp_lbl, st_short, scol, nlines, rh in reg_rows:
        d.line([PAD + 10, ry_tbl + rh - 4, PAD + CW - 10, ry_tbl + rh - 4], fill=_BG, width=1)
        d.text((c1, ry_tbl + 6), asp_lbl, font=f_small_b, fill=_TEXT_DARK)
        d.ellipse([c2, ry_tbl + 8, c2 + 12, ry_tbl + 20], fill=scol)
        d.text((c2 + 18, ry_tbl + 6), st_short, font=f_small_b, fill=scol)
        for ni, nln in enumerate(nlines):
            d.text((c3, ry_tbl + 4 + ni * 18), nln, font=f_small, fill=_TEXT_MUTED)
        ry_tbl += rh
    y += reg_h + GAP

    # ── 7. REKOMENDASI VALIDASI ILMIAH ──────────────────────────────────────
    val_wrapped = [_wrap_px(d, v, f_body, CW - 36) for v in _VALIDATION_STEPS]
    val_h = 46 + sum(len(vl) * 21 + 4 for vl in val_wrapped) + 14
    d.rounded_rectangle([PAD, y, PAD + CW, y + val_h],
                        radius=10, fill=_BLUE_LIGHT, outline=(147, 197, 253), width=2)
    d.text((PAD + 18, y + 12), "Rekomendasi Validasi Ilmiah", font=f_hdr, fill=_NAVY)
    vy = y + 44
    for vlines in val_wrapped:
        for vi, ln in enumerate(vlines):
            d.text((PAD + 18 + (16 if vi > 0 else 0), vy), ln, font=f_body, fill=_TEXT_DARK)
            vy += 21
        vy += 4
    y += val_h + GAP

    # ── 8. CATATAN / DISCLAIMER ─────────────────────────────────────────────
    disc_wrapped = [_wrap_px(d, dbt, f_body, CW - 36) for dbt in _DISCLAIMER_BULLETS]
    disc_h = 46 + sum(len(dl) * 21 + 4 for dl in disc_wrapped) + 14
    d.rounded_rectangle([PAD, y, PAD + CW, y + disc_h],
                        radius=10, fill=_BEIGE, outline=(234, 179, 8), width=2)
    d.ellipse([PAD + 16, y + 13, PAD + 38, y + 35], fill=(180, 83, 9))
    d.text((PAD + 24, y + 14), "i", font=f_small_b, fill=_WHITE)
    d.text((PAD + 48, y + 13), "Catatan:", font=f_body_b, fill=(146, 64, 14))
    dy = y + 44
    for dlines in disc_wrapped:
        for ln in dlines:
            d.text((PAD + 18, dy), ln, font=f_body, fill=_TEXT_DARK)
            dy += 21
        dy += 4
    y += disc_h + PAD

    final_img = img.crop((0, 0, W, min(y, MAX_H)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_img.save(str(out_path), format="PNG", compress_level=6)
    return out_path
