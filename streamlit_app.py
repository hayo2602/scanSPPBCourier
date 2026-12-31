import io
import re
import zipfile
import pandas as pd
import pytesseract
import streamlit as st
from pdf2image import convert_from_bytes
from PIL import Image
from pypdf import PdfReader
from PIL import Image, ImageEnhance, ImageFilter

st.set_page_config(page_title="SPPB PDF Renamer", page_icon="📄", layout="wide")

st.title("📄 Scan SPPB COURIER")
st.write(
    "Tinggal upload saja hasil scan PDF ajah "
)
uploaded_files = st.file_uploader(
    "Upload nang kene",
    type=["pdf"],
    accept_multiple_files=True,
)


def clean_filename(name: str) -> str:
    """Remove characters that are invalid in filenames."""
    name = re.sub(r'[\\/*?:"<>|]', "", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name


def score_sppb_text(text: str) -> int:
    """Score how likely the OCR text is right-side-up SPPB content."""
    keywords = [
        "SURAT", "PERSETUJUAN", "PENGELUARAN", "SPPB", "PPFTZ",
        "PENDAFTARAN", "PENGIRIM", "PENERIMA", "PPJK", "NPWP",
        "NAMA", "ALAMAT", "BATAM", "KEMENTERIAN", "KEUANGAN",
    ]
    upper_text = text.upper()
    return sum(1 for kw in keywords if kw in upper_text)

def preprocess_image_for_ocr(image: Image.Image) -> Image.Image:
    """Convert to grayscale, sharpen, and threshold to pure black & white for cleaner OCR."""
    gray = image.convert("L")
    gray = ImageEnhance.Contrast(gray).enhance(2.0)
    gray = gray.filter(ImageFilter.SHARPEN)
    # Threshold: faint gray lines/background become white, dark text stays black
    bw = gray.point(lambda x: 0 if x < 160 else 255, "1")
    return bw

def ocr_image_with_rotation_fallback(image: Image.Image) -> tuple[str, int]:
    """
    Attempt OCR after auto-rotating with OSD and preprocessing.
    Falls back to trying all 4 rotations and picking the best SPPB match.
    """
    tess_config = "--oem 3 --psm 6"

    # 1. Try Tesseract OSD auto-rotation first
    try:
        osd = pytesseract.image_to_osd(image, output_type=pytesseract.Output.DICT)
        osd_angle = osd.get("rotate", 0)
        if osd_angle in (90, 180, 270):
            rotated = image.rotate(-osd_angle, expand=True)
            cleaned = preprocess_image_for_ocr(rotated)
            text = pytesseract.image_to_string(cleaned, lang="ind+eng", config=tess_config).strip()
            if score_sppb_text(text) >= 2:
                return text, osd_angle
    except Exception:
        pass

    # 2. Fallback: try 0, 90, 180, 270 degrees
    best_text = ""
    best_score = -1
    best_angle = 0

    for angle in (0, 90, 180, 270):
        rotated = image.rotate(-angle, expand=True) if angle else image
        cleaned = preprocess_image_for_ocr(rotated)
        text = pytesseract.image_to_string(cleaned, lang="ind+eng", config=tess_config).strip()
        score = score_sppb_text(text)

        if score > best_score:
            best_score = score
            best_text = text
            best_angle = angle

        if score >= 5:
            break

    return best_text, best_angle


def extract_text_from_pdf(pdf_bytes: bytes) -> tuple[str, list[int]]:
    """Extract text via pypdf first; if text is empty or very short, run rotation-aware OCR."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    all_text = []
    rotations_used = []

    for i, page in enumerate(reader.pages):
        page_text = (page.extract_text() or "").strip()

        # Only trust pypdf if it found real document content (not just a scanner watermark/metadata)
        if len(page_text) >= 40 and score_sppb_text(page_text) >= 2:
            all_text.append(page_text)
            rotations_used.append(0)
        else:
            images = convert_from_bytes(
                pdf_bytes,
                first_page=i + 1,
                last_page=i + 1,
                dpi=300,
            )
            if images:
                ocr_text, angle = ocr_image_with_rotation_fallback(images[0])
                all_text.append(ocr_text)
                rotations_used.append(angle)
            else:
                all_text.append("")
                rotations_used.append(0)

    return "\n".join(all_text), rotations_used

def parse_sppb_fields(text: str) -> tuple[str, str]:
    """Extract (No Pendaftaran PPFTZ, AOC / Nama) from SPPB text."""
    # Normalize spaces/tabs slightly while keeping newlines
    cleaned_text = re.sub(r"[ \t]+", " ", text)

    # 1. Extract Nomor Pendaftaran PPFTZ (usually a 6-digit number, e.g., 149716)
    no_pendaftaran = ""
    reg_patterns = [
        # Handles typos like PPFTZ / PPFT2 / PPF TZ and optional newlines before the number
        r"Pendaftaran\s*PPF\s*T\s*[Z2]?\s*[:;|.\-]?\s*\n?\s*([0-9]{5,7})",
        r"PPF\s*T\s*[Z2]\s*[:;|.\-]?\s*\n?\s*([0-9]{5,7})",
        r"No(?:mor)?\.?\s*Pendaftaran[^\d]{0,20}([0-9]{5,7})",
    ]
    for pattern in reg_patterns:
        match = re.search(pattern, cleaned_text, re.IGNORECASE)
        if match:
            no_pendaftaran = match.group(1).strip()
            break

    # Fallback: look for a standalone 6-digit number in the header area (before "Kepada" / "Pengirim")
    # excluding the SPPB "Nomor: 149593/KPU.2/2026"
    if not no_pendaftaran:
        header_section = re.split(
            r"\b(Kepada|Pengirim|Penerima)\b",
            cleaned_text,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        header_no_sppb = re.sub(
            r"Nomor\s*[:|]?\s*[0-9]+\s*/\s*KPU[^\n]*",
            "",
            header_section,
            flags=re.IGNORECASE,
        )
        candidates = re.findall(r"\b([0-9]{6})\b", header_no_sppb)
        if candidates:
            no_pendaftaran = candidates[-1]

    # 2. Extract AOC / Nama under Pengirim/Penerima (stop before PPJK)
    top_section = re.split(r"\bPPJK\b", cleaned_text, maxsplit=1, flags=re.IGNORECASE)[0]
    aoc_name = ""

    # Pattern A: "Nama : PT. ..." on the same line
    match = re.search(r"\bNama\b\s*[:|]?\s*(PT\.?\s*[^\n]+)", top_section, re.IGNORECASE)
    if match:
        candidate = match.group(1).strip()
        if "BIROTIKA" not in candidate.upper():
            aoc_name = candidate

    # Pattern B: Any line containing "PT." in the top section (handles out-of-order OCR columns)
    if not aoc_name:
        for line in top_section.splitlines():
            pt_match = re.search(r"(PT\.?\s+[A-Z0-9][A-Z0-9\s\.&-]+)", line, re.IGNORECASE)
            if pt_match:
                candidate = pt_match.group(1).strip()
                if "BIROTIKA" not in candidate.upper():
                    aoc_name = candidate
                    break

    # Clean up trailing labels or OCR symbols
    if aoc_name:
        aoc_name = re.split(
            r"\b(Alamat|NPWP|NITKU|Kepada|Pengirim|Penerima)\b",
            aoc_name,
            flags=re.IGNORECASE,
        )[0]
        aoc_name = re.sub(r"^[|:;\s]+", "", aoc_name).strip()
        aoc_name = re.sub(r"\s+", " ", aoc_name)

    return no_pendaftaran, aoc_name


if uploaded_files:
    uploaded_names = [f.name for f in uploaded_files]

    if (
        "scan_results" not in st.session_state
        or st.session_state.get("last_uploaded_names") != uploaded_names
        or st.button("🔄 Re-scan All Files")
    ):
        results = []
        progress = st.progress(0, text="Scanning PDFs...")

        for idx, file in enumerate(uploaded_files):
            pdf_bytes = file.getvalue()
            raw_text, rotations = extract_text_from_pdf(pdf_bytes)
            no_reg, aoc = parse_sppb_fields(raw_text)

            parts = [p for p in [no_reg, aoc] if p]
            base_name = (
                clean_filename(" - ".join(parts))
                if parts
                else clean_filename(file.name.rsplit(".", 1)[0])
            )
            new_filename = f"{base_name}.pdf"

            results.append(
                {
                    "Original File": file.name,
                    "No. Pendaftaran": no_reg,
                    "AOC Name": aoc,
                    "Rotation Fixed": ", ".join(f"{r}°" for r in rotations),
                    "New Filename": new_filename,
                    "_raw_text": raw_text,
                }
            )
            progress.progress((idx + 1) / len(uploaded_files), text=f"Scanned {file.name}")

        progress.empty()
        st.session_state["scan_results"] = results
        st.session_state["last_uploaded_names"] = uploaded_names

    file_bytes_map = {f.name: f.getvalue() for f in uploaded_files}

    # Review & edit extracted names
    st.subheader("1. Review & Edit New Filenames")
    df = pd.DataFrame(st.session_state["scan_results"])
    display_df = df[["Original File", "No. Pendaftaran", "AOC Name", "Rotation Fixed", "New Filename"]]

    edited_df = st.data_editor(
        display_df,
        use_container_width=True,
        hide_index=True,
        disabled=["Original File", "Rotation Fixed"],
    )

    with st.expander("View Raw OCR Text (for debugging)"):
        selected = st.selectbox(
            "Select file",
            [r["Original File"] for r in st.session_state["scan_results"]],
        )
        matched_text = next(
            r["_raw_text"] for r in st.session_state["scan_results"] if r["Original File"] == selected
        )
        st.text_area("Extracted Text", matched_text, height=300)

    # Download renamed PDFs directly (no folders)
    st.subheader("2. Download Renamed PDFs")

    used_names = {}
    prepared_files = []

    for _, row in edited_df.iterrows():
        orig_name = row["Original File"]
        new_name = clean_filename(str(row["New Filename"]))
        if not new_name:
            new_name = orig_name
        if not new_name.lower().endswith(".pdf"):
            new_name += ".pdf"

        if new_name in used_names:
            used_names[new_name] += 1
            stem = new_name[:-4]
            new_name = f"{stem} ({used_names[new_name]}).pdf"
        else:
            used_names[new_name] = 0

        if orig_name in file_bytes_map:
            prepared_files.append((new_name, file_bytes_map[orig_name]))

    for new_name, data in prepared_files:
        st.download_button(
            label=f"⬇️ Download {new_name}",
            data=data,
            file_name=new_name,
            mime="application/pdf",
            key=f"dl_{new_name}",
        )

    if len(prepared_files) > 1:
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for new_name, data in prepared_files:
                zf.writestr(new_name, data)

        st.download_button(
            label="📦 Download All Renamed PDFs (Flat ZIP)",
            data=zip_buffer.getvalue(),
            file_name="renamed_sppb_pdfs.zip",
            mime="application/zip",
        )
else:
    st.info("Upload sebanyak-banyaknya")