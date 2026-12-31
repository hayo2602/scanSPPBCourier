import io
import re
import zipfile
import pandas as pd
import pytesseract
import streamlit as st
from pdf2image import convert_from_bytes
from PIL import Image
from pypdf import PdfReader

st.set_page_config(page_title="SPPB PDF Renamer", page_icon="📄", layout="wide")

st.title("📄 SPPB PDF Renamer")
st.write(
    "Upload one or more SPPB PDFs (digital, scanned, or rotated). The app will automatically "
    "fix page rotation, extract **No. Pendaftaran** and **AOC Name**, let you review/edit "
    "the new filename, and download the renamed PDF files."
)

uploaded_files = st.file_uploader(
    "Upload SPPB PDF files",
    type=["pdf"],
    accept_multiple_files=True,
)


def clean_filename(name: str) -> str:
    """Remove characters that are invalid in filenames."""
    name = re.sub(r'[\\/*?:"<>|]', "", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name


def correct_image_rotation(image: Image.Image) -> Image.Image:
    """Detect and fix 90/180/270-degree rotation using Tesseract OSD."""
    try:
        osd = pytesseract.image_to_osd(image, output_type=pytesseract.Output.DICT)
        angle = osd.get("rotate", 0)
        if angle in (90, 180, 270):
            # PIL rotates counter-clockwise, so negate Tesseract's clockwise angle
            return image.rotate(-angle, expand=True)
    except Exception:
        pass
    return image


def score_sppb_text(text: str) -> int:
    """Score how likely the OCR text is right-side-up SPPB content."""
    keywords = [
        "SURAT", "PERSETUJUAN", "PENGELUARAN", "SPPB", "PPFTZ",
        "PENDAFTARAN", "PENGIRIM", "PENERIMA", "PPJK", "NPWP",
        "NAMA", "ALAMAT", "BATAM", "KEMENTERIAN", "KEUANGAN",
    ]
    upper_text = text.upper()
    return sum(1 for kw in keywords if kw in upper_text)


def ocr_image_with_rotation_fallback(image: Image.Image) -> tuple[str, int]:
    """
    Attempt OCR after auto-rotating with OSD.
    If no strong SPPB keywords are found, try all 4 rotations and pick the best match.
    Returns (text, applied_angle).
    """
    # 1. Try Tesseract OSD auto-rotation first
    try:
        osd = pytesseract.image_to_osd(image, output_type=pytesseract.Output.DICT)
        osd_angle = osd.get("rotate", 0)
        if osd_angle in (90, 180, 270):
            rotated = image.rotate(-osd_angle, expand=True)
            text = pytesseract.image_to_string(rotated, lang="ind+eng").strip()
            if score_sppb_text(text) >= 2:
                return text, osd_angle
    except Exception:
        pass

    # 2. Fallback: try 0, 90, 180, 270 degrees and choose the best-scoring text
    best_text = ""
    best_score = -1
    best_angle = 0

    for angle in (0, 90, 180, 270):
        rotated = image.rotate(-angle, expand=True) if angle else image
        text = pytesseract.image_to_string(rotated, lang="ind+eng").strip()
        score = score_sppb_text(text)

        if score > best_score:
            best_score = score
            best_text = text
            best_angle = angle

        # Stop early once we have a very clear upright SPPB match
        if score >= 5:
            break

    return best_text, best_angle


def extract_text_from_pdf(pdf_bytes: bytes) -> tuple[str, list[int]]:
    """Extract text via pypdf first, falling back to rotation-aware OCR for scanned PDFs."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    all_text = []
    rotations_used = []

    for i, page in enumerate(reader.pages):
        page_text = (page.extract_text() or "").strip()
        if page_text:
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
    # 1. Extract Nomor Pendaftaran PPFTZ (e.g., 036052)
    no_pendaftaran = ""
    reg_patterns = [
        r"Nomor\s+Pendaftaran\s+PPFTZ\s*[:|]?\s*([0-9]+)",
        r"No\.?\s*Pendaftaran\s*[:|]?\s*([0-9]+)",
        r"PPFTZ\s*[:|]?\s*([0-9]{4,})",
    ]
    for pattern in reg_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            no_pendaftaran = match.group(1).strip()
            break

    # 2. Extract AOC / Nama under Pengirim/Penerima (stop before PPJK)
    aoc_name = ""
    top_section = re.split(r"\bPPJK\b", text, maxsplit=1, flags=re.IGNORECASE)[0]

    name_patterns = [
        r"\bNama\b\s*[:|]?\s*(PT\.?\s*[^\n]+)",
        r"(PT\.?\s+[A-Z0-9\s\.&-]+)",
    ]
    for pattern in name_patterns:
        match = re.search(pattern, top_section, re.IGNORECASE)
        if match:
            raw_name = match.group(1).strip()
            raw_name = re.split(r"\bAlamat\b", raw_name, flags=re.IGNORECASE)[0].strip()
            raw_name = re.sub(r"^[|:;\s]+", "", raw_name)
            aoc_name = raw_name
            break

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
        selected = st.selectbox("Select file", [r["Original File"] for r in st.session_state["scan_results"]])
        matched_text = next(r["_raw_text"] for r in st.session_state["scan_results"] if r["Original File"] == selected)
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
    st.info("Upload one or more SPPB PDF files to begin.")