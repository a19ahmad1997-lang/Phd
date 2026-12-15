import io
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

try:
    import pydicom
except Exception:
    pydicom = None

st.set_page_config(page_title="Pediatric RHD POCUS", page_icon="🫀", layout="wide")

st.title("🫀 Pediatric RHD POCUS Screening")
st.caption("PLAX cine-loop review • 2D grayscale + color Doppler • clinician-supervised research prototype")

st.warning(
    "RESEARCH / EDUCATIONAL PROTOTYPE — NOT FOR CLINICAL DECISIONS. "
    "There is no trained or validated RHD detection model in this package. "
    "The software does not diagnose or rule out RHD. All clinical observations below "
    "must be entered and verified by a qualified clinician. A PLAX-only study is not a "
    "complete confirmatory echocardiogram."
)

with st.sidebar:
    st.header("Patient / study")
    study_id = st.text_input("De-identified study ID", value="")
    age_years = st.number_input("Age (years)", min_value=0.0, max_value=20.0, value=8.0, step=0.5)
    weight_kg = st.number_input("Weight (kg)", min_value=0.1, max_value=150.0, value=25.0, step=0.5)
    acquisition = st.selectbox("Acquisition", ["POCUS handheld", "Cart-based echo", "Other / unknown"])
    st.caption("Do not enter names, dates of birth, or other direct identifiers.")

st.subheader("1. Upload PLAX cine loops")
c1, c2 = st.columns(2)
with c1:
    gray_file = st.file_uploader(
        "2D grayscale PLAX cine (MP4, AVI, MOV, DICOM)",
        type=["mp4", "avi", "mov", "dcm", "dicom"],
        key="gray"
    )
with c2:
    color_file = st.file_uploader(
        "Color Doppler PLAX cine (optional; MP4, AVI, MOV, DICOM)",
        type=["mp4", "avi", "mov", "dcm", "dicom"],
        key="color"
    )

def read_video(uploaded):
    raw = uploaded.getvalue()
    suffix = Path(uploaded.name).suffix.lower()
    if suffix in [".dcm", ".dicom"]:
        if pydicom is None:
            raise RuntimeError("pydicom is not installed. Install requirements.txt.")
        ds = pydicom.dcmread(io.BytesIO(raw))
        arr = ds.pixel_array
        if arr.ndim == 2:
            arr = arr[np.newaxis, ...]
        elif arr.ndim == 3 and arr.shape[-1] in (3, 4):
            arr = arr[np.newaxis, ...]
        elif arr.ndim == 4 and arr.shape[-1] in (3, 4):
            pass
        # Normalize multi-frame grayscale data for display.
        frames = []
        for frame in arr:
            f = np.asarray(frame)
            if f.ndim == 2:
                f = cv2.normalize(f.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                f = cv2.cvtColor(f, cv2.COLOR_GRAY2RGB)
            else:
                f = f[..., :3].astype(np.float32)
                f = cv2.normalize(f, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                # DICOM color arrays may be RGB or YBR; keep display best-effort.
            frames.append(f)
        fps = float(getattr(ds, "CineRate", 15) or 15)
        return frames, fps, {"rows": int(ds.Rows), "columns": int(ds.Columns), "format": "DICOM"}
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name
    cap = cv2.VideoCapture(tmp_path)
    if not cap.isOpened():
        os.unlink(tmp_path)
        raise RuntimeError("Could not decode this video. Try MP4/H.264 or DICOM cine.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    os.unlink(tmp_path)
    if not frames:
        raise RuntimeError("No frames were decoded.")
    return frames, fps, {"rows": height, "columns": width, "format": suffix.upper()}

def quality_summary(frames):
    # Technical image descriptors only; these are not validated echocardiographic quality scores.
    sample = frames[::max(1, len(frames)//20)]
    sharpness, brightness = [], []
    for f in sample:
        gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) if f.ndim == 3 else f
        sharpness.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        brightness.append(float(np.mean(gray)))
    return {
        "sampled_frames": len(sample),
        "mean_laplacian_variance": round(float(np.mean(sharpness)), 1),
        "mean_pixel_intensity": round(float(np.mean(brightness)), 1),
    }

def render_upload(label, uploaded, key):
    if uploaded is None:
        st.info(f"No {label} cine uploaded.")
        return None
    try:
        frames, fps, meta = read_video(uploaded)
    except Exception as e:
        st.error(f"{label}: {e}")
        return None
    st.markdown(f"**{label}:** {len(frames)} frames • {fps:.1f} fps • {meta['columns']} × {meta['rows']} px • {meta['format']}")
    q = quality_summary(frames)
    st.caption(
        "Technical descriptors only (not clinical quality validation): "
        f"{q['sampled_frames']} sampled frames; mean sharpness descriptor "
        f"{q['mean_laplacian_variance']}; mean grayscale intensity {q['mean_pixel_intensity']}."
    )
    idx = st.slider(f"{label} frame", 0, len(frames)-1, min(len(frames)//2, len(frames)-1), key=key)
    st.image(frames[idx], caption=f"{label} — frame {idx+1}/{len(frames)}", use_container_width=True)
    if st.checkbox(f"Show contact sheet for {label}", key=f"{key}_sheet"):
        indices = np.linspace(0, len(frames)-1, min(8, len(frames)), dtype=int)
        cols = st.columns(4)
        for j, frame_idx in enumerate(indices):
            with cols[j % 4]:
                st.image(frames[frame_idx], caption=f"Frame {frame_idx+1}", use_container_width=True)
    return {"frames": frames, "fps": fps, "meta": meta, "quality": q}

gray_data = render_upload("2D grayscale", gray_file, "gray_frame")
color_data = render_upload("Color Doppler", color_file, "color_frame")

st.divider()
st.subheader("2. Clinician-entered screening observations")
st.caption(
    "These fields are manual observations, not AI predictions. The software cannot reliably "
    "measure regurgitant jets or determine valve morphology from arbitrary compressed video."
)

if age_years > 20:
    st.error("The 2023 WHF screening criteria below are intended for individuals aged 20 years or younger.")

left, right = st.columns(2)
with left:
    st.markdown("**Mitral regurgitation (MR)**")
    mr_seen = st.checkbox("MR jet visually identified by reviewer")
    mr_length = st.number_input("Maximum MR jet length (cm; clinician measured)", min_value=0.0, max_value=10.0, value=0.0, step=0.1)
    mr_consecutive = st.number_input("Consecutive frames in which MR jet is visible", min_value=0, max_value=10000, value=0, step=1)
    mr_view_count = st.number_input("Number of views showing MR", min_value=0, max_value=10, value=1, step=1)
with right:
    st.markdown("**Aortic regurgitation (AR) / mitral stenosis (MS)**")
    ar_seen = st.checkbox("Any AR jet visually identified by reviewer")
    ar_consecutive = st.number_input("Consecutive frames in which AR jet is visible", min_value=0, max_value=10000, value=0, step=1)
    ms_restricted = st.checkbox("Restricted mitral leaflet motion with reduced opening")
    reviewer = st.text_input("Reviewer initials / role (optional)")

st.markdown("**Acquisition and interpretation limitations**")
plax_only = st.checkbox("Only PLAX view available", value=True)
color_available = color_data is not None
spectral_available = st.checkbox("Spectral Doppler available in this study", value=False)
additional_views = st.checkbox("Additional views available (e.g., PSAX, apical 2-/3-/4-chamber)", value=False)

st.divider()
st.subheader("3. Screening rule summary (WHF 2023 — screening criteria)")
mr_threshold = 1.5 if weight_kg < 30 else 2.0
mr_positive = mr_seen and mr_length >= mr_threshold and mr_consecutive >= 2
ar_positive = ar_seen and ar_consecutive >= 2
ms_positive = ms_restricted
criteria_positive = mr_positive or ar_positive or ms_positive

st.write(f"MR jet-length threshold based on entered weight: **{mr_threshold:.1f} cm**.")
st.write(f"MR screening criterion: {'Met' if mr_positive else 'Not met from entered fields'}.")
st.write(f"AR screening criterion: {'Met' if ar_positive else 'Not met from entered fields'}.")
st.write(f"MS screening criterion: {'Met' if ms_positive else 'Not met from entered fields'}.")

if st.button("Generate screening summary", type="primary", use_container_width=True):
    if age_years > 20:
        status = "Outside age range for WHF ≤20 screening criteria"
        recommendation = "Use an age-appropriate comprehensive echocardiographic assessment."
    elif criteria_positive:
        status = "SCREEN-POSITIVE — confirmatory echocardiography indicated"
        recommendation = (
            "Arrange expert confirmatory echocardiography. Do not label this child as having RHD "
            "from this PLAX-only screening result."
        )
    elif not (gray_data or color_data):
        status = "INDETERMINATE — no readable cine uploaded"
        recommendation = "Obtain technically adequate echocardiographic images and repeat review."
    elif plax_only or not additional_views:
        status = "NO WHF SCREENING FEATURE ENTERED — LIMITED STUDY"
        recommendation = (
            "This is not a rule-out result. PLAX-only imaging cannot establish absence of disease; "
            "obtain a complete screening protocol or expert echocardiogram if clinical concern persists."
        )
    else:
        status = "NO WHF SCREENING FEATURE ENTERED — reviewer verification required"
        recommendation = (
            "A negative screening assessment does not replace clinical judgment or confirmatory "
            "testing when indicated."
        )

    st.session_state["report"] = {
        "Study ID": study_id or "Not supplied",
        "Age (years)": age_years,
        "Weight (kg)": weight_kg,
        "Acquisition": acquisition,
        "2D cine": gray_file.name if gray_file else "Not uploaded",
        "Color Doppler cine": color_file.name if color_file else "Not uploaded",
        "MR entered": mr_seen,
        "MR length (cm)": mr_length,
        "MR consecutive frames": mr_consecutive,
        "AR entered": ar_seen,
        "AR consecutive frames": ar_consecutive,
        "Restricted MV motion entered": ms_restricted,
        "PLAX only": plax_only,
        "Color Doppler uploaded": color_available,
        "Spectral Doppler available": spectral_available,
        "Additional views available": additional_views,
        "Reviewer": reviewer or "Not supplied",
        "Screening summary": status,
        "Recommendation": recommendation,
        "Important limitation": "Research prototype; no trained AI model; not a diagnosis."
    }

if "report" in st.session_state:
    report = st.session_state["report"]
    st.subheader("4. Screening report")
    st.markdown(f"### {report['Screening summary']}")
    st.write(report["Recommendation"])
    st.dataframe(pd.DataFrame(report.items(), columns=["Field", "Value"]), use_container_width=True, hide_index=True)
    csv = pd.DataFrame(report.items(), columns=["Field", "Value"]).to_csv(index=False).encode("utf-8")
    st.download_button("Download report (CSV)", csv, file_name=f"RHD_screen_{study_id or 'deidentified'}.csv", mime="text/csv")
    st.download_button(
        "Download report (JSON)",
        __import__("json").dumps(report, indent=2).encode("utf-8"),
        file_name=f"RHD_screen_{study_id or 'deidentified'}.json",
        mime="application/json"
    )

st.divider()
st.subheader("5. AI model status")
st.info(
    "AI inference is intentionally disabled in this starter build. No segmentation model, "
    "jet detector, or RHD classifier is bundled. A clinically meaningful model requires "
    "expert-labeled pediatric PLAX cine loops, patient-level train/validation/test separation, "
    "external validation, calibration, and prospective evaluation."
)
st.markdown(
    "**Recommended future outputs:** valve segmentation masks; per-frame color-jet localization; "
    "temporal persistence across consecutive frames; uncertainty / out-of-distribution flag; "
    "and a model card reporting sensitivity, specificity, AUROC, calibration, and subgroup performance."
)
st.caption("Guideline basis: 2023 World Heart Federation echocardiographic screening criteria for people aged ≤20 years. "
           "Screen-positive findings require confirmatory echocardiography; screening criteria are not confirmatory diagnostic criteria.")
