# Pediatric RHD POCUS Screening — Web Prototype

## What this is
A local Streamlit web application for reviewing PLAX cine loops (2D grayscale and optional color Doppler), selecting frames, recording clinician-entered observations, and generating a structured screening summary.

**This is a research/educational prototype, not a medical device and not for clinical decisions.** It does not contain a trained RHD AI model. It does not automatically detect regurgitation, measure jets, segment valves, or diagnose/rule out RHD.

## Run locally
Python 3.10–3.12 recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501).

## Supported input
- MP4, AVI, MOV video via OpenCV
- Multi-frame DICOM via pydicom (decoder support depends on transfer syntax and installed codecs)
- Separate grayscale and color-Doppler uploads

Do not upload identifiable pediatric data to an unapproved environment. Use de-identified data and institution-approved storage / access controls.

## Current functionality
- Cine upload and frame-by-frame inspection
- Optional contact sheet
- Technical image descriptors (sharpness and mean intensity); these are not validated echo-quality scores
- Manual clinician-entered MR/AR/MS observations
- Transparent WHF 2023 screening-rule summary for age ≤20
- CSV and JSON report export

## Clinical rule implementation
For individuals aged ≤20 years, the WHF 2023 screening criteria include:
- MR: jet length ≥1.5 cm if weight <30 kg or ≥2.0 cm if weight ≥30 kg, visible in at least two consecutive frames.
- AR: any AR visible in at least two consecutive frames.
- MS: restricted mitral leaflet motion with reduced opening.
A positive screen should lead to confirmatory echocardiography. These screening criteria do not establish a diagnosis.

Important: the rule summary is based on reviewer-entered observations, not computer vision. The app is intentionally cautious with a PLAX-only study and does not treat absence of a feature in a single view as a definitive negative result.

## AI development roadmap
1. Build a governed, de-identified pediatric dataset with full cine loops, acquisition metadata, and expert adjudication.
2. Label anatomy (mitral valve, aortic valve, chambers), Doppler jets, frame-level persistence, and image quality.
3. Split by patient (not frame) into training, validation, and locked test sets; reserve an external-site cohort.
4. Train segmentation and color-jet detection models, then temporal models for persistence.
5. Evaluate sensitivity, specificity, AUROC, PPV/NPV at intended prevalence, calibration, failure rates, and subgroup performance (age, weight, device, site, operator).
6. Conduct prospective silent-mode evaluation, then clinical validation and regulatory review before any clinical deployment.

## Suggested architecture for a future production system
- Frontend: Streamlit prototype; production UI can move to React.
- Backend: FastAPI inference service.
- Imaging: pydicom + OpenCV; preserve DICOM metadata and pixel calibration.
- Models: PyTorch segmentation + temporal video model; model versioning and uncertainty.
- Data: encrypted, access-controlled storage; audit trail; role-based access.
- Deployment: institution-approved cloud/on-prem environment, privacy/security assessment, clinical safety case.

## References
- Rwebembera J, et al. 2023 World Heart Federation guidelines for the echocardiographic diagnosis of rheumatic heart disease. Nature Reviews Cardiology. https://doi.org/10.1038/s41569-023-00940-9
- Application of the 2023 World Heart Federation guidelines for the echocardiographic diagnosis of rheumatic heart disease. https://pmc.ncbi.nlm.nih.gov/articles/PMC11761449/

## Known limitations
- No trained AI weights are included.
- Compressed video pixel dimensions cannot be assumed to equal physical centimeters. MR jet length must be measured using calibrated ultrasound data by a qualified reviewer.
- PLAX-only does not satisfy the complete confirmatory assessment; additional views and Doppler evaluation are needed.
- DICOM support varies by transfer syntax; some files require additional pixel-data codecs.
- No patient database, authentication, audit logging, or institutional compliance controls are included.
