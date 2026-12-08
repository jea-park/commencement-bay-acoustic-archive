# Commencement Bay & Tideflats Corridor Acoustic Monitoring Archive

Continuous, time-synchronized 1-Hz environmental acoustic telemetry, compliance summaries, verification audits, and technical reporting for the Commencement Bay / Marine View Drive industrial corridor and Port of Tacoma Tideflats basin (Tacoma, WA).

---

## 1. Overview & Monitoring Scope

This repository houses the primary acoustic dataset, synchronization audit trail, and technical compliance analysis collected overlooking Commencement Bay and the Marine View Drive industrial basin:

- **Primary Reporting Window:** October 26, 2026 (`21:45:17 PST`) through November 16, 2026 (`23:59:59 PST`) across 43 consecutive 12-hour (`AM` / `PM`) archival batches (ongoing).
- **Time Reference Standard:** All processed time series, hourly compliance summaries, and synchronized video archives are locked to permanent **Pacific Standard Time (`PST`, `UTC-8`)**:
  - `AM` Batch Window: `00:00:00 – 11:59:59 PST`
  - `PM` Batch Window: `12:00:00 – 23:59:59 PST`

---

## 2. Repository Structure

```text
├── index.html                             # Self-contained deliverable (all six figures base64-embedded; GitHub Pages root)
├── report/
│   └── assets/                            # report_template.html + 6 figure PNGs + manifest.json
├── data/
│   ├── raw/                               # Time-calibrated 12-hr permanent-PST 1-Hz acoustic CSVs (CRYSOUND CRY2832-2 Lite exports)
│   └── summaries/                         # Hourly/daily compliance CSVs, State-4 features, overpressure catalog, forensic summaries
└── scripts/
    ├── 02_plot_acoustic_figures.py        # Figures 2, 2B, 3, 4 renderer (300 DPI) from summary CSVs (incl. Figure 2 renderer)
    └── build_report.py                    # Self-contained HTML report builder (template + assets -> HTML)
```

---

## 3. Instrumentation & Recording Specifications

| Subsystem | Hardware / Specification | Configuration & Role |
| :--- | :--- | :--- |
| **Sound Level Meter** | CRYSOUND CRY2832-2 Lite | **IEC 61672-1:2013 Class 2** data-logging integrating sound level meter; continuous 1-Hz multi-weighting logging (`A`, `C`, `Z`) to local SD storage |
| **Measurement Microphone** | CRYSOUND CRY321 | 1/2-inch prepolarized free-field measurement microphone |
| **Optical & Reference Audio** | Reolink 2560×1440 Fixed Corridor Camera + NVR | Continuous 1-hour H.264 main-stream segments (`~25.00–25.03 fps`, `~4.2–4.4 Mbps`) with mono AAC reference audio used for visual corroboration and sub-second clock-drift cross-correlation |

---

## 4. Dataset Schema & Acoustic Metrics

Each processed 12-hour file (`data/raw/YYYYMMDD_<WINDOW>_<AM|PM>_CRY2832.csv`) contains 1-second rows formatted at `YYYY-MM-DD HH:MM:SS.000` (`PST`, `UTC-8`):

### Logged 1-Hz Sound Pressure Parameters
- **A-Weighted (`dBA`):** `LAF` (Fast, 125 ms), `LAS` (Slow, 1,000 ms), `LAI` (Impulse, 35 ms), `LApeak`, plus cumulative batch registers (`LAeq`, `LAFmax`, `LAFmin`, `LASmax`, `LASmin`, `LAImax`, `LAImin`).
- **C-Weighted Low-Frequency (`dBC`):** `LCF` (Fast), `LCS` (Slow), `LCI` (Impulse), `LCpeak`, plus cumulative batch registers (`LCeq`, `LCFmax`, `LCFmin`, `LCSmax`, `LCSmin`, `LCImax`, `LCImin`).
- **Unweighted Broadband (`dB`, 10 Hz – 16 kHz):** `LZF` (Fast), `LZS` (Slow), `LZI` (Impulse), `LZpeak`, plus cumulative batch registers (`LZeq`, `LZFmax`, `LZFmin`, `LZSmax`, `LZSmin`, `LZImax`, `LZImin`).

### Derived Hourly & Spectral Compliance Metrics (`data/summaries/*_FORENSIC_SUMMARY.txt`)
- **Hourly Equivalent Continuous Levels:**
  $$L_{Aeq,1h} = 10 \log_{10}\left(\frac{1}{N}\sum_{i=1}^{N} 10^{L_{AS,i}/10}\right), \qquad L_{Ceq,1h} = 10 \log_{10}\left(\frac{1}{N}\sum_{i=1}^{N} 10^{L_{CS,i}/10}\right)$$
- **Low-Frequency Spectral Differential (`LCF - LAF`, `dB`):** Quantifies tonal/broadband low-frequency industrial and maritime energy relative to A-weighted levels.
- **WAC 173-60-040 Maximum Permissible Environmental Noise Levels** (Class C industrial source to Class A residential receiving property, evaluated via `LAS`):

| Regime (PST) | Base Limit | `+5 dBA` Tier (`<= 900s / hr`) | `+10 dBA` Tier (`<= 300s / hr`) | `+15 dBA` Tier (`<= 90s / hr`) |
| :--- | :--- | :--- | :--- | :--- |
| **Daytime** (`07:00:00 – 21:59:59`) | `60.0 dBA` | `> 65.0 dBA` | `> 70.0 dBA` | `> 75.0 dBA` |
| **Nighttime** (`22:00:00 – 06:59:59`) | `50.0 dBA` | `> 55.0 dBA` | `> 60.0 dBA` | `> 65.0 dBA` |

---

## 5. Temporal Synchronization & Data Integrity Controls

1. **Permanent PST (`UTC-8`) Normalization:**
   - The NVR transitioned to permanent `PST` (`UTC-8`) on `2026-10-25 02:00:00`. Raw sound level meter sessions recorded while the standalone meter clock remained on `PDT` (`UTC-7`, verified via `LastRecorded` vs. file `LastWriteTime` delta upon SD closure) receive a deterministic `-3,600s` base shift prior to sub-minute RTC calibration; sessions recorded after the meter was set to native `PST` on `2026-11-16` use a `0s` base shift.
2. **Per-Hour Audio Cross-Correlation:**
   - Independent quartz Real-Time Clock (RTC) offset (`+2s` to `+7s`) between the sound level meter and NVR is calibrated per 1-hour video segment by extracting the NVR's 1-Hz mono RMS audio envelope (`dBFS` at 4,000 Hz PCM) and maximizing transient-weighted cross-correlation (`0.40 * level_r + 0.60 * onset_diff_r`) against `0.70 * LAF + 0.30 * LCF` across `[-45s .. +45s]` (`>= 600s` valid overlap, `r >= 0.25`, `Z >= 3.2`).
3. **Zero-Interpolation Gap Policy:**
   - Brief logging pauses during physical SD card transfers (`~180–222s` typical; `537s` on `2026-10-28 PM`) are never interpolated or padded with synthetic values. Unlogged timestamps are omitted from processed CSVs, explicitly itemized in each `_FORENSIC_SUMMARY.txt`, and left without HUD text in corresponding video frames.
4. **Binary Stream Quarantine & Seamless GOP Stitching:**
   - All NVR MP4/fMP4 segments undergo binary `moov`/`moof`/`trun` stream inspection (enforcing `>= 22.0 fps`, audio coverage `>= 80%`, head/tail OSD clock continuity, and SHA-256 redownload verification) before lossless `-c:v copy` concatenation across IDR-keyframe boundaries.
5. **End-to-End OSD & Pixel-Template Verification:**
   - Every published 12-hour video archive was audited across 24 evenly spaced frames by locking HUD glyph coordinates and cross-referencing on-screen Reolink clock timestamps, dynamic decibel digits, and `LZFmax` peak timestamps against `data/raw/*_CRY2832.csv`. All 42 HUD-embedded archives from `2026-10-26 PM` through `2026-11-16 PM` verified at an **exact `0s` offset** (`median_r = 0.990–1.000`).

---

## 6. Reproducing the HTML Report

The published `index.html` at the repository root is fully self-contained (all six figures embedded as base64 data URIs) and is served directly by GitHub Pages from the branch root. It reproduces byte-for-byte from the committed template and assets (verified SHA-256 `b5ba303fdce2768413427ca24feb2e8781ce0bf33954b3710215877aded57b9e`). Python 3.9+ with `numpy`, `pandas`, `matplotlib`, `scipy`, and `scikit-learn` (see `requirements.txt`):

```powershell
pip install -r requirements.txt

# Rebuild the self-contained HTML from report/assets/ (byte-reproducible)
python .\scripts\build_report.py build --template report\assets\report_template.html --assets-dir report\assets --out index.html
```

Do not pass `--csv` to `build`: that path regenerates Figure 2 inside `build_report.py` without the standalone styling pass in script 02, which renders Figure 2 with default matplotlib styling instead of the published figure.

To re-render Figures 2, 2B, 3, and 4 from `data/summaries/` and refresh the canonical assets (Figures 1 and 5 are maintained manually as PNGs in `report/assets/`):

```powershell
python .\scripts\02_plot_acoustic_figures.py

Copy-Item .\report\figures\fig2_operational_state_heatmap.png .\report\assets\fig2_heatmap.png -Force
Copy-Item .\report\figures\fig2b_state4_acoustic_separation.png .\report\assets\fig2b_separation.png -Force
Copy-Item .\report\figures\fig3_daily_compliance_and_crashes.png .\report\assets\fig3_longitudinal.png -Force
Copy-Item .\report\figures\fig4_overpressure_catalog.png .\report\assets\fig4_overpressure.png -Force
```

`build_report.py init --source <report.html>` re-extracts the template and assets from any published self-contained report copy.

---

## 7. Regulatory & Technical References

- **Washington Administrative Code (WAC) Chapter 173-60:** *Maximum Environmental Noise Levels* (`WAC 173-60-040`, EDNA Class C industrial source to Class A residential receiving property).
- **Tacoma Municipal Code (TMC) Chapter 8.122 & Section 8.12.060:** *Noise Enforcement* and *Public Disturbance Noise*.
- **Puget Sound Clean Air Agency (PSCAA):** *Final Order of Approval, Notice of Construction No. 11986 (Registration No. 21432)*, issued April 11, 2024, and *PSCAA Regulation I*, Sections 9.03, 9.11, 9.13, and 9.15.
- **International Electrotechnical Commission (IEC):** *IEC 61672-1:2013 Electroacoustics — Sound Level Meters — Part 1: Specifications* (Class 2 performance requirements).
