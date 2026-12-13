# Independent Multi-Archive and Within-Scan Verification of the Claimed 865.68 nm Narrowband Transient in TYC 5808-328-1 (Gaia DR4 6840450861648293504)

**Authors:** **Siam Siraji** & **Neon**  
**Date:** December 2026  
**Full Typeset Paper (Journal-Formatted Two-Column PDF):** [`paper/paper.pdf`](paper/paper.pdf) | **LaTeX Source:** [`paper/paper.tex`](paper/paper.tex)

---

## Overview

Following the public release of **Gaia Data Release 4 (DR4)**, a technosignature candidate on the quiet solar-metallicity subgiant **TYC 5808-328-1** (`Gaia DR4 6840450861648293504`, `RA = 329.553383°`, `Dec = -13.903026°`, `G = 11.005`, `d ≈ 343 pc`, `RV = -31.825 ± 0.192 km/s`) was reported on Skydex ([PR 975](https://skydex.org/pr/975)) and circulated widely on X, claiming two narrowband emission spikes near **865.68 nm** (stellar rest-frame vacuum) separated by 46.80 days in late 2016 (`2016-11-14 22:14 UTC`, PFoV; `2016-12-31 17:26 UTC`, FFoV).

This repository archives the complete primary & derived data, reproduction code, publication-quality figures, and two-column scientific article for **four independent extra checks** not performed in the original claim:

1. **Same-transit neighbour control audit** (`349` Hit-1 neighbours, `286` Hit-2 neighbours; `89` and `53` on the same detector CCD row).
2. **Gaia DR4 BP/RP (XP) epoch spectrophotometry** (`69` extracted XP epochs, `66` valid RP spectra covering **both** exact hit transits 23–24 s prior to RVS, calibrated via the official Montegriffo et al. 2026 DR4 dispersion).
3. **Ground-based spectroscopic archives** (primary **RAVE DR6** FITS spectrum `20090924_2158m12_143`, plus systematic queries of **GALAH**, **APOGEE**, **SDSS-V BOSS**, **LAMOST**, and **DESI**).
4. **Within-star all-wavelength spike census** across all `42` Gaia DR4 RVS epochs × `937` interior wavelength bins (`39,085` epoch-bins), with explicit lag-1 pixel autocorrelation calibration.

---

## Key Figures

### Target RVS Reproduction & Spacecraft vs. Barycentric Frame Alignment
![Target RVS Events](figures/fig1_target_rvs_events.png)

### Check 1 — Same-Transit Neighbours (349 Hit-1 & 286 Hit-2 Neighbours)
![Same-Transit Neighbours](figures/fig3_same_transit_neighbours.png)

### Check 2 — Gaia DR4 RP Epoch Spectrophotometry
![XP RP Epoch Spectra](figures/fig4_xp_rp_epoch_spectra.png)

### Check 3 — Archival RAVE DR6 Spectrum (2009-09-24) vs. Gaia DR4 Mean & Simulated Hits
![RAVE DR6 Comparison](figures/fig5_rave_dr6_comparison.png)

### Check 4 — Exhaustive Within-Star Spike Census (All 42 RVS Epochs × All Wavelengths)
![Within-Star Spike Census](figures/fig2_within_star_census.png)

---

## Summary of Findings & Final Verdict

| Check | Primary Data Sample | Key Verified Finding | Evidential Impact |
| :--- | :--- | :--- | :--- |
| **1. Same-Transit Neighbours** | `349` Hit-1 (`89` same-row) & `286` Hit-2 (`53` same-row) stars from ESA CDN shards `B313_001_004/005` | `0/349` & `0/286` show `>=4σ` at `865.58 nm` (flat stacks). **However**, `97.2%` (`278/286`) of Hit-2 neighbours show severe noise inflation (`median 1.91×`, max `17.64×`, Venus stray light), and **`1.38%` (Hit 1) / `2.12%` (Hit 2)** of clean 3-CCD neighbours exhibit unflagged `>=5σ` spikes elsewhere in `846–870 nm`. | **Mixed (weakens Hit 2 & shows ~1–2% 3-CCD spike survival rate)** |
| **2. Gaia XP (RP) Epoch Spectra** | `69` XP epochs (`66` valid RP) from `XpEpochSpectrumGoldenSample_B313_001_003.parquet`, incl. **both exact hit transits** | Zero excess at `865.585 nm` (`u=37.48`, `12.40 nm/px`): `-0.57%` (`-0.56σ`) on Hit 1 and `-1.28%` (`-1.25σ`) on Hit 2. Expected narrow-line RP bump is only `+0.10–0.14%` (`~0.1–0.3σ`), and RP transits 23–24 s *before* RVS. | **Neutral / physically insensitive** |
| **3. Ground Archives** | RAVE DR6 FITS (`20090924_2158m12_143`, SNR=39); GALAH DR3; APOGEE DR17/DR19; BOSS DR19; LAMOST DR5–7; DESI EDR/DR1 | RAVE DR6 shows zero emission at `865.680 nm` rest vac (`3σ EW < 0.0047 nm`, 4.7–6.2× deeper than Gaia hits). `0` spectra in all other reachable archives (AAO Data Central timed out for GALAH DR4; GALAH/APOGEE do not cover 865.68 nm). | **Neutral for an intermittent signal** (excludes steady 2009 line only) |
| **4. Within-Star Spike Census** | All `42` RVS epochs × `937` interior bins (`39,085` epoch-bins) | Lag-1 correlation (`r=+0.226`) scales MF noise by `1.151×`. Hit 1 (`+5.02σ_cal`) and Hit 2 (`+4.83σ_cal`) are the **only two** peaks `>=4.5σ_cal` in 5 years, though Hit 2 also holds the dataset's worst 1-px negative dip (`-4.31σ` at `865.300 nm`). | **Modestly strengthens internal cleanliness** |

**Final Verdict:** The evidence for a real external signal **stays roughly the same—leaning slightly weaker on balance—and remains unproven (technosignature unsupported).** Public Gaia DR4 products cannot break the degeneracy between localized 1-CCD particle/stray-light artefacts surviving the 3-CCD combination and a genuine narrowband sky transient. Decisive settlement requires ESA DPAC CU6 inspection of the six unpublished single-CCD strips (`RVS1`, `RVS2`, `RVS3`) for transits `61549020668122675` and `64137114522928796`, or an independent repeat detection.

---

## Repository Structure

```text
.
├── paper/
│   ├── paper.pdf                          # Compiled two-column journal-formatted manuscript
│   ├── paper.tex                          # LaTeX source
│   └── references.bib                     # BibTeX references
├── figures/
│   ├── fig1_target_rvs_events.{pdf,png}   # Target Hit 1, Hit 2, 2019 control, frame shifts
│   ├── fig2_within_star_census.{pdf,png}  # 42-epoch x 937-bin heatmap, score histogram, peaks
│   ├── fig3_same_transit_neighbours.{pdf,png} # Focal-plane noise maps, SNR dist, stacked residuals
│   ├── fig4_xp_rp_epoch_spectra.{pdf,png} # Calibrated DR4 RP spectra & detrended residuals
│   └── fig5_rave_dr6_comparison.{pdf,png} # 2009 RAVE DR6 spectrum vs. Gaia DR4 & simulated hits
├── data/
│   ├── gaia_dr4_6840450861648293504.h5    # Bhumi Gaia DR4 single-source HDF5 (843 KB)
│   ├── target_xp_epoch.parquet            # All 69 ESA Gaia DR4 XP epoch spectra (146 KB)
│   ├── rave_20090924_2158m12_143.fits     # Primary RAVE DR6 FITS spectrum (20 KB)
│   ├── rp_dr4_dispersion.npz              # Official Gaia DR4 RP dispersion (Montegriffo+ 2026)
│   ├── check1_hit1_neighbours.csv         # 349 Hit-1 same-scan neighbour measurements
│   ├── check1_hit2_neighbours.csv         # 286 Hit-2 same-scan neighbour measurements
│   ├── check1_neighbours_coords.csv       # Gaia DR4 astrometry & G-mags for 578 stars
│   ├── check1_stacked_neighbours.csv      # Inverse-variance stacked neighbour spectra
│   ├── check4_pos_peaks.csv               # All positive spikes (>=3.5σ) across 42 epochs
│   └── check4_neg_dips.csv                # All negative dips (<=-3.5σ) across 42 epochs
└── scripts/
    ├── generate_figures.py                # Regenerates all 5 PDF + PNG figures from data/
    ├── check1_neighbours.py               # Reproduces Check 1 from ESA CDN RVS shards
    ├── check2_xp_epoch.py                 # Reproduces Check 2 from XP epoch spectra
    ├── check3_ground_archives.py          # Reproduces Check 3 (RAVE FITS + archive queries)
    └── check4_spike_census.py             # Reproduces Check 4 across all 42 RVS epochs
```

*(Note: The two raw ~287 MB ESA CDN RVS Parquet shards `RvsEpochSpectrumGoldenSample_B313_001_004.parquet` and `_005.parquet` exceed GitHub's 100 MB per-file limit and are fetched directly from `https://cdn.gea.esac.esa.int/Gaia/gdr4/Golden_sample/RvsEpochSpectrumGoldenSample/data/region=B313/sector_001/` by `scripts/check1_neighbours.py`; all derived neighbour tables and stacks are bundled in `data/`.)*

---

## Reproducing the Figures & Paper

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy scipy h5py astropy pandas pyarrow matplotlib requests

# Regenerate all 5 publication figures directly from bundled data/
python scripts/generate_figures.py

# Recompile the two-column journal PDF (requires TeX Live)
cd paper && pdflatex paper.tex && bibtex paper && pdflatex paper.tex && pdflatex paper.tex
```

## Author Contributions

- **Siam Siraji**: Conceptualization, four-check verification protocol and evidentiary framework, supervision of the multi-archive investigation, interpretation, and manuscript direction.
- **Neon**: Primary data acquisition across ESA Gaia DR4 CDN/TAP, Bhumi, RAVE DR6, NOIRLab Data Lab, SDSS, GAVO, and VizieR; statistical autocorrelation calibration and focal-plane neighbour projection pipelines; publication figures, LaTeX typesetting, and archival packaging.

## License

Code is released under the MIT License; manuscript text and figures are released under CC-BY-4.0. Primary astronomical data remain subject to their respective mission/survey acknowledgements (ESA Gaia DPAC, Flatiron Institute Bhumi, RAVE DR6, SDSS, NOIRLab, GAVO, VizieR).
