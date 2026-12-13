#!/usr/bin/env python3
"""
Generate all 5 publication-quality figures (PDF + 300-DPI PNG) for:
  "Independent Multi-Archive and Within-Scan Verification of the Claimed
   865.68 nm Narrowband Transient in TYC 5808-328-1 (Gaia DR4 6840450861648293504)"
  by Siam Siraji & Neon (2026).

All plots are computed directly from the bundled primary & derived data in ../data/.
"""

import os
import h5py
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.time import Time
from scipy.optimize import curve_fit
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.stats import norm
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ---------- Paths ----------
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO, "data")
FIG_DIR = os.path.join(REPO, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

H5_PATH = os.path.join(DATA_DIR, "gaia_dr4_6840450861648293504.h5")
XP_PATH = os.path.join(DATA_DIR, "target_xp_epoch.parquet")
RAVE_PATH = os.path.join(DATA_DIR, "rave_20090924_2158m12_143.fits")
RP_DISP_PATH = os.path.join(DATA_DIR, "rp_dr4_dispersion.npz")
H1_NB_PATH = os.path.join(DATA_DIR, "check1_hit1_neighbours.csv")
H2_NB_PATH = os.path.join(DATA_DIR, "check1_hit2_neighbours.csv")
COORDS_PATH = os.path.join(DATA_DIR, "check1_neighbours_coords.csv")
STACK_PATH = os.path.join(DATA_DIR, "check1_stacked_neighbours.csv")

C_KMS = 299792.458
HIT1_TID = 61549020668122675
HIT2_TID = 64137114522928796
CTRL_TID = 122143384183005960  # 2019-11-15 identical-PA PFoV control

# ---------- Publication Style ----------
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.6,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 4.5,
    "ytick.major.size": 4.5,
    "xtick.minor.size": 2.3,
    "ytick.minor.size": 2.3,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito / Astronomy palette
NAVY = "#1B3B6F"
VERM = "#C83E2B"
TEAL = "#0E7C7B"
GOLD = "#D98C00"
SLATE = "#4A5568"
LIGHT_GRAY = "#CBD5E1"


def save_fig(fig, name):
    pdf_p = os.path.join(FIG_DIR, f"{name}.pdf")
    png_p = os.path.join(FIG_DIR, f"{name}.png")
    fig.savefig(pdf_p)
    fig.savefig(png_p, dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}")


def gauss_model(x, a, mu, sig, b):
    return b + a * np.exp(-0.5 * ((x - mu) / sig) ** 2)


# ==============================================================================
# Load Target HDF5 once
# ==============================================================================
with h5py.File(H5_PATH, "r") as f:
    wl = f["spectra/rvs_epoch_wavelength/wavelength"][:]
    flux = f["spectra/rvs_epoch/flux"][:].astype(np.float64)
    ferr = f["spectra/rvs_epoch/flux_error"][:].astype(np.float64)
    tids = f["spectra/rvs_epoch/transit_id"][:]
    obs_t = f["spectra/rvs_epoch/obs_time_rv"][:]
    ccds = f["spectra/rvs_epoch/combined_ccds"][:]
    debl = f["spectra/rvs_epoch/deblended_ccds"][:]
    rv_bary = f["timeseries/epoch_rv_single/rad_vel_bary_corr"][:]
    rv_cat = float(f["gaia_source/radial_velocity"][0])
    mean_wl = f["spectra/rvs_mean_wavelength/wavelength"][:]
    mean_fl = f["spectra/rvs_mean/flux"][0].astype(np.float64)

n_ep, n_wl = flux.shape
ref_all = np.zeros_like(flux)
for i in range(n_ep):
    ref_all[i] = np.nanmedian(np.delete(flux, i, axis=0), axis=0)
res_all = flux - ref_all

idx_h1 = int(np.where(tids == HIT1_TID)[0][0])
idx_h2 = int(np.where(tids == HIT2_TID)[0][0])
idx_ctrl = int(np.where(tids == CTRL_TID)[0][0])


# ==============================================================================
# FIGURE 1: Target RVS Hit 1, Hit 2, Flat Control, and Frame Alignment
# ==============================================================================
def make_fig1():
    fig = plt.figure(figsize=(11.0, 6.4))
    gs = GridSpec(2, 2, height_ratios=[1.15, 1.0], hspace=0.36, wspace=0.26)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    wmask = (wl >= 864.95) & (wl <= 866.25)
    x_fine = np.linspace(864.95, 866.25, 600)

    fit_params = {}
    for ax, idx, col, title in [
        (ax1, idx_h1, NAVY, "(a) Hit 1: 2016-11-14 22:14 UTC (PFoV, 3 CCDs)"),
        (ax2, idx_h2, VERM, "(b) Hit 2: 2016-12-31 17:26 UTC (FFoV, Venus ~30')"),
    ]:
        ax.plot(wl[wmask], ref_all[idx, wmask], color=SLATE, lw=1.2, ls="--",
                label="Leave-one-out 41-epoch median", zorder=2)
        ax.errorbar(wl[wmask], flux[idx, wmask], yerr=ferr[idx, wmask],
                    fmt="o", ms=3.4, lw=0.85, capsize=1.5, color=col,
                    ecolor=col, alpha=0.92, label="Epoch RVS spectrum", zorder=3)
        fwin = (wl >= 865.25) & (wl <= 865.95)
        popt, pcov = curve_fit(gauss_model, wl[fwin], res_all[idx, fwin],
                               p0=[0.3, 865.585, 0.031, 0.0],
                               sigma=ferr[idx, fwin], absolute_sigma=True)
        fit_params[idx] = (popt, np.sqrt(np.diag(pcov)))
        y_fit = np.interp(x_fine, wl[wmask], ref_all[idx, wmask]) + gauss_model(x_fine, *popt)
        ax.plot(x_fine, y_fit, color=GOLD, lw=1.8, zorder=4,
                label=f"Gaussian fit ($A={popt[0]:+.2f}$, $\\sigma={popt[2]/0.025:.2f}$ bins)")
        ax.axvline(popt[1], color=col, lw=0.8, ls=":", alpha=0.7)
        ax.set_title(title, pad=6, fontweight="bold", fontsize=9.5)
        ax.set_xlim(865.00, 866.20)
        ax.set_ylim(0.50, 1.56)
        ax.set_xlabel(r"Barycentric vacuum wavelength $\lambda_{\mathrm{bary}}$ (nm)")
        ax.set_ylabel("Normalized RVS flux")
        ax.grid(True, alpha=0.22, lw=0.5)
        ax.legend(loc="lower left", frameon=True, framealpha=0.94, edgecolor=LIGHT_GRAY, fontsize=7.6)
        if idx == idx_h2:
            ax.annotate("$-4.31\\sigma$ 1-px dip\n(865.300 nm)",
                        xy=(865.300, 0.675), xytext=(865.05, 1.38),
                        fontsize=7.6, color=VERM, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=VERM, alpha=0.92),
                        arrowprops=dict(arrowstyle="->", color=VERM, lw=0.9, connectionstyle="arc3,rad=0.12"))
        ax.text(0.97, 0.95,
                f"$\\lambda_{{\\mathrm{{bary}}}} = {popt[1]:.4f}$ nm\n"
                f"$\\lambda_{{\\mathrm{{rest}}}} = {popt[1]/(1+rv_cat/C_KMS):.4f}$ nm\n"
                f"EW $= {popt[0]*np.sqrt(2*np.pi)*popt[2]:.4f}$ nm",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.7,
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=LIGHT_GRAY, alpha=0.94))

    # Panel (c): Residuals overlay in Barycentric frame
    zmask = (wl >= 865.25) & (wl <= 865.95)
    ax3.axhline(0.0, color="black", lw=0.8, ls="-", alpha=0.5)
    ax3.errorbar(wl[zmask], res_all[idx_ctrl, zmask], yerr=ferr[idx_ctrl, zmask],
                 fmt="s", ms=3.0, lw=0.7, color="#8C96A5", alpha=0.65,
                 label="Control: 2019-11-15 (same PA, PFoV)")
    ax3.errorbar(wl[zmask] - 0.002, res_all[idx_h1, zmask], yerr=ferr[idx_h1, zmask],
                 fmt="o-", ms=3.7, lw=1.1, color=NAVY, label="Hit 1 residual (2016-11-14)")
    ax3.errorbar(wl[zmask] + 0.002, res_all[idx_h2, zmask], yerr=ferr[idx_h2, zmask],
                 fmt="^-", ms=4.1, lw=1.1, color=VERM, label="Hit 2 residual (2016-12-31)")
    p1, _ = fit_params[idx_h1]
    p2, _ = fit_params[idx_h2]
    ax3.axvspan(min(p1[1], p2[1]), max(p1[1], p2[1]), color=GOLD, alpha=0.25)
    ax3.set_title("(c) Barycentric-frame alignment ($\\Delta\\lambda_{\\mathrm{bary}} = -0.0077$ nm)",
                  pad=6, fontweight="bold", fontsize=9.5)
    ax3.set_xlim(865.30, 865.90)
    ax3.set_ylim(-0.22, 0.54)
    ax3.set_xlabel(r"Barycentric vacuum wavelength $\lambda_{\mathrm{bary}}$ (nm)")
    ax3.set_ylabel("Residual flux ($F - F_{\\mathrm{med}}$)")
    ax3.grid(True, alpha=0.22, lw=0.5)
    ax3.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor=LIGHT_GRAY, fontsize=7.6)

    # Panel (d): Spacecraft detector frame shift
    wl_sc1 = wl / (1.0 + rv_bary[idx_h1] / C_KMS)
    wl_sc2 = wl / (1.0 + rv_bary[idx_h2] / C_KMS)
    mu_sc1 = p1[1] / (1.0 + rv_bary[idx_h1] / C_KMS)
    mu_sc2 = p2[1] / (1.0 + rv_bary[idx_h2] / C_KMS)
    ax4.axhline(0.0, color="black", lw=0.8, ls="-", alpha=0.5)
    m1 = (wl_sc1 >= 865.35) & (wl_sc1 <= 865.98)
    m2 = (wl_sc2 >= 865.35) & (wl_sc2 <= 865.98)
    ax4.errorbar(wl_sc1[m1], res_all[idx_h1, m1], yerr=ferr[idx_h1, m1],
                 fmt="o-", ms=3.7, lw=1.1, color=NAVY,
                 label=f"Hit 1 ($v_{{\\mathrm{{bary}}}}={rv_bary[idx_h1]:.2f}$ km/s)")
    ax4.errorbar(wl_sc2[m2], res_all[idx_h2, m2], yerr=ferr[idx_h2, m2],
                 fmt="^-", ms=4.1, lw=1.1, color=VERM,
                 label=f"Hit 2 ($v_{{\\mathrm{{bary}}}}={rv_bary[idx_h2]:.2f}$ km/s)")
    ax4.axvline(mu_sc1, color=NAVY, lw=1.0, ls="--")
    ax4.axvline(mu_sc2, color=VERM, lw=1.0, ls="--")
    ax4.annotate("", xy=(mu_sc2, 0.43), xytext=(mu_sc1, 0.43),
                 arrowprops=dict(arrowstyle="<->", color="black", lw=1.15))
    ax4.annotate("$-0.0313$ nm\n($-1.25$ bins)",
                 xy=(0.5 * (mu_sc1 + mu_sc2), 0.435), xytext=(865.50, 0.44),
                 ha="center", va="center", fontsize=8.0, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=LIGHT_GRAY, alpha=0.94),
                 arrowprops=dict(arrowstyle="->", color="black", lw=0.9))
    ax4.set_title("(d) Spacecraft detector frame ($\\Delta v_{\\mathrm{bary}} = +8.14$ km/s)",
                  pad=6, fontweight="bold", fontsize=9.5)
    ax4.set_xlim(865.38, 865.96)
    ax4.set_ylim(-0.22, 0.54)
    ax4.set_xlabel(r"Spacecraft-frame wavelength $\lambda_{\mathrm{sc}}$ (nm)")
    ax4.set_ylabel("Residual flux ($F - F_{\\mathrm{med}}$)")
    ax4.grid(True, alpha=0.22, lw=0.5)
    ax4.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor=LIGHT_GRAY, fontsize=7.6)

    save_fig(fig, "fig1_target_rvs_events")


# ==============================================================================
# FIGURE 2: Within-Star Spike Census (Check 4)
# ==============================================================================
def make_fig2():
    dx = np.arange(-5, 6)
    kernel = np.exp(-0.5 * (dx / 1.27) ** 2)
    mf_snr = np.full((n_ep, n_wl), np.nan)
    for i in range(n_ep):
        for j in range(12, n_wl - 12):
            flank = np.r_[j - 15:j - 5, j + 6:j + 16]
            flank = flank[(flank >= 0) & (flank < n_wl)]
            fv = res_all[i, flank]
            if np.isfinite(fv).sum() < 6:
                continue
            base = np.nanmedian(fv)
            y = res_all[i, j - 5:j + 6] - base
            e = ferr[i, j - 5:j + 6]
            ok = np.isfinite(y) & np.isfinite(e) & (e > 0)
            if ok.sum() < 7:
                continue
            w = 1.0 / (e[ok] ** 2)
            k_ok = kernel[ok]
            denom = np.sum(w * k_ok ** 2)
            amp = np.sum(w * k_ok * y[ok]) / denom
            mf_snr[i, j] = amp * np.sqrt(denom)

    flat_mf = mf_snr[np.isfinite(mf_snr)]
    mad_mf = 1.4826 * np.median(np.abs(flat_mf - np.median(flat_mf)))
    cal_snr = mf_snr / mad_mf

    pos_df = pd.read_csv(os.path.join(DATA_DIR, "check4_pos_peaks.csv"))
    pos_df["cal_snr"] = pos_df["mf_snr"] / mad_mf

    fig = plt.figure(figsize=(10.6, 6.3))
    gs = GridSpec(2, 2, height_ratios=[1.15, 1.0], hspace=0.36, wspace=0.26)

    ax1 = fig.add_subplot(gs[0, :])
    im = ax1.imshow(cal_snr[:, 12:-12], aspect="auto", origin="lower",
                    extent=[wl[12], wl[-13], -0.5, n_ep - 0.5],
                    cmap="RdBu_r", vmin=-4.5, vmax=4.5, interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax1, pad=0.015, aspect=22)
    cbar.set_label(r"Calibrated MF SNR ($\mathrm{SNR}_{\mathrm{nom}} / 1.151$)")
    ax1.scatter([865.59, 865.58], [idx_h1, idx_h2], s=110, facecolors="none",
                edgecolors="black", linewidths=1.5, zorder=5)
    ax1.annotate("Hit 1 (2016-11-14, $+5.02\\sigma_{\\mathrm{cal}}$)",
                 xy=(865.59, idx_h1), xytext=(857.8, idx_h1 - 2.3),
                 fontsize=8.2, fontweight="bold", color="black",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=NAVY, alpha=0.94),
                 arrowprops=dict(arrowstyle="->", color="black", lw=1.0))
    ax1.annotate("Hit 2 (2016-12-31, $+4.83\\sigma_{\\mathrm{cal}}$)",
                 xy=(865.58, idx_h2), xytext=(857.2, idx_h2 + 6.8),
                 fontsize=8.2, fontweight="bold", color="black",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=VERM, alpha=0.94),
                 arrowprops=dict(arrowstyle="->", color="black", lw=1.0))
    ax1.set_title("(a) Full-band within-star spike census across all 42 Gaia DR4 RVS epochs (39,085 interior epoch-bins)",
                  pad=6, fontweight="bold")
    ax1.set_xlabel(r"Barycentric vacuum wavelength $\lambda_{\mathrm{bary}}$ (nm)")
    ax1.set_ylabel("Chronological RVS epoch index")
    ax1.set_yticks([0, 7, 9, 15, 25, 35, 41])

    # Panel (b): Empirical histogram
    ax2 = fig.add_subplot(gs[1, 0])
    bins = np.linspace(-5.8, 6.2, 85)
    ax2.hist(flat_mf, bins=bins, density=True, histtype="step", lw=1.2, ls="--",
             color=SLATE, alpha=0.8, label=f"Nominal MF SNR ($\\sigma_{{\\mathrm{{MAD}}}}={mad_mf:.3f}$)")
    ax2.hist(flat_mf / mad_mf, bins=bins, density=True, color=NAVY, alpha=0.35,
             edgecolor=NAVY, lw=0.7, label="Calibrated MF SNR (lag-1 corrected)")
    xx = np.linspace(-5.8, 6.2, 400)
    ax2.plot(xx, norm.pdf(xx, 0, 1), color="black", lw=1.3, label=r"Unit Gaussian $\mathcal{N}(0,1)$")
    ax2.axvline(5.02, color=NAVY, lw=1.1, ls=":")
    ax2.axvline(4.83, color=VERM, lw=1.1, ls=":")
    ax2.annotate("Hit 1 & Hit 2\n(only peaks $\\geq 4.5\\sigma_{\\mathrm{cal}}$)",
                 xy=(4.92, 8e-5), xytext=(1.9, 2.5e-3), fontsize=7.8,
                 arrowprops=dict(arrowstyle="->", color=VERM, lw=0.9),
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=LIGHT_GRAY, alpha=0.94))
    ax2.set_yscale("log")
    ax2.set_ylim(2e-5, 0.7)
    ax2.set_xlim(-5.6, 6.1)
    ax2.set_title("(b) Distribution of all 39,085 matched-filter scores", pad=6, fontweight="bold")
    ax2.set_xlabel("Matched-filter significance ($\\sigma$)")
    ax2.set_ylabel("Probability density")
    ax2.grid(True, alpha=0.22, lw=0.5)
    ax2.legend(loc="lower center", frameon=True, framealpha=0.94, edgecolor=LIGHT_GRAY, fontsize=7.5)

    # Panel (c): Scatter of all positive peaks >= 3.5 nom SNR
    ax3 = fig.add_subplot(gs[1, 1])
    c3_mask = (pos_df["ccds"] == 3) & (pos_df["debl"] == 0)
    other_c3 = pos_df[c3_mask & (~pos_df["ep_idx"].isin([idx_h1, idx_h2]))]
    other_lo = pos_df[~c3_mask]
    hits_df = pos_df[pos_df["ep_idx"].isin([idx_h1, idx_h2]) & (pos_df["bin"].between(780, 788))]

    ax3.scatter(other_c3["cal_snr"], other_c3["max_res"], s=36, color=TEAL,
                alpha=0.85, label="Other 3-CCD clean peaks ($N=11$)", zorder=3)
    ax3.scatter(other_lo["cal_snr"], other_lo["max_res"], s=38, marker="s", color=GOLD,
                alpha=0.85, label="2-CCD peaks ($N=3$)", zorder=3)
    ax3.scatter(hits_df["cal_snr"], hits_df["max_res"], s=100, marker="*", color=VERM,
                edgecolors="black", linewidths=0.7, label="Claimed 865.68 nm hits ($N=2$)", zorder=5)

    for _, r in hits_df.iterrows():
        if r["ep_idx"] == idx_h1:
            ax3.annotate("Hit 1 (865.59 nm)\n$+5.02\\sigma_{\\mathrm{cal}}$",
                         xy=(r["cal_snr"], r["max_res"]), xytext=(4.66, 0.14),
                         fontsize=7.8, fontweight="bold", color=NAVY,
                         bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=NAVY, alpha=0.92),
                         arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.9))
        else:
            ax3.annotate("Hit 2 (865.58 nm)\n$+4.83\\sigma_{\\mathrm{cal}}$",
                         xy=(r["cal_snr"], r["max_res"]), xytext=(4.60, 0.395),
                         fontsize=7.8, fontweight="bold", color=VERM,
                         bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=VERM, alpha=0.92),
                         arrowprops=dict(arrowstyle="->", color=VERM, lw=0.9))

    r3 = pos_df.iloc[2]
    ax3.annotate(f"Rank #3 ({r3['wl_bary']:.2f} nm,\n2017-07-02)",
                 xy=(r3["cal_snr"], r3["max_res"]), xytext=(3.78, 0.23),
                 fontsize=7.4, color=SLATE,
                 arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.75))

    ax3.axvline(4.5, color=SLATE, lw=0.8, ls="--", alpha=0.6)
    ax3.set_title("(c) All positive peaks ($\\mathrm{SNR}_{\\mathrm{nom}} \\geq 3.5$) in 42 epochs", pad=6, fontweight="bold")
    ax3.set_xlabel(r"Calibrated matched-filter SNR ($\sigma_{\mathrm{cal}}$)")
    ax3.set_ylabel("Peak single-bin residual ($\\Delta F$)")
    ax3.set_xlim(2.95, 5.50)
    ax3.set_ylim(0.05, 0.455)
    ax3.grid(True, alpha=0.22, lw=0.5)
    ax3.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor=LIGHT_GRAY, fontsize=7.4)

    save_fig(fig, "fig2_within_star_census")


# ==============================================================================
# FIGURE 3: Same-Transit Neighbours (Check 1)
# ==============================================================================
def make_fig3():
    r1 = pd.read_csv(H1_NB_PATH)
    r2 = pd.read_csv(H2_NB_PATH)
    coords = pd.read_csv(COORDS_PATH)
    st = pd.read_csv(STACK_PATH)

    t_ra, t_dec = 329.5533833, -13.9030262
    cosd = np.cos(np.deg2rad(t_dec))

    def add_al_ac(df, pa_deg):
        m = df[~df["is_target"]].merge(coords, on="source_id", how="left")
        dE = (m["ra"] - t_ra) * cosd * 60.0
        dN = (m["dec"] - t_dec) * 60.0
        pa = np.deg2rad(pa_deg)
        m["dAL"] = dE * np.sin(pa) + dN * np.cos(pa)
        m["dAC"] = -dE * np.cos(pa) + dN * np.sin(pa)
        return m

    nb1 = add_al_ac(r1, -65.029)
    nb2 = add_al_ac(r2, -32.424)

    fig = plt.figure(figsize=(11.0, 6.6))
    gs = GridSpec(2, 2, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.26)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    for ax, nb, title in [
        (ax1, nb1, "(a) Hit 1 scan: 349 neighbours (med $0.83\\times$, $2.9\\% > 1.2\\times$)"),
        (ax2, nb2, "(b) Hit 2 scan: 286 neighbours (med $1.91\\times$, $97.2\\% > 1.2\\times$)"),
    ]:
        ax.axhspan(-3.0, 3.0, color=LIGHT_GRAY, alpha=0.38, label="Same CCD row ($|\\Delta\\mathrm{AC}| \\leq 3'$)")
        sc = ax.scatter(nb["dAL"], nb["dAC"], c=np.clip(nb["noise_ratio"], 0.5, 4.0),
                        cmap="inferno_r", vmin=0.5, vmax=4.0, s=18, alpha=0.86, edgecolors="none")
        ax.scatter([0], [0], marker="*", s=165, color="#00D4FF", edgecolors="black",
                   linewidths=0.9, zorder=6, label="TYC 5808-328-1")
        ax.set_title(title, pad=6, fontweight="bold", fontsize=9.2)
        ax.set_xlabel("Along-scan offset $\\Delta\\mathrm{AL}$ (arcmin $\\approx$ s)")
        ax.set_ylabel("Across-scan offset $\\Delta\\mathrm{AC}$ (arcmin)")
        ax.set_xlim(-125, 110)
        ax.set_ylim(-25, 15)
        ax.grid(True, alpha=0.22, lw=0.5)
        ax.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor=LIGHT_GRAY, fontsize=7.5)
        cb = fig.colorbar(sc, ax=ax, pad=0.015, aspect=20)
        cb.set_label(r"Noise ratio ($\sigma_{\mathrm{hit}} / \sigma_{\mathrm{med}}$)")

    # Panel (c): Neighbour SNR at 865.58 nm
    ax3 = fig.add_subplot(gs[1, 0])
    bins = np.linspace(-1.5, 6.3, 40)
    ax3.hist(nb1["snr_win"].dropna(), bins=bins, histtype="stepfilled", color=NAVY, alpha=0.35,
             edgecolor=NAVY, lw=1.1, label="Hit 1 neighbours ($N=349$, max $3.81\\sigma$)")
    ax3.hist(nb2["snr_win"].dropna(), bins=bins, histtype="step", color=VERM, lw=1.5,
             label="Hit 2 neighbours ($N=286$, max $3.21\\sigma$)")
    ax3.axvline(5.78, color=NAVY, lw=1.5, ls="--")
    ax3.axvline(5.56, color=VERM, lw=1.5, ls="--")
    ax3.annotate("Target Hit 1\n($5.78\\sigma$)", xy=(5.78, 30), xytext=(4.25, 32),
                 fontsize=7.8, fontweight="bold", color=NAVY,
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=NAVY, alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.9))
    ax3.annotate("Target Hit 2\n($5.56\\sigma$)", xy=(5.56, 18), xytext=(4.05, 20),
                 fontsize=7.8, fontweight="bold", color=VERM,
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=VERM, alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color=VERM, lw=0.9))
    ax3.set_title("(c) Neighbour MF SNR at 865.525–865.650 nm (bins 781–786)", pad=6, fontweight="bold", fontsize=9.2)
    ax3.set_xlabel("Max matched-filter SNR in target wavelength window ($\\sigma$)")
    ax3.set_ylabel("Number of neighbour stars")
    ax3.set_xlim(-1.2, 6.3)
    ax3.set_ylim(0, 42)
    ax3.grid(True, alpha=0.22, lw=0.5)
    ax3.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor=LIGHT_GRAY, fontsize=7.5)

    # Panel (d): Inverse-variance stacked neighbour spectra
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axhline(0.0, color="black", lw=0.8, alpha=0.5)
    ax4.errorbar(st["wl_bary_nm"], st["hit1_mean_res"], yerr=st["hit1_err_res"],
                 fmt="o-", ms=3.0, lw=1.0, color=NAVY,
                 label=f"Hit 1 neighbour stack ($N={int(st['hit1_n'].iloc[0])}$, bright/med)")
    ax4.errorbar(st["wl_bary_nm"], st["hit2_mean_res"] - 0.04, yerr=st["hit2_err_res"],
                 fmt="s-", ms=3.0, lw=1.0, color=VERM,
                 label=f"Hit 2 neighbour stack ($N={int(st['hit2_n'].iloc[0])}$, offset $-0.04$)")
    ax4.axhline(-0.04, color=VERM, lw=0.7, ls=":", alpha=0.6)
    ax4.axvspan(865.525, 865.650, color=GOLD, alpha=0.22, label="Target spike window (bins 781–786)")
    ax4.set_title("(d) Stacked neighbour RVS residuals near 865.58 nm", pad=6, fontweight="bold", fontsize=9.2)
    ax4.set_xlabel(r"Barycentric vacuum wavelength $\lambda_{\mathrm{bary}}$ (nm)")
    ax4.set_ylabel("Stacked residual flux")
    ax4.set_xlim(865.05, 866.15)
    ax4.set_ylim(-0.088, 0.048)
    ax4.grid(True, alpha=0.22, lw=0.5)
    ax4.legend(loc="lower left", frameon=True, framealpha=0.94, edgecolor=LIGHT_GRAY, fontsize=7.4)
    ax4.text(0.98, 0.95,
             "Whole-band (846–870 nm) $\\geq 5\\sigma$ spikes\nin clean 3-CCD neighbours:\n"
             "Hit 1: 4/290 (1.38%) | Hit 2: 5/236 (2.12%)",
             transform=ax4.transAxes, ha="right", va="top", fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=LIGHT_GRAY, alpha=0.94))

    save_fig(fig, "fig3_same_transit_neighbours")


# ==============================================================================
# FIGURE 4: Gaia DR4 XP (RP) Epoch Spectra (Check 2)
# ==============================================================================
def make_fig4():
    d = np.load(RP_DISP_PATH, allow_pickle=True)["data"]
    wl_to_pw = interp1d(d[0], d[1], kind="cubic")
    pw_to_wl = interp1d(d[1], d[0], kind="cubic")
    pw_865 = float(wl_to_pw(865.585))

    df = pd.read_parquet(XP_PATH)
    def ok_arr(x):
        if x is None: return False
        a = np.asarray(x, dtype=float)
        return len(a) >= 40 and np.isfinite(a).sum() >= 40

    vrp = df[df["rp_flux"].apply(ok_arr)].copy().reset_index(drop=True)
    grid_pw = np.arange(12.0, 50.0, 0.5)
    grid_wl = pw_to_wl(grid_pw)

    N, G = len(vrp), len(grid_pw)
    fl_raw = np.full((N, G), np.nan)
    for i, r in vrp.iterrows():
        pw = np.asarray(r["rp_pseudo_wavelength"], dtype=float)
        fl = np.asarray(r["rp_flux"], dtype=float)
        o = np.argsort(pw)
        pw, fl = pw[o], fl[o]
        m = np.isfinite(pw) & np.isfinite(fl)
        fl_raw[i] = np.interp(grid_pw, pw[m], fl[m], left=np.nan, right=np.nan)

    offsets = np.arange(-16, 14, 1.0)
    g2_pw = pw_865 + offsets
    g2_wl = pw_to_wl(g2_pw)
    G2 = len(g2_pw)
    fl2 = np.full((N, G2), np.nan)
    for i, r in vrp.iterrows():
        pw = np.asarray(r["rp_pseudo_wavelength"], dtype=float)
        fl = np.asarray(r["rp_flux"], dtype=float)
        o = np.argsort(pw)
        pw, fl = pw[o], fl[o]
        m = np.isfinite(pw) & np.isfinite(fl)
        fi = np.interp(g2_pw, pw[m], fl[m], left=np.nan, right=np.nan)
        fl2[i] = fi / np.nanmean(fi)

    detr = np.full((N, G2), np.nan)
    for i in range(N):
        ref = np.nanmedian(np.delete(fl2, i, axis=0), axis=0)
        frac = (fl2[i] - ref) / ref
        for j in range(6, G2 - 6):
            fi = np.r_[j - 6:j - 2, j + 3:j + 7]
            p = np.polyfit(offsets[fi] - offsets[j], frac[fi], 1)
            detr[i, j] = frac[j] - p[1]

    valid_cols = np.any(np.isfinite(detr), axis=0)
    emp_sig = np.full(G2, np.nan)
    emp_sig[valid_cols] = 1.4826 * np.nanmedian(
        np.abs(detr[:, valid_cols] - np.nanmedian(detr[:, valid_cols], axis=0)), axis=0
    )

    k1 = int(np.where(vrp["transit_id"].values == HIT1_TID)[0][0])
    k2 = int(np.where(vrp["transit_id"].values == HIT2_TID)[0][0])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.0, 6.2), gridspec_kw={"height_ratios": [1.0, 1.15], "hspace": 0.35})

    med_raw = np.nanmedian(fl_raw, axis=0)
    p16 = np.nanpercentile(fl_raw, 16, axis=0)
    p84 = np.nanpercentile(fl_raw, 84, axis=0)
    ax1.fill_between(grid_wl, p16, p84, color=NAVY, alpha=0.18, label="16th–84th percentile across 66 RP epochs")
    ax1.plot(grid_wl, med_raw, color=NAVY, lw=1.5, label="Median Gaia DR4 RP epoch spectrum")
    ax1.plot(grid_wl, fl_raw[k1], color=TEAL, lw=1.0, ls="--", label="Hit 1 RP (2016-11-14 22:13:52, 24 s pre-RVS)")
    ax1.plot(grid_wl, fl_raw[k2], color=VERM, lw=1.0, ls=":", label="Hit 2 RP (2016-12-31 17:25:54, 23 s pre-RVS)")
    ax1.axvspan(846.0, 870.0, color=GOLD, alpha=0.24, label="Gaia RVS bandpass (846–870 nm)")
    ax1.axvline(865.585, color="black", lw=1.0, ls="--")
    ax1.annotate("865.585 nm\n($u=37.48$, 12.40 nm/px)",
                 xy=(865.585, 15450), xytext=(896.0, 18800),
                 fontsize=8.0, ha="left", va="top",
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=LIGHT_GRAY, alpha=0.94),
                 arrowprops=dict(arrowstyle="->", color="black", lw=0.9))
    ax1.set_title("(a) Gaia DR4 RP epoch spectra calibrated via Montegriffo et al. (2026) dispersion",
                  pad=6, fontweight="bold")
    ax1.set_xlabel("Physical wavelength $\\lambda$ (nm)")
    ax1.set_ylabel("RP flux ($e^-\\,\\mathrm{s}^{-1}$)")
    ax1.set_xlim(625, 1020)
    ax1.set_ylim(0, 21000)
    ax1.grid(True, alpha=0.22, lw=0.5)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94, edgecolor=LIGHT_GRAY, fontsize=7.8)

    valid_m = np.isfinite(emp_sig) & (g2_wl >= 750) & (g2_wl <= 955)
    ax2.fill_between(g2_wl[valid_m], -300 * emp_sig[valid_m], 300 * emp_sig[valid_m],
                     color=LIGHT_GRAY, alpha=0.45, label="Empirical $\\pm 3\\sigma$ epoch scatter")
    ax2.fill_between(g2_wl[valid_m], -100 * emp_sig[valid_m], 100 * emp_sig[valid_m],
                     color=SLATE, alpha=0.25, label="Empirical $\\pm 1\\sigma$ epoch scatter")
    ax2.axhline(0.0, color="black", lw=0.8, alpha=0.6)
    ax2.plot(g2_wl[valid_m], 100 * detr[k1, valid_m], "o-", ms=4.0, lw=1.25, color=NAVY,
             label="Hit 1 detrended RP residual ($-0.57\\%$ at 865.6 nm)")
    ax2.plot(g2_wl[valid_m], 100 * detr[k2, valid_m], "^-", ms=4.2, lw=1.25, color=VERM,
             label="Hit 2 detrended RP residual ($-1.28\\%$ at 865.6 nm)")
    exp_bump = 0.14 * np.exp(-0.5 * ((g2_wl[valid_m] - 865.585) / 9.0) ** 2)
    ax2.plot(g2_wl[valid_m], exp_bump, color=GOLD, lw=2.0, ls="-",
             label="Expected RP bump from RVS Hit 2 ($+0.14\\%$, $\\sim 0.14\\sigma$)")
    ax2.axvline(865.585, color="black", lw=0.9, ls="--")
    ax2.set_title("(b) Local-detrended RP epoch residuals vs. expected narrowband dilution",
                  pad=6, fontweight="bold")
    ax2.set_xlabel("Physical wavelength $\\lambda$ (nm)")
    ax2.set_ylabel("Detrended RP flux residual (%)")
    ax2.set_xlim(750, 955)
    ax2.set_ylim(-3.8, 3.8)
    ax2.grid(True, alpha=0.22, lw=0.5)
    ax2.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.94, edgecolor=LIGHT_GRAY, fontsize=7.4)

    save_fig(fig, "fig4_xp_rp_epoch_spectra")


# ==============================================================================
# FIGURE 5: RAVE DR6 Ground Spectrum vs. Gaia DR4 Mean & Simulated Hits (Check 3)
# ==============================================================================
def air_to_vac_nm(wl_air_nm):
    s2 = (1e3 / wl_air_nm) ** 2
    n = 1.0 + 0.0000834254 + 0.02406147 / (130.0 - s2) + 0.00015998 / (38.9 - s2)
    return wl_air_nm * n


def make_fig5():
    with fits.open(RAVE_PATH) as hdul:
        h1 = hdul[1].header
        fl_rave = np.asarray(hdul[1].data, dtype=float)
        er_rave = np.asarray(hdul[2].data, dtype=float)
        wl_air_nm = (h1["CRVAL1"] + (np.arange(len(fl_rave)) + 1 - h1.get("CRPIX1", 1.0)) * h1["CDELT1"]) / 10.0

    wl_rave_vac = air_to_vac_nm(wl_air_nm) - 0.0060
    g_smooth = gaussian_filter1d(np.nan_to_num(mean_fl, nan=1.0), sigma=1.48)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.2, 6.4), gridspec_kw={"height_ratios": [1.0, 1.2], "hspace": 0.35})

    mr = (wl_rave_vac >= 847.0) & (wl_rave_vac <= 869.5)
    mg = (mean_wl >= 847.0) & (mean_wl <= 869.5)
    ax1.plot(mean_wl[mg], g_smooth[mg], color=NAVY, lw=1.2, label="Gaia DR4 mean RVS (smoothed to $R=7,500$)")
    ax1.plot(wl_rave_vac[mr], fl_rave[mr], color=VERM, lw=0.95, alpha=0.88,
             label="RAVE DR6 2009-09-24 (obs. 20090924_2158m12_143, SNR$=39$, $r=0.972$)")
    ax1.axvspan(865.2, 866.2, color=GOLD, alpha=0.25, label="Zoom window around 865.68 nm")
    ax1.axvline(865.680, color="black", lw=0.9, ls="--")
    ax1.set_title("(a) RAVE DR6 (2009-09-24, air$\\to$vacuum) vs. Gaia DR4 rest-frame RVS mean spectrum",
                  pad=6, fontweight="bold")
    ax1.set_xlabel(r"Stellar rest-frame vacuum wavelength $\lambda_{\mathrm{rest}}$ (nm)")
    ax1.set_ylabel("Normalized flux")
    ax1.set_xlim(847.0, 869.5)
    ax1.set_ylim(0.32, 1.15)
    ax1.grid(True, alpha=0.22, lw=0.5)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94, edgecolor=LIGHT_GRAY, fontsize=7.8)

    zm = (wl_rave_vac >= 865.10) & (wl_rave_vac <= 866.20)
    x_f = np.linspace(865.10, 866.20, 400)
    g_f = np.interp(x_f, mean_wl, g_smooth)
    sig_rave = (865.68 / 7500.0) / 2.3548  # 0.0490 nm
    sim_h1 = g_f + (0.0221 / (np.sqrt(2 * np.pi) * sig_rave)) * np.exp(-0.5 * ((x_f - 865.685) / sig_rave) ** 2)
    sim_h2 = g_f + (0.0293 / (np.sqrt(2 * np.pi) * sig_rave)) * np.exp(-0.5 * ((x_f - 865.677) / sig_rave) ** 2)

    ax2.plot(x_f, sim_h2, color=GOLD, lw=1.7, ls="--",
             label="Simulated Gaia Hit 2 in RAVE (EW$=0.0293$ nm $\\Rightarrow +23.9\\%$, $18.6\\sigma$)")
    ax2.plot(x_f, sim_h1, color=TEAL, lw=1.7, ls="-.",
             label="Simulated Gaia Hit 1 in RAVE (EW$=0.0221$ nm $\\Rightarrow +18.0\\%$, $14.0\\sigma$)")
    ax2.plot(x_f, g_f, color=NAVY, lw=1.2, alpha=0.85, label="Gaia DR4 mean RVS continuum ($R=7,500$)")
    ax2.errorbar(wl_rave_vac[zm], fl_rave[zm], yerr=er_rave[zm],
                 fmt="o-", ms=4.0, lw=1.1, capsize=1.8, color=VERM,
                 label="RAVE DR6 observed spectrum (2009-09-24)")
    ax2.axvline(865.680, color="black", lw=0.9, ls=":")
    ax2.text(865.125, 1.385,
             "RAVE 3$\\sigma$ emission limit: EW $< 0.0047$ nm\n"
             "(4.7–6.2$\\times$ deeper than Gaia hits;\n"
             "rules out steady emission, not intermittent bursts)",
             fontsize=7.8, va="top",
             bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=LIGHT_GRAY, alpha=0.94))
    ax2.set_title("(b) Zoom at 865.680 nm rest vacuum (865.442 nm rest air): null 2009 detection",
                  pad=6, fontweight="bold")
    ax2.set_xlabel(r"Stellar rest-frame vacuum wavelength $\lambda_{\mathrm{rest}}$ (nm)")
    ax2.set_ylabel("Normalized flux")
    ax2.set_xlim(865.10, 866.20)
    ax2.set_ylim(0.84, 1.42)
    ax2.grid(True, alpha=0.22, lw=0.5)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor=LIGHT_GRAY, fontsize=7.3)

    save_fig(fig, "fig5_rave_dr6_comparison")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("All 5 publication figures regenerated cleanly!")
