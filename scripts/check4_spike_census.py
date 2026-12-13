import h5py
import numpy as np
import pandas as pd
from astropy.time import Time

H5_PATH = '/home/antigravity/gaia_check/gaia_dr4_6840450861648293504.h5'
C_KMS = 299792.458

with h5py.File(H5_PATH, 'r') as f:
    wl = f['spectra/rvs_epoch_wavelength/wavelength'][:]
    flux = f['spectra/rvs_epoch/flux'][:].astype(np.float64)
    ferr = f['spectra/rvs_epoch/flux_error'][:].astype(np.float64)
    tids = f['spectra/rvs_epoch/transit_id'][:]
    obs_t = f['spectra/rvs_epoch/obs_time_rv'][:]
    ccds = f['spectra/rvs_epoch/combined_ccds'][:]
    debl = f['spectra/rvs_epoch/deblended_ccds'][:]
    cont = f['spectra/rvs_epoch/is_contaminated'][:]
    idx_arr = f['spectra/rvs_epoch/index'][:]
    ccd_in_idx = f['spectra/rvs_epoch/combined_ccd_in_index'][:]
    rv_cat = float(f['gaia_source/radial_velocity'][0])

n_ep, n_wl = flux.shape
t_iso = Time(2455197.5 + obs_t, format='jd', scale='tcb').utc.iso

# Correct per-bin CCD count map: default is combined_ccds[i], exceptions in index[i] -> combined_ccd_in_index[i]
ccd_map = np.tile(ccds[:, None], (1, n_wl))
for i in range(n_ep):
    inds = np.array(idx_arr[i], dtype=int)
    cnts = np.array(ccd_in_idx[i], dtype=int)
    if len(inds) > 0:
        ccd_map[i, inds] = cnts

print("Verify per-bin CCDs at bins 780..787 for Hit 1 (ep 7):", ccd_map[7, 780:788])
print("Verify per-bin CCDs at bins 780..787 for Hit 2 (ep 9):", ccd_map[9, 780:788])

# Leave-one-out median reference
ref_all = np.zeros_like(flux)
for i in range(n_ep):
    ref_all[i] = np.nanmedian(np.delete(flux, i, axis=0), axis=0)
res = flux - ref_all
z_single = res / ferr

# Check single-bin z distribution and lag-1, lag-2, lag-3 autocorrelation of z_single
valid_z = z_single[:, 15:-15]
flat_z = valid_z[np.isfinite(valid_z)]
print(f"\nSingle-bin z stats (interior 931 bins x 42 epochs, N={len(flat_z)}):")
print(f"  mean={np.mean(flat_z):.4f}, std={np.std(flat_z):.4f}, MAD*1.4826={1.4826*np.median(np.abs(flat_z - np.median(flat_z))):.4f}")
for lag in [1, 2, 3, 4, 5]:
    a = valid_z[:, :-lag]
    b = valid_z[:, lag:]
    m = np.isfinite(a) & np.isfinite(b)
    r = np.corrcoef(a[m], b[m])[0, 1]
    print(f"  lag-{lag} autocorrelation of z_single: r = {r:.4f}")

# Recompute matched filter (sigma=1.27) AND compute empirical calibration factor
SIGMA_LSF = 1.27
dx = np.arange(-5, 6)
kernel = np.exp(-0.5 * (dx / SIGMA_LSF) ** 2)

mf_amp = np.full((n_ep, n_wl), np.nan)
mf_err = np.full((n_ep, n_wl), np.nan)
mf_snr = np.full((n_ep, n_wl), np.nan)

for i in range(n_ep):
    for j in range(12, n_wl - 12):
        flank_idx = np.r_[j-15:j-5, j+6:j+16]
        flank_idx = flank_idx[(flank_idx >= 0) & (flank_idx < n_wl)]
        flank_vals = res[i, flank_idx]
        if np.isfinite(flank_vals).sum() < 6:
            continue
        base = np.nanmedian(flank_vals)
        win = np.arange(j - 5, j + 6)
        y = res[i, win] - base
        e = ferr[i, win]
        ok = np.isfinite(y) & np.isfinite(e) & (e > 0)
        if ok.sum() < 7:
            continue
        w = 1.0 / (e[ok] ** 2)
        k_ok = kernel[ok]
        denom = np.sum(w * k_ok ** 2)
        amp = np.sum(w * k_ok * y[ok]) / denom
        err_a = np.sqrt(1.0 / denom)
        mf_amp[i, j] = amp
        mf_err[i, j] = err_a
        mf_snr[i, j] = amp / err_a

flat_mf = mf_snr[np.isfinite(mf_snr)]
mad_mf = 1.4826 * np.median(np.abs(flat_mf - np.median(flat_mf)))
std_mf = np.std(flat_mf)
print(f"\nMatched-filter SNR distribution (all 42 epochs x 937 bins, N={len(flat_mf)}):")
print(f"  mean={np.mean(flat_mf):.4f}, std={std_mf:.4f}, robust_sigma(MAD)={mad_mf:.4f}")

# Also compute per-epoch robust_sigma of mf_snr
ep_mad = np.array([1.4826 * np.nanmedian(np.abs(mf_snr[i] - np.nanmedian(mf_snr[i]))) for i in range(n_ep)])
print(f"  per-epoch robust_sigma range: {np.min(ep_mad):.3f} to {np.max(ep_mad):.3f}, median={np.median(ep_mad):.3f}")
print(f"  Hit 1 (ep 7) robust_sigma={ep_mad[7]:.3f}, Hit 2 (ep 9) robust_sigma={ep_mad[9]:.3f}")

# Calibrated matched-filter SNR = mf_snr / mad_mf (global empirical scale)
mf_snr_cal = mf_snr / mad_mf

# List all peaks with calibrated |SNR| >= 3.0 or nominal |SNR| >= 4.0, AND check narrow (sigma=0.8) and broad (sigma=2.0)
def extract_peaks(score_arr, amp_arr, thresh, sign=1, min_sep=6):
    out = []
    for i in range(n_ep):
        s = sign * score_arr[i]
        cand = np.where(np.isfinite(s) & (s >= thresh))[0]
        if len(cand) == 0:
            continue
        order = cand[np.argsort(s[cand])[::-1]]
        used = np.zeros(n_wl, dtype=bool)
        for j in order:
            if used[j]:
                continue
            used[max(0,j-min_sep):min(n_wl,j+min_sep+1)] = True
            # Local max raw residual in [j-2, j+2]
            loc = slice(max(0,j-2), min(n_wl,j+3))
            mres = float(np.nanmax(res[i, loc]) if sign > 0 else np.nanmin(res[i, loc]))
            mz = float(np.nanmax(z_single[i, loc]) if sign > 0 else np.nanmin(z_single[i, loc]))
            out.append({
                'ep': i, 'tid': int(tids[i]), 'utc': t_iso[i][:19],
                'ccds': int(ccds[i]), 'debl': int(debl[i]), 'bin_ccd': int(ccd_map[i,j]),
                'bin': int(j), 'wl_bary': round(wl[j], 3), 'wl_rest': round(wl[j]/(1+rv_cat/C_KMS), 4),
                'nom_snr': round(float(mf_snr[i,j]), 2),
                'cal_snr': round(float(mf_snr_cal[i,j]), 2),
                'mf_amp': round(float(amp_arr[i,j]), 4),
                'max_res': round(mres, 4), 'max_z': round(mz, 2)
            })
    df = pd.DataFrame(out)
    if len(df):
        df = df.sort_values('cal_snr', ascending=(sign < 0)).reset_index(drop=True)
    return df

df_p = extract_peaks(mf_snr_cal, mf_amp, thresh=3.0, sign=1)
df_n = extract_peaks(mf_snr_cal, mf_amp, thresh=3.0, sign=-1)
print(f"\n=== CALIBRATED POSITIVE PEAKS (cal_snr >= 3.0, where cal_snr = nom_snr / {mad_mf:.3f}) ===")
print(f"Total positive cal_snr >= 3.0: {len(df_p)}, >= 3.5: {(df_p.cal_snr>=3.5).sum()}, >= 4.0: {(df_p.cal_snr>=4.0).sum()}, >= 4.5: {(df_p.cal_snr>=4.5).sum()}")
print(df_p.to_string(index=False))

print(f"\n=== CALIBRATED NEGATIVE DIPS (cal_snr <= -3.0) ===")
print(f"Total negative cal_snr <= -3.0: {len(df_n)}, <= -3.5: {(df_n.cal_snr<=-3.5).sum()}, <= -4.0: {(df_n.cal_snr<=-4.0).sum()}")
print(df_n.to_string(index=False))

# Check also: in all 42 epochs, how many epochs have a positive peak >= +0.20 in raw flux residual (at any bin with >= 2 consecutive bins > +0.15)?
print("\n=== MULTI-BIN AMPLITUDE CHECK: >= 2 ADJACENT BINS WITH res >= +0.15 (15% CONTINUUM) ===")
amp_hits = []
for i in range(n_ep):
    high = (res[i] >= 0.15) & np.isfinite(res[i])
    # find runs of True with length >= 2
    j = 0
    while j < n_wl:
        if high[j]:
            k = j
            while k < n_wl and high[k]:
                k += 1
            if k - j >= 2:
                peak_j = j + int(np.nanargmax(res[i, j:k]))
                amp_hits.append({
                    'ep': i, 'tid': int(tids[i]), 'utc': t_iso[i][:19],
                    'ccds': int(ccds[i]), 'debl': int(debl[i]), 'bin_ccd': int(ccd_map[i, peak_j]),
                    'start_bin': j, 'width_bins': k-j, 'peak_bin': peak_j,
                    'wl_bary': round(wl[peak_j], 3), 'wl_rest': round(wl[peak_j]/(1+rv_cat/C_KMS), 4),
                    'peak_res': round(float(res[i, peak_j]), 4),
                    'peak_z': round(float(z_single[i, peak_j]), 2),
                    'nom_mf_snr': round(float(mf_snr[i, peak_j]), 2) if np.isfinite(mf_snr[i, peak_j]) else np.nan,
                    'cal_mf_snr': round(float(mf_snr_cal[i, peak_j]), 2) if np.isfinite(mf_snr_cal[i, peak_j]) else np.nan,
                })
            j = k
        else:
            j += 1
df_ah = pd.DataFrame(amp_hits).sort_values('peak_res', ascending=False)
print(f"Total runs with >=2 consecutive bins >= +0.15 continuum: {len(df_ah)}")
print(df_ah.to_string(index=False))

# Also check >= 3 consecutive bins >= +0.15 continuum
print(f"Runs with >=3 consecutive bins >= +0.15 continuum: {(df_ah['width_bins'] >= 3).sum()}")
print(df_ah[df_ah['width_bins'] >= 3].to_string(index=False))
