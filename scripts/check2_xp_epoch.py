import pandas as pd
import numpy as np
from astropy.time import Time

df = pd.read_parquet('/home/antigravity/gaia_check/target_xp_epoch.parquet')
hit1_tid = 61549020668122675
hit2_tid = 64137114522928796

def is_valid_arr(x):
    if x is None:
        return False
    a = np.asarray(x, dtype=float)
    return len(a) >= 40 and np.isfinite(a).sum() >= 40

valid_rp = df[df['rp_flux'].apply(is_valid_arr) & df['rp_pseudo_wavelength'].apply(is_valid_arr)].copy().reset_index(drop=True)
print(f"Valid RP epoch spectra: {len(valid_rp)} / {len(df)}")
print("Counts by (window_class, rp_gate, rp_ccd_info_flags, rp_ccd_proc_flags):")
print(valid_rp.groupby(['window_class', 'rp_gate', 'rp_ccd_info_flags', 'rp_ccd_proc_flags']).size())

# Inspect sample pseudo-wavelengths and flux profile to confirm orientation (red vs blue end)
row0 = valid_rp[valid_rp['transit_id'] == hit1_tid].iloc[0]
pw0 = np.asarray(row0['rp_pseudo_wavelength'], dtype=float)
fl0 = np.asarray(row0['rp_flux'], dtype=float)
fe0 = np.asarray(row0['rp_flux_error'], dtype=float)

# Build common pseudo-wavelength grid from 5 to 55 at 0.5-unit steps (or 1.0-unit steps)
grid = np.arange(4.0, 56.0, 1.0)
N = len(valid_rp)
G = len(grid)
fl_mat = np.full((N, G), np.nan)
fe_mat = np.full((N, G), np.nan)
fl_norm = np.full((N, G), np.nan)
fe_norm = np.full((N, G), np.nan)

for i, row in valid_rp.iterrows():
    pw = np.asarray(row['rp_pseudo_wavelength'], dtype=float)
    fl = np.asarray(row['rp_flux'], dtype=float)
    fe = np.asarray(row['rp_flux_error'], dtype=float)
    order = np.argsort(pw)
    pw, fl, fe = pw[order], fl[order], fe[order]
    ok = np.isfinite(pw) & np.isfinite(fl) & np.isfinite(fe) & (fe > 0)
    f_i = np.interp(grid, pw[ok], fl[ok], left=np.nan, right=np.nan)
    e_i = np.interp(grid, pw[ok], fe[ok], left=np.nan, right=np.nan)
    fl_mat[i] = f_i
    fe_mat[i] = e_i
    # Normalize each epoch by its sum over interior grid [10..48] to remove small throughput/AC-centering offsets
    scale = np.nanmean(f_i[(grid >= 12) & (grid <= 46)])
    fl_norm[i] = f_i / scale
    fe_norm[i] = e_i / scale

# Print median RP profile vs pseudo-wavelength so we can see the band shape & Ca II triplet location!
med_raw = np.nanmedian(fl_mat, axis=0)
med_norm = np.nanmedian(fl_norm, axis=0)
emp_sig_norm = 1.4826 * np.nanmedian(np.abs(fl_norm - med_norm), axis=0)

print("\n=== MEDIAN RP PROFILE (confirming pseudo-wavelength -> wavelength orientation) ===")
for g_i in range(0, G, 2):
    print(f"  pw={grid[g_i]:4.1f} | med_flux={med_raw[g_i]:8.1f} | med_norm={med_norm[g_i]:.4f} | emp_scatter={100*emp_sig_norm[g_i]/med_norm[g_i]:.2f}%")

# Analyze Hit 1 and Hit 2 against BOTH all valid RP epochs AND same-window_class / same-gate epochs
for label, tid in [('Hit 1 (2016-11-14)', hit1_tid), ('Hit 2 (2016-12-31)', hit2_tid)]:
    idx_list = np.where(valid_rp['transit_id'].values == tid)[0]
    if len(idx_list) == 0:
        print(f"\n{label}: NOT FOUND in valid_rp")
        continue
    k = idx_list[0]
    wc = valid_rp.loc[k, 'window_class']
    gt = valid_rp.loc[k, 'rp_gate']
    
    # Reference 1: all other valid epochs
    others_all = np.arange(N) != k
    # Reference 2: same window_class & rp_gate
    same_cfg = (valid_rp['window_class'].values == wc) & (valid_rp['rp_gate'].values == gt) & (np.arange(N) != k)
    
    print(f"\n================ {label} (tid={tid}, wc={wc}, gate={gt}, n_same_cfg={same_cfg.sum()}) ================")
    for ref_name, mask in [('ALL other valid RP epochs', others_all), (f'Same (wc={wc}, gate={gt}) RP epochs', same_cfg)]:
        if mask.sum() < 3:
            continue
        ref = np.nanmedian(fl_norm[mask], axis=0)
        emp_sig = 1.4826 * np.nanmedian(np.abs(fl_norm[mask] - ref), axis=0)
        diff = fl_norm[k] - ref
        frac = diff / ref
        z_err = diff / fe_norm[k]
        z_emp = diff / emp_sig
        
        # Focus on the RP active spectral region where flux > 20% of peak (pw roughly 15..50)
        active = (med_raw > 0.2 * np.nanmax(med_raw)) & np.isfinite(frac)
        print(f"\n--- Ref: {ref_name} (n={mask.sum()}) ---")
        print(f"  Active pw range: {grid[active][0]:.1f} to {grid[active][-1]:.1f}")
        print(f"  Active region frac residual: min={100*np.nanmin(frac[active]):+.2f}%, max={100*np.nanmax(frac[active]):+.2f}%, RMS={100*np.sqrt(np.nanmean(frac[active]**2)):.2f}%")
        imax_z = np.where(active)[0][np.nanargmax(np.abs(z_emp[active]))]
        print(f"  Max |z_emp| in active region: {z_emp[imax_z]:+.2f} at pw={grid[imax_z]:.1f} (frac={100*frac[imax_z]:+.2f}%, z_err={z_err[imax_z]:+.2f})")
        imax_p = np.where(active)[0][np.nanargmax(z_emp[active])]
        print(f"  Max +z_emp in active region:  {z_emp[imax_p]:+.2f} at pw={grid[imax_p]:.1f} (frac={100*frac[imax_p]:+.2f}%, z_err={z_err[imax_p]:+.2f})")
        if ref_name.startswith('ALL'):
            print("  Sample-by-sample in active region (pw=12..52):")
            for g_i in range(G):
                if 12 <= grid[g_i] <= 52 and np.isfinite(frac[g_i]):
                    print(f"    pw={grid[g_i]:4.1f} | fl={fl_mat[k,g_i]:8.1f} | frac={100*frac[g_i]:+6.2f}% | err={100*fe_norm[k,g_i]/ref[g_i]:5.2f}% | emp={100*emp_sig[g_i]/ref[g_i]:5.2f}% | z_err={z_err[g_i]:+5.2f} | z_emp={z_emp[g_i]:+5.2f}")
