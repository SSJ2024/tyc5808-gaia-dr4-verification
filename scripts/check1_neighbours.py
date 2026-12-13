import pyarrow.parquet as pq
import numpy as np
import pandas as pd

FILES = [
    '/home/antigravity/gaia_check/RvsEpochSpectrumGoldenSample_B313_001_004.parquet',
    '/home/antigravity/gaia_check/RvsEpochSpectrumGoldenSample_B313_001_005.parquet',
]
TARGET_ID = 6840450861648293504
HIT1_TID = 61549020668122675
HIT2_TID = 64137114522928796
HIT1_T = 2509.927589
HIT2_T = 2556.727610

# Collect metadata from both shards
dfs_meta = []
for fpath in FILES:
    m = pq.read_table(fpath, columns=['source_id', 'transit_id', 'obs_time_rv', 'combined_ccds', 'deblended_ccds', 'is_contaminated']).to_pandas()
    m['file'] = fpath
    dfs_meta.append(m)
meta = pd.concat(dfs_meta, ignore_index=True)

dt1 = np.abs((meta['obs_time_rv'] - HIT1_T) * 86400.0)
dt2 = np.abs((meta['obs_time_rv'] - HIT2_T) * 86400.0)

for label, dt in [('Hit 1 (2016-11-14)', dt1), ('Hit 2 (2016-12-31)', dt2)]:
    for w in [30, 60, 180, 300]:
        sub = meta[(dt <= w) & (meta['source_id'] != TARGET_ID)]
        print(f"Combined B313_004+005 | {label} within +-{w}s: {len(sub)} transits ({sub['source_id'].nunique()} stars)")

# Load all epochs for stars within +-300s of Hit 1 or Hit 2
sel_ids = set(meta.loc[((dt1 <= 300) | (dt2 <= 300)), 'source_id'].unique()) | {TARGET_ID}
dfs_full = []
for fpath in FILES:
    sub_ids = list(sel_ids & set(meta.loc[meta['file'] == fpath, 'source_id'].unique()))
    if sub_ids:
        t = pq.read_table(fpath, filters=[('source_id', 'in', sub_ids)],
                          columns=['source_id', 'transit_id', 'obs_time_rv', 'combined_ccds', 'deblended_ccds', 'is_contaminated', 'flux', 'flux_error']).to_pandas()
        dfs_full.append(t)
df = pd.concat(dfs_full, ignore_index=True)
print(f"\nLoaded {len(df)} epoch spectra across {df['source_id'].nunique()} unique stars.")

SIGMA_LSF = 1.27
dx = np.arange(-5, 6)
kernel = np.exp(-0.5 * (dx / SIGMA_LSF) ** 2)
wl = 846.0 + 0.025 * np.arange(961)

def run_check(df, t0, label, win_s=300):
    sub_win = df[np.abs((df['obs_time_rv'] - t0) * 86400.0) <= win_s].copy()
    grouped = {sid: g for sid, g in df.groupby('source_id')}
    rows = []
    stack_res = []
    stack_err = []
    for _, row in sub_win.iterrows():
        sid = int(row['source_id'])
        tid = int(row['transit_id'])
        dt_s = float((row['obs_time_rv'] - t0) * 86400.0)
        g = grouped[sid]
        if len(g) < 5:
            continue
        fl_hit = np.asarray(row['flux'], dtype=np.float64)
        fe_hit = np.asarray(row['flux_error'], dtype=np.float64)
        others = g[g['transit_id'] != tid]
        fl_mat = np.vstack([np.asarray(x, dtype=np.float64) for x in others['flux']])
        fe_mat = np.vstack([np.asarray(x, dtype=np.float64) for x in others['flux_error']])
        ref = np.nanmedian(fl_mat, axis=0)
        res = fl_hit - ref
        z_sing = res / fe_hit
        
        med_err_hit = float(np.nanmedian(fe_hit[15:-15]))
        med_err_other = float(np.nanmedian(np.nanmedian(fe_mat[:, 15:-15], axis=1)))
        noise_ratio = med_err_hit / med_err_other if (med_err_other > 0 and np.isfinite(med_err_other)) else np.nan
        
        if sid != TARGET_ID and np.isfinite(med_err_hit) and med_err_hit < 0.25:
            stack_res.append(res)
            stack_err.append(fe_hit)
        
        # Matched filter across [15..945]
        mf_snr = np.full(961, np.nan)
        mf_amp = np.full(961, np.nan)
        for j in range(15, 946):
            y = res[j-5:j+6]
            e = fe_hit[j-5:j+6]
            ok = np.isfinite(y) & np.isfinite(e) & (e > 0)
            if ok.sum() < 7: continue
            flank = np.r_[res[j-15:j-5], res[j+6:j+16]]
            if np.isfinite(flank).sum() < 6: continue
            base = np.nanmedian(flank)
            w = 1.0 / (e[ok] ** 2)
            k_ok = kernel[ok]
            denom = np.sum(w * k_ok ** 2)
            if denom <= 0: continue
            amp = np.sum(w * k_ok * (y[ok] - base)) / denom
            mf_amp[j] = amp
            mf_snr[j] = amp * np.sqrt(denom)
            
        snr_win = float(np.nanmax(mf_snr[781:787])) if np.any(np.isfinite(mf_snr[781:787])) else np.nan
        best_j = 781 + int(np.nanargmax(mf_snr[781:787])) if np.any(np.isfinite(mf_snr[781:787])) else -1
        amp_win = float(mf_amp[best_j]) if best_j >= 0 else np.nan
        
        max_j = int(np.nanargmax(mf_snr)) if np.any(np.isfinite(mf_snr)) else -1
        max_snr_all = float(mf_snr[max_j]) if max_j >= 0 else np.nan
        max_wl_all = float(wl[max_j]) if max_j >= 0 else np.nan
        max_z_sing = float(np.nanmax(z_sing[15:-15])) if np.any(np.isfinite(z_sing[15:-15])) else np.nan
        min_z_sing = float(np.nanmin(z_sing[15:-15])) if np.any(np.isfinite(z_sing[15:-15])) else np.nan
        # FoV bit check: Gaia transit_id bit 16 (or check vs target)
        fov_bit16 = (tid >> 16) & 1
        
        rows.append({
            'source_id': sid, 'is_target': sid == TARGET_ID, 'transit_id': tid,
            'fov_bit16': fov_bit16, 'dt_sec': round(dt_s, 2), 'n_ep': len(g),
            'ccds': int(row['combined_ccds']), 'debl': int(row['deblended_ccds']),
            'contam': bool(row['is_contaminated']),
            'med_err_hit': round(med_err_hit, 4), 'med_err_other': round(med_err_other, 4),
            'noise_ratio': round(noise_ratio, 3),
            'snr_win': round(snr_win, 2) if np.isfinite(snr_win) else np.nan,
            'amp_win': round(amp_win, 4) if np.isfinite(amp_win) else np.nan,
            'max_snr_all': round(max_snr_all, 2) if np.isfinite(max_snr_all) else np.nan,
            'max_wl_all': round(max_wl_all, 3) if np.isfinite(max_wl_all) else np.nan,
            'max_z_sing': round(max_z_sing, 2) if np.isfinite(max_z_sing) else np.nan,
            'min_z_sing': round(min_z_sing, 2) if np.isfinite(min_z_sing) else np.nan,
        })
    rdf = pd.DataFrame(rows)
    nb = rdf[~rdf['is_target']]
    tgt = rdf[rdf['is_target']]
    print(f"\n================ {label} (B313_004+005, +-{win_s}s) ================")
    print(f"Total neighbours checked (n_ep >= 5): {len(nb)} (dt range: {nb['dt_sec'].min():.1f}s to {nb['dt_sec'].max():.1f}s)")
    print(f"  High-SNR neighbours (med_err_other < 0.15): {(nb['med_err_other'] < 0.15).sum()}")
    print(f"  Clean 3-CCD unblended neighbours: {((nb['ccds']==3) & (nb['debl']==0) & (~nb['contam'])).sum()}")
    print(f"  Within +-60s: {(nb['dt_sec'].abs() <= 60).sum()} | Within +-30s: {(nb['dt_sec'].abs() <= 30).sum()}")
    print(f"  Noise ratio: median={nb['noise_ratio'].median():.3f}, p90={nb['noise_ratio'].quantile(0.9):.3f}, max={nb['noise_ratio'].max():.3f}, >1.2x: {(nb['noise_ratio']>1.2).sum()}/{len(nb)} ({100*(nb['noise_ratio']>1.2).mean():.1f}%)")
    print(f"  At 865.525-865.650 nm (bins 781-786): median snr_win={nb['snr_win'].median():.2f}, max={nb['snr_win'].max():.2f}, >=3.5: {(nb['snr_win']>=3.5).sum()}, >=4.0: {(nb['snr_win']>=4.0).sum()}, >=5.0: {(nb['snr_win']>=5.0).sum()}")
    print(f"  Anywhere (846-870 nm): MF >=5.0: {(nb['max_snr_all']>=5.0).sum()}/{len(nb)}, max MF={nb['max_snr_all'].max():.2f}, max single-bin z={nb['max_z_sing'].max():.2f}, single-bin z>=5.0: {(nb['max_z_sing']>=5.0).sum()}/{len(nb)}")
    
    # Inverse-variance weighted stack of all bright/medium neighbours (med_err_hit < 0.25) at bins 778..789
    if len(stack_res) > 0:
        sr = np.vstack(stack_res)
        se = np.vstack(stack_err)
        w = np.where(np.isfinite(sr) & np.isfinite(se) & (se > 0), 1.0 / (se**2), 0.0)
        st_mean = np.sum(w * np.nan_to_num(sr), axis=0) / np.maximum(np.sum(w, axis=0), 1e-12)
        st_err = 1.0 / np.sqrt(np.maximum(np.sum(w, axis=0), 1e-12))
        st_z = st_mean / st_err
        print(f"  Inverse-variance stacked residual of {len(stack_res)} neighbours (med_err<0.25) at bins 781-786:")
        for b in range(781, 787):
            print(f"    bin {b} ({wl[b]:.3f} nm): mean_res={st_mean[b]:+.5f} +/- {st_err[b]:.5f} (z={st_z[b]:+.2f})")
            
    print("  Top 5 neighbours near 865.58 nm:")
    print(nb.sort_values('snr_win', ascending=False).head(5)[['source_id','dt_sec','ccds','debl','med_err_other','noise_ratio','snr_win','amp_win','max_snr_all','max_wl_all']].to_string(index=False))
    print("  Top 8 neighbours anywhere in band (by max_snr_all or max_z_sing):")
    print(nb.sort_values('max_snr_all', ascending=False).head(8)[['source_id','dt_sec','ccds','debl','med_err_other','noise_ratio','max_snr_all','max_wl_all','max_z_sing','snr_win']].to_string(index=False))
    return rdf

r1 = run_check(df, HIT1_T, "HIT 1 (2016-11-14 22:14 UTC)", 300)
r2 = run_check(df, HIT2_T, "HIT 2 (2016-12-31 17:26 UTC)", 300)
r1.to_csv('/home/antigravity/gaia_check/check1_both_hit1.csv', index=False)
r2.to_csv('/home/antigravity/gaia_check/check1_both_hit2.csv', index=False)
