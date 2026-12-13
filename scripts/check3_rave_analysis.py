from astropy.io import fits
import numpy as np
import h5py
from scipy.ndimage import gaussian_filter1d

RAVE_FITS = '/home/antigravity/gaia_check/rave_20090924_2158m12_143.fits'
H5_PATH = '/home/antigravity/gaia_check/gaia_dr4_6840450861648293504.h5'
C_KMS = 299792.458

with fits.open(RAVE_FITS) as hdul:
    hdul.info()
    for i, hdu in enumerate(hdul):
        print(f"\n--- HDU {i} HEADER ---")
        for k, v in hdu.header.items():
            if k and k not in ('COMMENT', 'HISTORY'):
                print(f"  {k} = {v}")
        if hdu.data is not None:
            print(f"  Data shape: {hdu.data.shape}, dtype: {hdu.data.dtype}")
    
    # Extract spectrum & error
    h0 = hdul[0].header
    h1 = hdul[1].header if len(hdul) > 1 else None
    data1 = hdul[1].data if len(hdul) > 1 else None
    data2 = hdul[2].data if len(hdul) > 2 else None

# Build wavelength array from HDU 1 header (or inspect)
if data1 is not None and h1 is not None and 'CRVAL1' in h1:
    crval = h1['CRVAL1']
    cdelt = h1.get('CDELT1', h1.get('CD1_1'))
    crpix = h1.get('CRPIX1', 1.0)
    n = len(data1)
    wl_rave = crval + (np.arange(n) + 1 - crpix) * cdelt
    flux_rave = np.asarray(data1, dtype=float)
    err_rave = np.asarray(data2, dtype=float) if data2 is not None else np.full(n, np.nan)
    print(f"\nRAVE wavelength: {wl_rave[0]:.3f} to {wl_rave[-1]:.3f}, step={cdelt:.5f}, N={n}")
    # Convert to nm if in Angstroms
    if wl_rave[0] > 2000:
        wl_rave_nm = wl_rave / 10.0
    else:
        wl_rave_nm = wl_rave

# Load Gaia DR4 rest-frame RVS mean spectrum (vacuum nm)
with h5py.File(H5_PATH, 'r') as f:
    g_wl = f['spectra/rvs_mean_wavelength/wavelength'][:]
    g_fl = f['spectra/rvs_mean/flux'][0].astype(float)
    g_fe = f['spectra/rvs_mean/flux_error'][0].astype(float)
    rv_gaia = float(f['gaia_source/radial_velocity'][0])

# Locate Ca II 8662/8664 line minimum in Gaia (vacuum rest) and RAVE to verify RAVE frame & air/vacuum!
# Ca II triplet:
# Air:    849.8023, 854.2091, 866.2141 nm
# Vacuum: 850.0358, 854.4438, 866.4520 nm (Ciddor 1996: n_air(865nm) = 1.0002747, shift = +0.2378 nm)
def air_to_vac_nm(wl_air_nm):
    # IAU standard Morton (2000) / Ciddor (1996)
    s2 = (1e3 / wl_air_nm) ** 2 # (1/um)^2
    n = 1.0 + 0.0000834254 + 0.02406147 / (130.0 - s2) + 0.00015998 / (38.9 - s2)
    return wl_air_nm * n

for name, lo, hi in [('Ca II #1', 849.3, 850.5), ('Ca II #2', 853.7, 855.0), ('Ca II #3', 865.7, 867.0)]:
    mg = (g_wl >= lo) & (g_wl <= hi)
    mr = (wl_rave_nm >= lo) & (wl_rave_nm <= hi)
    g_min_wl = g_wl[mg][np.nanargmin(g_fl[mg])]
    r_min_wl = wl_rave_nm[mr][np.nanargmin(flux_rave[mr])]
    print(f"{name}: Gaia mean min = {g_min_wl:.4f} nm (vac rest) | RAVE min = {r_min_wl:.4f} nm | RAVE->vac = {air_to_vac_nm(r_min_wl):.4f} nm | diff(Gaia - RAVE) = {g_min_wl - r_min_wl:+.4f} nm")

# Determine exact wavelength shift between RAVE and Gaia rest-frame vacuum via cross-correlation!
# RAVE DR6 SPARV spectra are rest-frame AIR wavelengths! Let's verify by comparing RAVE->vac vs Gaia rest vacuum!
wl_rave_vac_rest = air_to_vac_nm(wl_rave_nm)
# Cross-correlate around 848-868 nm to verify zero offset!
shifts = np.linspace(-0.20, 0.20, 801)
cc = []
mask_cc = (g_wl >= 848.0) & (g_wl <= 868.0) & np.isfinite(g_fl)
g_sub = g_fl[mask_cc] - np.mean(g_fl[mask_cc])
for sh in shifts:
    r_int = np.interp(g_wl[mask_cc], wl_rave_vac_rest + sh, flux_rave)
    r_sub = r_int - np.mean(r_int)
    cc.append(np.corrcoef(g_sub, r_sub)[0, 1])
best_sh = shifts[np.argmax(cc)]
print(f"\nCross-correlation (RAVE_air->vac + shift vs Gaia DR4 rest-frame vacuum):")
print(f"  Best shift = {best_sh:+.4f} nm ({best_sh/865.68*C_KMS:+.2f} km/s), max r = {max(cc):.5f}")

# Check RAVE spectrum around target rest-frame vacuum wavelength 865.680 nm (and also check if RAVE is NOT rest-frame!)
# Note: 865.680 nm vac rest = 865.442 nm air rest!
wl_rave_aligned = wl_rave_vac_rest + best_sh
target_rest_vac = 865.680 # nm (Hit 1 = 865.685, Hit 2 = 865.676, midpoint = 865.680 nm rest vacuum)
# Also check observed/barycentric just in case: 865.588 nm vac

# Smooth Gaia RVS mean (R~11500) slightly to RAVE resolution (R~7500) to compare cleanly!
# RVS FWHM ~ 0.075 nm (sigma ~ 0.032 nm), RAVE FWHM ~ 0.115 nm (sigma ~ 0.049 nm) -> kernel sigma ~ 0.037 nm = 1.48 RVS bins
g_smooth = gaussian_filter1d(np.nan_to_num(g_fl, nan=1.0), sigma=1.48)
g_on_rave = np.interp(wl_rave_aligned, g_wl, g_smooth)
res_rave = flux_rave - g_on_rave

# Measure continuum RMS in nearby clean window [862.5..865.3] and [867.5..869.5] nm vac rest
clean_c = ((wl_rave_aligned >= 862.5) & (wl_rave_aligned <= 865.3)) | ((wl_rave_aligned >= 867.5) & (wl_rave_aligned <= 869.5))
rms_res = float(np.std(res_rave[clean_c]))
med_err_rave = float(np.nanmedian(err_rave[clean_c]))
print(f"\nRAVE nearby clean region residual vs Gaia-smoothed mean: RMS = {rms_res:.4f} (median formal err = {med_err_rave:.4f})")

print("\n=== RAVE SPECTRUM PIXEL-BY-PIXEL AROUND 865.680 nm REST VACUUM (865.442 nm REST AIR) ===")
sel = (wl_rave_aligned >= 865.20) & (wl_rave_aligned <= 866.15)
for w_air, w_vac, fl, er, gm, rs in zip(wl_rave_nm[sel], wl_rave_aligned[sel], flux_rave[sel], err_rave[sel], g_on_rave[sel], res_rave[sel]):
    flag = " <--- TARGET 865.68 nm" if abs(w_vac - target_rest_vac) < 0.04 else ""
    print(f"  air={w_air:.4f} | vac_rest={w_vac:.4f} | rave_flux={fl:.4f} | err={er:.4f} | gaia_sm={gm:.4f} | res={rs:+.4f} ({rs/rms_res:+.2f} sig){flag}")

# Compute matched-filter amplitude & 3-sigma upper limit on an unresolved RAVE emission line (R~7500 -> sigma ~ 0.049 nm) at 865.680 nm vac rest!
sigma_rave_nm = (865.68 / 7500.0) / 2.3548  # 0.0490 nm
win = np.abs(wl_rave_aligned - target_rest_vac) <= 0.25
kern = np.exp(-0.5 * ((wl_rave_aligned[win] - target_rest_vac) / sigma_rave_nm) ** 2)
# Use empirical RMS per pixel (and also formal err)
y = res_rave[win]
amp_emp = np.sum(kern * y) / np.sum(kern ** 2)
err_emp = rms_res / np.sqrt(np.sum(kern ** 2))
ew_emp = amp_emp * np.sqrt(2 * np.pi) * sigma_rave_nm
ew_err = err_emp * np.sqrt(2 * np.pi) * sigma_rave_nm
print(f"\nMatched-filter line fit in RAVE at 865.680 nm rest vac (sigma_LSF={sigma_rave_nm:.4f} nm, R=7500):")
print(f"  Peak amplitude (at RAVE R=7500): {amp_emp:+.4f} +/- {err_emp:.4f} ({amp_emp/err_emp:+.2f} sigma)")
print(f"  Equivalent width (EW):           {ew_emp:+.5f} +/- {ew_err:.5f} nm (3-sigma upper limit: < {3*ew_err:.5f} nm)")
print(f"  Compare Gaia Hit 1 EW = 0.0206 nm (would appear as +{0.0206/(np.sqrt(2*np.pi)*sigma_rave_nm)*100:.1f}% peak in RAVE, {0.0206/ew_err:.1f} sigma!)")
print(f"  Compare Gaia Hit 2 EW = 0.0247 nm (would appear as +{0.0247/(np.sqrt(2*np.pi)*sigma_rave_nm)*100:.1f}% peak in RAVE, {0.0247/ew_err:.1f} sigma!)")
