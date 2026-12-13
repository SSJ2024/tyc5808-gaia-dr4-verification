import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

RA = 329.5533833
DEC = -13.9030262
GID = 6840450861648293504

DL = "https://datalab.noirlab.edu/tap/sync"

tasks = [
    ("DataLab_schemas", "GET", DL, {'REQUEST':'doQuery','LANG':'ADQL','FORMAT':'csv','QUERY':"SELECT schema_name FROM tap_schema.schemas WHERE schema_name LIKE '%desi%' OR schema_name LIKE '%galah%' OR schema_name LIKE '%sdss%' OR schema_name LIKE '%lamost%'"}),
    ("DataLab_DESI_DR1_cone", "GET", DL, {'REQUEST':'doQuery','LANG':'ADQL','FORMAT':'csv','QUERY':f"SELECT TOP 10 targetid, mean_fiber_ra, mean_fiber_dec, spectype, z, survey FROM desi_dr1.zpix WHERE mean_fiber_ra BETWEEN {RA-0.01} AND {RA+0.01} AND mean_fiber_dec BETWEEN {DEC-0.01} AND {DEC+0.01}"}),
    ("DataLab_DESI_EDR_cone", "GET", DL, {'REQUEST':'doQuery','LANG':'ADQL','FORMAT':'csv','QUERY':f"SELECT TOP 10 targetid, mean_fiber_ra, mean_fiber_dec, spectype, z, survey FROM desi_edr.zpix WHERE mean_fiber_ra BETWEEN {RA-0.01} AND {RA+0.01} AND mean_fiber_dec BETWEEN {DEC-0.01} AND {DEC+0.01}"}),
    ("DataLab_DESI_DR1_footprint", "GET", DL, {'REQUEST':'doQuery','LANG':'ADQL','FORMAT':'csv','QUERY':f"SELECT COUNT(*) AS n_1deg FROM desi_dr1.zpix WHERE mean_fiber_ra BETWEEN {RA-1.0} AND {RA+1.0} AND mean_fiber_dec BETWEEN {DEC-1.0} AND {DEC+1.0}"}),
    ("DataLab_GALAH_DR3_cone", "GET", DL, {'REQUEST':'doQuery','LANG':'ADQL','FORMAT':'csv','QUERY':f"SELECT TOP 10 sobject_id, star_id, raj2000, dej2000, rv_galah FROM galah_dr3.main_star WHERE raj2000 BETWEEN {RA-0.02} AND {RA+0.02} AND dej2000 BETWEEN {DEC-0.02} AND {DEC+0.02}"}),
    ("DataLab_GALAH_DR3_footprint", "GET", DL, {'REQUEST':'doQuery','LANG':'ADQL','FORMAT':'csv','QUERY':f"SELECT COUNT(*) AS n_1deg FROM galah_dr3.main_star WHERE raj2000 BETWEEN {RA-1.0} AND {RA+1.0} AND dej2000 BETWEEN {DEC-1.0} AND {DEC+1.0}"}),
    ("DataLab_APOGEE_DR17_cone", "GET", DL, {'REQUEST':'doQuery','LANG':'ADQL','FORMAT':'csv','QUERY':f"SELECT TOP 10 apstar_id, apogee_id, ra, dec, snr FROM sdss_dr17.apogee_star WHERE ra BETWEEN {RA-0.02} AND {RA+0.02} AND dec BETWEEN {DEC-0.02} AND {DEC+0.02}"}),
    ("SDSS_DR19_tables", "GET", "https://skyserver.sdss.org/dr19/SkyServerWS/SearchTools/SqlSearch", {'cmd': "SELECT TOP 40 name FROM sys.tables WHERE name LIKE '%apogee%' OR name LIKE '%astra%' OR name LIKE '%mwm%' OR name LIKE '%allstar%'", 'format': 'csv'}),
    ("SDSS_DR18_tables", "GET", "https://skyserver.sdss.org/dr18/SkyServerWS/SearchTools/SqlSearch", {'cmd': "SELECT TOP 40 name FROM sys.tables WHERE name LIKE '%apogee%' OR name LIKE '%astra%' OR name LIKE '%mwm%' OR name LIKE '%allstar%'", 'format': 'csv'}),
    ("VizierCfA_LAMOST_DR7_LRS", "GET", "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv", {'-source': 'V/156/dr7lrs', '-c': f"{RA} {DEC}", '-c.rs': '30', '-out.max': '5'}),
    ("VizierCfA_LAMOST_DR7_MRS", "GET", "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv", {'-source': 'V/156/dr7mrs', '-c': f"{RA} {DEC}", '-c.rs': '30', '-out.max': '5'}),
    ("VizierCfA_GALAH_DR3", "GET", "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv", {'-source': 'J/MNRAS/506/150/catalog', '-c': f"{RA} {DEC}", '-c.rs': '30', '-out.max': '5'}),
    ("VizierCfA_APOGEE_DR17", "GET", "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv", {'-source': 'III/286/catalog', '-c': f"{RA} {DEC}", '-c.rs': '30', '-out.max': '5'}),
    ("GAVO_TAP_schemas", "GET", "http://dc.g-vo.org/tap/sync", {'REQUEST':'doQuery','LANG':'ADQL','FORMAT':'csv','QUERY':"SELECT table_name FROM tap_schema.tables WHERE table_name LIKE '%lamost%' OR table_name LIKE '%galah%' OR table_name LIKE '%apogee%' OR table_name LIKE '%desi%'"}),
    ("DataCentral_GALAH_DR4_dir", "GET", "https://cloud.datacentral.org.au/teamdata/GALAH/public/GALAH_DR4/", None),
    ("GALAH_DR4_catalogues_page", "GET", "https://www.galah-survey.org/dr4/the_catalogues/", None),
    ("LAMOST_DR10_home", "GET", "https://www.lamost.org/dr10/v2.0/", None),
]

def run_one(t):
    name, method, url, params = t
    try:
        r = requests.request(method, url, params=params, timeout=12)
        txt = r.text.strip()
        if 'asu-tsv' in url:
            lines = [l for l in txt.splitlines() if l.strip() and not l.startswith('#')]
            return name, r.status_code, f"non-comment lines={len(lines)}: " + " | ".join(lines[:4])
        return name, r.status_code, txt[:400].replace('\n', ' // ')
    except Exception as e:
        return name, "ERR", str(e)[:200]

with ThreadPoolExecutor(max_workers=10) as ex:
    futs = [ex.submit(run_one, t) for t in tasks]
    for f in as_completed(futs):
        name, code, snippet = f.result()
        print(f"[{name}] HTTP={code} :: {snippet}", flush=True)
