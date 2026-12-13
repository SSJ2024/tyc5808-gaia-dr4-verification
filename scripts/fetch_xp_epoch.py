import io, struct, requests
import pyarrow.parquet as pq

TARGET_ID = 6840450861648293504
BASE = "https://cdn.gea.esac.esa.int/Gaia/gdr4/Golden_sample/XpEpochSpectrumGoldenSample/data/region=B313/sector_001/"

class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.session = requests.Session()
        h = self.session.head(url, timeout=15)
        h.raise_for_status()
        self.size = int(h.headers['Content-Length'])
        self.pos = 0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET: self.pos = offset
        elif whence == io.SEEK_CUR: self.pos += offset
        elif whence == io.SEEK_END: self.pos = self.size + offset
        return self.pos
    def read(self, n=-1):
        if n == -1:
            end = self.size - 1
        else:
            end = min(self.size - 1, self.pos + n - 1)
        if self.pos > end:
            return b''
        r = self.session.get(self.url, headers={'Range': f'bytes={self.pos}-{end}'}, timeout=30)
        r.raise_for_status()
        data = r.content
        self.pos += len(data)
        return data

found = []
for i in range(1, 8):
    fname = f"XpEpochSpectrumGoldenSample_B313_001_{i:03d}.parquet"
    url = BASE + fname
    f = HTTPRangeFile(url)
    pf = pq.ParquetFile(f)
    md = pf.metadata
    schema = pf.schema_arrow
    if i == 1:
        print("XP Epoch Parquet Schema:")
        for field in schema:
            print(f"  {field.name}: {field.type}")
    sid_col = schema.get_field_index('source_id')
    rg_min = md.row_group(0).column(sid_col).statistics.min
    rg_max = md.row_group(md.num_row_groups - 1).column(sid_col).statistics.max
    print(f"{fname}: rows={md.num_rows}, rgs={md.num_row_groups}, source_id=[{rg_min} .. {rg_max}]")
    for rg in range(md.num_row_groups):
        st = md.row_group(rg).column(sid_col).statistics
        if st.min <= TARGET_ID <= st.max:
            print(f"  >>> CANDIDATE MATCH in {fname} row_group={rg} ({st.min}..{st.max})!")
            tbl = pf.read_row_group(rg)
            df = tbl.to_pandas()
            sub = df[df['source_id'] == TARGET_ID]
            print(f"  >>> EXACT ROWS FOR TARGET: {len(sub)}")
            if len(sub) > 0:
                sub.to_parquet('/home/antigravity/gaia_check/target_xp_epoch.parquet')
                found.append((fname, rg, len(sub)))

print("\nSummary found:", found)
