"""Download the cloud data for the window around Bangladesh from public archives. No account is needed.

  python download.py clouds   --from 2023-08-20 --to 2026-12-28      about 17 GB on disk, 90 minutes on a fast line
  python download.py forecast --from 2023-08-19 --to 2026-12-28      about 0.1 GB on disk
  python download.py ground   --years 2023 2024 2025

One cloud file of the full disk has 850 MB. Only the pieces that cover the window are requested
(HTTP range requests on the HDF5 chunks), about 1 MB per image. Days that are already there are skipped.
"""
import argparse, io, os, re, time, zlib
from datetime import date, timedelta
from multiprocessing import Pool
import h5py, numpy as np, requests

GFS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/"
ISD = "https://noaa-global-hourly-pds.s3.amazonaws.com/"
ROWS, COLS = (1400, 1800), (400, 800)
LEADS = (5, 7, 9, 11, 13)
_s = None


def bucket(day):
    """Himawari-9 took over in December 2022."""
    return f"https://noaa-himawari{8 if day < date(2022, 12, 13) else 9}.s3.amazonaws.com/"


def web():
    global _s
    if _s is None:
        _s = requests.Session()
        r = requests.adapters.Retry(total=6, backoff_factor=0.5, status_forcelist=[500, 502, 503, 504])
        _s.mount("https://", requests.adapters.HTTPAdapter(max_retries=r))
    return _s


def part(url, a, b):
    r = web().get(url, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=60)
    r.raise_for_status()
    return r.content


class Remote(io.RawIOBase):
    """A read-only file on a web server that fetches blocks of 16 kB when they are needed."""

    def __init__(self, url, size, block=2**14):
        super().__init__()
        self.url, self.size, self.block, self.at, self.have = url, size, block, 0, {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, o, whence=0):
        self.at = (0, self.at, self.size)[whence] + o
        return self.at

    def readinto(self, buf):
        n, out = min(len(buf), self.size - self.at), b""
        while len(out) < n:
            k, o = divmod(self.at + len(out), self.block)
            if k not in self.have:
                self.have[k] = part(self.url, k * self.block, min(self.size, (k + 1) * self.block))
            out += self.have[k][o:o + n - len(out)]
        buf[:n] = out
        self.at += n
        return n


def window(url, size, names):
    """The window of some variables of a remote HDF5 file."""
    out = {}
    with h5py.File(Remote(url, size), "r") as h:
        for v in names:
            d = h[v]
            cr, cc = d.chunks[:2]
            info = [(r, c, d.id.get_chunk_info_by_coord((r, c))) for r in range(*ROWS, cr) for c in range(*COLS, cc)]
            a = np.empty((ROWS[1] - ROWS[0], COLS[1] - COLS[0]), d.dtype)
            lo, hi = min(i.byte_offset for *_, i in info), max(i.byte_offset + i.size for *_, i in info)
            whole = part(url, lo, hi) if hi - lo < 3e6 else None
            for r, c, i in info:
                b = whole[i.byte_offset - lo:][:i.size] if whole else part(url, i.byte_offset, i.byte_offset + i.size)
                b = zlib.decompress(b)
                if d.shuffle and d.dtype.itemsize > 1:
                    b = np.frombuffer(b, "u1").reshape(d.dtype.itemsize, -1).T.tobytes()
                a[r - ROWS[0]:, c - COLS[0]:][:cr, :cc] = np.frombuffer(b, d.dtype).reshape(cr, cc)
            out[v] = a
    return out


def listing(base, prefix):
    out, token = [], None
    while True:
        r = web().get(base, params={"list-type": "2", "prefix": prefix, **({"continuation-token": token} if token else {})}, timeout=60)
        r.raise_for_status()
        out += [(base + k, int(s)) for k, s in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", r.text)]
        m = re.search(r"<NextContinuationToken>([^<]+)<", r.text)
        if not m:
            return out
        token = m[1]


def image(job):
    clock, height, mask = job
    for n in range(4):
        try:
            h = window(*height, ["CldTopHght", "CldOptDpth"])
            m = window(*mask, ["CloudMask"])["CloudMask"]
            top, tau = (np.nan_to_num(h[v], nan=-999) for v in ("CldTopHght", "CldOptDpth"))
            top = np.where(top > -900, np.clip(np.round(top / 100), 0, 250), 255).astype("u1")          # 100 m
            tau = np.where(tau > -900, np.clip(np.round(tau * 10), 0, 250), 255).astype("u1")           # 0.1
            return clock, m.astype("i1"), top, tau
        except Exception as e:
            err = e
            time.sleep(1 + n)
    print("failed", height[0], err, flush=True)


def clouds(days, folder, jobs):
    os.makedirs(f"{folder}/raw", exist_ok=True)
    with Pool(jobs) as pool:
        for day in days:
            f = f"{folder}/raw/{day}a.npz"
            if os.path.exists(f):
                continue
            files = {}
            for url, size in listing(bucket(day), f"AHI-L2-FLDK-Clouds/{day:%Y/%m/%d}/"):
                clock, name = url.split("/")[-2:]
                files.setdefault(clock, {})[name[4:8]] = (url, size)
            todo = [(c, v["CHGT"], v["CMSK"]) for c, v in sorted(files.items()) if c[2:] in ("00", "20", "40") and {"CHGT", "CMSK"} <= set(v)]
            r = [x for x in pool.map(image, todo, chunksize=1) if x]
            if r:
                np.savez_compressed(f, t=[x[0] for x in r], m=np.stack([x[1] for x in r]), h=np.stack([x[2] for x in r]), c=np.stack([x[3] for x in r]))
            print(day, len(r), "images", flush=True)


def cycle(job):
    import eccodes
    day, hour, lead = job
    url = f"{GFS}gfs.{day:%Y%m%d}/{hour:02d}/atmos/gfs.t{hour:02d}z.pgrb2.0p25.f{lead:03d}"
    for n in range(4):
        try:
            r = web().get(url + ".idx", timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            rows, out = [x.split(":") for x in r.text.strip().split("\n")], []
            for name, level in (("TCDC", "entire atmosphere"), ("LCDC", "low cloud layer"), ("HCDC", "high cloud layer")):
                i = next(k for k, x in enumerate(rows) if x[3:6] == [name, level, f"{lead} hour fcst"])
                g = eccodes.codes_new_from_message(part(url, int(rows[i][1]), int(rows[i + 1][1])))
                out.append(eccodes.codes_get_values(g).reshape(721, 1440)[248:281, 336:381])             # 28 to 20 N, 84 to 95 E
                eccodes.codes_release(g)
            return [str(day), str(hour), str(lead)], np.round(np.array(out)).astype("u1")
        except Exception as e:
            err = e
            time.sleep(1 + n)
    print("failed", url, err, flush=True)


def forecast(days, folder, jobs):
    os.makedirs(f"{folder}/gfs", exist_ok=True)
    with Pool(jobs) as pool:
        for i in range(0, len(days), 30):
            f = f"{folder}/gfs/{days[i]}.npz"
            if os.path.exists(f):
                continue
            r = [x for x in pool.map(cycle, [(d, h, l) for d in days[i:i + 30] for h in (0, 6, 12, 18) for l in LEADS]) if x]
            np.savez_compressed(f, k=[x[0] for x in r], z=np.stack([x[1] for x in r]))
            print(days[i], len(r), "fields", flush=True)


def ground(years, folder):
    os.makedirs(f"{folder}/isd", exist_ok=True)
    for y in years:
        for area in ("418", "419"):
            for url, _ in listing(ISD, f"{y}/{area}"):
                open(f"{folder}/isd/{y}_{url.split('/')[-1]}", "wb").write(web().get(url, timeout=120).content)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=["clouds", "forecast", "ground"])
    a.add_argument("--from", dest="start", type=date.fromisoformat, default=date(2023, 8, 20))
    a.add_argument("--to", type=date.fromisoformat, default=date(2026, 12, 28))
    a.add_argument("--years", nargs="*", default=["2023", "2024", "2025"])
    a.add_argument("--work", default="work")
    a.add_argument("--jobs", type=int, default=48)
    a = a.parse_args()
    days = [a.start + timedelta(i) for i in range((a.to - a.start).days + 1)]
    {"clouds": lambda: clouds(days, a.work, a.jobs), "forecast": lambda: forecast(days, a.work, min(a.jobs, 32)), "ground": lambda: ground(a.years, a.work)}[a.what]()
