"""goes_clouds.py: the clouds overhead right now, from NOAA's GOES-West and GOES-East weather satellites
(s3://noaa-goes18 and s3://noaa-goes19, public domain): a new picture every 5 minutes, day and night, with a value
about every 2 km (a little coarser toward the north). The lower 48, Hawaii and Puerto Rico; Alaska is too near the
edge of what they see.

Cloud cover here is how much of the sky is clouded over, counting thin cloud for less, as a forecast's does. Three of
NOAA's products make it: how sure the satellite is of a cloud (ACMC), how thick it is (CODC) and how high its top is
(ACHA2KMC). Low cloud hides the sky however thin it is; high cloud hides 1 - e^-thickness of it.

A satellite sees a high cloud displaced away from it, by 10 miles or more in the north. Each spot is matched to the
cloud whose own height puts it there.

Checked 12/2026 against a day of 145 airports, every 3 hours: where they report no clouds, it has any on 3% of the sky
unless the tops are above 12,000 ft, which airport sensors can't see; under an overcast it sees cloud on 88%."""
import io, re, sys, datetime, urllib.request, concurrent.futures as cf
import numpy as np
from scipy.ndimage import map_coordinates, uniform_filter

SATS = {"west": "noaa-goes18", "east": "noaa-goes19"}
PRODUCTS = {"sure": ("ABI-L2-ACMC", "Cloud_Probabilities"), "thick": ("ABI-L2-CODC", "COD"), "top": ("ABI-L2-ACHA2KMC", "HT")}
SEES = {"conus": ("west", "east"), "hi": ("west",), "pr": ("east",)}
SEAM = (-112, -109)  # GOES-West's side of the lower 48 up to here, GOES-East's from there, blended in between. West sees no farther near Mexico
MAX_AGE_MIN = 60
TOPS = range(16000, -1, -1000)  # m, the highest first: it's the one the satellite sees
ORBIT, EQUATOR, POLE = 42164160.0, 6378137.0, 6356752.31414  # m from the Earth's middle
LOW, HIGH = 3000, 5000  # m: cloud below LOW hides the sky, above HIGH as much as its thickness says


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def listed(sat, product, now):
    """{when the scan began, to the minute: its file}, over the last hour or two"""
    out = {}
    for t in (now - datetime.timedelta(hours=1), now):
        text = get(f"https://{SATS[sat]}.s3.amazonaws.com/?list-type=2&prefix={product}/{t:%Y/%j/%H}/").decode()
        for key in re.findall(r"<Key>([^<]+)</Key>", text):
            began = re.search(r"_s(\d{11})", key)[1]
            out[datetime.datetime.strptime(began, "%Y%j%H%M").replace(tzinfo=datetime.timezone.utc)] = key
    return out


def newest(sat, now):
    """(time, {name: (values, y axis, x axis, longitude the satellite is over)}) of the last scan with all three products."""
    import h5py  # only the live grid's Action has it

    with cf.ThreadPoolExecutor(3) as pool:
        lists = dict(zip(PRODUCTS, pool.map(lambda p: listed(sat, p[0], now), PRODUCTS.values())))
        both = set.intersection(*(set(x) for x in lists.values()))
        if not both or now - max(both) > datetime.timedelta(minutes=MAX_AGE_MIN):
            raise RuntimeError(f"no recent clouds from GOES-{sat}")
        t = max(both)
        raw = dict(zip(PRODUCTS, pool.map(lambda k: get(f"https://{SATS[sat]}.s3.amazonaws.com/{lists[k][t]}"), PRODUCTS)))
    out = {}
    for name, (_, var) in PRODUCTS.items():  # HDF5 isn't safe to read from several threads
        with h5py.File(io.BytesIO(raw[name])) as f:
            d = f[var]
            v = d[()]
            scaled = v.astype(np.float32) * d.attrs["scale_factor"][0] + d.attrs["add_offset"][0]
            scaled[v == d.attrs["_FillValue"][0]] = np.nan
            y, x = ((float(f[a].attrs["add_offset"][0]), float(f[a].attrs["scale_factor"][0])) for a in "yx")
            out[name] = scaled, y, x, float(f["goes_imager_projection"].attrs["longitude_of_projection_origin"][0])
    return t, out


def looker(lat, lon, lon0):
    """height (m) -> the angles (north, east) the satellite over lon0 sees that height above each spot at."""
    la, lo = np.radians(lat), np.radians(lon - lon0)
    c = np.arctan((POLE / EQUATOR) ** 2 * np.tan(la))
    r0 = POLE / np.sqrt(1 - (1 - (POLE / EQUATOR) ** 2) * np.cos(c) ** 2)
    out, side, up = np.cos(c) * np.cos(lo), np.cos(c) * np.sin(lo), np.sin(c)

    def at(height):
        r = r0 + height
        sx, sy, sz = ORBIT - r * out, r * side, r * up
        return np.arctan(sz / sx), np.arcsin(sy / np.sqrt(sx * sx + sy * sy + sz * sz))

    return at


def pick(field, angles):
    """The field's value at each pair of angles, NaN outside its picture."""
    v, (y0, dy), (x0, dx), _ = field
    r, c = np.rint((angles[0] - y0) / dy).astype(np.int32), np.rint((angles[1] - x0) / dx).astype(np.int32)
    ok = (r >= 0) & (c >= 0) & (r < v.shape[0]) & (c < v.shape[1])
    return np.where(ok, v[np.clip(r, 0, v.shape[0] - 1), np.clip(c, 0, v.shape[1] - 1)], np.nan)


def near_mean(v, size):
    """Mean of the values within a size x size window, leaving out NaN. NaN where there are none."""
    has = np.isfinite(v)
    n = uniform_filter(has.astype(np.float32), size, mode="nearest")
    return np.where(n > 1e-4, uniform_filter(np.where(has, v, 0).astype(np.float32), size, mode="nearest") / np.maximum(n, 1e-4), np.nan)


def blend(v, passes=1):
    """Each square takes in a share of the ones around it, as blend() in public/map-detail.js. NaN stays."""
    for _ in range(passes):
        for axis in (1, 0):
            p = np.pad(v, [(1, 1) if a == axis else (0, 0) for a in (0, 1)], constant_values=np.nan)
            n = v.shape[axis]
            a, b = p.take(range(n), axis), p.take(range(2, n + 2), axis)
            v = (2 * v + np.where(np.isnan(a), v, a) + np.where(np.isnan(b), v, b)) / 4
    return v


def at_spots(v, box, lat, lon):
    """The grid's value at each spot as the zoomed-in map draws it (roundedAt() in public/map-detail.js). NaN off the grid."""
    rows, cols = v.shape
    y = (box["north"] - lat) / (box["north"] - box["south"]) * rows - 0.5
    x = (lon - box["west"]) / (box["east"] - box["west"]) * cols - 0.5
    read = lambda a: map_coordinates(a.astype(np.float64), [y, x], order=3, prefilter=False, mode="constant", cval=0)
    n = read(np.isfinite(v))
    return np.where(n > 0.01, read(np.nan_to_num(v)) / np.maximum(n, 0.01), np.nan)


def cover(sure, thick, top):
    """% of the sky hidden."""
    k = np.interp(np.where(np.isnan(top), (LOW + HIGH) / 2, top), [LOW, HIGH], [20, 1])
    return 100 * sure * (1 - np.exp(-k * thick))


def seen(fields, lat, lon):
    """(cover in %, height of the cloud tops in m or NaN) at a grid of spots. NaN where the satellite doesn't see."""
    thick = fields["thick"]
    gaps = np.isnan(thick[0]) & np.isfinite(fields["top"][0])  # mostly a cloud's own edge: as thick as around it
    fields = {**fields, "thick": (np.where(gaps, near_mean(thick[0], 5), thick[0]).astype(np.float32), *thick[1:])}
    look = looker(lat, lon, fields["sure"][3])
    out = np.full(lat.shape, np.nan, np.float32)
    height = np.full(lat.shape, np.nan, np.float32)
    left = np.ones(lat.shape, bool)
    for h in TOPS:
        angles = look(h)
        top = pick(fields["top"], angles)
        here = left & (np.abs(top - h) <= 1000)
        some = tuple(a[here] for a in angles)
        t = pick(fields["thick"], some)
        out[here] = cover(pick(fields["sure"], some), np.where(np.isnan(t), 3, t), top[here])
        height[here] = top[here]
        left &= ~here
    # No cloud's height leads here. Where the satellite sees the ground, that's clear sky (or a cloud it couldn't put a
    # height to); where it sees the side of a higher cloud, it's as around it.
    ground = look(0)
    clear = left & np.isnan(pick(fields["top"], ground))
    out[clear] = 100 * pick(fields["sure"], ground)[clear]
    hidden = left & ~clear
    out[hidden] = near_mean(out, 9)[hidden]
    height[np.nan_to_num(out) < 10] = np.nan
    return out, height


def region_clouds(region, box, rows, cols, scans):
    """(cover, tops), each rows x cols over the box, as the mean of the four spots in a square."""
    lat = box["north"] - (np.arange(rows * 2) + 0.5) * (box["north"] - box["south"]) / (rows * 2)
    lon = box["west"] + (np.arange(cols * 2) + 0.5) * (box["east"] - box["west"]) / (cols * 2)
    parts, weights = [], []
    for sat in SEES[region]:
        w = np.ones(len(lon))
        if len(SEES[region]) == 2:
            w = np.interp(lon, SEAM, [1, 0] if sat == "west" else [0, 1])
        use = np.flatnonzero(w > 0)
        got = seen(scans[sat][1], *np.meshgrid(lat, lon[use], indexing="ij"))
        full = np.full((2, len(lat), len(lon)), np.nan, np.float32)
        full[:, :, use] = got
        parts.append(full)
        weights.append(w)
    out = []
    for k in (0, 1):
        n = sum(np.isfinite(p[k]) * w for p, w in zip(parts, weights))
        both = sum(np.nan_to_num(p[k]) * w for p, w in zip(parts, weights)) / np.where(n > 0, n, np.nan)
        four = both.reshape(rows, 2, cols, 2).transpose(0, 2, 1, 3).reshape(rows, cols, 4)
        ok = np.isfinite(four)
        out.append((np.where(ok, four, 0).sum(-1) / np.where(ok.any(-1), ok.sum(-1), np.nan)).astype(np.float32))
    return out


def clouds(regions, scale, now):
    """{region: (time, cover, tops)} for the regions the satellites see, scale times finer than the map's grid. A region
    whose satellite is down is left out."""
    def scan(sat):
        try:
            return newest(sat, now)
        except Exception as err:
            print(f"GOES-{sat}:", err, file=sys.stderr)
            return None

    scans = {s: x for s in SATS if (x := scan(s))}
    out = {}
    for region, sats in SEES.items():
        if region not in regions or not all(s in scans for s in sats):
            continue
        r = regions[region]
        got = region_clouds(region, r, r["rows"] * scale[region], r["cols"] * scale[region], scans)
        out[region] = (min(scans[s][0] for s in sats), *got)
        print(region, "satellite clouds", f"{out[region][0]:%H:%M}", "mean", round(float(np.nanmean(got[0])), 1), "not seen", round(float(np.isnan(got[0]).mean()), 4), flush=True)
    return out
