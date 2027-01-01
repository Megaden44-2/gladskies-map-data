#!/usr/bin/env python3
"""build-hourly.py: the live map's next hours, a picture for each hour and layer: temperature, feels like, dew point,
wind, clouds, UV, rain and snow, and the Gladskies score of the hour.

From the National Weather Service's forecast grids (NDFD, 2.5 km, s3://noaa-ndfd-pds, public domain), as in
build-forecast.py. The lower 48 and Puerto Rico have a value for every hour; Alaska and Hawaii one every 3 hours, with
the hours between drawn in a straight line. UV is worked out from the sun and the forecast clouds by
scripts/live-feels-uv.mjs, like the live map's.

Clouds continue the live map's, which are the satellites' (goes_clouds.py). The offices' own are smooth, change in steps
at the lines between offices and rarely match what's overhead, so each hour is half theirs and half HRRR's, which has
clouds' real shapes, and starts from the satellites' newest picture, which counts for less the further ahead the hour
is. Checked on 12/31/2026 against the satellites over the lower 48, the hour's miss fell from 23 points with the
offices' alone to 16 an hour ahead, 20 at 2 to 5 hours and 22 at 8. zip-clouds.bin has them at every zip (write_clouds), so its page and the map agree.

Rain and snow continue the live map's radar, so they are in its units (echo strength, dBZ), over water too. The lower 48
and Alaska: what NOAA's HRRR model (3 km, a new run every hour, every 3 in Alaska, s3://noaa-hrrr-bdp-pds) expects the
radar to see 1 km up on the hour. That is closer than the model's strongest echo at any height to the radar mosaic the
map shows. Hawaii and Puerto Rico have no HRRR: the hour's rain in NOAA's National Blend of Models
(s3://noaa-nbm-grib2-pds), as the echo that much rain usually gives, where rain is more likely than not: the blend
averages many models, so on its own its amounts spread a drizzle over everywhere one of them has a shower.

The score is the site's own for an hour (hour_score in scripts/map_score.py), with the hour's chance and amount of rain
from the National Blend everywhere: NDFD has rain only by 6 and 12 hours.

zip-hours.bin has each hour's rain at every zip (write_rain), from the present hour on, so its page times showers as the
map does: the amount from the same model as the map's rain, the chance from the National Blend.

The site shows the 12 hours after the present one. HOURS is a few more, so there are still 12 when the next run is late.

.github/workflows/forecast-map.yml runs this about every hour and uploads OUT to the "live-data" release. OUT gets
hours-<stamp>.bin, all the pictures (PNG, as build-live-grid.py's) one after the other, so a run is one upload rather than 100, and
hourly-grid.json: {"time", "hours": [ms], "regions", "layers": {id: {min, step, files: [one per hour]}}}; rain has "regions"
of its own, with their edges. So does the nautical wind ("sail"), over the water only: wind, gusts and direction from the
National Blend everywhere, its gusts in pictures of their own (scripts/sail.py), and "hours" of its own, from the present one on. A file is
"hours-<stamp>_<first byte>-<last byte>" in the .bin; worker/livegrid.js asks for just those bytes.

Usage: python3 scripts/build-hourly.py OUT   (needs numpy, scipy, pillow, eccodes, h5py, and node)"""
import sys, os, io, glob, json, math, datetime as dt, tempfile, subprocess, traceback, urllib.error, importlib.util, concurrent.futures as cf
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("forecast", os.path.join(HERE, "build-forecast.py"))
forecast = importlib.util.module_from_spec(spec)
spec.loader.exec_module(forecast)
live = forecast.live
import goes_clouds
import sail as nautical  # build-live-day.py put scripts/ on the path
from map_score import hour_score  # build-live-day.py put scripts/ on the path

UTC, HOUR = live.UTC, live.HOUR
HOURS = 15
ELEMENTS = {"temp": "temp", "feels": "apt", "dew": "td", "wind": "wspd", "gust": "wgust", "cloud": "sky"}
HRRR = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
NBM = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"
BLEND = NBM + "/blend.{t:%Y%m%d}/{t:%H}/core/blend.t{t:%H}z.core.f{h:03d}.{region}.grib2"
BLEND_FIELD = ":APCP:surface:{a}-{h} hour acc fcst:"
# region: (address of a run's file for one hour ahead, the field in its index, whether it's an amount of rain)
RAIN = {
    "conus": (HRRR + "/hrrr.{t:%Y%m%d}/conus/hrrr.t{t:%H}z.wrfsfcf{h:02d}.grib2", ":REFD:1000 m above ground:", False),
    "ak": (HRRR + "/hrrr.{t:%Y%m%d}/alaska/hrrr.t{t:%H}z.wrfsfcf{h:02d}.ak.grib2", ":REFD:1000 m above ground:", False),
    "hi": (BLEND.replace("{region}", "hi"), BLEND_FIELD, True),
    "pr": (BLEND.replace("{region}", "pr"), BLEND_FIELD, True),
}
CLOUD_FIELD = ":TCDC:entire atmosphere:"  # in the same HRRR files
FADE_H = 3.5  # hours until the satellites' picture counts for 1/e
RAIN_BOX = nautical.BOX  # rain's own edges, wider than the map's regions so storms at sea aren't cut off at the coast
MAX_RUN_H = 9  # how old a model run may be
RAIN_DRY = 4  # dBZ, stands for nothing falling: the map leaves it clear (HOUR_DRY in public/map.js)
RAIN_MIN = 5  # weaker echoes hardly ever reach the ground
# Rows and columns a degree: the lower 48's and Alaska's are the model's own 3 km. The map draws rain between them.
RAIN_GRID = {"conus": (37, 29.5), "ak": (37, 18), "hi": (48, 48), "pr": (60, 60)}
RAIN_STEP = 0.5  # dBZ between two grays: finer only makes the pictures bigger
RAIN_MM = 0.25  # an hour's least measurable rain (0.01 inch)
ZIP_MM = 0.1  # stands for an hour that starts with rain on the map and then has next to none
ZIP_STEP = 0.04  # the amounts are kept as square roots, in these steps
MAX_ISSUE_H = 6  # a region whose newest forecast is older is left out


def messages(region, element, now):
    """[(time, raw message)] from the latest issue, plus the hours just before it starts from an earlier one."""
    days = sorted({(now - 8 * HOUR).date(), now.date()})
    found = {t: k for t, k in forecast.issues(element, forecast.SOON[region], days).items() if t <= now}
    if not found or now - max(found) > MAX_ISSUE_H * HOUR:
        raise RuntimeError(f"no recent {element} forecast for {region}")
    newest = max(found)
    out = forecast.raw_messages(found[newest])
    if out[0][0] > now:
        older = [t for t in found if t <= newest - 3 * HOUR]
        if older:
            out = [m for m in forecast.raw_messages(found[max(older)]) if m[0] < out[0][0]] + out
    return out


def around(times, t):
    """Which two of the sorted times t is between, and how far along it is from the first (0 to 1)."""
    b = next((k for k, x in enumerate(times) if x >= t), len(times) - 1)
    a = b if times[b] <= t or b == 0 else b - 1
    span = (times[b] - times[a]) / HOUR
    return a, b, min(1, max(0, (t - times[a]) / HOUR / span)) if span else 0


def region_hours(region, r, now, hours):
    """{layer: (hours, rows, cols)}"""
    rows, cols, at, lat, lon, _ = live.cells(region, r)
    with cf.ThreadPoolExecutor(len(ELEMENTS)) as pool:
        got = dict(zip(ELEMENTS, pool.map(lambda e: messages(region, e, now), ELEMENTS.values())))
    _, glat, glon = live.decode(got["temp"][0][1], True)
    dist, near = cKDTree(live.xyz(glat, glon)).query(live.xyz(lat, lon), workers=-1)
    far = dist > 8

    def layer(name):
        msgs = got[name]
        times = [t for t, _ in msgs]
        if times[-1] < hours[-1]:
            raise RuntimeError(f"{region} {name} stops at {times[-1]}")
        seen = {}

        def value(k):
            if k not in seen:
                v = live.decode(msgs[k][1])[near]
                v[far] = np.nan
                seen[k] = v
            return seen[k]

        out = np.full((len(hours), rows, cols), np.nan, np.float32)
        for h, t in enumerate(hours):
            a, b, part = around(times, t)
            v = value(a) if a == b else value(a) * (1 - part) + value(b) * part
            out[h][at] = v * 3.6 if name in ("wind", "gust") else np.clip(v, 0, 100) if name == "cloud" else v - 273.15
        return out

    with cf.ThreadPoolExecutor(4) as pool:
        grids = dict(zip(ELEMENTS, pool.map(layer, ELEMENTS)))
    print(region, {k: np.nanpercentile(v, [0, 50, 100]).round(1).tolist() for k, v in grids.items()}, flush=True)
    return grids


def index(url):
    """A model file's index, or None when that hour isn't out (yet)."""
    try:
        return live.get(url + ".idx").decode().splitlines()
    except urllib.error.HTTPError as err:
        if err.code in (403, 404):
            return None
        raise


def newest_run(pattern, now, hours):
    """The newest model run with a file for every hour, and how far ahead of it each hour is. The files of a run come out
    over several minutes in no set order, so the last hour's can be there before the first's."""
    this_hour = now.replace(minute=0, second=0, microsecond=0)
    for age in range(MAX_RUN_H + 1):
        run = this_hour - age * HOUR
        leads = [round((t - run) / HOUR) for t in hours]
        with cf.ThreadPoolExecutor(8) as pool:
            if all(pool.map(lambda h: index(pattern.format(t=run, h=h)), leads)):
                return run, leads
    raise RuntimeError(f"no recent model run at {pattern}")


def message(url, lines, which):
    """The field of a model file whose line in its index ends with which."""
    i = next((k for k, line in enumerate(lines) if line.endswith(which)), None)
    if i is None:
        raise RuntimeError(f"no {which} in {url}")
    end = int(lines[i + 1].split(":")[1]) - 1 if i + 1 < len(lines) else ""
    return live.get(url, (int(lines[i].split(":")[1]), end))


def hour_rain(url, lead):
    """(amount, chance of any) in an hour of the National Blend, both raw."""
    lines = index(url) or []
    want = BLEND_FIELD.format(a=lead - 1, h=lead)
    return message(url, lines, want), message(url, lines, f"{want}prob >0.254:prob fcst 255/255")


def region_scores(region, r, now, hours, g):
    """(hours, rows, cols) of how nice each hour is."""
    _, _, at, lat, lon, _ = live.cells(region, r)
    pattern = BLEND.replace("{region}", {"conus": "co"}.get(region, region))
    run, leads = newest_run(pattern, now, hours)
    with cf.ThreadPoolExecutor(8) as pool:
        raws = list(pool.map(lambda h: hour_rain(pattern.format(t=run, h=h), h), leads))
    _, glat, glon = live.decode(raws[0][0], True)
    dist, near = cKDTree(live.xyz(glat, glon)).query(live.xyz(lat, lon), workers=-1)
    far = dist > 8
    f = lambda c: c * 9 / 5 + 32
    out = np.full(g["temp"].shape, np.nan, np.float32)
    for h, (t, raw) in enumerate(zip(hours, raws)):
        mm, chance = (live.decode(x)[near] for x in raw)
        value = lambda k: g[k][h][at]
        score = hour_score(f(value("temp")), f(value("dew")), chance, mm / np.maximum(chance / 100, 0.01), value("cloud"),
                           value("wind") / 1.609344, live.sun_up(t, lat, lon))
        score[far] = np.nan
        out[h][at] = score
    print(region, "score", f"{run:%H}Z rain, middle of the map:", np.nanmedian(out, axis=(1, 2)).round().tolist(), flush=True)
    return out


def region_rain(region, now, hours):
    """(hours, rows, cols) of echo strength over RAIN_BOX, water and all, in RAIN_GRID's squares, from the newest run
    that reaches the last hour."""
    north, south, west, east = RAIN_BOX[region]
    rows, cols = round((north - south) * RAIN_GRID[region][0]), round((east - west) * RAIN_GRID[region][1])
    pattern, field, amount = RAIN[region]
    run, leads = newest_run(pattern, now, hours)

    def one(lead):
        """The hour's field and, for an amount, the chance of any."""
        url = pattern.format(t=run, h=lead)
        return hour_rain(url, lead) if amount else (message(url, index(url) or [], f"{field}{lead} hour fcst:"), None)

    with cf.ThreadPoolExecutor(8) as pool:
        raws = list(pool.map(one, leads))
    lat = np.repeat(north - (np.arange(rows) + 0.5) * (north - south) / rows, cols)
    lon = np.tile(west + (np.arange(cols) + 0.5) * (east - west) / cols, rows)
    _, glat, glon = live.decode(raws[0][0], True)
    dist, near = cKDTree(live.xyz(glat, glon)).query(live.xyz(lat, lon), workers=-1)
    out = np.empty((len(hours), rows, cols), np.float32)
    for h, (raw, chance) in enumerate(raws):
        v = live.decode(raw)
        if amount:  # Marshall and Palmer's usual rule: Z = 200 R^1.6, R in mm an hour
            v = np.where(live.decode(chance) >= 50, 10 * np.log10(200 * np.maximum(v, RAIN_MM) ** 1.6), RAIN_DRY)
        v = np.where(v >= RAIN_MIN, v, np.where(np.isnan(v), np.nan, RAIN_DRY))[near]
        v[dist > 6] = np.nan
        out[h] = v.reshape(rows, cols)
    print(region, "rain", f"{run:%H}Z run, share of the map wet:", [round(float((x >= RAIN_MIN).mean()), 3) for x in out], flush=True)
    return out


def model_clouds(region, r, now, hours, shape):
    """(hours, rows, cols) of HRRR's cloud cover (%), its hard edges a little softened."""
    pattern = RAIN[region][0]
    run, leads = newest_run(pattern, now, hours)

    def one(lead):
        url = pattern.format(t=run, h=lead)
        return message(url, index(url) or [], f"{CLOUD_FIELD}{lead} hour fcst:")

    with cf.ThreadPoolExecutor(8) as pool:
        raws = list(pool.map(one, leads))
    rows, cols, at, lat, lon, _ = live.cells(region, r)
    _, glat, glon = live.decode(raws[0], True)
    dist, near = cKDTree(live.xyz(glat, glon)).query(live.xyz(lat, lon), workers=-1)
    out = np.full(shape, np.nan, np.float32)
    for h, raw in enumerate(raws):
        v = live.decode(raw)[near]
        v[dist > 8] = np.nan
        out[h][at] = v
        out[h] = goes_clouds.blend(out[h], 2)
    return out


def add_clouds(got, regions, now, hours):
    """Turns the offices' clouds into the map's. What can't be had is left out, down to the offices' alone."""
    try:
        seen = goes_clouds.clouds({k: regions[k] for k in got}, live.SCALE, now)
    except Exception:
        traceback.print_exc()
        seen = {}
    for region, g in got.items():
        office = g["cloud"]
        out = office.copy()
        if "hrrr" in RAIN[region][0]:
            try:
                model = model_clouds(region, regions[region], now, hours, office.shape)
                out = np.where(np.isnan(model), office, (office + model) / 2)
            except Exception:
                traceback.print_exc()
        if region in seen:
            t, v, _ = seen[region]
            v = goes_clouds.blend(np.where(np.isnan(office[0]), np.nan, v))
            for h, hour in enumerate(hours):
                share = np.exp(-((hour - t) / HOUR) / FADE_H)
                out[h] = np.where(np.isnan(v), out[h], share * v + (1 - share) * out[h])
        g["cloud"] = np.clip(out, 0, 100).astype(np.float32)
        print(region, "clouds, change from the offices':", np.nanmean(abs(g["cloud"] - office), axis=(1, 2)).round().tolist(), flush=True)


def zip_spots():
    """Every zip, in order, and where it is."""
    at = {}
    for file in glob.glob(os.path.join(HERE, "..", "public", "data", "zips", "*.json")):
        at.update({int(z): v[:2] for z, v in json.load(open(file)).items()})
    zips = np.array(sorted(at))
    lat, lon = np.array([at[z] for z in zips]).T
    return zips, lat, lon


def write_clouds(path, got, regions, hours):
    """The clouds at every zip, little-endian: float64 first hour (ms), uint32 count, uint32 hours, count uint32 zips, then
    one uint8 per zip for each hour (%, 255 = no data). worker/spots.js reads it."""
    zips, lat, lon = zip_spots()
    out = np.full((len(hours), len(zips)), np.nan)
    for region, g in got.items():
        for h in range(len(hours)):
            v = goes_clouds.at_spots(g["cloud"][h], regions[region], lat, lon)
            out[h] = np.where(np.isnan(out[h]), v, out[h])
    with open(path, "wb") as f:
        f.write(np.array([hours[0].timestamp() * 1000], "<f8").tobytes() + np.array([len(zips), len(hours)], "<u4").tobytes())
        f.write(zips.astype("<u4").tobytes() + np.where(np.isnan(out), 255, np.rint(np.nan_to_num(out))).astype(np.uint8).tobytes())
    print("clouds at", int(np.isfinite(out[0]).sum()), "of", len(zips), "zips")


def hour_amount(url, lead):
    """The rain in the hour up to lead in a file of HRRR's, raw. Its first hour is in there twice, alike."""
    return message(url, index(url) or [], f":APCP:surface:{lead - 1}-{lead} hour acc fcst:")


def zip_rain(region, r, now, hours, lat, lon):
    """(hours, spots) of rain (mm, snow melted) and of the chance of any (%), NaN outside the region. An hour's rain is what
    falls from it to the next. hours starts with the present one."""
    inside = np.flatnonzero((lat <= r["north"]) & (lat >= r["south"]) & (lon >= r["west"]) & (lon <= r["east"]))
    spots = live.xyz(lat[inside], lon[inside])
    mm, chance = (np.full((len(hours), len(lat)), np.nan, np.float32) for _ in range(2))
    ends = [t + HOUR for t in hours]

    def nearest(raw, k):
        """Where the spots are in a field: the k squares around each, none where it's far from the nearest."""
        _, glat, glon = live.decode(raw, True)
        dist, near = cKDTree(live.xyz(glat, glon)).query(spots, k=k, workers=-1)
        return near, (dist if k == 1 else dist[:, 0]) > 8

    pattern = BLEND.replace("{region}", {"conus": "co"}.get(region, region))
    run, leads = newest_run(pattern, now, ends)
    with cf.ThreadPoolExecutor(8) as pool:
        raws = list(pool.map(lambda h: hour_rain(pattern.format(t=run, h=h), h), leads))
    near, far = nearest(raws[0][0], 1)
    for h, (amount, likely) in enumerate(raws):
        likely = live.decode(likely)[near]
        chance[h][inside] = np.where(far, np.nan, likely)
        if RAIN[region][2]:  # as region_rain: wet where it's more likely than not
            mm[h][inside] = np.where(far, np.nan, np.where(likely >= 50, np.maximum(live.decode(amount)[near], RAIN_MM), 0))
    if RAIN[region][2]:
        return mm, chance

    pattern, field, _ = RAIN[region]
    run, leads = newest_run(pattern, now, ends)
    with cf.ThreadPoolExecutor(8) as pool:
        amounts = list(pool.map(lambda h: hour_amount(pattern.format(t=run, h=h), h), leads))
        echoes = list(pool.map(lambda h: message(pattern.format(t=run, h=h), index(pattern.format(t=run, h=h)) or [], f"{field}{h} hour fcst:"), leads[:-1]))
    near, far = nearest(amounts[0], 9)  # a shower is never exactly where the model has it: about 9 km around
    for h, raw in enumerate(amounts):
        v = live.decode(raw)[near].mean(axis=1)
        if h:  # the map's picture of this hour; the present one has the radar instead
            v = np.where(live.decode(echoes[h - 1])[near[:, 0]] >= RAIN_MIN, np.maximum(v, ZIP_MM), v)
        mm[h][inside] = np.where(far, np.nan, v)
    return mm, chance


def write_rain(path, regions, now, hours):
    """The next hours' rain at every zip, little-endian: float64 first hour (ms), uint32 count, uint32 hours, count uint32
    zips, then one uint8 per zip for each hour of rain (square root of mm, in steps of ZIP_STEP), and as many again of the chance
    of any (%). 255 = no data. worker/rain.js reads it. A region that can't be had is left empty."""
    zips, lat, lon = zip_spots()
    mm, chance = (np.full((len(hours), len(zips)), np.nan, np.float32) for _ in range(2))
    for region, r in regions.items():
        try:
            got = zip_rain(region, r, now, hours, lat, lon)
        except Exception:
            traceback.print_exc()
            continue
        for out, v in zip((mm, chance), got):
            out[:] = np.where(np.isnan(out), v, out)
    if not np.isfinite(mm).any():
        raise RuntimeError("no rain for any zip")
    code = lambda v: np.where(np.isnan(v), 255, np.clip(np.rint(np.nan_to_num(v)), 0, 254)).astype(np.uint8).tobytes()
    with open(path, "wb") as f:
        f.write(np.array([hours[0].timestamp() * 1000], "<f8").tobytes() + np.array([len(zips), len(hours)], "<u4").tobytes())
        f.write(zips.astype("<u4").tobytes() + code(np.sqrt(np.maximum(mm, 0)) / ZIP_STEP) + code(chance))
    print("rain at", int(np.isfinite(mm[0]).sum()), "of", len(zips), "zips, share wet:", np.nanmean(mm >= ZIP_MM, axis=1).round(3).tolist(), flush=True)


def region_sail(region, now, hours):
    """The nautical wind of each hour, from the newest run that reaches the last one."""
    pattern = BLEND.replace("{region}", {"conus": "co"}.get(region, region))
    run, leads = newest_run(pattern, now, hours)

    def one(lead):
        url = pattern.format(t=run, h=lead)
        lines = index(url) or []
        return [message(url, lines, f"{field}{lead} hour fcst:") for field in nautical.FIELDS]

    with cf.ThreadPoolExecutor(8) as pool:
        raws = list(pool.map(one, leads))
    water = nautical.Water(region)
    out = np.stack([water.lay(water.read(raw)) for raw in raws])
    print(region, "nautical wind", f"{run:%H}Z run, knots:", np.nanpercentile(out[0][..., 0], [0, 50, 100]).round(1).tolist(), flush=True)
    return out


def add_uv(got, regions, hours):
    """UV for every region and hour, by the site's own formula."""
    with tempfile.TemporaryDirectory() as tmp:
        jobs = []
        for region, g in got.items():
            r = regions[region]
            _, rows, cols = g["temp"].shape
            tall = forecast.heights(region, r, rows, cols).astype("<f4")
            for h, t in enumerate(hours):
                name = f"{region}{h}"
                for k in ("temp", "dew", "wind", "cloud"):
                    g[k][h].astype("<f4").tofile(f"{tmp}/{name}-{k}.f32")
                tall.tofile(f"{tmp}/{name}-height.f32")
                jobs.append({"name": name, "time": int(t.timestamp() * 1000), "rows": rows, "cols": cols, **{k: r[k] for k in ("north", "south", "west", "east")}})
        json.dump(jobs, open(f"{tmp}/job.json", "w"))
        subprocess.run(["node", os.path.join(HERE, "live-feels-uv.mjs"), tmp], check=True)
        for region, g in got.items():
            shape = g["temp"].shape
            g["uv"] = np.stack([np.fromfile(f"{tmp}/{region}{h}-uv.f32", "<f4").reshape(shape[1:]) for h in range(shape[0])])


def stacked(grids):
    """{region: its rows, cols and first line in a picture of them all}"""
    y, at = 0, {}
    for region, g in grids.items():
        rows, cols = g.shape[1:3]
        at[region] = {"rows": rows, "cols": cols, "y": y}
        y += rows
    return at


def pictures(layer, grids, count):
    """The layer's lowest value and step, and a picture an hour with the regions stacked in it."""
    grids = list(grids.values())
    lo = RAIN_DRY if layer == "rain" else math.floor(min(np.nanmin(g) for g in grids))
    step = max(RAIN_STEP if layer == "rain" else 0.01, math.ceil((float(max(np.nanmax(g) for g in grids)) - lo) / 254 * 1000) / 1000)
    out = []
    for h in range(count):
        img = np.zeros((sum(g.shape[1] for g in grids), max(g.shape[2] for g in grids)), np.uint8)
        y = 0
        for g in grids:
            code = np.where(np.isnan(g[h]), 0, np.rint((np.nan_to_num(g[h], nan=lo) - lo) / step) + 1)
            img[y : y + g.shape[1], : g.shape[2]] = np.clip(code, 0, 255)
            y += g.shape[1]
        png = io.BytesIO()
        Image.fromarray(img).save(png, "PNG")
        out.append(png.getvalue())
    return lo, step, out


def main():
    dest = sys.argv[1]
    os.makedirs(dest, exist_ok=True)
    regions = json.load(open(os.path.join(live.MAP, "meta.json")))["regions"]
    now = dt.datetime.now(UTC)
    first = now.replace(minute=0, second=0, microsecond=0) + HOUR
    hours = [first + h * HOUR for h in range(HOURS)]
    got = {}
    for region, r in regions.items():
        try:
            got[region] = region_hours(region, r, now, hours)
        except Exception:
            if region == "conus":
                raise
            traceback.print_exc()
    add_clouds(got, regions, now, hours)
    write_clouds(os.path.join(dest, "zip-clouds.bin"), got, regions, hours)
    add_uv(got, regions, hours)
    grids = {layer: {region: g[layer] for region, g in got.items()} for layer in [*ELEMENTS, "uv"]}
    rain = {}
    for region, r in regions.items():
        try:
            rain[region] = region_rain(region, now, hours)
        except Exception:
            traceback.print_exc()
    if "conus" in rain:  # or the map goes without hours for the radar, and keeps the rest
        grids["rain"] = rain
    try:
        write_rain(os.path.join(dest, "zip-hours.bin"), regions, now, [first - HOUR, *hours[:-1]])
    except Exception:  # the zip pages then keep the local office's hours
        traceback.print_exc()
    sail = {}
    sail_hours = [first - HOUR, *hours]  # its Now is this hour's forecast
    for region in regions:
        try:
            sail[region] = region_sail(region, now, sail_hours)
        except Exception:
            traceback.print_exc()
    scores = {}
    for region, r in regions.items():
        if region in got:
            try:
                scores[region] = region_scores(region, r, now, hours, got[region])
            except Exception:  # the pictures share one layout, so the region stays, empty
                traceback.print_exc()
                scores[region] = np.full(got[region]["temp"].shape, np.nan, np.float32)
    if "conus" in scores and np.isfinite(scores["conus"]).any():
        grids["score"] = scores
    stamp = f"{now:%Y%m%d%H%M}"
    layers, end = {}, 0
    with cf.ThreadPoolExecutor(4) as pool, open(os.path.join(dest, f"hours-{stamp}.bin"), "wb") as pack:
        def add(pngs):
            """Puts pictures in the pack. Their names, and where it ends now."""
            names = []
            for png in pngs:
                start = pack.tell()
                pack.write(png)
                names.append(f"hours-{stamp}_{start}-{pack.tell() - 1}")
            return names, pack.tell()

        for layer, (lo, step, pngs) in zip(grids, pool.map(lambda k: pictures(k, grids[k], HOURS), grids)):
            files, end = add(pngs)
            layers[layer] = {"min": lo, "step": step, "files": files}
        if "conus" in sail:
            winds, gusts = nautical.pictures(sail)
            files, end = add(winds)
            gust_files, end = add(gusts)
            layers["sail"] = {"step": nautical.STEP, "files": files, "gusts": gust_files, "hours": [int(t.timestamp() * 1000) for t in sail_hours],
                              "regions": nautical.places(sail)}
    if "rain" in layers:
        at = stacked(rain)
        layers["rain"]["regions"] = {k: {**at[k], **dict(zip(("north", "south", "west", "east"), RAIN_BOX[k]))} for k in at}
    ms = lambda t: int(t.timestamp() * 1000)
    json.dump({"time": ms(now), "hours": [ms(t) for t in hours], "regions": stacked(grids["temp"]), "layers": layers},
              open(os.path.join(dest, "hourly-grid.json"), "w"), separators=(",", ":"))
    print("pictures", sum(len(x["files"]) for x in layers.values()), f"{end / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
