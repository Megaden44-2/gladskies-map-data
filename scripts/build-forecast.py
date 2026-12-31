#!/usr/bin/env python3
"""build-forecast.py: the map's Forecast view, a picture for each of the next 7 days and each layer: the nice weather
score, daytime high, overnight low, highest feels-like temperature, rain (with any snow as melted water), snow, dew point, wind,
strongest gust, clouds and peak UV, and the wind on the water each afternoon (the Nautical wind).

From the National Weather Service's forecast grids (NDFD, 2.5 km, s3://noaa-ndfd-pds, public domain), the source of a
zip page's Forecast: days 1 to 3 are reissued every half hour, days 4 to 7 a few times a day. Each spot's days run
midnight to midnight there and add up as worker/nws.js buildLive does. Hours of the first day that are already past come
from an early issue, as in build-live-day.py. NDFD's rain and snow amounts stop after day 3, and so do its gusts
outside the lower 48: from there on they come from NOAA's blend of weather models (NBM, 2.5 km, s3://noaa-nbm-grib2-pds,
public domain), which most local offices start from. Without it the later days have no such maps and their scores go by the
chance of rain alone. The Nautical wind is NBM's on all
days (scripts/sail.py has its pictures). UV is worked out from the sun and the day's clouds by scripts/day-uv.mjs.

The first day is today in the Eastern time zone, so every spot has all of each day: at 1 AM in New York, the West's
Thursday evening is no longer shown.

.github/workflows/forecast-map.yml runs this about every hour and uploads OUT to the "live-data" release. OUT gets
fcst-<stamp>.bin, all the pictures (PNG; 0: no data, else min + (value - 1) * step, squared when the layer has "sqrt") one
after the other, as build-hourly.py's, so a run is one upload rather than 91, and forecast-grid.json: {"time", "days": [dates], "regions", "layers": {id: {min, step, sqrt, files: [one per day]}}}. A file is
"fcst-<stamp>_<first byte>-<last byte>" in the .bin; worker/livegrid.js asks for just those bytes.
OUT also gets zip-rain.bin, the rain and snow maps read at every zip (write_zips has the format), which fills in the zip pages'
amounts (worker/rain.js).

Usage: python3 scripts/build-forecast.py OUT   (needs numpy, scipy, pillow, eccodes, and node)"""
import sys, os, io, re, glob, json, math, datetime as dt, tempfile, subprocess, traceback, urllib.error, importlib.util, concurrent.futures as cf, multiprocessing as mp
from zoneinfo import ZoneInfo
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from map_score import day_score
import sail as nautical
spec = importlib.util.spec_from_file_location("live_day", os.path.join(HERE, "build-live-day.py"))
live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)

UTC, HOUR = live.UTC, live.HOUR
DAYS = 7
SOON = live.ISSUES  # NDFD file names, days 1 to 3
LATER = {"conus": "UZ97", "ak": "RZ97", "hi": "SZ97", "pr": "AZ97"}  # days 4 to 7
PERIOD = {"qpf": 6, "snow": 6, "pop12": 12}  # hours each amount or chance is for; the rest hold until the next value
MIN_HOURS = 12  # of a day's temperatures, to have a high and a low
FULL_DAY = 23  # hours of rain amounts a day needs for a total (23: when the clocks go forward)
ELEMENTS = [*live.ELEMENTS, "apt", "wgust", "snow"]
LAYERS = ["score", "hi", "lo", "feels", "precip", "snow", "dew", "wind", "gust", "cloud", "uv"]
SQRT = {"precip", "snow"}  # kept as square roots, for fine steps at the dry end
NBM = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"
NBM_REGION = {"conus": "co", "ak": "ak", "hi": "hi", "pr": "pr"}
NBM_SNOW = {"conus", "ak"}  # the regions with snow amounts there
NBM_MAX_AGE_H = 24
AFTERNOON = 15  # the hour of the day the Nautical wind is for, by the sun
ZIP_RAIN = "https://github.com/Megaden44-2/gladskies-map-data/releases/download/live-data/zip-rain.bin"
ZIP_RAIN_FIRST = "https://github.com/Megaden44-2/weatherhub/releases/download/live-data/zip-rain.bin"  # where it was before this repository's first run
ZIP_KM = 15  # a zip off the edge of the map takes the nearest spot this close
TOO_WARM = 2  # °C: where there are no snow amounts, a night this mild means none


def issues(element, codes, days):
    """{issue time: key} of an element's forecasts issued on these UTC days."""
    out = {}
    for d in days:
        for key in live.listing(live.NDFD, f"wmo/{element}/{d:%Y/%m/%d}/"):
            m = re.search(rf"/\w\w(?:{codes})_KWBN_(\d{{12}})$", key)
            if m:
                out[dt.datetime.strptime(m[1], "%Y%m%d%H%M").replace(tzinfo=UTC)] = key
    return out


def raw_messages(key):
    """[(end of its period, raw message)] of a whole file."""
    data = live.get(f"{live.NDFD}/{key}")
    out, at = [], data.find(b"GRIB")
    while at >= 0:
        size = int.from_bytes(data[at + 8 : at + 16], "big")
        raw = data[at : at + size]
        out.append((live.end_time(raw), raw))
        at = data.find(b"GRIB", at + size)
    return sorted(out, key=lambda m: m[0])


def hours_of(messages, first, last):
    """[(first hour, hours, raw)] of values that hold until the next one, clipped to first..last (inclusive)."""
    out = []
    for n, (end, raw) in enumerate(messages):
        # The last one holds as long as the one before it did.
        a, b = (end, messages[n + 1][0]) if n + 1 < len(messages) else (messages[n - 1][0], end)
        span = min(6, int((b - a) / HOUR))
        a, b = max(end, first), min(end + (span - 1) * HOUR, last)
        if a <= b:
            out.append((a, int((b - a) / HOUR) + 1, raw))
    return out


def fetch(region, element, now, first, last):
    """An element's hours over the whole stretch, each hour from one issue, and when the newest came out."""
    days = [now.date() - dt.timedelta(days=1), now.date()]
    if first.date() < days[0]:
        days.insert(0, first.date())
    soon = {t: k for t, k in issues(element, SOON[region], days).items() if t <= now}
    later = {t: k for t, k in issues(element, LATER[region], days).items() if t <= now}
    if not soon:
        raise RuntimeError(f"no {element} forecast for {region}")
    newest = max(soon)
    messages = raw_messages(soon[newest])
    if later:
        ends = messages[-1][0]
        messages += [m for m in raw_messages(later[max(later)]) if m[0] > ends]
    this_hour = now.replace(minute=0, second=0, microsecond=0)
    early = [t for t in soon if t <= first] or [min(soon)]
    past = raw_messages(soon[max(early)]) if first <= this_hour else []
    if element in PERIOD:  # whole periods: the early issue's until the latest one's first
        span = PERIOD[element]
        both = [m for m in past if m[0] < messages[0][0]] + messages
        return [(end - span * HOUR, span, raw) for end, raw in both if end > first], newest
    return hours_of(past, first, this_hour) + hours_of(messages, max(first, this_hour + HOUR), last), newest


def from_nbm(region, field, steps, now, start, last):
    """[(time, raw)] of an NBM field at each of these forecast hours (steps) from start through last, from its newest
    complete run. field: the end of its line in a file's index, given the hour."""
    run = now.replace(hour=now.hour // 6 * 6, minute=0, second=0, microsecond=0)
    while now - run <= NBM_MAX_AGE_H * HOUR:
        base = f"{NBM}/blend.{run:%Y%m%d}/{run:%H}/core/blend.t{run:%H}z.core.f%03d.{NBM_REGION[region]}.grib2"
        ahead = [h for h in steps if start <= run + h * HOUR <= last]

        def one(h):
            index = live.get(base % h + ".idx").decode().splitlines()
            i = next(k for k, line in enumerate(index) if line.endswith(field(h)))
            at = [int(line.split(":")[1]) for line in index[i : i + 2]]
            return run + h * HOUR, live.get(base % h, (at[0], at[1] - 1))

        try:
            one(ahead[-1])  # not out yet: skip to the run before
            with cf.ThreadPoolExecutor(6) as pool:
                return list(pool.map(one, ahead))
        except urllib.error.HTTPError as err:
            if err.code not in (403, 404):
                raise
        run -= 6 * HOUR
    raise RuntimeError(f"no recent NBM run for {region}")


def later_amounts(region, name, now, start, last):
    """[(first hour, hours, raw)] of NBM's 6-hour amounts of rain ("APCP") or snow ("ASNOW") from start on."""
    field = lambda h: f":{name}:surface:{h - 6}-{h} hour acc fcst:"
    return [(end - 6 * HOUR, 6, raw) for end, raw in from_nbm(region, field, range(6, 265, 6), now, start + 6 * HOUR, last + 6 * HOUR)]


def later_gusts(region, now, start, last):
    """The same for gusts: every 3 hours, then every 6."""
    field = lambda h: f":GUST:10 m above ground:{h} hour fcst:"
    return hours_of(from_nbm(region, field, [*range(3, 193, 3), *range(198, 265, 6)], now, start, last), start, last)


def later(what, *args):
    """What NBM has for the later days, or nothing when it can't be had: the other layers don't need it."""
    try:
        return what(*args)
    except Exception:
        traceback.print_exc()
        return []


def afternoon_wind(region, now, day0):
    """(days, rows, cols, 3) of the Nautical wind (scripts/sail.py) at about 3 PM by the sun, between NBM's 3-hour steps
    either side of it. An afternoon that's already past comes from a run before it."""
    water = nautical.Water(region)
    at = AFTERNOON - water.lon / 15  # hours UTC, past 24 in the west
    hours = range(int(at.min() // 3) * 3, int(at.max() // 3) * 3 + 4, 3)
    start = dt.datetime.combine(day0, dt.time(), UTC)
    times = [start + (24 * d + h) * HOUR for d in range(DAYS) for h in hours]
    fields = [lambda h, f=f: f"{f}{h} hour fcst:" for f in nautical.FIELDS]

    def fetch(newest, times):
        """{time: its three messages}, all from the newest run there was then."""
        got = [dict(from_nbm(region, f, range(3, 193, 3), newest, times[0], times[-1])) for f in fields]
        return {t: [g[t] for g in got] for t in times if all(t in g for g in got)}

    raws = fetch(now, [t for t in times if t > now])
    for t in times:
        if t not in raws:  # past, or before the newest run's first step
            raws.update(fetch(t - 3 * HOUR, [t]))
    first = water.read(raws[times[0]])  # finds the squares
    with cf.ThreadPoolExecutor(4) as pool:
        read = dict(zip(times, [first, *pool.map(lambda t: water.read(raws[t]), times[1:])]))
    out = []
    for d in range(DAYS):
        parts = 0
        for h in hours:
            wind, gust, come = np.moveaxis(read[start + (24 * d + h) * HOUR], 1, 0)
            share = np.clip(1 - np.abs(at - h) / 3, 0, 1)
            parts = parts + np.where(share, share * np.stack([wind, gust, wind * np.sin(np.radians(come)), wind * np.cos(np.radians(come))]), 0)
        wind, gust, x, y = parts
        out.append(water.lay(np.stack([wind, gust, np.degrees(np.arctan2(x, y)) % 360], -1)))
    out = np.stack(out)
    print(region, "nautical wind, knots:", np.nanpercentile(out[..., 0], [0, 50, 100]).round(1).tolist(), flush=True)
    return out


# Set before the workers fork, so they share it: the region's cells and which square of each source's grid each one is in.
cell = {}


def find_squares(name, raw):
    """Remember the square of a source's grid ("ndfd" or "nbm") nearest to each cell."""
    _, glat, glon = live.decode(raw, True)
    dist, near = cKDTree(live.xyz(glat, glon)).query(live.xyz(cell["lat"], cell["lon"]), workers=-1)
    cell[name] = near, dist > 8


def on_grid(raw, grid="ndfd"):
    near, far = cell[grid]
    v = live.decode(raw)[near]
    v[far] = np.nan
    return v


def day_of(t):
    """Which day (0 is the first) an hour belongs to in each cell."""
    offset = np.array([t.astimezone(z).utcoffset().total_seconds() / 3600 for z in cell["zones"]])[cell["zone"]]
    return np.floor((t.toordinal() * 24 + t.hour + offset) / 24).astype(int) - cell["day0"]


def day_chance(windows, amounts, later):
    """Each day's chance of rain or snow: the highest of its 12-hour chances. In most of the country those run past
    midnight, so one counts for a day by how much of its rain is forecast in that day's part, or how many of its hours are
    when there's no amount; half or more counts in full. That is closest to the hourly chances a zip page takes its
    highest from (off by 3 points on average at 69 cities, against 4.5 when every window counts in full on both days)."""
    n = len(cell["zone"])
    every = np.arange(n)
    best = np.full((DAYS, n), np.nan, np.float32)
    rain = {}  # hour -> amount
    for start, span, raw, grid in [(*a, "ndfd") for a in amounts] + [(*a, "nbm") for a in later]:
        v = np.nan_to_num(on_grid(raw, grid)) / span
        rain.update({start + h * HOUR: v for h in range(span)})
    dry = np.zeros(n, np.float32)
    for start, span, raw in windows:
        chance = on_grid(raw)
        hours, amount = np.zeros((2, DAYS, n), np.float32)
        whole = np.zeros(n, np.float32)
        for h in range(span):
            t = start + h * HOUR
            d, r = day_of(t), rain.get(t, dry)
            whole += r
            w = (d >= 0) & (d < DAYS)
            hours[d[w], every[w]] += 1
            amount[d[w], every[w]] += r[w]
        part = np.where(whole > 0.05, amount / np.maximum(whole, 0.05), hours / span)
        best = np.fmax(best, np.where(hours > 0, chance * np.minimum(1, 2 * part), np.nan))
    return best


def add_up(element, hours, grid="ndfd"):
    """An element's totals for each cell and day, as the site adds up a day."""
    lat, lon, zone = cell["lat"], cell["lon"], cell["zone"]
    shape = (DAYS, len(zone))
    n = np.zeros(shape, np.float32)
    total = np.zeros(shape, np.float32)
    top, low = np.full(shape, -999, np.float32), np.full(shape, 999, np.float32)
    light, light_n = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    every = np.arange(len(zone))
    for start, span, raw in hours:
        v = on_grid(raw, grid)
        ok = ~np.isnan(v)
        for h in range(span):
            t = start + h * HOUR
            d = day_of(t)
            w = ok & (d >= 0) & (d < DAYS)
            at = (d[w], every[w])  # a cell is in one day only, so nothing is written twice
            x = v[w]
            n[at] += 1
            total[at] += x / span if element in PERIOD else x
            if element in ("temp", "apt", "wgust"):
                top[at] = np.maximum(top[at], x)
                low[at] = np.minimum(low[at], x)
            if element == "sky":
                up = w & live.sun_up(t + HOUR / 2, lat, lon)
                light[d[up], every[up]] += v[up]
                light_n[d[up], every[up]] += 1
    return {"n": n, "total": total, "top": top, "low": low, "light": light, "light_n": light_n}


def region_days(region, r, now, names, day0):
    """{layer: (days, rows, cols)} and the newest issue's time."""
    rows, cols, at, lat, lon, zone = live.cells(region, r)
    zones = [ZoneInfo(n) for n in names]
    midnight = dt.datetime.combine(day0, dt.time(), UTC)
    offs = [midnight.astimezone(zones[z]).utcoffset().total_seconds() / 3600 for z in np.unique(zone)]
    first = midnight - int(max(offs)) * HOUR
    last = midnight + (DAYS * 24 - 1 - int(min(offs)) + 1) * HOUR
    elements = [e for e in ELEMENTS if e != "snow" or region != "pr"]  # nobody forecasts snow in Puerto Rico
    with cf.ThreadPoolExecutor(len(elements)) as pool:
        got = dict(zip(elements, pool.map(lambda e: fetch(region, e, now, first, last), elements)))
    end = lambda e: max(start + span * HOUR for start, span, _ in got[e][0])
    amounts = got["qpf"][0]
    more = {"qpf": later(later_amounts, region, "APCP", now, end("qpf"), last)}
    if region in NBM_SNOW:
        more["snow"] = later(later_amounts, region, "ASNOW", now, end("snow"), last)
    if end("wgust") <= last - 24 * HOUR:
        more["wgust"] = later(later_gusts, region, now, end("wgust"), last)
    more = {e: hours for e, hours in more.items() if hours}
    cell.update(lat=lat, lon=lon, zone=zone, day0=day0.toordinal(), zones=zones)
    find_squares("ndfd", got["temp"][0][0][2])
    if more:
        find_squares("nbm", next(iter(more.values()))[0][2])
    with cf.ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool:
        jobs = {e: pool.submit(add_up, e, hours) for e, (hours, _) in got.items() if e != "pop12"}
        added = {e: pool.submit(add_up, e, hours, "nbm") for e, hours in more.items()}
        chance = pool.submit(day_chance, got["pop12"][0], amounts, more.get("qpf", []))
        sums = {e: job.result() for e, job in jobs.items()}
        for e, job in added.items():
            a, b = sums[e], job.result()
            sums[e] = {**a, "n": a["n"] + b["n"], "total": a["total"] + b["total"], "top": np.maximum(a["top"], b["top"])}
        pop = chance.result()
    with np.errstate(all="ignore"):
        mean = lambda e: sums[e]["total"] / sums[e]["n"]
        temp, sky = sums["temp"], sums["sky"]
        hi, lo = temp["top"] - 273.15, temp["low"] - 273.15
        cloud = np.where(sky["light_n"] > 0, sky["light"] / sky["light_n"], mean("sky"))
        mps = mean("wspd")
        rain = sums["qpf"]
        precip = np.where(rain["n"] >= FULL_DAY, rain["total"], np.nan)
        snow = np.where(lo > TOO_WARM, 0, np.nan)
        if "snow" in sums:
            snow = np.where(sums["snow"]["n"] >= FULL_DAY, sums["snow"]["total"] * 100, snow)
        top = lambda e, least: np.where(sums[e]["n"] >= least, sums[e]["top"], np.nan)
        # The forecast amount already allows for the chance it stays dry; the score wants the amount if it rains.
        if_wet = np.where(pop > 0, rain["total"] / (pop / 100), 0)
        f = lambda c: c * 1.8 + 32
        score = day_score(f(hi), f(lo), f(mean("td") - 273.15), pop, if_wet, cloud, mps * 2.236936)
        out = {"score": score, "hi": hi, "lo": lo, "feels": top("apt", 1) - 273.15, "precip": precip, "snow": snow,
               "dew": mean("td") - 273.15, "wind": mps * 3.6, "gust": np.maximum(top("wgust", MIN_HOURS), mps) * 3.6, "cloud": cloud}
    grids = {}
    for layer, v in out.items():
        v = np.where(temp["n"] >= MIN_HOURS, v, np.nan)
        g = np.full((DAYS, rows, cols), np.nan, np.float32)
        g[:, at[0], at[1]] = v
        grids[layer] = g
    newest = got["temp"][1]
    print(region, newest.strftime("%H:%M"), {k: np.nanpercentile(v, [0, 50, 100]).round(1).tolist() for k, v in out.items()},
          "hours", [int(np.median(x)) for x in temp["n"]],
          {e: [int(np.median(x)) for x in sums[e]["n"]] for e in ("qpf", "snow", "wgust", "apt") if e in sums}, flush=True)
    return grids, newest


def heights(region, r, rows, cols):
    """Average height of each square in meters, from the map's own (public/data/map/<region>/elev.png, steps of 20 m)."""
    h = np.asarray(Image.open(os.path.join(live.MAP, region, "elev.png")).convert("L")).astype(np.float32) * 20
    k = h.shape[0] // rows
    if h.shape != (rows * k, cols * k):
        raise RuntimeError(f"{region} heights are {h.shape}, the map {rows}x{cols}")
    return h.reshape(rows, k, cols, k).mean((1, 3))


def add_uv(got, regions, days):
    """Each day's peak UV for every region, by the site's own formula."""
    with tempfile.TemporaryDirectory() as tmp:
        jobs = []
        for region, g in got.items():
            r = regions[region]
            _, rows, cols = g["cloud"].shape
            g["cloud"].astype("<f4").tofile(f"{tmp}/{region}-cloud.f32")
            heights(region, r, rows, cols).astype("<f4").tofile(f"{tmp}/{region}-height.f32")
            jobs.append({"name": region, "dates": days, "rows": rows, "cols": cols, "north": r["north"], "south": r["south"]})
        json.dump(jobs, open(f"{tmp}/job.json", "w"))
        subprocess.run(["node", os.path.join(HERE, "day-uv.mjs"), tmp], check=True)
        for region, g in got.items():
            g["uv"] = np.fromfile(f"{tmp}/{region}-uv.f32", "<f4").reshape(g["cloud"].shape)


def pictures(layer, grids):
    """How to read the layer's pictures ({min, step, sqrt}), and one a day with the regions stacked in it."""
    grids = [np.sqrt(g) if layer in SQRT else g for g in grids]
    lo = math.floor(min(0, *(np.nanmin(g) for g in grids)))
    step = max(0.02, math.ceil((float(max(np.nanmax(g) for g in grids)) - lo) / 254 * 1000) / 1000)
    out = []
    for d in range(DAYS):
        img = np.zeros((sum(g.shape[1] for g in grids), max(g.shape[2] for g in grids)), np.uint8)
        y = 0
        for g in grids:
            code = np.where(np.isnan(g[d]), 0, np.rint((np.nan_to_num(g[d], nan=lo) - lo) / step) + 1)
            img[y : y + g.shape[1], : g.shape[2]] = np.clip(code, 0, 255)
            y += g.shape[1]
        png = io.BytesIO()
        Image.fromarray(img).save(png, "PNG")
        out.append(png.getvalue())
    return {"min": lo, "step": step, **({"sqrt": True} if layer in SQRT else {})}, out


def at_zips(got, regions, layers):
    """{layer: (days, zips)} read from the maps at every zip, and the zips, sorted."""
    at = {}
    for path in glob.glob(os.path.join(HERE, "..", "public", "data", "zips", "*.json")):
        at.update({int(z): v[:2] for z, v in json.load(open(path)).items()})
    zips = np.array(sorted(at))
    lat, lon = np.array([at[z] for z in zips]).T
    out = {k: np.full((DAYS, len(zips)), np.nan, np.float32) for k in layers}
    todo = np.ones(len(zips), bool)
    for region, g in got.items():  # the lower 48 comes first and keeps its own: Alaska's map reaches down to Seattle
        r, (_, rows, cols) = regions[region], g["hi"].shape
        j, i = np.nonzero(~np.isnan(g["hi"][0]))
        cells = live.xyz(r["north"] - (j + 0.5) * (r["north"] - r["south"]) / rows, r["west"] + (i + 0.5) * (r["east"] - r["west"]) / cols)
        dist, near = cKDTree(cells).query(live.xyz(lat, lon), workers=-1)
        here = todo & (dist <= ZIP_KM)
        for k in layers:
            out[k][:, here] = g[k][:, j[near[here]], i[near[here]]]
        todo &= ~here
    print("zips", len(zips), "off the map", int(todo.sum()))
    return out, zips


def day_before(old, zips, day0):
    """The codes for the day before day0 in the last zip-rain.bin: its totals are complete, and in the West that day goes
    on for hours after the East's has ended. {layer: codes}, or {} when it isn't there."""
    n = int.from_bytes(old[8:12], "little") if len(old) > 24 else 0
    if n != len(zips) or len(old) != 24 + n * (4 + 2 * (DAYS + 1)) or not np.array_equal(np.frombuffer(old, "<u4", n, 24), zips):
        return {}
    first = dt.date.fromordinal(int.from_bytes(old[12:16], "little"))  # of the days in it
    col = (day0 - first).days - 1
    if not 0 <= col <= DAYS:
        return {}
    codes = np.frombuffer(old, np.uint8, offset=24 + n * 4).reshape(2, DAYS + 1, n)
    steps = np.frombuffer(old, "<f4", 2, 16)
    return {k: np.where(codes[x, col] == 0, np.nan, ((codes[x, col] - 1.0) * steps[x]) ** 2) for x, k in enumerate(("precip", "snow"))}


def write_zips(path, amounts, zips, day0, now, old):
    """Little-endian: float64 time made (ms), uint32 count, uint32 first day (Python's date ordinal: the day before day0),
    float32 step for rain and for snow, count uint32 zips, then one uint8 per zip for each day's rain (mm), then each day's
    snow (cm): 0 = no data, else ((value - 1) * step) squared."""
    before = day_before(old, zips, day0)
    none = np.full(len(zips), np.nan)
    roots = [np.sqrt(np.vstack([before.get(k, none), amounts[k]])) for k in ("precip", "snow")]
    steps = [max(0.02, float(np.nanmax(v)) / 254) if not np.isnan(v).all() else 0.02 for v in roots]
    steps = np.array(steps, "<f4") * np.float32(1.0001)  # so rounding can't pass 255
    with open(path, "wb") as f:
        f.write(np.array([now.timestamp() * 1000], "<f8").tobytes() + np.array([len(zips), day0.toordinal() - 1], "<u4").tobytes())
        f.write(steps.tobytes() + zips.astype("<u4").tobytes())
        for v, step in zip(roots, steps):
            f.write(np.where(np.isnan(v), 0, np.rint(np.nan_to_num(v) / step) + 1).astype(np.uint8).tobytes())


def main():
    dest = sys.argv[1]
    os.makedirs(dest, exist_ok=True)
    regions = json.load(open(os.path.join(live.MAP, "meta.json")))["regions"]
    names = json.load(open(os.path.join(HERE, "timezones", "names.json")))
    now = dt.datetime.now(UTC)
    day0 = now.astimezone(ZoneInfo("America/New_York")).date()
    got, time = {}, None
    for region, r in regions.items():
        try:
            got[region], newest = region_days(region, r, now, names, day0)
            time = time or newest
        except Exception:
            if region == "conus":
                raise
            traceback.print_exc()
    stamp = f"{now:%Y%m%d%H%M}"
    days = [str(day0 + dt.timedelta(days=d)) for d in range(DAYS)]
    add_uv(got, regions, days)
    sail = {}
    for region in nautical.BOX:
        try:
            sail[region] = afternoon_wind(region, now, day0)
        except Exception:  # the other layers don't need it
            traceback.print_exc()
    layers, end = {}, 0

    def put(pngs):
        """Adds pictures to the pack and gives their names."""
        nonlocal end
        files = []
        for png in pngs:
            pack.write(png)
            files.append(f"fcst-{stamp}_{end}-{end + len(png) - 1}")
            end += len(png)
        return files

    with cf.ThreadPoolExecutor(4) as pool, open(os.path.join(dest, f"fcst-{stamp}.bin"), "wb") as pack:
        for layer, (how, pngs) in zip(LAYERS, pool.map(lambda k: pictures(k, [g[k] for g in got.values()]), LAYERS)):
            layers[layer] = {**how, "files": put(pngs)}
        if "conus" in sail:
            winds, gusts = nautical.pictures(sail)
            layers["sail"] = {"step": nautical.STEP, "files": put(winds), "gusts": put(gusts), "regions": nautical.places(sail)}
    amounts, zips = at_zips(got, regions, ["precip", "snow"])
    try:
        try:
            old = live.get(ZIP_RAIN)
        except urllib.error.HTTPError:
            old = live.get(ZIP_RAIN_FIRST)
    except Exception as err:  # not there yet, or it's just being replaced
        print("no earlier zip-rain.bin:", err)
        old = b""
    write_zips(os.path.join(dest, "zip-rain.bin"), amounts, zips, day0, now, old)
    y, at = 0, {}
    for region, g in got.items():
        _, rows, cols = g["hi"].shape
        at[region] = {"rows": rows, "cols": cols, "y": y}
        y += rows
    meta = {"time": int(time.timestamp() * 1000), "days": days, "regions": at, "layers": layers}
    json.dump(meta, open(os.path.join(dest, "forecast-grid.json"), "w"), separators=(",", ":"))


if __name__ == "__main__":
    main()
