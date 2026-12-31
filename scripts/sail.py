"""What the Nautical wind's builders share (build-hourly.py, build-forecast.py, build-sail.py): its squares, reading NOAA's
wind for them, and its pictures."""
import importlib.util, io, os
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("live_day_sail", os.path.join(HERE, "build-live-day.py"))
live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)

# Each region's edges (north, south, west, east), well out to sea. Alaska's and the lower 48's don't overlap.
BOX = {"conus": (52.5, 21.5, -129.7, -61), "ak": (73, 49, -179.2, -129.825), "hi": (25, 16.5, -164, -151), "pr": (19.5, 17, -68, -64)}
GRID = {"conus": (24, 19), "ak": (18, 9), "hi": (36, 36), "pr": (45, 45)}  # rows and columns a degree, about 5 km
STEP = 0.5  # knots between two grays of the wind
VARIES = 36  # stands for no usual direction
KNOT = 0.514444  # m/s
FIELDS = (":WIND:10 m above ground:", ":GUST:10 m above ground:", ":WDIR:10 m above ground:")  # in the National Blend


def size(region):
    north, south, west, east = BOX[region]
    return round((north - south) * GRID[region][0]), round((east - west) * GRID[region][1])


class Water:
    """A region's squares on and near the water (scripts/water/, from build-water.py)."""

    def __init__(self, region):
        north, south, west, east = BOX[region]
        self.rows, self.cols = size(region)
        self.j, self.i = np.nonzero(np.asarray(Image.open(os.path.join(HERE, "water", f"{region}.png"))))
        self.lat = north - (self.j + 0.5) * (north - south) / self.rows
        self.lon = west + (self.i + 0.5) * (east - west) / self.cols
        self.near = None

    def find(self, lat, lon):
        """Remembers which of a source's spots each square is nearest to."""
        dist, self.near = cKDTree(live.xyz(lat, lon)).query(live.xyz(self.lat, self.lon), workers=-1)
        self.far = dist > 6

    def read(self, raw):
        """(squares, 3) of wind and gust (knots) and where it comes from (degrees), from the Blend's three messages."""
        if self.near is None:
            self.find(*live.decode(raw[0], True)[1:])
        wind, gust, come = (live.decode(x)[self.near] for x in raw)
        v = np.stack([wind / KNOT, np.maximum(gust, wind) / KNOT, come % 360], -1)
        v[self.far | np.isnan(v).any(-1)] = np.nan
        return v

    def lay(self, v):
        out = np.full((self.rows, self.cols, 3), np.nan, np.float32)
        out[self.j, self.i] = v
        return out


def places(grids):
    """{region: its rows, cols, first line in the pictures, and edges}"""
    y, out = 0, {}
    for region, g in grids.items():
        rows, cols = g.shape[1:3]
        out[region] = {"rows": rows, "cols": cols, "y": y, **dict(zip(("north", "south", "west", "east"), BOX[region]))}
        y += rows
    return out


def pictures(grids, step=STEP):
    """Two pictures for each time, with the regions stacked in them. The first has the wind (0 = no data, else 1 + knots /
    step) and below it, on as many lines, where it comes from in steps of 10 degrees, as the Blend has it (VARIES = no
    usual direction). The second has the gusts (0 = no data, else 1 + knots): only a tap on the map asks for it.
    grids: {region: (times, rows, cols, 3)} of wind, gust and direction; a direction below 0 is none."""
    winds, gusts = [], []
    for h in range(len(next(iter(grids.values())))):
        planes = np.zeros((3, sum(g.shape[1] for g in grids.values()), max(g.shape[2] for g in grids.values())), np.uint8)
        y = 0
        for g in grids.values():
            v = np.nan_to_num(g[h])
            none = np.isnan(g[h]).any(-1)
            come = np.where(v[..., 2] < 0, VARIES, np.rint(v[..., 2] / 10) % 36)
            for plane, code in zip(planes, (np.rint(v[..., 0] / step) + 1, come, np.rint(v[..., 1]) + 1)):
                plane[y : y + g.shape[1], : g.shape[2]] = np.where(none, 0, np.clip(code, 0, 255))
            y += g.shape[1]
        for out, img in ((winds, np.concatenate(planes[:2])), (gusts, planes[2])):
            png = io.BytesIO()
            Image.fromarray(img).save(png, "PNG", optimize=True)
            out.append(png.getvalue())
    return winds, gusts
