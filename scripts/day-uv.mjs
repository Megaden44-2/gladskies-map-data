// Bundled from the site's own code, so the map and the pages agree. Do not edit here: see README.md.
// scripts/day-uv.mjs
import { readFileSync, writeFileSync } from "node:fs";

// worker/air.js
var MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
var MONTH_MID = MONTH_DAYS.reduce((acc, d, i) => (acc.push((i ? acc[i - 1] + MONTH_DAYS[i - 1] / 2 : 0) + d / 2), acc), []);


// worker/climate.js
var DATA_VERSION = 7;
var MONTH_DAYS2 = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
var MONTH_START = MONTH_DAYS2.reduce((acc, d, i) => (acc.push(i ? acc[i - 1] + MONTH_DAYS2[i - 1] : 0), acc), []);
function dayIndex(isoDate) {
  const month = Number(isoDate.slice(5, 7)) - 1;
  const day = Number(isoDate.slice(8, 10));
  if (month === 1 && day === 29) return -1;
  return MONTH_START[month] + day - 1;
}
var OZONE_40N = [332, 333, 346, 350, 336, 314, 304, 297, 285, 280, 282, 297];
var OZONE_PER_DEG = [4.5, 4.5, 4.6, 3.8, 2.2, 2.2, 2, 1.1, 0.4, 0.9, 2.7, 3.1];
var UV_SUN = 2.581;
function clearSkyUv(i, latDeg, elevationM) {
  const rad = Math.PI / 180;
  const doy = i + 1;
  const decl = 23.44 * Math.sin(2 * Math.PI * (284 + doy) / 365);
  const cosNoon = Math.cos((latDeg - decl) * rad);
  if (cosNoon <= 0) return 0;
  const m = (doy / 30.42 + 11.5) % 12;
  const between = (xs) => xs[Math.floor(m)] * (1 - m % 1) + xs[(Math.floor(m) + 1) % 12] * (m % 1);
  const ozone = between(OZONE_40N) + between(OZONE_PER_DEG) * (Math.min(65, latDeg) - 40);
  const distance = 1 + 0.033 * Math.cos(2 * Math.PI * doy / 365);
  return 10.86 * (1 + 0.131 * Math.max(0, elevationM || 0) / 1e3) * (300 / ozone) ** 1.23 * distance * cosNoon ** UV_SUN;
}
function uvEstimate(i, latDeg, elevationM, cloudPct) {
  if (cloudPct == null || Number.isNaN(cloudPct)) return null;
  return clearSkyUv(i, latDeg, elevationM) * (1 - 0.487 * (Math.max(0, Math.min(100, cloudPct)) / 100) ** 5.42);
}
var SNOW_RATIO = 10 / 7;



// worker/nws.js
var RAD = Math.PI / 180;
var solarDay = (date) => {
  const i = dayIndex(date);
  return i < 0 ? 58 : i;
};
function peakUv(date, lat, elevation, cloud) {
  return uvEstimate(solarDay(date), lat, elevation, cloud ?? 50);
}

// scripts/day-uv.mjs
var dir = process.argv[2];
var read = (name) => {
  const b = readFileSync(`${dir}/${name}.f32`);
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
};
for (const r of JSON.parse(readFileSync(`${dir}/job.json`))) {
  const cloud = read(`${r.name}-cloud`), height = read(`${r.name}-height`);
  const cells = r.rows * r.cols;
  const uv = cloud.map((c, i) => {
    if (Number.isNaN(c)) return NaN;
    const lat = r.north - (Math.floor(i % cells / r.cols) + 0.5) * (r.north - r.south) / r.rows;
    return peakUv(r.dates[Math.floor(i / cells)], lat, height[i % cells], c) ?? NaN;
  });
  writeFileSync(`${dir}/${r.name}-uv.f32`, Buffer.from(uv.buffer));
}
