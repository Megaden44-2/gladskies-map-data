// Bundled from the site's own code, so the map and the pages agree. Do not edit here: see README.md.
// scripts/live-feels-uv.mjs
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
var SNOW_RATIO = 10 / 7;



// worker/nws.js
var RAD = Math.PI / 180;
function sunAt(ms) {
  const d = new Date(ms);
  const doy = Math.floor((ms - Date.UTC(d.getUTCFullYear(), 0, 1)) / 864e5) + 1;
  const g = 2 * Math.PI / 365 * (doy - 1 + (d.getUTCHours() - 12) / 24);
  const eqTime = 229.18 * (75e-6 + 1868e-6 * Math.cos(g) - 0.032077 * Math.sin(g) - 0.014615 * Math.cos(2 * g) - 0.040849 * Math.sin(2 * g));
  const decl = 6918e-6 - 0.399912 * Math.cos(g) + 0.070257 * Math.sin(g) - 6758e-6 * Math.cos(2 * g) + 907e-6 * Math.sin(2 * g) - 2697e-6 * Math.cos(3 * g) + 148e-5 * Math.sin(3 * g);
  return { decl, eqTime };
}
function sunAltitude(ms, lat, lon) {
  const { decl, eqTime } = sunAt(ms);
  const d = new Date(ms);
  const minutes = d.getUTCHours() * 60 + d.getUTCMinutes() + eqTime + 4 * lon;
  const ha = (minutes / 4 - 180) * RAD;
  const cosZ = Math.sin(lat * RAD) * Math.sin(decl) + Math.cos(lat * RAD) * Math.cos(decl) * Math.cos(ha);
  return 90 - Math.acos(Math.max(-1, Math.min(1, cosZ))) / RAD;
}
function feelsLike(t, dew, wind) {
  if (t == null) return null;
  if (t <= 10 && wind != null && wind > 4.8) {
    const v = wind ** 0.16;
    return 13.12 + 0.6215 * t - 11.37 * v + 0.3965 * t * v;
  }
  if (t >= 26.7 && dew != null) {
    const f = t * 1.8 + 32;
    const rh = 100 * Math.exp(17.625 * dew / (243.04 + dew) - 17.625 * t / (243.04 + t));
    const hi = -42.379 + 2.04901523 * f + 10.14333127 * rh - 0.22475541 * f * rh - 683783e-8 * f * f - 0.05481717 * rh * rh + 122874e-8 * f * f * rh + 85282e-8 * f * rh * rh - 199e-8 * f * f * rh * rh;
    return (Math.max(f, hi) - 32) / 1.8;
  }
  return t;
}
var solarDay = (date) => {
  const i = dayIndex(date);
  return i < 0 ? 58 : i;
};
function uvNow(ms, lat, lon, elevation, cloud) {
  const alt = sunAltitude(ms, lat, lon);
  if (alt <= 0) return 0;
  const i = solarDay(new Date(ms + lon * 24e4).toISOString().slice(0, 10));
  const { decl } = sunAt(ms);
  const noonAlt = 90 - Math.abs(lat - decl / RAD);
  const sun = Math.min(1, (Math.sin(alt * RAD) / Math.sin(Math.max(1, noonAlt) * RAD)) ** UV_SUN);
  return clearSkyUv(i, lat, elevation) * sun * (1 - 0.556 * ((cloud ?? 50) / 100) ** 2.87);
}
var round = (v, digits = 1) => v == null || Number.isNaN(v) ? null : Math.round(v * 10 ** digits) / 10 ** digits;
function uvAt(ms, lat, lon, elevation, cloud) {
  return round(uvNow(ms, lat, lon, elevation, cloud));
}

// scripts/live-feels-uv.mjs
var dir = process.argv[2];
var read = (name) => {
  const b = readFileSync(`${dir}/${name}.f32`);
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
};
for (const r of JSON.parse(readFileSync(`${dir}/job.json`))) {
  const [temp, dew, wind, cloud, height] = ["temp", "dew", "wind", "cloud", "height"].map((k) => read(`${r.name}-${k}`));
  const feels = new Float32Array(temp.length).fill(NaN);
  const uv = new Float32Array(temp.length).fill(NaN);
  for (let i = 0; i < temp.length; i++) {
    if (Number.isNaN(temp[i])) continue;
    const lat = r.north - (Math.floor(i / r.cols) + 0.5) * (r.north - r.south) / r.rows;
    const lon = r.west + (i % r.cols + 0.5) * (r.east - r.west) / r.cols;
    feels[i] = feelsLike(temp[i], dew[i], wind[i]);
    uv[i] = uvAt(r.time, lat, lon, height[i], cloud[i]) ?? NaN;
  }
  writeFileSync(`${dir}/${r.name}-feels.f32`, Buffer.from(feels.buffer));
  writeFileSync(`${dir}/${r.name}-uv.f32`, Buffer.from(uv.buffer));
}
