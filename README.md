# Gladskies map data

Builds the pictures behind the weather map on [gladskies.com](https://gladskies.com) from NOAA, National Weather Service and EPA
data, and puts them on this repository's [live-data release](../../releases/tag/live-data), where the site reads them.

| Workflow | Every | Makes |
| --- | --- | --- |
| `live-grid.yml` | 15 minutes | current temperature, feels like, humidity, wind, gusts, UV and clouds |
| `live-day.yml` | half hour | today's Gladskies score and air quality |
| `forecast-map.yml` | hour | the next 7 days, and the next hours |

`live-grid.yml` starts the others and its own next run, because GitHub starts scheduled runs late.

## Settings this repository needs

- **Public**, so the site can read the files.
- An environment named `live-map-timer` (Settings > Environments) with a 12-minute wait timer.
- A secret named `SCORE_FORMULA` (Settings > Secrets and variables > Actions). The formula is private: never print it, and don't
  add anything here that describes it.

`scripts/live-feels-uv.mjs` and `scripts/day-uv.mjs` are bundled from the site's own code. Change them there and bundle them again.
