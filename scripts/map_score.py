"""The Gladskies score on numpy arrays. Its formula is private: it comes from this repository's SCORE_FORMULA secret, and
nothing here says what's in it. Without the secret there's no score to draw."""
import base64, os, zlib

_packed = os.environ.pop("SCORE_FORMULA", "")
if not _packed:
    raise SystemExit("The SCORE_FORMULA secret is missing: add it under Settings > Secrets and variables > Actions.")
try:
    _made = {}
    exec(compile(zlib.decompress(base64.b64decode(_packed)), "<score>", "exec"), _made)
    _day, _hour = _made["day_score"], _made["hour_score"]
except Exception:
    raise SystemExit("The SCORE_FORMULA secret can't be read: paste it again, all on one line.") from None
os.environ["SCORE_FORMULA"] = _packed  # for the processes a build starts


def _quiet(f):
    def run(*values):
        try:
            return f(*values)
        except Exception as err:  # logs here are public, so say only what kind of error it was
            raise RuntimeError(f"score: {type(err).__name__}") from None
    return run


day_score = _quiet(_day)  # hi_f, low_f, dew_f, rain_pct, rain_mm, cloud, mph
hour_score = _quiet(_hour)  # temp_f, dew_f, rain_pct, rain_mm, cloud, mph, sun
