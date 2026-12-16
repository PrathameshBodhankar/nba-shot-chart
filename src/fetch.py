"""Download shot-level data from stats.nba.com and cache it as CSV.

One API call to the ShotChartDetail endpoint returns two tables:
  1. every field-goal attempt by the player (location, make/miss, zone labels)
  2. league-wide FGA/FGM/FG% for each official shot zone that season

We save both to data/raw/ so charts can be re-drawn without touching the API.

Usage (from the project root):
    python -m src.fetch "Stephen Curry"            # current season
    python -m src.fetch "Stephen Curry" 2024-25    # a past season
"""
from __future__ import annotations

import sys
import time
import unicodedata
from datetime import date
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import shotchartdetail
from nba_api.stats.static import players

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# A note on headers: stats.nba.com stalls requests it thinks come from a bot.
# The usual advice is to send a hand-written browser User-Agent, but in testing
# (Dec 2026) a custom header set made every request hang, while nba_api's own
# built-in headers answered in under a second. nba_api keeps those headers up to
# date, so we rely on them and only add a timeout and retries on top.

# A finished season never changes, so its cache is kept forever. The current
# season gains games every night, so its cache is re-downloaded after this long.
CURRENT_SEASON_MAX_AGE = 12 * 60 * 60  # seconds

TIMEOUT = 60       # seconds per request
RETRIES = 4        # attempts before giving up
BACKOFF = 3        # seconds; wait grows 3, 6, 9...


def current_season(today: date | None = None) -> str:
    """NBA season string for a date, e.g. '2026-27'.

    The regular season tips off in October, so October-December belong to the
    season that starts that year, and January-September to the one before.
    """
    today = today or date.today()
    start = today.year if today.month >= 10 else today.year - 1
    return f"{start}-{str(start + 1)[-2:]}"


def find_player(name: str) -> tuple[int, str]:
    """Look up a player's NBA ID and official full name by full name (case- and accent-insensitive, offline).

    "Luka Doncic" finds "Luka Dončić"; "jokic" finds "Nikola Jokić".
    Active players win ties, so "Anthony Davis" doesn't collide with retirees.
    """
    query = _plain(name)
    matches = [p for p in players.get_players() if query in _plain(p["full_name"])]
    exact = [p for p in matches if _plain(p["full_name"]) == query]
    matches = exact or matches
    matches = [p for p in matches if p["is_active"]] or matches
    if not matches:
        raise ValueError(f"No NBA player found matching {name!r}")
    if len(matches) > 1:
        names = ", ".join(p["full_name"] for p in matches)
        raise ValueError(f"{name!r} is ambiguous: {names}")
    return matches[0]["id"], matches[0]["full_name"]


def _plain(text: str) -> str:
    """Lower-case and strip accents: 'Dončić' -> 'doncic'."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower().strip()


def slug(name: str) -> str:
    return _plain(name).replace(" ", "_").replace(".", "").replace("'", "")


def _call_api(player_id: int, season: str, season_type: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Call ShotChartDetail with retries. Returns (shots, league_averages)."""
    for attempt in range(1, RETRIES + 1):
        try:
            resp = shotchartdetail.ShotChartDetail(
                team_id=0,                      # 0 = any team (handles mid-season trades)
                player_id=player_id,
                season_nullable=season,
                season_type_all_star=season_type,
                # The default, "PTS", returns only made shots. "FGA" returns
                # every attempt, makes and misses, which is what we need.
                context_measure_simple="FGA",
                timeout=TIMEOUT,
            )
            shots, league = resp.get_data_frames()
            return shots, league
        except Exception as exc:  # network errors, timeouts, bad JSON
            if attempt == RETRIES:
                raise RuntimeError(f"stats.nba.com failed after {RETRIES} attempts") from exc
            wait = BACKOFF * attempt
            print(f"  attempt {attempt} failed ({type(exc).__name__}); retrying in {wait}s")
            time.sleep(wait)
    raise AssertionError("unreachable")


def get_shots(
    player_name: str,
    season: str | None = None,
    season_type: str = "Regular Season",
    refresh: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (shots, league_averages) for a player-season, using the CSV cache.

    season defaults to the current season. Pass refresh=True to ignore the
    cache and re-download.
    """
    season = season or current_season()
    # Resolve the name first (offline) so "jokic" and "Nikola Jokić" share a cache file
    player_id, full_name = find_player(player_name)
    tag = f"{season}_{season_type.lower().replace(' ', '_')}"
    shots_path = RAW_DIR / f"shots_{slug(full_name)}_{tag}.csv"
    league_path = RAW_DIR / f"league_avg_{tag}.csv"

    if season == current_season() and shots_path.exists():
        age = time.time() - shots_path.stat().st_mtime
        refresh = refresh or age > CURRENT_SEASON_MAX_AGE

    if not refresh and shots_path.exists() and league_path.exists():
        return pd.read_csv(shots_path), pd.read_csv(league_path)

    print(f"Fetching {full_name} ({player_id}), {season} {season_type}...")
    shots, league = _call_api(player_id, season, season_type)
    if shots.empty:
        raise ValueError(f"No shots returned for {player_name} in {season} {season_type}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    shots.to_csv(shots_path, index=False)
    # League averages are the same for every player in a season, so one file
    # per season is enough; it is overwritten with identical data each time.
    league.to_csv(league_path, index=False)
    print(f"  saved {len(shots):,} shots -> {shots_path.relative_to(RAW_DIR.parent.parent)}")
    print(f"  saved {len(league)} league zones -> {league_path.relative_to(RAW_DIR.parent.parent)}")
    return shots, league


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    name = args[0] if args else "Stephen Curry"
    season = args[1] if len(args) > 1 else None
    get_shots(name, season, refresh="--refresh" in sys.argv)
