"""Shot charts: v1 scatter, v2 hexbin, v3 polished.

Usage (from the project root):
    python -m src.chart "Luka Doncic"                       # polished chart, current season
    python -m src.chart "Nikola Jokic" --season 2024-25
    python -m src.chart "Luka Doncic" --all-versions        # also writes v1 and v2
    python -m src.chart "Luka Doncic" --title "Your own headline"
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files; no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize

from src.court import BASELINE_Y, COURT_HALF_WIDTH, FT, draw_court
from src.fetch import current_season, get_shots, slug

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
ZONE_KEYS = ["SHOT_ZONE_BASIC", "SHOT_ZONE_AREA", "SHOT_ZONE_RANGE"]

# --- hex grid --------------------------------------------------------------
# 20 hexes across the 50-ft court = 2.5-ft hexes. Small enough to show where a
# player likes to shoot; big enough that a ~500-shot sample gives most hexes
# several shots, so hex SIZE has a real range to show.
HEX_NX = 20
HEX_WIDTH = 2 * COURT_HALF_WIDTH / HEX_NX
# matplotlib's hex rows are sqrt(3) x width apart when the hexagons are regular
HEX_ROW = np.sqrt(3) * HEX_WIDTH
HEX_NY = 10
EXTENT = (-COURT_HALF_WIDTH, COURT_HALF_WIDTH, BASELINE_Y, BASELINE_Y + HEX_NY * HEX_ROW)
# Show 40 ft of floor from the baseline: deep pull-up threes (Luka, Curry, Lillard)
# land around 30-34 ft from the hoop. Hexes are only drawn if they fit fully
# inside the view, and heaves beyond that are counted but not drawn.
SHOW_Y_MAX = BASELINE_Y + 40 * FT
VIEW_Y_MIN = BASELINE_Y - 5

# --- colour ------------------------------------------------------------------
# Diverging scale: two opposite hues (cool blue = below league, warm red =
# above) meeting at a neutral grey, so "league average" reads as "nothing to
# see". The range is clipped at +/-10 FG% points: beyond that, a zone is simply
# "much better / much worse", and a wider range would wash out the middle.
DIFF_LIMIT = 0.10

# Shrinkage strength, in "phantom shots" at league average added to each zone.
# A zone where the player took 5 shots is mostly luck; one with 200 is mostly
# skill. Blending each zone's FG% with K league-average shots pulls small
# samples towards grey (league average) and leaves big ones nearly untouched:
#   5 shots   -> 25% of the raw difference survives
#   50 shots  -> 77%
#   200 shots -> 93%
# This is the standard empirical-Bayes fix used across sports analytics.
SHRINK_K = 15

# Below this many attempts, the shot-diet strip shows "made of attempted"
# instead of a percentage and a comparison: "0% (-37)" from 2 shots is noise.
MIN_FGA_FOR_COMPARISON = 10
BLUE, RED = "#2f6db5", "#d4483b"


def diverging_cmap(mid: str) -> LinearSegmentedColormap:
    """Blue -> neutral -> red. `mid` should be a grey that suits the background."""
    return LinearSegmentedColormap.from_list("below_above", [BLUE, mid, RED])


THEMES = {
    # Light: for v2 and for print
    "light": dict(bg="#ffffff", court="#c8c8c8", text="#1a1a1a", muted="#6b6b6b", mid="#dcdcdc"),
    # Dark: for v3. Not pure black (harsh); the court sits just above the background.
    "dark": dict(bg="#141414", court="#3d3d3d", text="#f2f2f2", muted="#9a9a9a", mid="#5e5e5e"),
}


# =============================================================================
# Data preparation
# =============================================================================
def prepare(shots: pd.DataFrame, league: pd.DataFrame) -> pd.DataFrame:
    """Attach league-average and player FG% for each shot's zone.

    Adds columns:
      league_fg  league FG% in the shot's zone
      player_fg  this player's raw FG% in the same zone (all their attempts there)
      zone_fga   this player's attempts in the zone
      zone_diff  shrunk player FG% - league_fg: the number the hex colour shows
    """
    lg = league[ZONE_KEYS + ["FG_PCT"]].rename(columns={"FG_PCT": "league_fg"})
    df = shots.merge(lg, on=ZONE_KEYS, how="left")

    zone = df.groupby(ZONE_KEYS)["SHOT_MADE_FLAG"].agg(player_fg="mean", zone_fga="size")
    df = df.merge(zone.reset_index(), on=ZONE_KEYS, how="left")
    makes = df["player_fg"] * df["zone_fga"]
    shrunk_fg = (makes + SHRINK_K * df["league_fg"]) / (df["zone_fga"] + SHRINK_K)
    df["zone_diff"] = shrunk_fg - df["league_fg"]
    return df


def hex_bins(df: pd.DataFrame) -> pd.DataFrame:
    """Bin shots into a hexagonal grid.

    Returns one row per non-empty hex: centre (x, y), attempts, and the mean
    zone_diff of its shots. We let matplotlib's hexbin do the binning on a
    throwaway figure, then draw our own hexagons so we can size them freely.
    """
    plotted = df[df["LOC_Y"] < SHOW_Y_MAX]
    fig, ax = plt.subplots()
    kw = dict(gridsize=(HEX_NX, HEX_NY), extent=EXTENT, mincnt=1)
    counts = ax.hexbin(plotted.LOC_X, plotted.LOC_Y, **kw)
    diffs = ax.hexbin(plotted.LOC_X, plotted.LOC_Y, C=plotted.zone_diff,
                      reduce_C_function=np.mean, **kw)
    plt.close(fig)

    xy = counts.get_offsets()
    # Both calls use the same grid and mincnt, so their hexes line up row for row.
    bins = pd.DataFrame({
        "x": xy[:, 0], "y": xy[:, 1],
        "attempts": counts.get_array(),
        "zone_diff": diffs.get_array(),
    })
    # Drop hexes whose top would poke out of the view (they'd be drawn half-cut)
    return bins[bins.y + HEX_ROW / 3 <= SHOW_Y_MAX].reset_index(drop=True)


def hexagon(x: float, y: float, scale: float) -> np.ndarray:
    """Vertices of one pointy-top hexagon matching matplotlib's hexbin grid."""
    unit = np.array([[0.5, -0.5], [0.5, 0.5], [0, 1], [-0.5, 0.5], [-0.5, -0.5], [0, -1]])
    return np.array([x, y]) + unit * [HEX_WIDTH, HEX_ROW / 3] * scale


def size_scale(attempts: np.ndarray, cap: float) -> np.ndarray:
    """Map attempts to a hexagon scale factor (0..1).

    We size by AREA, not width: a hex with 4x the shots gets 4x the ink, which
    is what readers perceive. So scale (a length) goes with sqrt(attempts).
    `cap` stops the rim hex, which often has 10x more shots than anywhere
    else, from shrinking every other hex to a dot. A floor keeps single shots visible.
    """
    return np.clip(np.sqrt(attempts / cap), 0.25, 1.0)


# =============================================================================
# v1: scatter, to check the coordinates line up with the court
# =============================================================================
def plot_scatter(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6.6))
    draw_court(ax, color="#999999", y_max=SHOW_Y_MAX)
    made = df["SHOT_MADE_FLAG"] == 1
    # Green/red is what was asked for, and is fine for a debugging view, but it
    # is the classic colour-blind failure. So makes and misses also differ in
    # SHAPE (o vs x): never let colour carry meaning alone.
    ax.scatter(df.loc[~made, "LOC_X"], df.loc[~made, "LOC_Y"], marker="x", s=14,
               lw=1, color="#d62728", alpha=0.6, label=f"Miss ({(~made).sum()})")
    ax.scatter(df.loc[made, "LOC_X"], df.loc[made, "LOC_Y"], marker="o", s=14,
               color="#2ca02c", alpha=0.7, edgecolors="none", label=f"Make ({made.sum()})")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.set_title(f"{df.PLAYER_NAME.iloc[0]}: every shot (v1 coordinate check)", fontsize=11)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# v2: hexbin, size = frequency, colour = FG% vs league in that zone
# =============================================================================
def draw_hexes(ax, bins: pd.DataFrame, theme: dict, cap: float):
    """Draw sized, coloured hexagons. Returns the colormap norm for legends."""
    norm = Normalize(-DIFF_LIMIT, DIFF_LIMIT, clip=True)
    cmap = diverging_cmap(theme["mid"])
    scales = size_scale(bins["attempts"].to_numpy(), cap)
    polys = [hexagon(x, y, s) for x, y, s in zip(bins.x, bins.y, scales)]
    coll = PolyCollection(
        polys, facecolors=cmap(norm(bins["zone_diff"])),
        # A thin background-coloured edge separates neighbouring hexes
        edgecolors=theme["bg"], linewidths=0.6, zorder=2,
    )
    ax.add_collection(coll)
    return cmap, norm


def default_cap(bins: pd.DataFrame) -> float:
    """Attempts at which a hex reaches full size.

    The 97th-percentile hex: only the true hot spots are full size, so a rim
    with 80 attempts looks very different from an elbow with 7.
    """
    return max(4.0, float(np.percentile(bins["attempts"], 97)))


def plot_hexbin(df: pd.DataFrame, path: Path) -> None:
    theme = THEMES["light"]
    bins = hex_bins(df)
    fig, ax = plt.subplots(figsize=(7, 7))
    draw_court(ax, color=theme["court"], y_max=SHOW_Y_MAX)
    cmap, norm = draw_hexes(ax, bins, theme, default_cap(bins))
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                        orientation="horizontal", fraction=0.04, pad=0.02)
    cbar.set_label("FG% vs league average in zone (percentage points)")
    cbar.set_ticks([-0.10, -0.05, 0, 0.05, 0.10], labels=["-10", "-5", "0", "+5", "+10"])
    ax.set_title(f"{df.PLAYER_NAME.iloc[0]}: hex size = frequency, colour = FG% vs league (v2)",
                 fontsize=10)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# v3: polished
# =============================================================================
# Five shot families a basketball reader thinks in. Built from the NBA's own
# zone labels, so they line up exactly with the league table.
# key: (short label for the strip, phrase for the headline, points per make)
FAMILY_INFO = {
    "rim": ("At the rim", "at the rim", 2),
    "paint": ("Paint", "in the paint", 2),
    "mid": ("Mid-range", "from mid-range", 2),
    "corner3": ("Corner 3", "from the corners", 3),
    "break3": ("Above-break 3", "from above the break", 3),
}
ZONE_TO_FAMILY = {
    "Restricted Area": "rim",
    "In The Paint (Non-RA)": "paint",
    "Mid-Range": "mid",
    "Left Corner 3": "corner3",
    "Right Corner 3": "corner3",
    "Above the Break 3": "break3",
}


@dataclass
class Family:
    label: str
    where: str
    fga: int
    share: float             # share of the player's shots
    fg: float
    league_fg: float
    points_vs_league: float  # extra points vs a league-average shooter on the same shots


def family_summary(df: pd.DataFrame, league: pd.DataFrame) -> list[Family]:
    """Summarise the player's shooting by shot family, versus league average.

    These are the raw, unshrunk numbers: text on the chart states facts.
    (Only the hex colours use the shrunk estimate.)
    """
    lg = league.assign(fam=league.SHOT_ZONE_BASIC.map(ZONE_TO_FAMILY)).dropna(subset=["fam"])
    d = df.assign(fam=df.SHOT_ZONE_BASIC.map(ZONE_TO_FAMILY)).dropna(subset=["fam"])
    total = len(d)
    out = []
    for key, (label, where, pts) in FAMILY_INFO.items():
        g = d[d.fam == key]
        lgf = lg[lg.fam == key]
        league_fg = lgf.FGM.sum() / lgf.FGA.sum()
        if g.empty:
            out.append(Family(label, where, 0, 0.0, float("nan"), league_fg, 0.0))
            continue
        # Expected makes use the league rate for each shot's exact zone.
        extra = ((g.SHOT_MADE_FLAG - g.league_fg) * pts).sum()
        out.append(Family(label, where, len(g), len(g) / total,
                          g.SHOT_MADE_FLAG.mean(), league_fg, extra))
    return out


def auto_headline(name: str, families: list[Family]) -> str:
    """A takeaway title from the data: the shot family that matters most.

    Picks the family where the player adds the most points over a league-
    average shooter taking the same shots. If they are below average
    everywhere, names where it costs them most instead. Override with --title
    when you can write something sharper.
    """
    last = name.split()[-1]
    best = max(families, key=lambda f: f.points_vs_league)
    if best.points_vs_league > 0:
        return f"{last} does his damage {best.where}"
    worst = min(families, key=lambda f: f.points_vs_league)
    return f"{last}'s shot is costing him {worst.where}"


def headline_detail(families: list[Family], headline: str) -> str:
    """One line of evidence for the headline, e.g. '41% on 210 shots vs 35% league'."""
    f = next((f for f in families if f.where in headline), None)
    if f is None:
        return ""
    sign = "+" if f.points_vs_league >= 0 else "−"
    return (f"{f.fg:.0%} on {f.fga} shots {f.where} vs {f.league_fg:.0%} league average "
            f"({sign}{abs(f.points_vs_league):.0f} pts over an average shooter)")


def plot_polished(
    df: pd.DataFrame,
    league: pd.DataFrame,
    season: str,
    path: Path,
    title: str | None = None,
    credit: str = "Data: NBA.com Stats via nba_api",
    theme_name: str = "dark",
) -> None:
    theme = THEMES[theme_name]
    name = df.PLAYER_NAME.iloc[0]
    families = family_summary(df, league)
    title = title or auto_headline(name, families)
    games = df.GAME_ID.nunique()
    last_date = pd.to_datetime(str(df.GAME_DATE.max()), format="%Y%m%d")
    through = f" (through {last_date:%b} {last_date.day})" if season == current_season() else ""

    bins = hex_bins(df)
    cap = default_cap(bins)

    # --- layout, in inches -------------------------------------------------
    # Size the court axes to the court's exact aspect ratio, then stack the
    # header above and the legends/footer below. Working in inches (not figure
    # fractions) is what removes dead space: nothing is left for matplotlib to
    # "fit" by shrinking the court.
    W, MARGIN = 8.0, 0.4
    court_w = W - 2 * MARGIN
    court_h = court_w * (SHOW_Y_MAX - VIEW_Y_MIN) / (2 * COURT_HALF_WIDTH + 10)
    HEADER, STRIP, LEGEND, FOOTER = 1.45, 0.95, 0.8, 0.5
    H = HEADER + court_h + STRIP + LEGEND + FOOTER
    fig = plt.figure(figsize=(W, H), facecolor=theme["bg"])

    def at(x_in, y_from_top_in):
        """Figure-fraction coords from inches (x from left, y from top)."""
        return x_in / W, 1 - y_from_top_in / H

    ax = fig.add_axes([MARGIN / W, (STRIP + LEGEND + FOOTER) / H, court_w / W, court_h / H],
                      facecolor=theme["bg"])
    draw_court(ax, color=theme["court"], lw=1.0, y_max=SHOW_Y_MAX)
    cmap, norm = draw_hexes(ax, bins, theme, cap)

    # --- header: takeaway title, then the facts that frame it ---------------
    # Hierarchy by size and colour only: one bold line in full-strength text,
    # supporting lines smaller and muted. No boxes, rules or logos.
    fig.text(*at(MARGIN, 0.35), title, fontsize=20, fontweight="bold",
             color=theme["text"], va="top")
    fig.text(*at(MARGIN, 0.85), f"{name} · {season} regular season{through} · "
             f"{len(df):,} shots in {games} games", fontsize=10.5, color=theme["muted"], va="top")
    detail = headline_detail(families, title)
    if detail:
        fig.text(*at(MARGIN, 1.1), detail, fontsize=10.5, color=theme["muted"], va="top")

    # --- shot diet: where the shots come from, and how they go in -----------
    _diet_strip(fig, theme, families, cmap, norm,
                x0=MARGIN / W, y0=(LEGEND + FOOTER + 0.05) / H,
                w=court_w / W, h=(STRIP - 0.2) / H)

    # --- legends: size and colour, side by side under the court -------------
    legend_y = (FOOTER + 0.12) / H
    _size_legend(fig, theme, cap, x0=MARGIN / W, y0=legend_y)
    _color_legend(fig, theme, cmap, norm, x0=0.55, y0=legend_y)

    # --- footer: method note and source --------------------------------------
    fig.text(*at(MARGIN, H - 0.3), "Colour compares FG% in each NBA shot zone with the league "
             f"average for that zone; zones with few attempts are pulled toward average.",
             fontsize=7.5, color=theme["muted"])
    fig.text(*at(MARGIN, H - 0.12), credit, fontsize=7.5, color=theme["muted"])

    fig.savefig(path, dpi=200, facecolor=theme["bg"])
    plt.close(fig)


def _diet_strip(fig, theme, families, cmap, norm, x0, y0, w, h):
    """Five columns, one per shot family: share of shots, then FG% vs league.

    A thin rule above each column is as wide as that family's share of shots,
    so the strip doubles as a tiny bar chart of the shot diet.
    """
    col_w = w / len(families)
    for i, f in enumerate(families):
        cx = x0 + i * col_w
        ax = fig.add_axes([cx, y0, col_w * 0.92, h], facecolor=theme["bg"])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        # share-of-shots bar: full column width = 60% of shots
        ax.add_patch(plt.Rectangle((0, 0.93), 1, 0.05, color=theme["court"], lw=0))
        ax.add_patch(plt.Rectangle((0, 0.93), min(f.share / 0.6, 1), 0.05,
                                   color=theme["muted"], lw=0))
        ax.text(0, 0.74, f.label, fontsize=9, color=theme["text"], va="center",
                fontweight="bold")
        share = f"{f.share:.0%}" if f.share >= 0.005 or f.fga == 0 else "<1%"
        ax.text(0, 0.50, f"{share} of shots", fontsize=8.5, color=theme["muted"],
                va="center")
        if f.fga < MIN_FGA_FOR_COMPARISON:
            # Too few shots to compare honestly: state the raw count instead
            if f.fga:
                ax.text(0, 0.22, f"{round(f.fg * f.fga)} of {f.fga}", fontsize=8.5,
                        color=theme["muted"], va="center")
            continue
        diff = f.fg - f.league_fg
        sign = "+" if diff >= 0 else "−"
        # colour chip uses the same (shrunk) scale as the hexes
        shrunk = (f.fg * f.fga + SHRINK_K * f.league_fg) / (f.fga + SHRINK_K) - f.league_fg
        ax.add_patch(plt.Rectangle((0, 0.14), 0.07, 0.17, color=cmap(norm(shrunk)), lw=0))
        ax.text(0.11, 0.22, f"{f.fg:.0%} FG  ({sign}{abs(diff) * 100:.0f})",
                fontsize=8.5, color=theme["text"], va="center")


def _size_legend(fig, theme, cap, x0, y0):
    """Three hexes of increasing size, labelled with the shots they stand for."""
    ax = fig.add_axes([x0, y0, 0.36, 0.06], facecolor=theme["bg"])
    ax.set_xlim(0, 10)
    ax.set_ylim(-HEX_ROW * 0.55, HEX_ROW * 0.55)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    samples = [1, max(2, round(cap / 2)), round(cap)]
    span = 3 * HEX_WIDTH * 1.6
    for i, n in enumerate(samples):
        x = HEX_WIDTH * 0.6 + i * HEX_WIDTH * 1.6
        ax.add_patch(plt.Polygon(hexagon(x, 0, size_scale(np.array([n]), cap)[0]),
                                 color=theme["muted"]))
    ax.set_xlim(0, span + HEX_WIDTH * 4.5)
    ax.text(span + HEX_WIDTH * 0.2, 0,
            f"Shot frequency\n{samples[0]}, {samples[1]}, {samples[2]}+ attempts",
            fontsize=8, color=theme["text"], va="center", linespacing=1.4)


def _color_legend(fig, theme, cmap, norm, x0, y0):
    """Horizontal colour bar labelled in plain words at the ends."""
    cax = fig.add_axes([x0, y0 + 0.02, 0.40, 0.012])
    gradient = np.linspace(-DIFF_LIMIT, DIFF_LIMIT, 256)[None, :]
    cax.imshow(gradient, aspect="auto", cmap=cmap, norm=norm,
               extent=(-DIFF_LIMIT, DIFF_LIMIT, 0, 1))
    cax.set_yticks([])
    cax.set_xticks([-0.10, 0, 0.10], labels=["−10 pts", "League avg", "+10 pts"])
    cax.tick_params(colors=theme["muted"], labelsize=7.5, length=0, pad=4)
    for s in cax.spines.values():
        s.set_visible(False)
    cax.set_title("FG% vs league average in zone", fontsize=8, color=theme["text"],
                  loc="left", pad=5)


# =============================================================================
# Entry point
# =============================================================================
def make_charts(
    player: str,
    season: str | None = None,
    title: str | None = None,
    all_versions: bool = False,
    theme: str = "dark",
) -> list[Path]:
    """Fetch (or load cached) data and write the chart(s). Returns file paths."""
    season = season or current_season()
    shots, league = get_shots(player, season)
    df = prepare(shots, league)
    name = slug(df.PLAYER_NAME.iloc[0])
    OUTPUT_DIR.mkdir(exist_ok=True)

    paths = []
    if all_versions:
        paths.append(OUTPUT_DIR / f"{name}_{season}_v1_scatter.png")
        plot_scatter(df, paths[-1])
        paths.append(OUTPUT_DIR / f"{name}_{season}_v2_hexbin.png")
        plot_hexbin(df, paths[-1])
    suffix = "" if theme == "dark" else f"_{theme}"
    paths.append(OUTPUT_DIR / f"{name}_{season}_v3{suffix}.png")
    plot_polished(df, league, season, paths[-1], title=title, theme_name=theme)
    return paths


def main() -> None:
    p = argparse.ArgumentParser(description="Make an NBA shot chart for any player.")
    p.add_argument("player", help='Full name, e.g. "Luka Doncic" (accents optional)')
    p.add_argument("--season", help="e.g. 2024-25 (default: current season)")
    p.add_argument("--title", help="Override the auto-generated headline")
    p.add_argument("--theme", choices=THEMES, default="dark")
    p.add_argument("--all-versions", action="store_true", help="Also write v1 and v2")
    a = p.parse_args()
    for path in make_charts(a.player, a.season, a.title, a.all_versions, a.theme):
        print(f"saved {path.relative_to(OUTPUT_DIR.parent)}")


if __name__ == "__main__":
    main()
