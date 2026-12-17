"""Head-to-head shot-chart Reel: two players on one split court.

Player A's shots are folded onto the LEFT half of the court, player B's onto
the RIGHT half, on the same scale. Two stacked courts would each be too small
to read on a phone; one split court keeps both at full size and puts the
comparison side by side. Folding (x -> |x|) gives up left-vs-right preference,
which matters little here; it keeps distance, angle and efficiency.

One continuous animation:
  1. question headline in, split court draws in
  2. both players' shots rain in at once, in the order they happened
  3. dots condense into hexes, which grow and take their colour
  4. a spotlight sweeps zone by zone; each zone's head-to-head row appears
  5. the finished picture holds

Usage (from the project root):
    python -m src.versus "Luka Doncic" "Shai Gilgeous-Alexander" --handle @you
"""
from __future__ import annotations

import argparse
import textwrap
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe

from src.chart import (
    COURT_HALF_WIDTH, DIFF_LIMIT, FAMILY_INFO, HEX_WIDTH, MIN_FGA_FOR_COMPARISON, OUTPUT_DIR,
    SHOW_Y_MAX, THEMES, VIEW_Y_MIN, ZONE_TO_FAMILY, Family, diverging_cmap, family_summary,
    hex_bins, hexagon, prepare, size_scale,
)
from src.court import BASELINE_Y, draw_court
from src.fetch import current_season, get_shots, slug
from src.reel import (
    H, HEAD_FONT, LABEL_FONT, NUM_FONT, W, export, font, fx, fy, mix, phase, swatch,
)

# --- layout (px from the top-left of the 1080x1920 frame) -----------------------
# A slightly narrower court than the single-player Reel buys room underneath
# for five head-to-head rows, all inside Instagram's safe area (y <= ~1520).
COURT_LEFT, COURT_W = 130, 820
COURT_TOP = 560
COURT_H = COURT_W * (SHOW_Y_MAX - VIEW_Y_MIN) / (2 * COURT_HALF_WIDTH + 10)
COURT_BOTTOM = COURT_TOP + COURT_H
MID_X = 540                       # the midline, in px

# --- timeline (seconds) ---------------------------------------------------------
T_RAIN, T_RAIN_END = 1.0, 7.0
T_MORPH = 7.2
T_COLOR = 8.6
T_ROWS = 10.0                      # spotlight sweeps zone by zone; rows appear
ROW_STEP = 0.6
T_VERDICT = T_ROWS + ROW_STEP * len(FAMILY_INFO) + 0.2   # back to the deciding zone
T_UNFOCUS = T_VERDICT + 4.0   # long enough for the spoken verdict
T_END = T_UNFOCUS + 2.6


# =============================================================================
# Data
# =============================================================================
@dataclass
class Side:
    """Everything one player contributes to the split court."""
    name: str
    last: str                 # surname, for the on-court label
    short: str                # what fans call him, for the headline
    df: pd.DataFrame          # chronological shots, folded coordinates in fold_x
    bins: pd.DataFrame        # hexes on the folded (right-hand) grid
    families: list[Family]
    sign: int                 # -1 = drawn on the left half, +1 = right half


def load_side(player: str, season: str, sign: int) -> Side:
    shots, league = get_shots(player, season)
    df = prepare(shots, league)   # zone comparisons use the TRUE side of the floor
    df = df.sort_values(["GAME_DATE", "GAME_ID", "PERIOD", "MINUTES_REMAINING",
                         "SECONDS_REMAINING"], ascending=[True, True, True, False, False])
    df = df.reset_index(drop=True)
    df["family"] = df.SHOT_ZONE_BASIC.map(ZONE_TO_FAMILY)

    # Fold onto the right half. The tiny nudge keeps shots at exactly x = 0
    # from tying between the two hex columns either side of the midline.
    folded = df.assign(LOC_X=df.LOC_X.abs() + 0.01)
    bins = hex_bins(folded)
    bins["share"] = bins.attempts / len(df)   # size by share of HIS shots, not count

    # Shot -> hex (nearest centre) and hex -> family (majority of its shots)
    sx, sy = folded.LOC_X.to_numpy(float), folded.LOC_Y.to_numpy(float)
    d2 = (sx[:, None] - bins.x.to_numpy()[None]) ** 2 + (sy[:, None] - bins.y.to_numpy()[None]) ** 2
    ok = (sy < SHOW_Y_MAX) & (np.sqrt(d2.min(axis=1)) < HEX_WIDTH)
    df["hex"] = np.where(ok, d2.argmin(axis=1), -1)
    df["fold_x"] = folded.LOC_X
    fam = df[df.hex >= 0].groupby("hex")["family"].agg(lambda s: s.mode().iat[0])
    bins["family"] = fam.reindex(range(len(bins))).to_numpy()

    name = df.PLAYER_NAME.iloc[0]
    return Side(name, name.split()[-1], short_name(name), df, bins,
                family_summary(df, league), sign)


def short_name(full: str) -> str:
    """Headline name: the surname, or initials for a long hyphenated surname.

    "Luka Dončić" -> "Dončić"; "Shai Gilgeous-Alexander" -> "SGA", which is
    also what fans call him. A long single surname ("Antetokounmpo") stays:
    it still fits, and initials nobody uses would read as a typo.
    Override with --title when a nickname is better ("Giannis").
    """
    last = full.split()[-1]
    if "-" not in last or len(last) <= 12:
        return last
    return "".join(part[0] for part in full.replace("-", " ").split()).upper()


def battle_family(a: Side, b: Side) -> int:
    """The shot family worth asking about: central to BOTH games, and they differ.

    A head-to-head question should be about what defines both players, so a
    family qualifies only if it is at least 15% of each player's shots (at a
    10% bar, "Giannis or Jokic from above the break?" won on a 4-point gap
    between two non-shooters). Among those, pick the biggest FG% gap, ties
    going to the family they shoot most combined. If none qualifies, take
    the one they share most.
    """
    keys = range(len(FAMILY_INFO))
    fa, fb = a.families, b.families
    both = [i for i in keys if fa[i].share >= 0.15 and fb[i].share >= 0.15]
    if both:
        return max(both, key=lambda i: (round(abs(fa[i].fg - fb[i].fg), 2),
                                        fa[i].share + fb[i].share))
    return max(keys, key=lambda i: min(a.families[i].share, b.families[i].share))


# =============================================================================
# Animation
# =============================================================================
class Versus:
    def __init__(self, a: Side, b: Side, season: str, title: str | None, handle: str | None):
        self.a, self.b = a, b
        self.th = th = THEMES["dark"]
        self.fig = fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=th["bg"])
        self.cmap = diverging_cmap(th["mid"])
        self.norm = Normalize(-DIFF_LIMIT, DIFF_LIMIT, clip=True)

        # ---- header ---------------------------------------------------------
        last = pd.to_datetime(str(max(a.df.GAME_DATE.max(), b.df.GAME_DATE.max())), format="%Y%m%d")
        through = f" · THROUGH {last:%b} {last.day}".upper() if season == current_season() else ""
        self.kicker = fig.text(fx(100), fy(240), f"HEAD TO HEAD · {season}{through}",
                               fontproperties=font(LABEL_FONT, 34), color=th["muted"], va="top")
        self.battle = battle_family(a, b)
        where = FAMILY_INFO[list(FAMILY_INFO)[self.battle]][1]
        title = title or f"Who's better {where}: {a.short} or {b.short}?"
        # Two lines at full size, else step down so a third line still clears
        # the court. break_on_hyphens=False: never split "mid-range".
        size, width = 80, 27
        lines = textwrap.wrap(title, width, break_on_hyphens=False)
        if len(lines) > 2:
            size, width = 66, 33
            lines = textwrap.wrap(title, width, break_on_hyphens=False)
        self.headline = fig.text(fx(100), fy(285), "\n".join(lines[:3]),
                                 fontproperties=font(HEAD_FONT, size), color=th["text"],
                                 va="top", linespacing=0.95)

        # ---- split court ----------------------------------------------------
        self.ax = ax = fig.add_axes([fx(COURT_LEFT), fy(COURT_BOTTOM), fx(COURT_W), COURT_H / H],
                                    facecolor=th["bg"])
        draw_court(ax, color=th["court"], lw=2.0, y_max=SHOW_Y_MAX)
        self.midline = Line2D([0, 0], [BASELINE_Y, SHOW_Y_MAX], color=th["muted"], lw=1.5,
                              linestyle=(0, (6, 6)), zorder=1)
        ax.add_line(self.midline)
        self.court_art = list(ax.patches) + [self.midline]

        # Player names in the top corners of their half (deep corners are empty)
        nf = font(HEAD_FONT, 50)
        self.names = [
            ax.text(-COURT_HALF_WIDTH + 8, SHOW_Y_MAX - 8, a.last.upper(), fontproperties=nf,
                    color=th["text"], va="top", ha="left", zorder=5),
            ax.text(COURT_HALF_WIDTH - 8, SHOW_Y_MAX - 8, b.last.upper(), fontproperties=nf,
                    color=th["text"], va="top", ha="right", zorder=5),
        ]
        sf = font(LABEL_FONT, 26)
        self.name_subs = [
            ax.text(-COURT_HALF_WIDTH + 8, SHOW_Y_MAX - 48, self._games(a), fontproperties=sf,
                    color=th["muted"], va="top", ha="left", zorder=5),
            ax.text(COURT_HALF_WIDTH - 8, SHOW_Y_MAX - 48, self._games(b), fontproperties=sf,
                    color=th["muted"], va="top", ha="right", zorder=5),
        ]
        # A background-coloured outline keeps labels legible over deep-three hexes
        for txt in self.names + self.name_subs:
            txt.set_path_effects([pe.withStroke(linewidth=6, foreground=th["bg"])])

        # ---- per-side hexes and dots ------------------------------------------
        # One shared size cap, in share-of-shots, so hexes compare across sides
        shares = np.concatenate([a.bins.share, b.bins.share])
        self.cap = max(0.008, float(np.percentile(shares, 97)))
        self.sides = [self._side_artists(s) for s in (a, b)]

        # ---- legends (swap in place: dots first, then hexes) ------------------
        y_leg = COURT_BOTTOM + 22
        lf = font(LABEL_FONT, 30)
        self.rain_legend = [
            swatch(fig, 380, y_leg, "#f4f1ea", circle=True),
            fig.text(fx(410), fy(y_leg), "MADE", fontproperties=lf, color=th["muted"], va="top"),
            swatch(fig, 530, y_leg, "#8a8a8a", circle=True),
            fig.text(fx(560), fy(y_leg), "MISSED", fontproperties=lf, color=th["muted"], va="top"),
        ]
        self.hex_legend = [
            fig.text(fx(130), fy(y_leg), "BIGGER = MORE OF HIS SHOTS", fontproperties=lf,
                     color=th["muted"], va="top"),
            swatch(fig, 530, y_leg, self.cmap(1.0)),
            fig.text(fx(560), fy(y_leg), "ABOVE LEAGUE AVG", fontproperties=lf,
                     color=th["muted"], va="top"),
            swatch(fig, 800, y_leg, self.cmap(0.0)),
            fig.text(fx(830), fy(y_leg), "BELOW", fontproperties=lf, color=th["muted"], va="top"),
        ]

        # ---- live counters during the rain --------------------------------------
        y_cnt = COURT_BOTTOM + 80
        self.counters = []
        for side, x, ha in ((a, 130, "left"), (b, 950, "right")):
            big = fig.text(fx(x), fy(y_cnt), "", fontproperties=font(NUM_FONT, 110),
                           color=th["text"], va="top", ha=ha)
            small = fig.text(fx(x), fy(y_cnt + 135), "", fontproperties=font(LABEL_FONT, 30),
                             color=th["muted"], va="top", ha=ha)
            self.counters.append((big, small))
        self.vs = fig.text(fx(MID_X), fy(y_cnt + 30), "FG%", fontproperties=font(LABEL_FONT, 40),
                           color=th["muted"], va="top", ha="center")

        # ---- head-to-head rows ----------------------------------------------------
        self.rows = []
        y0, step = COURT_BOTTOM + 78, 46
        for i, key in enumerate(FAMILY_INFO):
            y = y0 + i * step
            fa, fb = a.families[i], b.families[i]
            va_txt, vb_txt, a_wins, b_wins = self._compare(fa, fb)
            label = fig.text(fx(MID_X), fy(y + 4), FAMILY_INFO[key][0].upper(),
                             fontproperties=font(LABEL_FONT, 32), color=th["muted"],
                             va="top", ha="center")
            ta = fig.text(fx(400), fy(y), va_txt, fontproperties=font(NUM_FONT, 40),
                          color=th["text"] if a_wins else th["muted"], va="top", ha="right")
            tb = fig.text(fx(680), fy(y), vb_txt, fontproperties=font(NUM_FONT, 40),
                          color=th["text"] if b_wins else th["muted"], va="top", ha="left")
            # A short bar under the winning number, in that zone's colour for the winner
            bars = []
            for wins, fam, x0 in ((a_wins, fa, 300), (b_wins, fb, 680)):
                bar = Rectangle((fx(x0), fy(y + 46)), 100 / W, 4 / H, transform=fig.transFigure,
                                color=self.cmap(self.norm(fam.fg - fam.league_fg)) if wins
                                else th["bg"], lw=0)
                fig.add_artist(bar)
                bars.append(bar)
            self.rows.append((label, ta, tb, *bars))

        # ---- footer -----------------------------------------------------------------
        self.footer = [fig.text(fx(100), fy(1590), "DATA: NBA.COM STATS · SHOTS FOLDED ONTO EACH HALF",
                                fontproperties=font(LABEL_FONT, 26), color=th["muted"], va="top")]
        if handle:
            self.footer.append(fig.text(fx(980), fy(1586), handle, fontproperties=font(NUM_FONT, 30),
                                        color=th["text"], va="top", ha="right"))

    # -------------------------------------------------------------------------
    @staticmethod
    def _games(s: Side) -> str:
        return f"{len(s.df)} SHOTS · {s.df.GAME_ID.nunique()} GAMES"

    @staticmethod
    def _compare(fa: Family, fb: Family):
        """Row text for both players, and who wins (higher FG%, enough shots)."""
        def txt(f):
            if f.fga >= MIN_FGA_FOR_COMPARISON:
                return f"{f.fg:.0%}"
            return f"{round(f.fg * f.fga) if f.fga else 0}/{f.fga}"
        ok_a = fa.fga >= MIN_FGA_FOR_COMPARISON
        ok_b = fb.fga >= MIN_FGA_FOR_COMPARISON
        if ok_a and ok_b:
            a_wins = round(fa.fg, 2) >= round(fb.fg, 2)
            b_wins = round(fb.fg, 2) >= round(fa.fg, 2)
        else:  # no fair contest: nobody gets highlighted
            a_wins = b_wins = False
        return txt(fa), txt(fb), a_wins, b_wins

    def _side_artists(self, s: Side) -> dict:
        ax, th = self.ax, self.th
        # Each side is clipped to its own half, so the hex column on the
        # midline shows as two half-hexes, one per player.
        half = Rectangle((0 if s.sign > 0 else -COURT_HALF_WIDTH - 10, BASELINE_Y - 10),
                         COURT_HALF_WIDTH + 10, SHOW_Y_MAX - BASELINE_Y + 20,
                         transform=ax.transData)
        bx = s.bins.x.to_numpy() * s.sign
        by = s.bins.y.to_numpy()
        hexes = PolyCollection([hexagon(x, y, 0) for x, y in zip(bx, by)],
                               edgecolors=th["bg"], linewidths=1.2, zorder=2)
        hexes.set_clip_path(half)
        ax.add_collection(hexes)

        df = s.df
        xy0 = np.column_stack([df.fold_x.to_numpy() * s.sign, df.LOC_Y.to_numpy(float)])
        idx = df.hex.to_numpy()
        xy1 = np.where(idx[:, None] >= 0, np.column_stack([bx, by])[np.clip(idx, 0, None)], xy0)
        dots = ax.scatter(xy0[:, 0], xy0[:, 1], s=np.zeros(len(df)), zorder=3, linewidths=0)
        dots.set_clip_path(half)
        n = len(df)
        frac = (np.arange(n) / max(n - 1, 1)) ** 0.75
        return dict(
            hexes=hexes, dots=dots, bx=bx, by=by, xy0=xy0, xy1=xy1,
            visible=idx >= 0, made=df.SHOT_MADE_FLAG.to_numpy() == 1,
            t_shot=T_RAIN + frac * (T_RAIN_END - T_RAIN - 0.3),
            scale=size_scale(s.bins.share.to_numpy(), self.cap),
            rgba=self.cmap(self.norm(s.bins.zone_diff.to_numpy())),
            family=s.bins.family.to_numpy(),
            side=s,
        )

    # -------------------------------------------------------------------------
    def update(self, t: float):
        th = self.th
        a = phase(t, 0.0, 0.6)
        self.kicker.set_alpha(a)
        self.headline.set_alpha(a)
        self.headline.set_y(fy(285 + 30 * (1 - a)))
        court_a = phase(t, 0.3, 0.8)
        for art in self.court_art + self.names + self.name_subs + self.footer:
            art.set_alpha(court_a)

        # Spotlight: which family (if any) is lit right now
        keys = list(FAMILY_INFO)
        if T_ROWS <= t < T_VERDICT:
            lit = min(int((t - T_ROWS) // ROW_STEP), len(keys) - 1)
        elif T_VERDICT <= t < T_UNFOCUS:
            lit = self.battle            # hold on the zone the question is about
        else:
            lit = None
        dim = phase(t, T_ROWS, 0.3) * (1 - phase(t, T_UNFOCUS, 0.5))

        for art in self.sides:
            age = t - art["t_shot"]
            shown = age >= 0
            pop = np.clip(age / 0.25, 0, 1)
            sizes = np.where(shown, np.where(art["made"], 60.0, 38.0) * (1 + 2 * (1 - pop) ** 2), 0)
            rgba = np.where(art["made"][:, None], to_rgba("#f4f1ea", 0.95),
                            to_rgba("#8a8a8a", 0.75)).copy()
            rgba[:, 3] *= np.where(shown, np.clip(pop * 1.5, 0, 1), 0) * art["visible"]
            m = phase(t, T_MORPH, 1.3)
            rgba[:, 3] *= 1 - phase(t, T_MORPH + 0.5, 0.9)
            art["dots"].set_offsets(art["xy0"] * (1 - m) + art["xy1"] * m)
            art["dots"].set_sizes(sizes * (1 - 0.6 * m))
            art["dots"].set_facecolors(rgba)

            grow = phase(t, T_MORPH + 0.3, 1.3)
            k = np.clip((t - T_MORPH - 0.3) / 1.3, 0, 1)
            scale = art["scale"] * grow * (1 + 0.12 * np.sin(np.pi * k))
            art["hexes"].set_verts([hexagon(x, y, s) for x, y, s in zip(art["bx"], art["by"], scale)])
            colors = mix(np.tile(to_rgba(th["mid"]), (len(scale), 1)), art["rgba"],
                         phase(t, T_COLOR, 1.2))
            on = (art["family"] == keys[lit]) if lit is not None else np.ones(len(scale), bool)
            colors[:, 3] = np.where(on, 1.0, 1 - 0.8 * dim) * (grow > 0)
            art["hexes"].set_facecolors(colors)

        # Legends swap in place
        rain_a = phase(t, T_RAIN, 0.4) * (1 - phase(t, T_MORPH, 0.5))
        for art in self.rain_legend:
            art.set_alpha(rain_a)
        for art in self.hex_legend:
            art.set_alpha(phase(t, T_COLOR + 0.4, 0.6))

        # Live FG% race during the rain
        cnt_a = phase(t, T_RAIN, 0.4) * (1 - phase(t, T_ROWS - 0.5, 0.4))
        for (big, small), art in zip(self.counters, self.sides):
            k = int((t >= art["t_shot"]).sum())
            big.set_text(f"{art['made'][:k].mean():.0%}" if k else "–")
            small.set_text(f"{k} SHOTS")
            big.set_alpha(cnt_a)
            small.set_alpha(cnt_a)
        self.vs.set_alpha(cnt_a)

        # Head-to-head rows appear one by one, in step with the spotlight
        for i, row in enumerate(self.rows):
            ra = phase(t, T_ROWS + i * ROW_STEP, 0.3)
            if i != self.battle:   # during the verdict, the deciding row stands alone
                ra *= 1 - 0.65 * phase(t, T_VERDICT, 0.3) * (1 - phase(t, T_UNFOCUS, 0.4))
            for art in row:
                art.set_alpha(ra)

    def frame(self, t: float) -> bytes:
        self.update(t)
        self.fig.canvas.draw()
        return self.fig.canvas.buffer_rgba().tobytes()


# =============================================================================
# Sound: effects + voiceover
# =============================================================================
def build_audio(v: Versus, path: Path, voice: bool = True) -> Path:
    from src import sfx
    tr = sfx.Track(T_END)
    tr.add(sfx.whoomp(), 0.0, 0.5)
    # Each player's shots on their own side of the stereo field
    for art, pan in zip(v.sides, (-0.6, 0.6)):
        sfx.shot_rain(tr, art["t_shot"], art["made"], art["visible"], pan=pan, gain=0.58)
    tr.add(sfx.whoosh(1.6), T_MORPH, 0.4)
    tr.add(sfx.impact(), T_MORPH + 1.6, 0.5)
    tr.add(sfx.swell(), T_COLOR, 0.22)
    for i in range(len(FAMILY_INFO)):           # one hit per zone, rising
        tr.add(sfx.impact(0.4, 1 + 0.1 * i), T_ROWS + i * ROW_STEP, 0.3)
    tr.add(sfx.impact(0.9, 0.8), T_VERDICT, 0.7)
    if voice:
        from src.voice import Line, Narrator, mix_voice
        mix_voice(tr, Narrator().fit(versus_script(v)))
    return tr.write(path)


def versus_script(v: Versus):
    """Narration, one line per beat of the animation. Built from the data."""
    from src.voice import Line
    a, b, i = v.a, v.b, v.battle
    where = FAMILY_INFO[list(FAMILY_INFO)[i]][1]
    fa, fb = a.families[i], b.families[i]
    pa, pb = round(fa.fg * 100), round(fb.fg * 100)
    if pa == pb:
        verdict = f"{where.capitalize()}: both {pa} percent. Dead even."
    else:
        (w, wp), (l, lp) = sorted([(a.short, pa), (b.short, pb)], key=lambda x: -x[1])
        verdict = f"{where.capitalize()}: {w}, {wp} percent. {l}, {lp}."
    return [
        Line(f"{a.short} or {b.short}. Who's better {where}?", 0.15, 3.5),
        Line("Every shot they've taken this season, side by side.", 3.7, 7.1),
        Line("Red beats the league average. Blue falls short.", 7.3, 9.9),
        Line("Here's how they compare, zone by zone.", 10.0, T_VERDICT - 0.1),
        Line(verdict, T_VERDICT + 0.1, T_UNFOCUS),
        Line("Who are you taking? Tell me in the comments.", T_UNFOCUS + 0.2, T_END - 0.2),
    ]


def render(player_a, player_b, season=None, title=None, handle=None, voice=True) -> Path:
    season = season or current_season()
    a = load_side(player_a, season, sign=-1)
    b = load_side(player_b, season, sign=+1)
    name = f"{slug(a.name)}_vs_{slug(b.name)}_{season}"
    anim = Versus(a, b, season, title, handle)
    audio = build_audio(anim, OUTPUT_DIR / f"{name}_reel_audio.wav", voice)
    return export(anim, T_END, OUTPUT_DIR / f"{name}_reel.mp4",
                  OUTPUT_DIR / f"{name}_reel_cover.png", audio=audio)


def main():
    p = argparse.ArgumentParser(description="Render a head-to-head shot-chart Reel.")
    p.add_argument("player_a", help="Shown on the LEFT half")
    p.add_argument("player_b", help="Shown on the RIGHT half")
    p.add_argument("--season", help="e.g. 2024-25 (default: current season)")
    p.add_argument("--title", help="Override the auto-generated question headline")
    p.add_argument("--handle", help="Your handle, shown bottom-right")
    p.add_argument("--no-voice", action="store_true", help="Sound effects only")
    a = p.parse_args()
    out = render(a.player_a, a.player_b, a.season, a.title, a.handle, voice=not a.no_voice)
    print(f"saved {out.relative_to(OUTPUT_DIR.parent)}")


if __name__ == "__main__":
    main()
