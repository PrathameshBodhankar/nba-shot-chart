"""Animated shot-chart Reel: one continuous 1080x1920 shot, no slides.

The picture evolves in place:
  1. headline in, court lines draw in
  2. every shot drops onto the court in the order it happened (live counter)
  3. the dots slide into their hexes; hexes grow to size, then take their colour
  4. everything but the headline zone dims; its key number counts up
  5. the shot-diet numbers build underneath; the finished chart holds

Usage (from the project root):
    python -m src.reel "Luka Doncic" --handle @yourhandle
    python -m src.reel "Nikola Jokic" --title "Your own headline"

Writes output/<player>_<season>_reel.mp4 plus a _cover.png (the final frame,
for the Reel's cover image).
"""
from __future__ import annotations

import argparse
import subprocess
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize, to_rgba
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Ellipse, Rectangle

from src.chart import (
    COURT_HALF_WIDTH, DIFF_LIMIT, FAMILY_INFO, HEX_WIDTH, MIN_FGA_FOR_COMPARISON, OUTPUT_DIR,
    SHOW_Y_MAX, SHRINK_K, THEMES, VIEW_Y_MIN, ZONE_TO_FAMILY, auto_headline,
    default_cap, diverging_cmap, family_summary, hex_bins, hexagon, prepare, size_scale,
)
from src.court import draw_court
from src.fetch import current_season, get_shots, slug

# --- canvas ------------------------------------------------------------------
W, H, FPS = 1080, 1920, 30
FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"
HEAD_FONT = FONT_DIR / "BarlowCondensed-Bold.ttf"
NUM_FONT = FONT_DIR / "BarlowSemiCondensed-SemiBold.ttf"
LABEL_FONT = FONT_DIR / "BarlowCondensed-SemiBold.ttf"

# Instagram draws its own UI over a Reel: the top ~220 px (header), the bottom
# ~400 px (caption, audio) and a column of buttons on the right of the lower
# half. Everything a viewer must read sits between y=220 and y=1520, and the
# court stops short of the button column.
COURT_LEFT, COURT_W = 100, 880          # px
COURT_TOP = 560                         # px from the top
COURT_H = COURT_W * (SHOW_Y_MAX - VIEW_Y_MIN) / (2 * COURT_HALF_WIDTH + 10)

# --- timeline (seconds) --------------------------------------------------------
T_INTRO = 0.0     # headline + court in
T_RAIN = 1.0      # shots start dropping
T_RAIN_END = 7.0
T_MORPH = 7.2     # dots slide into hexes
T_COLOR = 8.6     # hexes take their colour
T_FOCUS = 10.2    # dim everything but the headline zone
T_UNFOCUS = 13.8  # long enough for the spoken stat
T_DIET = 14.1     # shot-diet numbers build
T_END = 18.2

# Instagram-friendly H.264 (same settings as the Lakers channel pipeline),
# plus a silent 48 kHz stereo track: some uploaders reject video-only files.
H264 = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "4.1",
        "-preset", "medium", "-crf", "18", "-maxrate", "10M", "-bufsize", "20M",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart"]


# =============================================================================
# Small helpers
# =============================================================================
def ease(x):
    """Smoothstep: 0 -> 1 with a soft start and stop. Input is clipped."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def phase(t, start, dur):
    """Eased progress (0..1) of an animation that runs from `start` for `dur` s."""
    return ease((t - start) / dur)


def fx(px):
    return px / W


def fy(px):
    """Figure fraction for a y position given in px from the TOP."""
    return 1 - px / H


def font(path, px):
    """FontProperties sized in pixels (the figure is 100 dpi: 1 px = 0.72 pt)."""
    return FontProperties(fname=str(path), size=px * 0.72)


def mix(c1, c2, m):
    """Blend two RGBA arrays (m=0 -> c1, m=1 -> c2)."""
    return np.asarray(c1) * (1 - m) + np.asarray(c2) * m


def swatch(fig, x, y, color, px=24, circle=False):
    """A small colour key drawn as a shape (the fonts have no square glyph).

    x, y are px from the top-left, aligned with text drawn at the same y.
    """
    if circle:
        # An ellipse in figure fractions, so it stays round on a 9:16 canvas
        r = px / 2
        art = Ellipse((fx(x + r), fy(y + r + 6)), px / W, px / H,
                      transform=fig.transFigure, color=color, lw=0)
    else:
        art = Rectangle((fx(x), fy(y + px + 6)), px / W, px / H,
                        transform=fig.transFigure, color=color, lw=0)
    fig.add_artist(art)
    return art


def export(anim, duration: float, out: Path, cover: Path, audio: Path | None = None) -> Path:
    """Render `anim.frame(t)` for every frame into an Instagram-ready MP4.

    Frames are raw RGBA piped straight into ffmpeg: no temp files. The final
    frame is also saved as a PNG for the Reel's cover image. `audio` is a
    48 kHz stereo WAV; without one, a silent track is added.
    """
    sound = ["-i", str(audio)] if audio else ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           *sound, *H264, str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i in range(int(duration * FPS)):
            proc.stdin.write(anim.frame(i / FPS))
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode:
        raise RuntimeError("ffmpeg failed")
    anim.update(duration)
    anim.fig.savefig(cover, dpi=100, facecolor=anim.fig.get_facecolor())
    plt.close(anim.fig)
    return out


# =============================================================================
# Data for the animation
# =============================================================================
def build_scene(player, season, title):
    season = season or current_season()
    shots, league = get_shots(player, season)
    df = prepare(shots, league)
    # Chronological order: game, period, then game clock counting down
    df = df.sort_values(["GAME_DATE", "GAME_ID", "PERIOD", "MINUTES_REMAINING",
                         "SECONDS_REMAINING"], ascending=[True, True, True, False, False])
    df = df.reset_index(drop=True)

    families = family_summary(df, league)
    keys = list(FAMILY_INFO)
    title = title or auto_headline(df.PLAYER_NAME.iloc[0], families)
    # The family the headline is about (best by points over average, or worst)
    best = max(range(len(families)), key=lambda i: families[i].points_vs_league)
    if families[best].points_vs_league <= 0:
        best = min(range(len(families)), key=lambda i: families[i].points_vs_league)
    focus_key, focus = keys[best], families[best]

    bins = hex_bins(df)
    cap = default_cap(bins)

    # Which hex each shot belongs to: on a regular hex grid that is simply the
    # nearest hex centre.
    sx, sy = df.LOC_X.to_numpy(float), df.LOC_Y.to_numpy(float)
    d2 = (sx[:, None] - bins.x.to_numpy()[None]) ** 2 + (sy[:, None] - bins.y.to_numpy()[None]) ** 2
    nearest = d2.argmin(axis=1)
    in_view = (sy < SHOW_Y_MAX) & (np.sqrt(d2.min(axis=1)) < HEX_WIDTH)
    df["hex"] = np.where(in_view, nearest, -1)
    df["family"] = df.SHOT_ZONE_BASIC.map(ZONE_TO_FAMILY)

    # A hex belongs to the shot family most of its shots come from
    fam = df[df.hex >= 0].groupby("hex")["family"].agg(lambda s: s.mode().iat[0])
    bins["family"] = fam.reindex(range(len(bins))).to_numpy()

    return dict(df=df, bins=bins, cap=cap, title=title, season=season,
                families=families, focus_key=focus_key, focus=focus,
                name=df.PLAYER_NAME.iloc[0])


# =============================================================================
# Rendering
# =============================================================================
class Reel:
    """Builds every artist once, then updates them frame by frame."""

    def __init__(self, scene, handle=None):
        self.s = scene
        self.theme = th = THEMES["dark"]
        self.fig = fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=th["bg"])
        df, bins = scene["df"], scene["bins"]
        n = len(df)

        # ---- header ---------------------------------------------------------
        last = pd.to_datetime(str(df.GAME_DATE.max()), format="%Y%m%d")
        through = (f" · THROUGH {last:%b}".upper() + f" {last.day}"
                   if scene["season"] == current_season() else "")
        self.kicker = fig.text(fx(100), fy(240), f"{scene['name'].upper()} · {scene['season']}"
                               f"{through}", fontproperties=font(LABEL_FONT, 34),
                               color=th["muted"], va="top")
        lines = textwrap.wrap(scene["title"], 24)[:2]
        self.headline = fig.text(fx(100), fy(290), "\n".join(lines),
                                 fontproperties=font(HEAD_FONT, 92), color=th["text"],
                                 va="top", linespacing=0.95)

        # ---- court ----------------------------------------------------------
        self.ax = ax = fig.add_axes([fx(COURT_LEFT), fy(COURT_TOP + COURT_H),
                                     fx(COURT_W), COURT_H / H], facecolor=th["bg"])
        draw_court(ax, color=th["court"], lw=2.0, y_max=SHOW_Y_MAX)
        self.court_patches = list(ax.patches)

        # ---- hexes (start invisible) ----------------------------------------
        self.cmap = diverging_cmap(th["mid"])
        self.norm = Normalize(-DIFF_LIMIT, DIFF_LIMIT, clip=True)
        self.final_scale = size_scale(bins.attempts.to_numpy(), scene["cap"])
        self.final_rgba = self.cmap(self.norm(bins.zone_diff.to_numpy()))
        self.mid_rgba = np.array(to_rgba(th["mid"]))
        self.hexes = PolyCollection([hexagon(x, y, 0) for x, y in zip(bins.x, bins.y)],
                                    edgecolors=th["bg"], linewidths=1.2, zorder=2)
        ax.add_collection(self.hexes)
        self.is_focus = (bins.family == scene["focus_key"]).to_numpy()

        # ---- shot dots ------------------------------------------------------
        self.xy0 = df[["LOC_X", "LOC_Y"]].to_numpy(float)
        hex_idx = df.hex.to_numpy()
        self.xy1 = np.where(hex_idx[:, None] >= 0,
                            bins[["x", "y"]].to_numpy()[np.clip(hex_idx, 0, None)], self.xy0)
        self.made = df.SHOT_MADE_FLAG.to_numpy() == 1
        self.visible = hex_idx >= 0
        self.dots = ax.scatter(self.xy0[:, 0], self.xy0[:, 1], s=np.zeros(n), zorder=3,
                               linewidths=0)
        # Each shot's drop time. The exponent < 1 makes the first games arrive
        # slowly (the viewer learns what a dot is) and the rest accelerate.
        frac = (np.arange(n) / max(n - 1, 1)) ** 0.75
        self.t_shot = T_RAIN + frac * (T_RAIN_END - T_RAIN - 0.3)
        self.game_no = df.GAME_ID.rank(method="dense").astype(int).to_numpy()

        # ---- plain-words legends --------------------------------------------
        # During the rain: what the dots mean. Once hexes have colour: what the
        # hexes mean. Same spot, cross-faded, so the screen never gets busier.
        y_leg = COURT_TOP + COURT_H + 34
        lf = font(LABEL_FONT, 32)
        self.rain_legend = [
            self._swatch(100, y_leg, "#f4f1ea", circle=True),
            fig.text(fx(132), fy(y_leg), "MADE", fontproperties=lf, color=th["muted"], va="top"),
            self._swatch(240, y_leg, "#8a8a8a", circle=True),
            fig.text(fx(272), fy(y_leg), "MISSED", fontproperties=lf, color=th["muted"], va="top"),
        ]
        self.hex_legend = [
            fig.text(fx(100), fy(y_leg), "BIGGER = MORE SHOTS", fontproperties=lf,
                     color=th["muted"], va="top"),
            self._swatch(420, y_leg, self.cmap(1.0)),
            fig.text(fx(452), fy(y_leg), "BETTER THAN LEAGUE", fontproperties=lf,
                     color=th["muted"], va="top"),
            self._swatch(720, y_leg, self.cmap(0.0)),
            fig.text(fx(752), fy(y_leg), "WORSE", fontproperties=lf, color=th["muted"], va="top"),
        ]

        # ---- stat zone: live counter during the rain --------------------------
        y_stat = COURT_TOP + COURT_H + 100
        self.counter = []
        for i, label in enumerate(["SHOTS", "FG%", "GAME"]):
            x = 100 + i * 300
            lab = fig.text(fx(x), fy(y_stat), label, fontproperties=font(LABEL_FONT, 32),
                           color=th["muted"], va="top")
            val = fig.text(fx(x), fy(y_stat + 40), "", fontproperties=font(NUM_FONT, 96),
                           color=th["text"], va="top")
            self.counter.append((lab, val))

        # ---- stat zone: focus number ----------------------------------------
        f = scene["focus"]
        self.focus_big = fig.text(fx(100), fy(y_stat - 10), "", fontproperties=font(NUM_FONT, 150),
                                  color=th["text"], va="top")
        diff = (f.fg - f.league_fg) * 100
        self.focus_note = fig.text(
            fx(400), fy(y_stat + 20),
            f"{f.where.upper()}\nLEAGUE AVERAGE {f.league_fg:.0%}\n"
            f"{f.fga} SHOTS · {'+' if diff >= 0 else '−'}{abs(diff):.0f} VS AVERAGE",
            fontproperties=font(LABEL_FONT, 38), color=th["muted"], va="top", linespacing=1.25)

        # ---- stat zone: shot diet -------------------------------------------
        self.diet = []
        col_w = 176
        for i, fam in enumerate(scene["families"]):
            x = 100 + i * col_w
            lab = fig.text(fx(x), fy(y_stat), fam.label.upper().replace("ABOVE-BREAK", "ARC"),
                           fontproperties=font(LABEL_FONT, 30), color=th["muted"], va="top")
            val = fig.text(fx(x), fy(y_stat + 38), "", fontproperties=font(NUM_FONT, 64),
                           color=th["text"], va="top")
            sub = fig.text(fx(x), fy(y_stat + 116), "", fontproperties=font(LABEL_FONT, 28),
                           color=th["muted"], va="top")
            sq = self._swatch(x, y_stat + 154, th["mid"], px=20)
            chip = fig.text(fx(x + 28), fy(y_stat + 150), "", fontproperties=font(LABEL_FONT, 28),
                            color=th["muted"], va="top")
            self.diet.append((lab, val, sub, chip, sq, fam))

        # ---- footer -----------------------------------------------------------
        foot = "DATA: NBA.COM STATS"
        # The footer sits inside Instagram's caption zone on purpose: it is
        # the only thing on screen a viewer doesn't need to read.
        self.footer = fig.text(fx(100), fy(1590), foot, fontproperties=font(LABEL_FONT, 26),
                               color=th["muted"], va="top")
        self.handle = (fig.text(fx(980), fy(1586), handle, fontproperties=font(NUM_FONT, 30),
                                color=th["text"], va="top", ha="right") if handle else None)

    def _swatch(self, x, y, color, px=24, circle=False):
        return swatch(self.fig, x, y, color, px, circle)

    # -------------------------------------------------------------------------
    def update(self, t):
        s, th = self.s, self.theme

        # 1. intro: headline slides up 30 px and fades in; court lines fade in
        a = phase(t, T_INTRO, 0.6)
        self.kicker.set_alpha(a)
        self.headline.set_alpha(a)
        self.headline.set_y(fy(290 + 30 * (1 - a)))
        court_a = phase(t, 0.3, 0.8)
        for p in self.court_patches:
            p.set_alpha(court_a)
        self.footer.set_alpha(court_a)
        if self.handle:
            self.handle.set_alpha(court_a)

        # 2. rain: dots drop in with a short "pop" (bigger, then settle)
        age = t - self.t_shot
        shown = age >= 0
        pop = np.clip(age / 0.25, 0, 1)
        base = np.where(self.made, 70.0, 45.0)
        sizes = np.where(shown, base * (1 + 2.0 * (1 - ease(pop))), 0)
        rgba = np.where(self.made[:, None], to_rgba("#f4f1ea", 0.95), to_rgba("#8a8a8a", 0.75))
        rgba = rgba.copy()
        rgba[:, 3] *= np.where(shown, ease(pop * 1.5), 0) * self.visible

        # 3. morph: dots slide to their hex centre and fade; hexes grow
        m = phase(t, T_MORPH, 1.3)
        xy = self.xy0 * (1 - m) + self.xy1 * m
        rgba[:, 3] *= 1 - phase(t, T_MORPH + 0.5, 0.9)
        sizes = sizes * (1 - 0.6 * m)
        self.dots.set_offsets(xy)
        self.dots.set_sizes(sizes)
        self.dots.set_facecolors(rgba)

        grow = phase(t, T_MORPH + 0.3, 1.3)
        # Each hex overshoots slightly as it lands: a little life, no gimmick
        overshoot = 1 + 0.12 * np.sin(np.pi * np.clip((t - T_MORPH - 0.3) / 1.3, 0, 1))
        scale = self.final_scale * grow * overshoot
        bins = s["bins"]
        self.hexes.set_verts([hexagon(x, y, k) for x, y, k in zip(bins.x, bins.y, scale)])
        c = phase(t, T_COLOR, 1.2)
        colors = mix(np.tile(self.mid_rgba, (len(bins), 1)), self.final_rgba, c)

        # 4. focus: dim everything except the headline zone
        dim = phase(t, T_FOCUS, 0.5) * (1 - phase(t, T_UNFOCUS, 0.5))
        alpha = np.where(self.is_focus, 1.0, 1 - 0.8 * dim)
        colors[:, 3] = alpha * (grow > 0)
        self.hexes.set_facecolors(colors)

        leg_a = phase(t, T_COLOR + 0.4, 0.6)
        for art in self.hex_legend:
            art.set_alpha(leg_a)
        rain_a = phase(t, T_RAIN, 0.4) * (1 - phase(t, T_MORPH, 0.5))
        for art in self.rain_legend:
            art.set_alpha(rain_a)

        # Live counter, visible during the rain and the morph
        k = int(shown.sum())
        counter_a = phase(t, T_RAIN, 0.4) * (1 - phase(t, T_FOCUS - 0.4, 0.4))
        if k:
            fg = self.made[:k].mean()
            vals = [f"{k}", f"{fg:.0%}", f"{self.game_no[k - 1]}"]
        else:
            vals = ["0", "–", "1"]
        for (lab, val), v in zip(self.counter, vals):
            lab.set_alpha(counter_a)
            val.set_alpha(counter_a)
            val.set_text(v)

        # Focus number counts up from league average to the player's number
        f = s["focus"]
        fa = phase(t, T_FOCUS, 0.4) * (1 - phase(t, T_UNFOCUS, 0.4))
        count = f.league_fg + (f.fg - f.league_fg) * phase(t, T_FOCUS + 0.2, 1.2)
        self.focus_big.set_text(f"{count:.0%}")
        self.focus_big.set_alpha(fa)
        self.focus_note.set_alpha(fa)

        # 5. shot diet: columns build left to right
        for i, (lab, val, sub, chip, sq, fam) in enumerate(self.diet):
            da = phase(t, T_DIET + 0.25 * i, 0.4)
            for txt in (lab, val, sub, chip, sq):
                txt.set_alpha(da)
            if fam.fga >= MIN_FGA_FOR_COMPARISON:
                shown_fg = fam.league_fg + (fam.fg - fam.league_fg) * phase(t, T_DIET + 0.25 * i, 0.8)
                val.set_text(f"{shown_fg:.0%}")
                diff = (fam.fg - fam.league_fg) * 100
                shrunk = ((fam.fg * fam.fga + SHRINK_K * fam.league_fg) / (fam.fga + SHRINK_K)
                          - fam.league_fg)
                chip.set_text(f"{'+' if diff >= 0 else '−'}{abs(diff):.0f} VS AVG")
                sq.set_facecolor(self.cmap(self.norm(shrunk)))
            else:
                val.set_text(f"{round(fam.fg * fam.fga) if fam.fga else 0}/{fam.fga}")
                chip.set_text("FEW SHOTS")
                sq.set_visible(False)
            share = f"{fam.share:.0%}" if fam.share >= 0.005 or fam.fga == 0 else "<1%"
            sub.set_text(f"{share} OF SHOTS")

    def frame(self, t) -> bytes:
        self.update(t)
        self.fig.canvas.draw()
        return self.fig.canvas.buffer_rgba().tobytes()


# =============================================================================
# Sound: effects + voiceover
# =============================================================================
def build_audio(reel: Reel, path: Path, voice: bool = True) -> Path:
    from src import sfx
    s = reel.s
    tr = sfx.Track(T_END)
    tr.add(sfx.whoomp(), 0.0, 0.5)
    sfx.shot_rain(tr, reel.t_shot, reel.made, reel.visible, gain=0.65)
    tr.add(sfx.whoosh(1.6), T_MORPH, 0.4)          # dots -> hexes
    tr.add(sfx.impact(), T_MORPH + 1.6, 0.5)        # hexes land at full size
    tr.add(sfx.swell(), T_COLOR, 0.22)              # colour arrives
    tr.add(sfx.impact(0.9, 0.8), T_FOCUS, 0.7)      # spotlight
    f = s["focus"]
    sfx.count_ticks(tr, T_FOCUS + 0.2, 1.2, abs(round(f.fg * 100) - round(f.league_fg * 100)))
    for i in range(len(s["families"])):             # shot-diet columns
        tr.add(sfx.impact(0.35, 1 + 0.12 * i), T_DIET + 0.25 * i, 0.28)
    if voice:
        from src.voice import Narrator, mix_voice
        mix_voice(tr, Narrator().fit(reel_script(reel)))
    return tr.write(path)


def reel_script(reel: Reel):
    """Narration, one line per beat of the animation. Built from the data."""
    from src.voice import Line
    s, df = reel.s, reel.s["df"]
    last = s["name"].split()[-1]
    f = s["focus"]
    fg_all = round(df.SHOT_MADE_FLAG.mean() * 100)
    lead = f.where.capitalize()
    if f.points_vs_league > 0:
        close = f"That's where {last} does his damage. Follow for more."
    else:
        close = f"That's where it's costing {last}. Follow for more."
    return [
        Line(f"Every shot {last} has taken this season.", 0.15, 3.3),
        Line(f"{len(df)} shots. {fg_all} percent from the field.", 3.5, 7.1),
        Line("Red is better than the league average. Blue is worse.", 7.3, 10.1),
        Line(f"{lead}: {round(f.fg * 100)} percent. "
             f"League average, {round(f.league_fg * 100)}.", 10.3, T_UNFOCUS - 0.1),
        Line(close, T_DIET + 0.1, T_END - 0.1),
    ]


def render(player, season=None, title=None, handle=None, voice=True) -> Path:
    scene = build_scene(player, season, title)
    name = f"{slug(scene['name'])}_{scene['season']}"
    reel = Reel(scene, handle)
    audio = build_audio(reel, OUTPUT_DIR / f"{name}_reel_audio.wav", voice)
    return export(reel, T_END, OUTPUT_DIR / f"{name}_reel.mp4",
                  OUTPUT_DIR / f"{name}_reel_cover.png", audio=audio)


def main():
    p = argparse.ArgumentParser(description="Render an animated shot-chart Reel (1080x1920 MP4).")
    p.add_argument("player")
    p.add_argument("--season", help="e.g. 2024-25 (default: current season)")
    p.add_argument("--title", help="Override the auto-generated headline")
    p.add_argument("--handle", help="Your handle, shown bottom-right, e.g. @yourname")
    p.add_argument("--no-voice", action="store_true", help="Sound effects only")
    a = p.parse_args()
    out = render(a.player, a.season, a.title, a.handle, voice=not a.no_voice)
    print(f"saved {out.relative_to(OUTPUT_DIR.parent)}")


if __name__ == "__main__":
    main()
