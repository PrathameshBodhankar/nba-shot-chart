# NBA Shot Chart

Publication-quality shot charts for any NBA player and season, built in Python
from the NBA's own shot-tracking data (via [`nba_api`](https://github.com/swar/nba_api)).

Each chart answers one question: **where does this player shoot from, and how
well do they shoot there compared with the rest of the league?**

![Luka Dončić shot chart](output/luka_doncic_2026-27_v3.png)

| Giannis Antetokounmpo | Nikola Jokić |
|---|---|
| ![Giannis](output/giannis_antetokounmpo_2026-27_v3.png) | ![Jokić](output/nikola_jokic_2026-27_v3.png) |

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt    # Reels also need ffmpeg: brew install ffmpeg

python -m src.chart "Luka Doncic"                      # current season, polished chart
python -m src.chart "Nikola Jokic" --season 2024-25    # any past season
python -m src.chart "Giannis" --all-versions           # also the v1/v2 working charts
python -m src.chart "Luka Doncic" --title "Write your own headline"
python -m src.chart "Luka Doncic" --theme light        # white background for print
```

Names are case- and accent-insensitive (`doncic` finds Dončić). The first run
for a player downloads their shots to `data/raw/`; later runs read the CSV.
Current-season data refreshes automatically after 12 hours.

## Animated Reel (Instagram / TikTok / Shorts)

[![Reel cover: click to watch](output/luka_doncic_2026-27_reel_cover.png)](output/luka_doncic_2026-27_reel.mp4)

```bash
python -m src.reel "Luka Doncic" --handle @yourhandle
```

The Reel is an 18-second, 1080×1920 MP4 built as one continuous animation, not a slideshow:
every shot drops onto the court in the order it happened (with a live shot/FG%/game
counter), the dots slide into hexes that grow and take their colour, the
headline zone is spotlit while its number counts up, and the shot diet builds
underneath. It is exported as H.264 High 4.1 with BT.709 colour tags and a silent 48 kHz
audio track (add music in the app). All text sits inside Instagram's safe area,
and the final frame is saved as `_reel_cover.png`.

## Head-to-head Reel

[![Luka vs SGA: click to watch](output/luka_doncic_vs_shai_gilgeous-alexander_2026-27_reel_cover.png)](output/luka_doncic_vs_shai_gilgeous-alexander_2026-27_reel.mp4)

```bash
python -m src.versus "Luka Doncic" "Shai Gilgeous-Alexander" --handle @yourhandle
```

Two players on **one split court**: player A's shots are folded onto the left
half and player B's onto the right, on the same scale. Two stacked courts would each be
too small on a phone. Folding gives up left-versus-right preference, but keeps distance,
angle and efficiency, which is what a comparison is about.

- **The question picks itself.** The headline asks about the shot family that makes up
  at least 15% of *both* players' shots and where their FG% differs most
  ("Who's better at the rim: Antetokounmpo or Jokić?"). Long hyphenated
  surnames become initials in the headline ("SGA").
- **Hex size = share of his own shots**, not raw count, so a player who has
  missed games isn't drawn smaller.
- **The animation:** both players' shots rain in together, with a live FG% for each; the dots condense into
  hexes; then a spotlight sweeps zone by zone while each head-to-head row appears.
  The higher FG% is in white with a bar in that zone's colour. Zones with fewer
  than 10 attempts show the raw count and name no winner.

## Sound: effects and voiceover

Both Reels ship with a full soundtrack: sound effects built in code
(`src/sfx.py`, no samples and nothing to license) and a voiceover from
[Piper](https://github.com/rhasspy/piper), an offline neural text-to-speech engine (`src/voice.py`).

- **Effects are timed to the frame.** Each shot makes a sound as it lands: a bright ping for
  a make, a muted "tok" for a miss. They thin out as the shots speed up, so the rain becomes a
  patter rather than noise. There is a whoosh as the dots condense, an impact when the hexes land, a chord when
  colour arrives, a hit for each spotlight, and ticks as numbers count up. In the
  head-to-head, each player's shots play on their own side of the stereo field.
- **The narration is written from the data**, one line per beat of the animation
  ("From mid-range: Dončić, 53 percent. SGA, 43."). The effects drop
  about 10 dB under the voice. A line that runs long is re-spoken slightly faster, and
  the spotlight holds are timed to fit the spoken stat.
- **Names are respelled for the voice** ("Dončić" → "Donchich", "Jokić" → "Yokich"); add
  more to `PRONOUNCE` in `src/voice.py`.
- `--no-voice` gives effects only, for laying music under in the app.

The voice model (`en_US-ryan-high`, ~115 MB) is not in the repo. Download
`en_US-ryan-high.onnx` and `.onnx.json` from
[rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/ryan/high)
into `assets/voices/`.

## How to read the chart

- **Hex size** = how often the player shoots from that spot (area scales with attempts).
- **Hex colour** = the player's FG% in that NBA shot zone minus the league's FG%
  in the same zone. Red is better than league average, blue is worse, and grey is about average.
- **Shot-diet strip** = share of shots and FG% for five shot families, with
  the difference from league average in brackets.
- **Headline** = generated from the data: the shot family where the player adds
  the most points over a league-average shooter taking the same shots.

## Design decisions

These are the choices that separate a portfolio chart from a default plot.

**Colour comes from the zone, size from the spot.** With about 500 shots spread over about
200 hexes, most hexes hold only a few shots, so a per-hex FG% would be noise.
Each shot instead inherits its zone's FG% versus league average (one comparison
per official NBA zone, matching the league table exactly), while size still
shows exactly where the shots come from.

**Small samples fade toward grey.** A zone where a player went 0-for-2 is not
"37 points below average"; it is unknown. Each zone's FG% is blended with 15
league-average "phantom" shots (empirical-Bayes shrinkage), so 5-shot zones keep 25%
of their difference and 200-shot zones keep 93%. Colour intensity therefore
tracks confidence. The text always states the raw numbers, and a family with
fewer than 10 attempts shows "2 of 4" rather than a percentage.

**A diverging scale with a grey midpoint.** It uses two opposite hues (cool blue, warm
red) and a neutral middle, so "league average" reads as nothing to see. It is
clipped at ±10 points so the middle of the scale isn't washed out by outliers.

**Area, not width, encodes volume.** Hex side length grows with the square root
of attempts, so twice the shots means twice the ink. Size is capped at the
97th-percentile hex: the rim can hold 80+ attempts, and an uncapped scale would
shrink every other hex to a dot.

**The title states the takeaway.** It reads "Jokić does his damage in the paint", not
"Jokić Shot Chart". The line below gives the evidence, so the reader can check the claim.

**No chart junk.** There are no axes, ticks, gridlines, borders or logos. The court is drawn
in thin, low-contrast lines because it is context, not data. Text hierarchy comes
from size and weight alone.

**Colour never carries meaning alone.** The v1 scatter uses the requested green/red
for makes and misses, but also gives them different shapes (o / x). The strip's
numbers are printed in text colour with a small colour chip beside them.

## The three versions

| v1: coordinate check | v2: hexbin | v3: polished |
|---|---|---|
| ![v1](output/luka_doncic_2026-27_v1_scatter.png) | ![v2](output/luka_doncic_2026-27_v2_hexbin.png) | ![v3](output/luka_doncic_2026-27_v3.png) |

v1 checks that the data's coordinates line up with the drawn court. v2 proves the
encoding. v3 is the version made to be published.

## Project structure

```
nba-shot-chart/
├── src/
│   ├── fetch.py    # ShotChartDetail download: retries, CSV cache, player lookup
│   ├── court.py    # Regulation NBA half court in nba_api coordinates
│   ├── chart.py    # Binning, shrinkage, v1/v2/v3 charts, CLI
│   ├── reel.py     # Animated 9:16 Reel (matplotlib frames piped to ffmpeg)
│   ├── versus.py   # Head-to-head Reel on a split court
│   ├── sfx.py      # Sound effects synthesised in numpy, mixing and ducking
│   └── voice.py    # Piper voiceover fitted to the animation timeline
├── assets/fonts/   # Barlow (SIL Open Font License)
├── data/raw/       # Cached API pulls (gitignored; rebuilt on first run)
├── notebooks/      # Exploration
└── output/         # Rendered PNGs
```

## Data notes

- Source: NBA Stats `ShotChartDetail`, which returns every field-goal attempt
  (location in tenths of a foot, hoop at the origin) plus league FG% for each of
  its 20 official shot zones. `context_measure_simple="FGA"` is required; the default
  returns made shots only.
- **Headers:** a common tip is to send a custom browser User-Agent to
  stats.nba.com. In testing, a hand-written header set made every request hang,
  while `nba_api`'s built-in headers answered in under a second. The fetcher
  relies on `nba_api`'s headers and adds a timeout plus retries with backoff.
- Shots beyond 40 ft from the baseline (heaves) are counted in totals but not drawn.

Data © NBA.com. This is an independent, non-commercial project.
