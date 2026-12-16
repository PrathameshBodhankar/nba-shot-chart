"""Draw an NBA half court in the same coordinate system as nba_api shot data.

Coordinate system (ShotChartDetail LOC_X / LOC_Y):
  * units are tenths of a foot (10 units = 1 ft)
  * the centre of the hoop is the origin (0, 0)
  * x runs sideline to sideline (-250 .. 250)
  * y runs from the baseline (about -52.5) towards half court (417.5)

All dimensions below are official NBA measurements converted to these units.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Arc, Circle, Rectangle

FT = 10  # data units per foot

# --- official NBA dimensions, relative to the hoop centre -----------------
HOOP_RADIUS = 0.75 * FT              # 18-inch rim
BASELINE_Y = -5.25 * FT              # hoop centre is 63 in from the baseline
BACKBOARD_Y = -1.25 * FT             # backboard face is 15 in behind hoop centre
BACKBOARD_HALF_WIDTH = 3 * FT        # 6-ft backboard
LANE_HALF_WIDTH = 8 * FT             # 16-ft wide paint
FT_LINE_Y = BASELINE_Y + 19 * FT     # free-throw line is 19 ft from baseline
FT_CIRCLE_RADIUS = 6 * FT
RESTRICTED_RADIUS = 4 * FT
THREE_RADIUS = 23.75 * FT            # 23 ft 9 in at the top of the arc
CORNER_THREE_X = 22 * FT             # 22 ft in the corners
HALF_COURT_Y = BASELINE_Y + 47 * FT  # court is 94 ft long
COURT_HALF_WIDTH = 25 * FT           # court is 50 ft wide

# Where the straight corner-three line meets the arc (about 14 ft up the sideline)
CORNER_THREE_Y = (THREE_RADIUS**2 - CORNER_THREE_X**2) ** 0.5


def draw_court(
    ax: Axes | None = None,
    color: str = "#888888",
    lw: float = 1.0,
    outer_lines: bool = True,
    y_max: float = 0.75 * 47 * FT,
) -> Axes:
    """Draw a half court on `ax` and set sensible limits.

    Parameters
    ----------
    ax : matplotlib Axes to draw on (created if None).
    color, lw : line colour and width. Keep these quiet: the court is context,
        the shots are the data.
    outer_lines : draw the baseline and sidelines.
    y_max : how far up the floor to show. The default (~35 ft from baseline)
        covers every meaningful shot while leaving out empty backcourt.
        Pass HALF_COURT_Y to show the whole half court.
    """
    if ax is None:
        ax = plt.gca()

    style = dict(color=color, lw=lw, fill=False, zorder=0)

    elements = [
        # Hoop and backboard
        Circle((0, 0), HOOP_RADIUS, **style),
        Rectangle((-BACKBOARD_HALF_WIDTH, BACKBOARD_Y), 2 * BACKBOARD_HALF_WIDTH, 0, **style),
        # Paint (the lane), from baseline to free-throw line
        Rectangle((-LANE_HALF_WIDTH, BASELINE_Y), 2 * LANE_HALF_WIDTH, FT_LINE_Y - BASELINE_Y, **style),
        # Free-throw circle: solid top half, dashed bottom half (inside the lane)
        Arc((0, FT_LINE_Y), 2 * FT_CIRCLE_RADIUS, 2 * FT_CIRCLE_RADIUS, theta1=0, theta2=180, **style),
        Arc((0, FT_LINE_Y), 2 * FT_CIRCLE_RADIUS, 2 * FT_CIRCLE_RADIUS, theta1=180, theta2=360,
            linestyle=(0, (4, 4)), **style),
        # Restricted area: 4-ft arc around the hoop, with short legs to the backboard
        Arc((0, 0), 2 * RESTRICTED_RADIUS, 2 * RESTRICTED_RADIUS, theta1=0, theta2=180, **style),
        Rectangle((-RESTRICTED_RADIUS, BACKBOARD_Y), 0, -BACKBOARD_Y, **style),
        Rectangle((RESTRICTED_RADIUS, BACKBOARD_Y), 0, -BACKBOARD_Y, **style),
        # Three-point line: straight corner segments, then the arc
        Rectangle((-CORNER_THREE_X, BASELINE_Y), 0, CORNER_THREE_Y - BASELINE_Y, **style),
        Rectangle((CORNER_THREE_X, BASELINE_Y), 0, CORNER_THREE_Y - BASELINE_Y, **style),
        Arc((0, 0), 2 * THREE_RADIUS, 2 * THREE_RADIUS,
            theta1=_deg_of(CORNER_THREE_X, CORNER_THREE_Y),
            theta2=180 - _deg_of(CORNER_THREE_X, CORNER_THREE_Y), **style),
    ]

    if outer_lines:
        elements.append(
            Rectangle((-COURT_HALF_WIDTH, BASELINE_Y), 2 * COURT_HALF_WIDTH,
                      HALF_COURT_Y - BASELINE_Y, **style)
        )
        # Centre circle (only visible if y_max reaches half court)
        elements.append(Arc((0, HALF_COURT_Y), 12 * FT, 12 * FT, theta1=180, theta2=360, **style))

    for el in elements:
        ax.add_patch(el)

    # Equal aspect so circles are circles; a little padding outside the lines
    ax.set_xlim(-COURT_HALF_WIDTH - 5, COURT_HALF_WIDTH + 5)
    ax.set_ylim(BASELINE_Y - 5, y_max)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def _deg_of(x: float, y: float) -> float:
    """Angle in degrees of point (x, y) from the origin."""
    import math
    return math.degrees(math.atan2(y, x))


if __name__ == "__main__":
    # Quick visual check: python -m src.court
    fig, ax = plt.subplots(figsize=(6, 5.6))
    draw_court(ax, color="black", y_max=HALF_COURT_Y + 5)
    fig.savefig("output/court_check.png", dpi=150, bbox_inches="tight")
    print("saved output/court_check.png")
