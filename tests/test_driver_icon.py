"""icon_present: a recipe-picker slot holds an icon, whatever its colour.

The samples are real: ICON_GRID around the picker's first slot (505, 315),
read from screenshots of live runs.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live import driver  # noqa: E402

# m5-0444-recipe, run-20261214-022904: "burner mining drill" searched, the
# drill (a dark grey icon) is the first result.
DRILL = [
    (196, 188, 197),
    (118, 113, 114),
    (71, 67, 65),
    (90, 93, 96),
    (67, 65, 67),
    (64, 53, 57),
    (107, 108, 85),
    (94, 118, 112),
    (71, 68, 64),
    (94, 49, 2),
    (117, 110, 112),
    (37, 32, 32),
    (69, 70, 70),
    (61, 46, 51),
    (67, 36, 12),
    (144, 133, 140),
    (36, 36, 36),
    (105, 105, 100),
    (75, 63, 66),
    (35, 35, 35),
    (115, 112, 120),
    (35, 35, 35),
    (106, 104, 104),
    (34, 34, 34),
    (56, 44, 49),
]  # noqa: E501
# m5-0333-recipe, run-20261213-223312: the red pack.
RED_PACK = [
    (49, 44, 46),
    (162, 157, 159),
    (133, 128, 130),
    (42, 37, 39),
    (51, 49, 50),
    (50, 44, 49),
    (49, 44, 41),
    (63, 58, 55),
    (44, 39, 36),
    (51, 49, 50),
    (35, 33, 31),
    (255, 225, 224),
    (183, 47, 68),
    (194, 143, 135),
    (44, 44, 44),
    (208, 180, 178),
    (208, 113, 118),
    (236, 97, 94),
    (219, 53, 68),
    (40, 40, 40),
    (106, 78, 78),
    (173, 60, 66),
    (174, 84, 76),
    (106, 45, 50),
    (37, 37, 32),
]  # noqa: E501
# The empty slot next to the drill, and a stretch of world behind no GUI.
EMPTY = [(36, 35, 36)] * 4 + [(34, 32, 33)] + ([(36, 35, 36)] * 4 + [(34, 32, 33)]) * 4
WORLD = [(41, 40, 41), (58, 57, 58), (64, 63, 64), (48, 47, 48), (49, 48, 48)] * 5


def test_a_dark_icon_counts():
    assert driver.icon_present(DRILL)


def test_a_bright_icon_counts():
    assert driver.icon_present(RED_PACK)


def test_flat_slots_and_world_do_not():
    assert not driver.icon_present(EMPTY)
    assert not driver.icon_present(WORLD)
    assert not driver.icon_present([])


# slot_filled's own probes, (0,0) (+6,+6) (-6,-6) (+6,-6) around (505, 315),
# on the same screenshot as DRILL.
DRILL_SLOT_FILLED_PROBES = [(69, 70, 70), (70, 53, 58), (40, 34, 39), (72, 71, 67)]


def test_slot_filleds_test_misses_the_drill():
    """Why icon_present exists: m5-0444 reported "no result" with the drill shown."""
    probes = DRILL_SLOT_FILLED_PROBES
    assert not any(max(p) - min(p) > 25 or max(p) > 95 for p in probes)


class _Shot:
    """GameSession.icon_in_slot without an X server: pixels() is scripted."""

    def __init__(self, samples):
        self.samples = samples
        self.asked = None

    def pixels(self, coords):
        self.asked = coords
        return self.samples


def test_icon_in_slot_samples_the_grid_around_the_slot():
    shot = _Shot(DRILL)
    assert driver.GameSession.icon_in_slot(shot, 505, 315)
    assert shot.asked[0] == (497, 307) and shot.asked[-1] == (513, 323)
