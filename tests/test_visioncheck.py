"""The optional OpenCV ground truth (live/visioncheck.py).

Two kinds of test. The ones without ``pytest.importorskip("cv2")`` run in the
plain environment and pin what must hold when OpenCV is missing: the module
imports, the null checker stands in, the counters and the never-raise rule
work. The others run where cv2 is installed (the nix-shell in the flowvision
module docstring) and exercise every check on frames built here.

Frames are synthetic (numpy terrain, painted GUI panels) except for four tiny
crops of real screens under tests/data/visioncheck: the character screen's
inventory grid and the game menu (lab stills, lossless), and the surroundings
of a wooden chest before and after it was placed (a live run's capture). A
crop's file name ends in the screen position of its top-left corner.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

actions = importlib.import_module("live.actions")
driver = importlib.import_module("live.driver")
vc = importlib.import_module("live.visioncheck")

H, W = 720, 1280
PPT = 48.13
DATA = Path(__file__).resolve().parent / "data" / "visioncheck"
GREY = (49, 48, 49)  # the same in BGR and RGB order, near enough
WORLD_ORIGIN = (450, 340)  # where the unscrolled view sits inside world()
CHARACTER_SCREEN = (309, 164, 971, 484)  # measured window rectangle
HUD_TOOLTIP = (706, 72, 1130, 300)  # what the pointer parked at (1150, 52) brings up
CHEST = (594, 506)  # screen centre of the placed chest in the real crops


# -- frames ---------------------------------------------------------------------


def texture(shape: tuple[int, int], seed: int) -> np.ndarray:
    """Olive terrain as BGR uint8: coarse blotches plus per-pixel grain.

    Green is always at least 12 above red, so no pixel is ever frame grey.
    """
    rng = np.random.default_rng(seed)
    h, w = shape
    coarse = rng.integers(0, 60, (h // 8 + 1, w // 8 + 1))
    g = 50 + np.kron(coarse, np.ones((8, 8), dtype=np.int64))[:h, :w] + rng.integers(0, 40, (h, w))
    return np.stack([g // 4, g, (g * 3) // 4], axis=2).astype(np.uint8)


def world(seed: int = 1) -> np.ndarray:
    return texture((1400, 2200), seed)


def dress(view: np.ndarray) -> np.ndarray:
    """Make a 1280x720 terrain view look like the game window: black margin,
    HUD panels, and the character standing at the centre."""
    frame = view.copy()
    frame[:32] = frame[-32:] = 0
    frame[:, :32] = frame[:, -32:] = 0
    frame[32:326, 1056:1248] = GREY  # research panel + minimap
    frame[616:688, 446:846] = GREY  # quickbar
    frame[616:688, 32:174] = GREY  # weapon bar
    frame[330:390, 620:660] = (90, 120, 160)  # the character does not scroll
    return frame


def view(land: np.ndarray, shift: tuple[int, int] = (0, 0)) -> np.ndarray:
    """The dressed screen with the terrain moved by `shift` px (right/down positive)."""
    ox, oy = WORLD_ORIGIN[0] - shift[0], WORLD_ORIGIN[1] - shift[1]
    return dress(land[oy : oy + H, ox : ox + W])


def paint_window(frame: np.ndarray, rect: tuple[int, int, int, int]) -> np.ndarray:
    """A frame-grey window: 24 px title bar, 8 px border, lighter inner panel."""
    x0, y0, x1, y1 = rect
    frame[y0:y1, x0:x1] = GREY
    frame[y0 + 24 : y1 - 8, x0 + 8 : x1 - 8] = (64, 63, 64)
    return frame


def paint_tooltip(frame: np.ndarray, rect=HUD_TOOLTIP) -> np.ndarray:
    """The science-production tooltip: warm dark grey, a darker graph, a white caption."""
    x0, y0, x1, y1 = rect
    frame[y0:y1, x0:x1] = (29, 35, 37)  # measured (37, 35, 29) RGB
    frame[y0 + 22 : y1 - 56, x0 + 6 : x1 - 6] = (14, 14, 15)
    frame[y0 + 8 : y0 + 14, x0 + 24 : x0 + 160 : 3] = (184, 186, 187)
    return frame


def crop(name: str, cv2) -> tuple[np.ndarray, int, int]:
    """A real crop and the screen position its file name carries."""
    path = next(DATA.glob(f"{name}_*"))
    x, y = (int(v) for v in path.stem.split("_")[-2:])
    image = cv2.imread(str(path))
    assert image is not None, path
    return image, x, y


def paste(frame: np.ndarray, name: str, cv2) -> np.ndarray:
    image, x, y = crop(name, cv2)
    frame[y : y + image.shape[0], x : x + image.shape[1]] = image
    return frame


def character_screen(cv2) -> np.ndarray:
    """A world view with the character screen up: synthetic frame, real slot grid.

    The real grid holds stacks in slots 0..6 (slot 1 is the hand marker).
    """
    frame = paint_window(view(world()), CHARACTER_SCREEN)
    return paste(frame, "inventory-grid", cv2)


def copy_slot(frame: np.ndarray, src: int, dst: int) -> None:
    sx0, sy0, sx1, sy1 = vc.slot_rect(src)
    dx0, dy0, dx1, dy1 = vc.slot_rect(dst)
    frame[dy0:dy1, dx0:dx1] = frame[sy0:sy1, sx0:sx1]


def checker(tmp_path, frame=None, **options):
    lines: list[str] = []
    made = vc.VisionChecker(lambda: frame, tmp_path / "vision", log=lines.append, **options)
    return made, lines


def counts(chk: vc.VisionChecker, fact: str) -> tuple[int, int, int]:
    c = chk.summary()["by_fact"][fact]
    return (c["agreements"], c["disagreements"], c["unknown"])


# == without OpenCV ===============================================================


def load_without_cv2(monkeypatch):
    """A fresh copy of the module, imported while ``import cv2`` fails."""
    monkeypatch.setitem(sys.modules, "cv2", None)  # makes `import cv2` raise ImportError
    spec = importlib.util.spec_from_file_location("visioncheck_nocv2", vc.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def test_the_module_imports_and_says_unavailable_without_cv2(monkeypatch):
    module = load_without_cv2(monkeypatch)
    assert module.available() is False
    assert vc.available() is False  # the already-imported module sees it too


def test_available_is_whether_cv2_imports():
    try:
        import cv2
    except ImportError:
        assert vc.available() is False
    else:
        assert cv2 is not None
        assert vc.available() is True


def test_make_checker_falls_back_to_the_null_checker_without_cv2(monkeypatch, tmp_path):
    module = load_without_cv2(monkeypatch)
    made = module.make_checker(True, lambda: None, tmp_path, print)
    assert isinstance(made, module.NullChecker)
    summary = made.summary()
    assert summary["enabled"] is False
    assert "cv2" in summary["reason"]


def test_make_checker_is_null_when_the_mode_is_off(tmp_path):
    made = vc.make_checker(False, lambda: None, tmp_path, print)
    assert isinstance(made, vc.NullChecker)
    assert made.summary() == {"enabled": False, "reason": "vision check is off"}


def test_null_checker_answers_every_check_with_unknown_and_touches_nothing(tmp_path):
    null = vc.NullChecker("no OpenCV here")
    frame = np.zeros((H, W, 3), np.uint8)
    checks = [
        null.check_gui("world"),
        null.check_gui("window", frame=frame),
        null.check_entity(frame, frame, (640, 360), 2, True, name="stone-furnace"),
        null.check_entity(frame, frame, (640, 360), (1, 2), False, action="remove"),
        null.check_pose(frame, frame, (1.0, 0.0)),
        null.check_inventory_slots({0, 3}),
        null.check_inventory_slots({0}, slots=40, frame=frame),
    ]
    facts = [c.fact for c in checks]
    assert facts == ["gui", "gui", "entity", "entity", "pose", "inventory", "inventory"]
    assert all(c.agree is None and c.frame_path is None for c in checks)
    assert all(c.detail == "no OpenCV here" for c in checks)
    assert null.frame() is None
    assert null.summary() == {"enabled": False, "reason": "no OpenCV here"}
    assert list(tmp_path.iterdir()) == []


def test_null_and_real_checkers_have_the_same_methods():
    public = {n for n in dir(vc.VisionChecker) if not n.startswith("_")}
    assert public <= set(dir(vc.NullChecker))
    assert {"frame", "check_gui", "check_entity", "check_pose", "check_inventory_slots"} <= public


def test_to_bgr_drops_the_x_channel_and_rejects_anything_else():
    bgrx = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    out = vc.to_bgr(bgrx)
    assert out.shape == (2, 3, 3) and out.flags["C_CONTIGUOUS"]
    assert (out == bgrx[:, :, :3]).all()
    assert vc.to_bgr(out) is not None
    for bad in (np.zeros((2, 3), np.uint8), np.zeros((2, 3, 3), np.float32), None):
        with pytest.raises(ValueError):
            vc.to_bgr(bad)


def test_frame_normalises_what_grab_returns(tmp_path):
    chk, _ = checker(tmp_path, frame=np.full((H, W, 4), 7, np.uint8))
    assert chk.frame().shape == (H, W, 3)


def test_frame_grey_is_the_drivers_colour_and_nothing_near_it():
    assert vc.FRAME_GREY[0] == driver.FRAME_GREY
    pixels = np.array(
        [[(49, 48, 49), (50, 49, 50), (48, 47, 49), (29, 35, 37), (64, 63, 64), (14, 46, 47)]],
        dtype=np.uint8,
    )
    assert vc.frame_grey_mask(pixels).tolist() == [[True, True, True, False, False, False]]


def test_slot_cells_tile_the_measured_grid_and_hold_the_bots_click_points():
    """The grid is 300x240 px from (326, 226): a 30 px pitch. actions.inv_slot_px
    steps by 31, which must still land inside the same slot for all 80."""
    assert vc.slot_rect(0) == (326, 226, 356, 256)
    assert vc.slot_rect(79) == (596, 436, 626, 466)
    for index in range(80):
        x0, y0, x1, y1 = vc.slot_rect(index)
        px, py = actions.inv_slot_px(index)
        assert x0 < px < x1 - 1 and y0 < py < y1 - 1, index


def fake_view(monkeypatch, state: str):
    """Replace the cv2 part of the GUI check: vision "sees" `state`. No drawing either."""
    monkeypatch.setattr(vc, "find_window", lambda bgr: vc.GuiView(state, f"fake {state}"))

    def no_cv2():
        raise ImportError("No module named 'cv2'")

    monkeypatch.setattr(vc, "_cv2", no_cv2)


def test_counters_follow_agree_disagree_unknown(monkeypatch, tmp_path):
    chk, lines = checker(tmp_path, frame=np.zeros((H, W, 3), np.uint8))
    fake_view(monkeypatch, "world")
    assert chk.check_gui("world").agree is True
    assert chk.check_gui("menu").agree is False
    fake_view(monkeypatch, "window")
    assert chk.check_gui("tech").agree is True
    assert chk.check_gui("window").agree is True
    assert chk.check_gui("world").agree is False
    fake_view(monkeypatch, "unknown")
    assert chk.check_gui("world").agree is None
    assert counts(chk, "gui") == (3, 2, 1)
    summary = chk.summary()
    assert (summary["agreements"], summary["disagreements"], summary["unknown"]) == (3, 2, 1)
    assert len(lines) == 2  # one line per disagreement, none for the rest
    assert lines[0].startswith("[vision] DISAGREE gui: memory says 'menu', screen shows ")


def test_a_disagreement_is_counted_and_logged_even_if_its_frame_cannot_be_saved(
    monkeypatch, tmp_path
):
    chk, lines = checker(tmp_path, frame=np.zeros((H, W, 3), np.uint8))
    fake_view(monkeypatch, "window")  # and cv2 is "missing", so nothing can be drawn
    check = chk.check_gui("world")
    assert check.agree is False
    assert check.frame_path is None
    assert "frame not saved" in check.detail and "cv2" in check.detail
    assert counts(chk, "gui") == (0, 1, 0)
    assert chk.summary()["disagreement_frames"] == []
    assert lines == [
        "[vision] DISAGREE gui: memory says 'world', screen shows a window (frame None)"
    ]


def test_summary_shape(tmp_path):
    chk, _ = checker(tmp_path)
    blank = {"agreements": 0, "disagreements": 0, "unknown": 0}
    assert chk.summary() == {
        "enabled": True,
        **blank,
        "by_fact": {"gui": blank, "entity": blank, "pose": blank, "inventory": blank},
        "disagreement_frames": [],
    }
    chk.summary()["by_fact"]["gui"]["unknown"] = 99  # a copy: the caller cannot corrupt it
    assert chk.summary()["by_fact"]["gui"] == blank


def test_no_check_raises_into_the_caller(monkeypatch, tmp_path):
    """Whatever breaks - the grab, a frame, the check itself - comes back as an unknown."""

    def broken_grab():
        raise RuntimeError("framebuffer went away")

    lines: list[str] = []
    chk = vc.VisionChecker(broken_grab, tmp_path / "vision", log=lines.append)
    gui = chk.check_gui("world")
    slots = chk.check_inventory_slots({0})
    assert gui.agree is None and "RuntimeError: framebuffer went away" in gui.detail
    assert slots.agree is None and "framebuffer went away" in slots.detail

    bad = np.zeros((4, 4), np.uint8)  # not a frame at all
    entity = chk.check_entity(bad, bad, (1, 1), 1, True)
    pose = chk.check_pose(bad, None, (0.0, 0.0))
    assert entity.agree is None and "ValueError" in entity.detail
    assert pose.agree is None and "ValueError" in pose.detail

    def explode(*args, **kwargs):
        raise ZeroDivisionError("inside the check")

    frame = np.zeros((H, W, 3), np.uint8)
    for name in ("find_window", "footprint_change", "read_slots"):
        monkeypatch.setattr(vc, name, explode)
    results = [
        chk.check_gui("world", frame=frame),
        chk.check_entity(frame, frame, (640, 360), 1, True),
        chk.check_pose(frame, frame, (1.0, 0.0)),
        chk.check_inventory_slots({1}, frame=frame),
    ]
    assert all(c.agree is None and "ZeroDivisionError" in c.detail for c in results)
    assert chk.summary()["unknown"] == 8
    assert chk.summary()["agreements"] == chk.summary()["disagreements"] == 0
    assert lines == []
    assert not (tmp_path / "vision").exists()  # created only for a disagreement frame


def test_a_broken_logger_or_clock_does_not_break_a_check(monkeypatch, tmp_path):
    def bad_log(line):
        raise OSError("log file is gone")

    fake_view(monkeypatch, "window")
    chk = vc.VisionChecker(lambda: np.zeros((H, W, 3), np.uint8), tmp_path, log=bad_log)
    assert chk.check_gui("world").agree is False
    assert counts(chk, "gui") == (0, 1, 0)

    def bad_clock():
        raise OSError("no clock")

    lines: list[str] = []
    chk = vc.VisionChecker(
        lambda: np.zeros((H, W, 3), np.uint8), tmp_path, log=lines.append, clock=bad_clock
    )
    assert chk.check_gui("world").agree is False  # the verdict stands; only the timing is lost
    assert chk.check_gui("menu").agree is True
    assert counts(chk, "gui") == (1, 1, 0)
    assert len(lines) == 1 and chk.seconds == 0.0


def test_arguments_that_make_no_sense_are_unknown_too(tmp_path):
    frame = np.zeros((H, W, 3), np.uint8)
    for chk in (vc.VisionChecker(lambda: frame, tmp_path, log=lambda line: None), vc.NullChecker()):
        results = [
            chk.check_pose(frame, frame, None),
            chk.check_pose(frame, frame, (1.0,)),
            chk.check_inventory_slots(None),
            chk.check_inventory_slots({0}, slots="many"),
            chk.check_entity(frame, frame, None, 1, True),
            chk.check_entity(frame, frame, (640, 360), "big", np.zeros(3)),
            chk.check_entity(frame, frame, (640, 360), 1, True, name=np.array([1, 2])),
            chk.check_gui(["world"]),
        ]
        assert all(c.agree is None and c.frame_path is None for c in results)
        assert results[0].believed is None and results[2].believed is None


def test_time_spent_checking_is_kept_by_the_given_clock(monkeypatch, tmp_path):
    fake_view(monkeypatch, "world")
    ticks = iter(range(100))
    chk, _ = checker(tmp_path, frame=np.zeros((H, W, 3), np.uint8), clock=lambda: next(ticks))
    chk.check_gui("world")
    chk.check_gui("world")
    assert chk.seconds == 2.0  # each check reads the clock at its start and its end


def test_an_unrecognised_gui_belief_is_unknown_not_a_guess(tmp_path):
    chk, _ = checker(tmp_path, frame=np.zeros((H, W, 3), np.uint8))
    check = chk.check_gui("inventory")
    assert check.agree is None and "not a GUI state" in check.detail
    assert set(vc.GUI_BELIEFS) == {"world", "window", "menu", "tech"}


def test_a_move_too_long_for_the_frames_to_overlap_is_unknown(tmp_path):
    chk, _ = checker(tmp_path)
    frame = np.zeros((H, W, 3), np.uint8)
    for move in ((9.0, 0.0), (0.0, -5.0)):
        check = chk.check_pose(frame, frame, move)
        assert check.agree is None and "too little overlap" in check.detail
        assert check.believed == move
    assert counts(chk, "pose") == (0, 0, 2)


# == with OpenCV: check_gui =======================================================


def test_world_view_agrees_with_world_and_disagrees_with_a_believed_window(tmp_path):
    cv2 = pytest.importorskip("cv2")
    frame = view(world())
    chk, lines = checker(tmp_path, frame=np.dstack([frame, np.zeros((H, W), np.uint8)]))  # BGRX
    ok = chk.check_gui("world")
    assert (ok.fact, ok.believed, ok.seen, ok.agree) == ("gui", "world", "world", True)
    assert ok.frame_path is None and lines == []

    wrong = chk.check_gui("window")
    assert (wrong.seen, wrong.agree) == ("world", False)
    saved = Path(wrong.frame_path)
    assert saved == tmp_path / "vision" / "disagree-0001-gui.png"
    assert cv2.imread(str(saved)).shape == (H, W, 3)
    assert lines == [
        "[vision] DISAGREE gui: memory says 'window', screen shows the world view, no window "
        f"(frame {saved})"
    ]
    assert counts(chk, "gui") == (1, 1, 0)
    assert chk.summary()["disagreement_frames"] == [str(saved)]


@pytest.mark.parametrize("believed", ["window", "menu", "tech"])
def test_a_window_agrees_with_any_window_belief(tmp_path, believed):
    pytest.importorskip("cv2")
    chk, _ = checker(tmp_path)
    check = chk.check_gui(believed, frame=paint_window(view(world()), CHARACTER_SCREEN))
    assert (check.seen, check.agree) == ("window", True)


def test_a_window_the_bot_takes_for_the_world_is_a_disagreement_with_a_frame(tmp_path):
    pytest.importorskip("cv2")
    chk, lines = checker(tmp_path, frame=paint_window(view(world()), CHARACTER_SCREEN))
    check = chk.check_gui("world")
    assert (check.seen, check.agree) == ("window", False)
    assert Path(check.frame_path).name == "disagree-0001-gui.png"
    assert Path(check.frame_path).stat().st_size > 0
    assert "memory says 'world', screen shows a window" in lines[0]


def test_the_real_game_menu_is_a_window(tmp_path):
    cv2 = pytest.importorskip("cv2")
    frame = paste(view(world()), "game-menu", cv2)
    seen = vc.find_window(frame)
    assert seen.state == "window"
    assert seen.box == (509, 224, 770, 495)  # 261x271, as on the full real frame
    assert seen.blob_pixels > 2 * vc.WINDOW_MIN_PIXELS  # 9046 there
    chk, _ = checker(tmp_path)
    assert chk.check_gui("menu", frame=frame).agree is True
    assert chk.check_gui("world", frame=frame).agree is False


def test_the_parked_pointers_tooltip_is_not_a_window(tmp_path):
    """The pointer rests at (1150, 52); the research panel answers with a
    424x228 tooltip over the world. It is a panel, but not a frame-grey one."""
    pytest.importorskip("cv2")
    frame = paint_tooltip(view(world()))
    assert vc.find_window(frame).state == "world"
    chk, _ = checker(tmp_path)
    assert chk.check_gui("world", frame=frame).agree is True


def test_the_tooltip_over_a_windows_corner_does_not_hide_the_window(tmp_path):
    """Measured: with the character screen up, that tooltip covers its top
    right corner and takes the top and right frame sides down to ~0.6."""
    pytest.importorskip("cv2")
    frame = paint_tooltip(paint_window(view(world()), CHARACTER_SCREEN))
    seen = vc.find_window(frame)
    assert seen.state == "window"
    assert seen.box == CHARACTER_SCREEN
    chk, _ = checker(tmp_path)
    assert chk.check_gui("window", frame=frame).agree is True


def test_a_full_screen_view_is_a_window(tmp_path):
    """The technology screen and the map: a frame around the whole game area,
    running on under the HUD, so only its top and left sides are in view."""
    pytest.importorskip("cv2")
    frame = view(world())
    frame[32:688, 32:1248] = GREY
    frame[62:656, 446:1236] = (10, 30, 28)  # the tree pane
    frame[64:360, 40:436] = (64, 63, 64)
    seen = vc.find_window(frame)
    assert seen.state == "window" and "full-screen" in seen.why
    chk, _ = checker(tmp_path)
    assert chk.check_gui("tech", frame=frame).agree is True


def test_frame_grey_speckle_in_the_terrain_is_still_the_world():
    pytest.importorskip("cv2")
    frame = view(world())
    rng = np.random.default_rng(5)
    ys, xs = rng.integers(40, 590, 2500), rng.integers(40, 1040, 2500)
    frame[ys, xs] = GREY  # 0.4 % of the area, as much as the worst real view
    frame[200:205, 300:306] = GREY  # and a rock-sized blob
    seen = vc.find_window(frame)
    assert seen.state == "world" and 20 <= seen.blob_pixels < vc.WORLD_MAX_BLOB


def test_what_is_neither_clearly_world_nor_a_framed_box_is_unknown(tmp_path):
    cv2 = pytest.importorskip("cv2")
    chk, lines = checker(tmp_path)
    strip = view(world())
    strip[40:60, 40:1050] = GREY  # a bar, not a box
    blob = view(world())
    cv2.circle(blob, (500, 300), 150, GREY, -1)  # big, grey, no straight sides
    small = paint_window(view(world()), (400, 300, 560, 380))  # a button-sized panel
    black = np.zeros((H, W, 3), np.uint8)
    half_size = view(world())[::2, ::2]
    cutscene = world()[:H, :W].copy()  # terrain edge to edge: no HUD, so not the game view
    loading = np.full((H, W, 3), 24, np.uint8)  # the loading screen's dark backdrop
    for frame in (strip, blob, small, black, half_size, cutscene, loading):
        for believed in ("world", "window"):
            check = chk.check_gui(believed, frame=frame)
            assert (check.seen, check.agree, check.frame_path) == ("unknown", None, None)
    assert "no quickbar" in chk.check_gui("world", frame=cutscene).detail
    assert counts(chk, "gui") == (0, 0, 15)
    assert lines == []


def test_frame_grey_in_lines_too_thin_to_be_a_blob_is_not_called_the_world(tmp_path):
    pytest.importorskip("cv2")
    frame = view(world())
    frame[40:590:8, 40:1040] = GREY
    frame[41:590:8, 40:1040] = GREY  # a quarter of the area, in 2 px lines
    seen = vc.find_window(frame)
    assert seen.state == "unknown" and seen.blob_pixels == 0 and seen.grey_fraction > 0.2
    chk, lines = checker(tmp_path)
    assert chk.check_gui("window", frame=frame).agree is None
    assert lines == []


def test_two_checkers_never_overwrite_each_others_frames(tmp_path):
    pytest.importorskip("cv2")
    frame = view(world())
    first, _ = checker(tmp_path, frame=frame)
    second, _ = checker(tmp_path, frame=frame)  # the same out_dir: a rerun, say
    checks = [first.check_gui("menu"), second.check_gui("tech"), first.check_gui("window")]
    names = [Path(c.frame_path).name for c in checks]
    assert names == ["disagree-0001-gui.png", "disagree-0002-gui.png", "disagree-0003-gui.png"]
    assert len(first.summary()["disagreement_frames"]) == 2


def test_a_quickbar_full_of_icons_is_still_the_world_views_witness():
    pytest.importorskip("cv2")
    frame = view(world())
    for slot in range(10):  # two rows of ten slots, an icon over most of each
        x = 492 + slot * 31
        frame[624:650, x : x + 24] = (30, 140, 220)
        frame[656:682, x : x + 24] = (200, 90, 40)
    assert vc.find_window(frame).state == "world"


# == with OpenCV: check_entity ====================================================


def with_entity(frame: np.ndarray, centre: tuple[int, int], size: int = 2) -> np.ndarray:
    """Paint a machine over most of a size x size footprint, plus its shadow to the east."""
    out = frame.copy()
    half = round(size * PPT / 2)
    cx, cy = centre
    body = (slice(cy - half - 20, cy + half - 8), slice(cx - half + 8, cx + half - 8))
    out[body] = (40, 170, 210)
    out[cy - 6 : cy + half - 8, cx + half - 8 : cx + half + 30] //= 3
    return out


def test_a_placed_entity_changes_its_footprint_and_agrees_with_memory(tmp_path):
    pytest.importorskip("cv2")
    before = view(world())
    after = with_entity(before, (500, 400))
    chk, lines = checker(tmp_path)
    check = chk.check_entity(before, after, (500, 400), 2, True, name="stone-furnace")
    assert (check.fact, check.believed, check.seen, check.agree) == ("entity", True, True, True)
    assert "footprint" in check.detail
    assert lines == [] and counts(chk, "entity") == (1, 0, 0)


def test_memory_holds_an_entity_the_screen_never_drew(tmp_path):
    cv2 = pytest.importorskip("cv2")
    before = view(world())
    chk, lines = checker(tmp_path)
    check = chk.check_entity(before, before.copy(), (500, 400), 2, True, name="stone-furnace")
    assert (check.seen, check.agree) == (False, False)
    saved = Path(check.frame_path)
    assert saved.name == "disagree-0001-entity.png"
    assert cv2.imread(str(saved)).shape == (H, 2 * W, 3)  # before | after
    assert lines == [
        "[vision] DISAGREE entity: memory says stone-furnace present at (500, 400), "
        f"screen shows the footprint unchanged after the place (frame {saved})"
    ]
    assert counts(chk, "entity") == (0, 1, 0)


def test_a_failed_placement_agrees_when_nothing_changed_and_not_when_something_did(tmp_path):
    pytest.importorskip("cv2")
    before = view(world())
    chk, lines = checker(tmp_path)
    assert chk.check_entity(before, before.copy(), (500, 400), 2, False).agree is True
    check = chk.check_entity(before, with_entity(before, (500, 400)), (500, 400), 2, False)
    assert (check.seen, check.agree) == (True, False)
    assert "memory says entity absent at (500, 400)" in lines[0]
    assert "the footprint changed after the place" in lines[0]


def test_a_removal_reads_a_changed_footprint_as_gone(tmp_path):
    pytest.importorskip("cv2")
    bare = view(world())
    built = with_entity(bare, (700, 300), size=3)
    chk, lines = checker(tmp_path)
    gone = chk.check_entity(built, bare, (700, 300), 3, False, name="tree", action="remove")
    assert (gone.seen, gone.agree) == (False, True)
    still = chk.check_entity(built, built.copy(), (700, 300), 3, False, action="remove")
    assert (still.seen, still.agree) == (True, False)  # memory: gone; screen: nothing changed
    stays = chk.check_entity(built, built.copy(), (700, 300), 3, True, action="remove")
    assert (stays.seen, stays.agree) == (True, True)
    assert "after the remove" in lines[0] and len(lines) == 1


def test_the_real_chest_placement_reads_as_placed(tmp_path):
    """Frames of a live run's capture, 20 s apart: the bare spot with the item
    still on the cursor elsewhere, then the wooden chest standing."""
    cv2 = pytest.importorskip("cv2")
    base = view(world())
    before = paste(base.copy(), "chest-before", cv2)
    after = paste(base.copy(), "chest-after", cv2)
    seen = vc.footprint_change(before, after, CHEST, 1, PPT)
    assert seen.state == "changed"
    assert seen.inner > 0.6 and seen.around < 0.03  # the capture itself: 0.69 and 0.003
    chk, _ = checker(tmp_path)
    assert chk.check_entity(before, after, CHEST, 1, True, name="wooden-chest").agree is True
    assert chk.check_entity(before, after, CHEST, (1, 1), False).agree is False
    assert chk.check_entity(after, after.copy(), CHEST, 1, True).agree is False
    assert chk.check_entity(after, before, CHEST, 1, False, action="remove").agree is True


def test_entity_check_is_unknown_when_vision_cannot_tell(tmp_path):
    pytest.importorskip("cv2")
    land = world()
    before = view(land)
    built = with_entity(before, (500, 400))
    chk, lines = checker(tmp_path)

    scrolled = with_entity(view(land, (40, 0)), (500, 400))  # the camera moved as well
    sliver = before.copy()
    sliver[352:448, 452:462] = (40, 170, 210)  # a tenth of the footprint
    pole = before.copy()
    pole[320:376, 495:505] = (40, 170, 210)  # a pole: all of it above its own tile
    cases = [
        chk.check_entity(before, scrolled, (500, 400), 2, True),
        chk.check_entity(before, sliver, (500, 400), 2, True),
        chk.check_entity(before, pole, (500, 400), 1, True),
        chk.check_entity(before, built, (20, 400), 2, True),  # footprint off the screen
        chk.check_entity(before, built, (1150, 120), 2, True),  # footprint under the minimap
        chk.check_entity(before, built[:-2], (500, 400), 2, True),  # frames of two sizes
        chk.check_entity(before, built, (500, 400), 2, True, action="upgrade"),
        chk.check_entity(before, built, (500, 400), 0, True),
    ]
    assert [c.agree for c in cases] == [None] * 8
    assert all(c.seen is None and c.frame_path is None for c in cases)
    assert "surroundings changed" in cases[0].detail
    assert "neither clearly changed nor clearly unchanged" in cases[1].detail
    assert "neither clearly changed nor clearly unchanged" in cases[2].detail
    assert "outside the world area" in cases[3].detail
    assert "outside the world area" in cases[4].detail
    assert counts(chk, "entity") == (0, 0, 8)
    assert lines == []


def test_no_change_is_only_said_of_a_spot_that_could_have_shown_one(tmp_path):
    """The dangerous answer is "the screen shows nothing there" against a memory
    that holds the entity. A spot hidden in both frames shows nothing either."""
    pytest.importorskip("cv2")
    bare = view(world())
    chk, lines = checker(tmp_path)
    assert vc.ENTITY_AREA == actions.WORLD_RECT

    window = paint_window(bare.copy(), CHARACTER_SCREEN)  # over the spot, before and after
    hidden = chk.check_entity(window, window.copy(), (500, 300), 2, True)
    assert hidden.agree is None and "not a clear world view" in hidden.detail
    opened = chk.check_entity(bare, window, (500, 300), 2, True)  # it opened in between
    assert opened.agree is None

    tooltip = paint_tooltip(bare.copy())  # the pointer was parked for both frames
    assert vc.tooltip_up(tooltip) and not vc.tooltip_up(bare)
    for spot in ((900, 200), (760, 250), (1000, 120), (900, 330)):  # under it, or just below
        under = chk.check_entity(tooltip, tooltip.copy(), spot, 1, True)
        assert under.agree is None and "tooltip" in under.detail, spot
    appeared = chk.check_entity(bare, tooltip, (900, 200), 1, True)  # parked in between
    assert appeared.agree is None

    # under the side panel, below the rectangle flowvision masks for it
    panel = chk.check_entity(bare, bare.copy(), (1150, 295), 1, True)
    assert panel.agree is None and "outside the world area" in panel.detail

    night = (bare * 0.2).astype(np.uint8)
    dark = chk.check_entity(night, night.copy(), (500, 400), 2, True)
    assert dark.agree is None and "too dark" in dark.detail
    black = np.zeros_like(bare)
    assert chk.check_entity(black, black.copy(), (500, 400), 2, True).agree is None

    assert counts(chk, "entity") == (0, 0, 10)
    assert lines == []


def test_the_tooltip_elsewhere_does_not_stop_the_check(tmp_path):
    """The bot parks the pointer after every placement; the tooltip that brings
    up is in most after frames, far from most footprints."""
    pytest.importorskip("cv2")
    bare = view(world())
    chk, _ = checker(tmp_path)
    after = paint_tooltip(with_entity(bare, (500, 400)))
    assert chk.check_entity(bare, after, (500, 400), 2, True).agree is True
    both = paint_tooltip(bare.copy())
    built = paint_tooltip(with_entity(bare, (300, 450)))
    assert chk.check_entity(both, built, (300, 450), 2, True).agree is True
    assert chk.check_entity(both, both.copy(), (300, 450), 2, True).agree is False


def dim(frame: np.ndarray, light: float) -> np.ndarray:
    """The same view with the world darkened; night does not dim the HUD."""
    return dress((frame * light).astype(np.uint8))


def test_a_change_is_still_seen_in_poor_light_but_never_denied(tmp_path):
    cv2 = pytest.importorskip("cv2")
    base = view(world())
    chk, lines = checker(tmp_path)
    built = with_entity(base, (500, 400))
    assert chk.check_entity(dim(base, 0.5), dim(built, 0.5), (500, 400), 2, True).agree is True
    unlit = chk.check_entity(dim(base, 0.3), dim(base, 0.3), (500, 400), 2, True)
    assert unlit.agree is None and "too dark" in unlit.detail

    # the real chest, darkened to a fifth: 6 % of the footprint still differs, 69 % by day
    before = dim(paste(base.copy(), "chest-before", cv2), 0.2)
    after = dim(paste(base.copy(), "chest-after", cv2), 0.2)
    faint = chk.check_entity(before, after, CHEST, 1, True, name="wooden-chest")
    assert faint.agree is None, faint.detail
    assert lines == []


# == with OpenCV: check_pose ======================================================


@pytest.mark.parametrize("shift", [(96, -48), (-150, 60), (3, 2), (0, 0), (330, 0), (0, -190)])
def test_a_walk_scrolls_the_terrain_by_what_memory_says(tmp_path, shift):
    pytest.importorskip("cv2")
    land = world()
    moved = (-shift[0] / PPT, -shift[1] / PPT)  # the terrain scrolls against the walk
    chk, lines = checker(tmp_path)
    check = chk.check_pose(view(land), view(land, shift), moved)
    assert check.agree is True, check.detail
    assert check.seen == pytest.approx(moved, abs=0.05)
    assert check.believed == moved and lines == []


def test_the_scroll_measure_follows_flowvisions_sign_convention():
    pytest.importorskip("cv2")
    land = world()
    scroll = vc.measure_scroll(view(land), view(land, (7, -3)))  # world right 7, up 3
    assert scroll.dx == pytest.approx(7.0, abs=0.1)
    assert scroll.dy == pytest.approx(-3.0, abs=0.1)
    assert scroll.match > 0.95


def test_memory_moved_but_the_screen_stood_still(tmp_path):
    cv2 = pytest.importorskip("cv2")
    frame = view(world())
    chk, lines = checker(tmp_path)
    check = chk.check_pose(frame, frame.copy(), (2.0, 0.0))
    assert check.agree is False
    assert check.seen == pytest.approx((0.0, 0.0), abs=0.02)
    saved = Path(check.frame_path)
    assert saved.name == "disagree-0001-pose.png"
    assert cv2.imread(str(saved)).shape == (H, 2 * W, 3)
    assert lines[0].startswith(
        "[vision] DISAGREE pose: memory says the character moved (+2.00, +0.00) tiles, "
        "screen shows the terrain scrolled as for ("
    )
    assert lines[0].endswith(f"(frame {saved})")
    assert counts(chk, "pose") == (0, 1, 0)


def test_the_screen_scrolled_but_memory_stood_still(tmp_path):
    pytest.importorskip("cv2")
    land = world()
    chk, _ = checker(tmp_path)
    check = chk.check_pose(view(land), view(land, (-96, 48)), (0.0, 0.0))
    assert check.agree is False
    assert check.seen == pytest.approx((96 / PPT, -48 / PPT), abs=0.05)


def test_pose_is_unknown_when_vision_cannot_tell(tmp_path):
    pytest.importorskip("cv2")
    land = world()
    chk, lines = checker(tmp_path)
    still = view(land)

    elsewhere = chk.check_pose(still, view(world(seed=2)), (1.0, 0.0))  # nothing in common
    assert elsewhere.agree is None and "no trustworthy scroll estimate" in elsewhere.detail

    # half a tile and a bit out: more than the tolerance, less than twice it
    borderline = chk.check_pose(still, still.copy(), (0.75, 0.0))
    assert borderline.agree is None and borderline.detail.startswith("borderline")
    assert borderline.seen == pytest.approx((0.0, 0.0), abs=0.02)

    window_up = paint_window(view(land, (48, 0)), CHARACTER_SCREEN)
    blocked = chk.check_pose(still, window_up, (-1.0, 0.0))
    assert blocked.agree is None and "the after frame is not a clear world view" in blocked.detail

    small = chk.check_pose(still[::2, ::2], still[::2, ::2], (0.0, 0.0))
    assert small.agree is None and "1280x720" in small.detail

    assert counts(chk, "pose") == (0, 0, 4)
    assert lines == [] and not (tmp_path / "vision").exists()


def test_terrain_that_repeats_cannot_contradict_memory(tmp_path):
    """On a surface that repeats every 96 px, a 96 px scroll and no scroll look
    the same; whatever the estimate, memory's shift overlays as well."""
    pytest.importorskip("cv2")
    tile = texture((96, 96), seed=3)
    land = np.tile(tile, (15, 23, 1))
    frame = view(land)
    chk, lines = checker(tmp_path)
    check = chk.check_pose(frame, frame.copy(), (96 / PPT, 0.0))
    assert check.agree is None, check.detail
    assert "overlay as well at memory's shift" in check.detail
    assert check.seen == pytest.approx((0.0, 0.0), abs=0.02)
    assert lines == []


def test_overlay_match_needs_enough_overlap():
    pytest.importorskip("cv2")
    patch = vc._pose_patch(view(world()))
    assert vc.overlay_match(patch, patch, 0, 0) == pytest.approx(1.0)
    assert vc.overlay_match(patch, patch, 9, 9) < 0.2  # one blotch off: nothing lines up
    assert vc.overlay_match(patch, patch, 900, 0) is None
    assert vc.overlay_match(patch, patch, 0, 480) is None
    flat = np.zeros_like(patch)
    assert vc.overlay_match(flat, flat, 0, 0) is None


# == with OpenCV: check_inventory_slots ===========================================


def test_the_real_grid_reads_its_seven_stacks(tmp_path):
    cv2 = pytest.importorskip("cv2")
    frame = character_screen(cv2)
    seen = vc.read_slots(frame, 80)
    assert seen.ok and seen.filled == set(range(7)) and seen.unsure == set()
    assert seen.empty == set(range(7, 80))
    chk, lines = checker(tmp_path, frame=frame)
    check = chk.check_inventory_slots(set(range(7)))
    assert (check.fact, check.agree) == ("inventory", True)
    assert check.believed == check.seen == list(range(7))
    assert lines == [] and counts(chk, "inventory") == (1, 0, 0)


def test_a_stack_memory_holds_but_the_screen_does_not_show(tmp_path):
    cv2 = pytest.importorskip("cv2")
    frame = character_screen(cv2)
    chk, lines = checker(tmp_path, frame=frame)
    check = chk.check_inventory_slots({0, 1, 2, 3, 4, 5, 6, 23})
    assert check.agree is False
    assert "memory-only slots [23], screen-only slots []" in check.detail
    saved = Path(check.frame_path)
    assert saved.name == "disagree-0001-inventory.png" and cv2.imread(str(saved)) is not None
    assert lines == [
        "[vision] DISAGREE inventory: memory says stacks in slots [0, 1, 2, 3, 4, 5, 6, 23], "
        f"screen shows icons in slots [0, 1, 2, 3, 4, 5, 6] (frame {saved})"
    ]


def test_an_icon_on_screen_that_memory_does_not_hold(tmp_path):
    cv2 = pytest.importorskip("cv2")
    frame = character_screen(cv2)
    copy_slot(frame, src=4, dst=58)  # the same real icon, drawn where memory has nothing
    chk, _ = checker(tmp_path)
    check = chk.check_inventory_slots(set(range(7)), frame=frame)
    assert check.agree is False
    assert check.seen == [0, 1, 2, 3, 4, 5, 6, 58]
    assert "screen-only slots [58]" in check.detail
    assert counts(chk, "inventory") == (0, 1, 0)


def test_only_the_slots_asked_for_and_on_screen_are_compared(tmp_path):
    cv2 = pytest.importorskip("cv2")
    frame = character_screen(cv2)
    copy_slot(frame, src=4, dst=58)
    chk, _ = checker(tmp_path, frame=frame)
    # with 40 slots, the icon in slot 58 is not this inventory's business
    assert chk.check_inventory_slots(set(range(7)), slots=40).agree is True
    # a 90-slot inventory has a row the screen does not show: slot 85 is left out
    check = chk.check_inventory_slots({0, 1, 2, 3, 4, 5, 6, 58, 85}, slots=90)
    assert check.agree is True and check.believed == [0, 1, 2, 3, 4, 5, 6, 58]


def test_inventory_is_unknown_when_vision_cannot_tell(tmp_path):
    cv2 = pytest.importorskip("cv2")
    chk, lines = checker(tmp_path)
    stacks = set(range(7))

    no_screen = chk.check_inventory_slots(stacks, frame=view(world()))
    assert no_screen.agree is None and "not on the screen" in no_screen.detail

    hovered = character_screen(cv2)
    x0, y0, x1, y1 = vc.slot_rect(40)
    hovered[y0 + 3 : y1 - 3, x0 + 3 : x1 - 3] = (120, 120, 120)  # a highlighted empty slot
    hover = chk.check_inventory_slots(stacks, frame=hovered)
    assert hover.agree is None and "cannot read [40]" in hover.detail

    tooltip = character_screen(cv2)
    tooltip[296:312, 400:500] = (173, 207, 230)  # an item tooltip's cream title bar
    covered = chk.check_inventory_slots(stacks, frame=tooltip)
    assert covered.agree is None and "tooltip" in covered.detail

    panel = character_screen(cv2)
    panel[350:470, 330:520] = (30, 31, 32)  # something dark drawn over twenty-odd slots
    hidden = chk.check_inventory_slots(stacks, frame=panel)
    assert hidden.agree is None and "covers it" in hidden.detail

    assert chk.check_inventory_slots(stacks, slots=0, frame=hovered).agree is None
    assert chk.check_inventory_slots(stacks, frame=hovered[::2, ::2]).agree is None
    assert counts(chk, "inventory") == (0, 0, 6)
    assert lines == []


def test_a_clear_mismatch_outweighs_a_slot_vision_cannot_read(tmp_path):
    cv2 = pytest.importorskip("cv2")
    frame = character_screen(cv2)
    x0, y0, x1, y1 = vc.slot_rect(40)
    frame[y0 + 3 : y1 - 3, x0 + 3 : x1 - 3] = (120, 120, 120)
    chk, _ = checker(tmp_path)
    assert chk.check_inventory_slots({0, 1, 2, 3, 4, 5}, frame=frame).agree is False  # 6 is there


# == with OpenCV: the run report ==================================================


def test_a_runs_summary_counts_every_fact_and_lists_the_frames(tmp_path):
    cv2 = pytest.importorskip("cv2")
    land = world()
    bare = view(land)
    chk = vc.make_checker(True, lambda: bare, tmp_path / "out", log=lambda line: None)
    assert isinstance(chk, vc.VisionChecker)
    assert not (tmp_path / "out").exists()

    chk.check_gui("world")  # agree
    chk.check_gui("menu")  # disagree -> 0001
    chk.check_entity(bare, with_entity(bare, (500, 400)), (500, 400), 2, True)  # agree
    chk.check_entity(bare, bare.copy(), (500, 400), 2, True)  # disagree -> 0002
    chk.check_pose(bare, view(land, (48, 0)), (-48 / PPT, 0.0))  # agree
    chk.check_pose(bare, bare.copy(), (0.0, 9.0))  # unknown
    chk.check_inventory_slots({0}, frame=character_screen(cv2))  # disagree -> 0003
    chk.check_inventory_slots({0})  # unknown: no character screen

    out = tmp_path / "out"
    names = ("disagree-0001-gui.png", "disagree-0002-entity.png", "disagree-0003-inventory.png")
    frames = [str(out / name) for name in names]
    assert chk.summary() == {
        "enabled": True,
        "agreements": 3,
        "disagreements": 3,
        "unknown": 2,
        "by_fact": {
            "gui": {"agreements": 1, "disagreements": 1, "unknown": 0},
            "entity": {"agreements": 1, "disagreements": 1, "unknown": 0},
            "pose": {"agreements": 1, "disagreements": 0, "unknown": 1},
            "inventory": {"agreements": 0, "disagreements": 1, "unknown": 1},
        },
        "disagreement_frames": frames,
    }
    assert sorted(p.name for p in out.iterdir()) == list(names)
    assert chk.seconds >= 0.0
