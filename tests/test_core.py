"""python -m pytest: checks the browser code in Node on drawn spoons of known size."""
import json, pathlib, subprocess, sys, cv2, numpy as np, pytest
ROOT = pathlib.Path(__file__).parents[1]; sys.path.insert(0, str(ROOT / "eval")); from photos import card, run
def js(code): r = subprocess.run(["node", "--input-type=module", "-e", f'import * as c from "{(ROOT / "site/core.js").as_uri()}"; console.log(JSON.stringify({code}))'], capture_output=True, text=True); assert r.returncode == 0, r.stderr; return json.loads(r.stdout)
K = 5                                                                    # pixels per millimetre in the drawings
def sheet(shape, paper=(60, 130, 60), with_card=True, colour=(200, 205, 205)):
    im = np.full((1200, 1600, 3), paper, np.float32)
    if with_card: c, a = card(np.random.default_rng(3)); k = cv2.resize(c, (int(85.6 * K), int(53.98 * K)), interpolation=cv2.INTER_AREA); a = cv2.resize(a, k.shape[1::-1], interpolation=cv2.INTER_AREA)[..., None]; im[760:760 + k.shape[0], 500:500 + k.shape[1]] = im[760:760 + k.shape[0], 500:500 + k.shape[1]] * (1 - a) + k * a
    if shape is not None: cv2.fillPoly(im, [np.int32(shape)], colour, cv2.LINE_8)
    return np.clip(cv2.GaussianBlur(im, (0, 0), 1) + np.random.default_rng(0).normal(0, 3, im.shape), 0, 255).astype(np.uint8)
def pair(long=50, wide=32, deep=9, flip=False, **k):
    """A bowl whose sections are parabolas: volume = 2/3 * integral of width times depth."""
    x = np.linspace(0, 1, 200); w = wide * np.sqrt(np.clip(1 - (2 * x - 1) ** 2, 0, 1)); d = deep * (1 - (2 * x - 1) ** 2); X = 700 + x * long * K; top = np.r_[np.c_[X, 400 - w * K / 2], np.c_[X, 400 + w * K / 2][::-1]]; side = np.r_[np.c_[X, np.full(200, 400.)], np.c_[X, 400 + (d + 1) * K][::-1]]; hx = [300, 720]; f = lambda p: np.c_[1600 - p[:, 0], p[:, 1]] if flip else p
    a = sheet(f(top), **k); b = sheet(f(side), **k); 
    for im, y in ((a, 400), (b, 404)): q = f(np.array([[hx[0], y - 18], [hx[1], y - 18], [hx[1], y + 18], [hx[0], y + 18]] if im is a else [[hx[0], y - 4], [hx[1], y - 4], [hx[1], y + 6], [hx[0], y + 6]], float)); cv2.fillPoly(im, [np.int32(q)], (200, 205, 205))
    return a, b, 2 / 3 * np.trapezoid(w * d, x) * long / 1000
def ask(a, b, wall=1): return run([(a, b, wall)])[0]
@pytest.mark.parametrize("long, wide, deep", [(50, 32, 9), (42, 28, 7), (62, 42, 12)])
def test_size_of_a_drawn_spoon(long, wide, deep): a, b, v = pair(long, wide, deep); r = ask(a, b); assert r["problem"] is None and r["wide"] == pytest.approx(wide, rel=.06) and r["long"] == pytest.approx(long, rel=.12) and .65 < r["ml"] / v < 1.1
def test_a_deeper_spoon_holds_more(): x, y = (ask(*pair(deep=d)[:2])["ml"] for d in (7, 11)); assert y > x * 1.35
def test_a_thicker_edge_holds_less(): a, b, _ = pair(); assert ask(a, b, 3)["ml"] < ask(a, b, 1)["ml"] * .85
def test_the_tip_may_point_left(): a, b, _ = pair(); c, d, _ = pair(flip=True); assert ask(c, d)["ml"] == pytest.approx(ask(a, b)["ml"], rel=.08)
def test_missing_card_grey_paper_no_spoon():
    a, b, _ = pair(); assert ask(sheet(None, with_card=False), b)["problem"] == "card" and ask(sheet(None), b)["problem"] in ("spoon", "contrast", "handle"); g, h, _ = pair(paper=(200, 200, 200)); r = ask(g, h); assert r["problem"] == "paper" and r["photo"] == 1 and ask(a, h)["photo"] == 2
def test_waterline_stays_below_the_rim():
    m = js("(() => { const rim = Array.from({ length: 150 }, (_, i) => 2 - 1.5 * Math.sin(i / 149 * Math.PI)), base = rim.map((r, i) => r - 9 * Math.sin(i / 149 * Math.PI)), l = c.waterline(rim, base, 1); return Math.min(...rim.map((r, i) => i < 4 ? 9 : r - l.m * i * .3 - l.b)); })()"); assert m > -1e-9
def test_volume_grows_with_the_cube_of_the_size(): a, b = js("[1, 2].map(k => { const n = 150 * k, rim = Array(n).fill(0), base = rim.map((_, i) => -9 * k * Math.sin((i + .5) / n * Math.PI)), width = rim.map((_, i) => 30 * k * Math.sin((i + .5) / n * Math.PI)); return c.volume({ width, rim, base }, .001).ml; })"); assert b / a == pytest.approx(8, rel=.03)
def test_water_in_a_glass(): r = js("c.water(10, 60, 17.7)"); assert r["ml"] == pytest.approx(5.0, abs=.01) and r["low"] < 5 < r["high"] and js("[c.water(0, 60, 10), c.water(10, NaN, 10), c.water(10, 60, 0)]") == [None] * 3
def test_example_photos(): r = ask(*(cv2.imread(str(ROOT / f"site/{n}.jpg")) for n in ("above", "side")), .5); assert r["problem"] is None and 3 < r["ml"] < 5
