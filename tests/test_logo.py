import random
import xml.etree.ElementTree as ET

import matplotlib.image as mpimg
import numpy as np
import pytest
from matplotlib.colors import to_rgb
from matplotlib.path import Path as MplPath

import logo

DEFAULT = logo.Params()
EDGE_PARAMS = [
    DEFAULT,
    logo.Params(clef_weight=logo.CLEF_WEIGHT_MIN * 4.0),
    logo.Params(clef_weight=logo.CLEF_WEIGHT_MAX * 4.0),
    logo.Params(otter_plumpness=0.0, wave_detail=0.0),
    logo.Params(otter_plumpness=1.0, wave_detail=1.0),
    logo.Params(dryness=0.0, bleed=0.0),
    logo.Params(dryness=1.0, bleed=1.0),
    logo.Params(size=1.0, clef_weight=0.06),
    logo.Params(size=8.0, clef_weight=0.48),
    logo.Params(seed=0),
    logo.Params(seed=logo.SEED_MAX),
]
VARIANT_KEYS = tuple(logo.VARIANTS)
VARIANT_FNS = [fn for _, fn in logo.VARIANTS.values()]
SVG_NS = "{http://www.w3.org/2000/svg}"


def single_contour_crossings(c: np.ndarray, n: int = 16) -> int:
    """将单条闭合轮廓细分为折线，统计非相邻线段的真自交次数。"""
    p = logo.flatten(c, n)
    a0, a1 = p, np.roll(p, -1, axis=0)
    amin, amax = np.minimum(a0, a1), np.maximum(a0, a1)
    m = len(p)
    r, col = np.ogrid[:m, :m]
    cand = (
        (col - r > 1)
        & (col - r != m - 1)
        & (amax[:, None, 0] >= amin[None, :, 0])
        & (amax[None, :, 0] >= amin[:, None, 0])
        & (amax[:, None, 1] >= amin[None, :, 1])
        & (amax[None, :, 1] >= amin[:, None, 1])
    )
    ri, ci = np.nonzero(cand)
    if not len(ri):
        return 0

    def cross(u, v, w):
        return (v[:, 0] - u[:, 0]) * (w[:, 1] - u[:, 1]) - (v[:, 1] - u[:, 1]) * (w[:, 0] - u[:, 0])

    pa0, pa1, qb0, qb1 = a0[ri], a1[ri], a0[ci], a1[ci]
    hit = (cross(pa0, pa1, qb0) * cross(pa0, pa1, qb1) < 0) & (cross(qb0, qb1, pa0) * cross(qb0, qb1, pa1) < 0)
    return int(hit.sum())


# ---------------------------------------------------------------- 轮廓合法性：有限、闭合、三次 Bézier、方向与无自交


@pytest.mark.parametrize("p", EDGE_PARAMS)
@pytest.mark.parametrize("fn", VARIANT_FNS)
def test_logo_valid_closed_cubic_bezier_across_extremes(fn, p):
    lg = fn(p)
    logo.validate_logo(lg)
    for lyr in lg.layers:
        for c in lyr.outers:
            assert np.isfinite(c).all() and (len(c) - 1) % 3 == 0
            assert np.allclose(c[0], c[-1])
            assert logo.signed_area(c) > 0
            assert single_contour_crossings(c) == 0
        for h in lyr.holes:
            assert np.isfinite(h).all() and (len(h) - 1) % 3 == 0
            assert np.allclose(h[0], h[-1])
            assert logo.signed_area(h) < 0
            assert single_contour_crossings(h) == 0
        mp = logo.to_path([*lyr.outers, *lyr.holes])
        assert set(mp.codes) <= {MplPath.MOVETO, MplPath.CURVE4, MplPath.CLOSEPOLY}


def test_holes_cut_by_winding_orientation_not_even_odd():
    """验证飞白与白文印章刻痕依靠顺时针反方向（nonzero 规则）镂空，而非依赖 even-odd。"""
    lg = logo.variant_c(logo.Params(dryness=0.8))
    hole_layers = [lyr for lyr in lg.layers if lyr.holes]
    assert len(hole_layers) >= 3  # 圆相飞白、谱号飞白、海獭飞白、白文朱印镂空
    for lyr in hole_layers:
        probes = np.vstack([logo.flatten(h, 6).mean(axis=0, keepdims=True) for h in lyr.holes])
        inside_hole = logo.winding(probes, lyr.holes) == -1
        probes = probes[inside_hole]
        if not len(probes):
            continue
        assert (logo.winding(probes, [*lyr.outers, *lyr.holes]) == 0).all()
        reversed_holes = [h[::-1] for h in lyr.holes]
        assert (logo.winding(probes, [*lyr.outers, *reversed_holes]) == 2).all()


# ---------------------------------------------------------------- 海獭 × 中音谱号双重核心特征检查


@pytest.mark.parametrize("key", VARIANT_KEYS)
def test_alto_clef_bars_notch_and_counters(key):
    lg = logo.get_variant(key)(DEFAULT)
    bars = [c for lyr in lg.layers if lyr.tag == "clef_bars" for c in lyr.outers]
    bodies = [c for lyr in lg.layers if lyr.tag == "clef_body" for c in lyr.outers]
    assert len(bars) == 2 and len(bodies) == 1

    b0 = logo.bbox_of([bars[0]])
    b1 = logo.bbox_of([bars[1]])
    body_box = logo.bbox_of(bodies)
    # 左柱粗、右柱细，且依次排在谱号双卷主体左侧
    w_thick, w_thin = b0[2] - b0[0], b1[2] - b1[0]
    assert w_thick > 2.5 * w_thin
    assert b0[2] < b1[0] and b1[2] < body_box[0]

    # 中央 C 尖凹与上下留白
    nx, ny = lg.c_notch
    d = 0.015 * lg.size
    assert logo.winding([(nx - d, ny)], bodies)[0] == 1
    assert logo.winding([(nx + d, ny)], bodies)[0] == 0
    for (cx, cy), sign in zip(lg.clef_counters, (1, -1)):
        assert (cy - ny) * sign > 0
        assert logo.winding([(cx, cy)], bodies)[0] == 0


@pytest.mark.parametrize("key", VARIANT_KEYS)
def test_sea_otter_anatomy_present(key):
    lg = logo.get_variant(key)(DEFAULT)
    face_contours = [c for lyr in lg.layers if lyr.tag == "otter_face" for c in lyr.outers]
    body_contours = [c for lyr in lg.layers if lyr.tag in ("otter_body", "clef_body") for c in lyr.outers]
    assert face_contours and body_contours
    # 海獭鼻头必须落在奶油色脸颊面罩之内
    assert (logo.winding([lg.otter_nose], face_contours) >= 1).any()


def test_three_variants_cover_distinct_compositions():
    a, b, c = (logo.get_variant(k)(DEFAULT) for k in ("a", "b", "c"))
    # A 为同构谱号：C 尖凹严格在 y = 0
    assert a.c_notch[1] == pytest.approx(0.0)
    # B 为仰泳怀抱：包含独立抱爪层 otter_paw，且海獭头在上方、谱号在胸前偏下
    assert any(lyr.tag == "otter_paw" for lyr in b.layers)
    assert b.otter_nose[1] > b.c_notch[1] + 0.2 * DEFAULT.size
    # C 为水墨圆形印章：包含圆相外框层 frame，且谱号在左、海獭在右
    assert any(lyr.tag == "frame" for lyr in c.layers)
    assert c.c_notch[0] < 0.0 < c.otter_nose[0]


# ---------------------------------------------------------------- 破坏结构的反例校验


def _broken_logo(kind: str) -> logo.Logo:
    base = logo.variant_c(DEFAULT)
    if kind == "empty":
        return base._replace(layers=())
    if kind == "no_clef":
        return base._replace(layers=tuple(l for l in base.layers if not l.tag.startswith("clef")))
    if kind == "no_otter":
        return base._replace(layers=tuple(l for l in base.layers if not l.tag.startswith("otter")))
    if kind == "nan":
        bad = base.layers[2].outers[0].copy()
        bad[3, 0] = np.nan
        return base._replace(layers=(*base.layers[:2], base.layers[2]._replace(outers=(bad,)), *base.layers[3:]))
    if kind == "open":
        bad = base.layers[2].outers[0][:-3]
        return base._replace(layers=(*base.layers[:2], base.layers[2]._replace(outers=(bad,)), *base.layers[3:]))
    if kind == "outer_cw":
        bad = base.layers[2].outers[0][::-1]
        return base._replace(layers=(*base.layers[:2], base.layers[2]._replace(outers=(bad,)), *base.layers[3:]))
    if kind == "hole_ccw":
        idx = next(i for i, l in enumerate(base.layers) if l.holes)
        lyr = base.layers[idx]
        return base._replace(
            layers=(*base.layers[:idx], lyr._replace(holes=(lyr.holes[0][::-1],)), *base.layers[idx + 1 :])
        )
    if kind == "hole_outside":
        idx = next(i for i, l in enumerate(base.layers) if l.tag == "clef_body")
        lyr = base.layers[idx]
        far_hole = logo.ensure_cw(logo.ellipse(9.0, 9.0, 0.2, 0.2))
        return base._replace(layers=(*base.layers[:idx], lyr._replace(holes=(far_hole,)), *base.layers[idx + 1 :]))
    if kind == "bad_notch":
        return base._replace(c_notch=(base.c_notch[0] + 0.5, base.c_notch[1]))
    if kind == "bad_nose":
        return base._replace(otter_nose=(8.0, 8.0))
    raise AssertionError(kind)


@pytest.mark.parametrize(
    "kind, pattern",
    [
        ("empty", "没有任何图层"),
        ("no_clef", "缺少中音谱号"),
        ("no_otter", "缺少海獭"),
        ("nan", "非有限"),
        ("open", "未闭合"),
        ("outer_cw", "逆时针"),
        ("hole_ccw", "顺时针"),
        ("hole_outside", "外轮廓之内"),
        ("bad_notch", "尖凹"),
        ("bad_nose", "鼻头"),
    ],
)
def test_validate_logo_rejects_invalid_structures(kind, pattern):
    with pytest.raises(ValueError, match=pattern):
        logo.validate_logo(_broken_logo(kind))


# ---------------------------------------------------------------- 参数校验与参数效应


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(size=0),
        dict(size=-2.0),
        dict(clef_weight=0.10),  # 低于 0.04 * 4.0 = 0.16
        dict(clef_weight=0.50),  # 高于 0.095 * 4.0 = 0.38
        dict(otter_plumpness=-0.01),
        dict(otter_plumpness=1.01),
        dict(wave_detail=-0.1),
        dict(wave_detail=1.2),
        dict(dryness=-0.1),
        dict(dryness=1.1),
        dict(bleed=-0.05),
        dict(bleed=1.05),
        dict(size=float("nan")),
        dict(clef_weight=float("inf")),
        dict(otter_plumpness=True),
        dict(seed=-1),
        dict(seed=logo.SEED_MAX + 1),
        dict(seed=True),
        dict(seed=2.5),
        dict(seed="7"),
    ],
)
def test_params_reject_invalid_values(kwargs):
    with pytest.raises(ValueError):
        logo.Params(**kwargs)


def test_clef_weight_and_plumpness_effects():
    thin_p = logo.Params(clef_weight=0.17, dryness=0.0)
    bold_p = logo.Params(clef_weight=0.36, dryness=0.0)
    for fn in VARIANT_FNS:
        a_thin = sum(logo.signed_area(c) for l in fn(thin_p).layers if l.tag == "clef_bars" for c in l.outers)
        a_bold = sum(logo.signed_area(c) for l in fn(bold_p).layers if l.tag == "clef_bars" for c in l.outers)
        assert a_bold > 1.5 * a_thin

    slim = logo.variant_b(logo.Params(otter_plumpness=0.0, wave_detail=0.0, bleed=0.0))
    chubby = logo.variant_b(logo.Params(otter_plumpness=1.0, wave_detail=0.0, bleed=0.0))
    w_slim = logo.logo_bbox(slim)[2] - logo.logo_bbox(slim)[0]
    w_chubby = logo.logo_bbox(chubby)[2] - logo.logo_bbox(chubby)[0]
    assert w_chubby > w_slim * 1.06


def test_dryness_bleed_and_rng_isolation():
    random.seed(42)
    np.random.seed(42)
    py_state = random.getstate()
    np_state = np.random.get_state()

    c_dry0 = logo.variant_c(logo.Params(dryness=0.0, bleed=0.0))
    c_dry1 = logo.variant_c(logo.Params(dryness=0.9, bleed=0.8, seed=7))
    c_dry1_dup = logo.variant_c(logo.Params(dryness=0.9, bleed=0.8, seed=7))
    c_dry1_other = logo.variant_c(logo.Params(dryness=0.9, bleed=0.8, seed=19))

    # dryness=0 时飞白消失（仅剩白文印章刻痕），bleed=0 时无半透明墨晕
    non_seal_holes_0 = [h for l in c_dry0.layers if l.tag != "wave" for h in l.holes]
    non_seal_holes_1 = [h for l in c_dry1.layers if l.tag != "wave" for h in l.holes]
    assert non_seal_holes_0 == []
    assert len(non_seal_holes_1) >= 4
    assert not [l for l in c_dry0.layers if l.tag == "bleed"]
    assert [l for l in c_dry1.layers if l.tag == "bleed"]

    # seed 确定性复现且不污染全局随机状态
    assert random.getstate() == py_state
    after = np.random.get_state()
    assert after[0] == np_state[0] and np.array_equal(after[1], np_state[1]) and after[2:] == np_state[2:]
    assert all(
        np.array_equal(x, y)
        for l1, l2 in zip(c_dry1.layers, c_dry1_dup.layers)
        for x, y in zip(l1.outers, l2.outers)
    )
    body1 = next(l.outers[0] for l in c_dry1.layers if l.tag == "clef_body")
    body2 = next(l.outers[0] for l in c_dry1_other.layers if l.tag == "clef_body")
    assert not np.array_equal(body1, body2)


# ---------------------------------------------------------------- 配色、纯矢量导出与小尺寸可读性


def test_mono_palettes_strictly_two_colors():
    for pal in (logo.MONO, logo.MONO_DARK):
        allowed = {pal.bg, pal.fur}
        for fn in VARIANT_FNS:
            lg = fn(DEFAULT)
            resolved = {pal.resolve(lyr.role) for lyr in lg.layers if lyr.alpha == 1.0}
            assert resolved == allowed


def test_export_all_pure_vector_svg_and_png(tmp_path):
    written = logo.export_all(tmp_path)
    expected = {f"variant_{k}.{ext}" for k in VARIANT_KEYS for ext in ("png", "svg")} | {
        "compare.png",
        "breakdown.png",
        "small_scale.png",
        "avatars.png",
    }
    assert set(written) == expected

    pal = logo.PALETTES["kelp"]
    for k in VARIANT_KEYS:
        img = mpimg.imread(written[f"variant_{k}.png"])[..., :3]
        assert img.shape == (512, 512, 3)
        for col in (pal.bg, pal.fur, pal.cream):
            assert (np.abs(img - to_rgb(col)).max(axis=2) < 0.03).sum() > 25

        root = ET.parse(written[f"variant_{k}.svg"]).getroot()
        assert root.get("viewBox")
        assert not root.findall(f".//{SVG_NS}image"), "SVG 必须为纯矢量，不得嵌入栅格图"
        assert len(root.findall(f".//{SVG_NS}path")) >= 5

    # B 与 C 默认含墨晕/水晕裁切路径
    for k in ("b", "c"):
        root = ET.parse(written[f"variant_{k}.svg"]).getroot()
        assert root.findall(f".//{SVG_NS}clipPath")


@pytest.mark.parametrize("px", [32, 64])
@pytest.mark.parametrize("fn", VARIANT_FNS)
def test_small_scale_raster_clarity(fn, px):
    rgba = logo.rasterize(fn(DEFAULT), logo.MONO, px=px)
    assert rgba.shape == (px, px, 4)
    dark_ratio = (rgba[..., :3].astype(int).sum(axis=2) < 3 * 128).mean()
    assert 0.12 < dark_ratio < 0.62
