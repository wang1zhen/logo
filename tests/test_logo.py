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
    logo.Params(otter_plumpness=0.0, enso_weight=0.0),
    logo.Params(otter_plumpness=1.0, enso_weight=1.0),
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
    """将单条闭合三次 Bézier 轮廓细分为折线，统计非相邻线段的真自交次数。"""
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


@pytest.mark.parametrize("key", VARIANT_KEYS)
def test_holes_cut_by_winding_orientation_not_even_odd(key):
    """验证飞白与印章/扇贝刻纹依靠顺时针反方向（nonzero 规则）镂空，而非依赖 even-odd。"""
    lg = logo.get_variant(key)(logo.Params(dryness=0.8))
    hole_layers = [lyr for lyr in lg.layers if lyr.holes]
    assert len(hole_layers) >= 2
    for lyr in hole_layers:
        probes = np.vstack([logo.flatten(h, 6).mean(axis=0, keepdims=True) for h in lyr.holes])
        inside_hole = logo.winding(probes, lyr.holes) == -1
        probes = probes[inside_hole]
        if not len(probes):
            continue
        assert (logo.winding(probes, [*lyr.outers, *lyr.holes]) == 0).all()
        reversed_holes = [h[::-1] for h in lyr.holes]
        assert (logo.winding(probes, [*lyr.outers, *reversed_holes]) == 2).all()


# ---------------------------------------------------------------- 核心命题校验：海獭代替最左粗画 + 细竖画 + 双卷谱身 + 圆相印章


@pytest.mark.parametrize("key", VARIANT_KEYS)
def test_otter_replaces_leftmost_stroke_of_alto_clef(key):
    lg = logo.get_variant(key)(DEFAULT)
    pillars = [c for lyr in lg.layers if lyr.tag == "otter_pillar" for c in lyr.outers]
    thins = [c for lyr in lg.layers if lyr.tag == "clef_thin" for c in lyr.outers]
    bodies = [c for lyr in lg.layers if lyr.tag == "clef_body" for c in lyr.outers]
    faces = [c for lyr in lg.layers if lyr.tag == "otter_face" for c in lyr.outers]
    ensos = [c for lyr in lg.layers if lyr.tag == "enso" for c in lyr.outers]

    assert pillars and len(thins) == 1 and len(bodies) == 1 and faces and len(ensos) == 1

    # 在中央 C 水平线上，从左到右严格为：海獭粗柱 → 留白 → 细竖画 → 留白 → 谱号双卷
    ny = lg.c_notch[1]
    e_box = logo.bbox_of(ensos)
    iv_p = logo._x_interval_at_y(pillars, ny, e_box[0], e_box[2])
    iv_t = logo._x_interval_at_y(thins, ny, e_box[0], e_box[2])
    iv_b = logo._x_interval_at_y(bodies, ny, e_box[0], e_box[2])
    assert iv_p is not None and iv_t is not None and iv_b is not None
    assert iv_p[1] < iv_t[0] < iv_t[1] < iv_b[0]
    assert (iv_p[1] - iv_p[0]) > 4.0 * (iv_t[1] - iv_t[0])

    # 海獭鼻头位于左侧海獭粗柱与面罩内部（位于细竖画左侧）
    assert lg.otter_nose[0] < iv_t[0]
    assert (logo.winding([lg.otter_nose], faces) >= 1).any()
    assert (logo.winding([lg.otter_nose], pillars) >= 1).any()

    # 中央 C 尖凹与上下卷叶留白
    nx, _ = lg.c_notch
    d = 0.015 * lg.size
    assert logo.winding([(nx - d, ny)], bodies)[0] == 1
    assert logo.winding([(nx + d, ny)], bodies)[0] == 0
    for (cx, cy), sign in zip(lg.clef_counters, (1, -1)):
        assert (cy - ny) * sign > 0
        assert logo.winding([(cx, cy)], bodies)[0] == 0


def test_three_variants_distinct_postures_and_features():
    a, b, c = (logo.get_variant(k)(DEFAULT) for k in ("a", "b", "c"))

    # A 含右下压角白文小印（位于 x > 0.2 * size）
    a_wave_boxes = [logo.bbox_of(l.outers) for l in a.layers if l.tag == "wave" and l.role == "accent"]
    assert any(bx[0] > 0.20 * DEFAULT.size for bx in a_wave_boxes)

    # B 为正面仰泳立柱，鼻头位于左柱对称轴上，且具备胸腹浅褐毛色层 chest
    assert any(l.role == "chest" for l in b.layers)
    assert abs(b.otter_nose[0] - a.otter_nose[0]) > 0.002 * DEFAULT.size

    # C 为水尾连波：海獭柱体底端向右延伸越过 x = 0 承托谱底，且上胸抱有扇贝（accent + holes）
    c_pillars = [cnt for l in c.layers if l.tag == "otter_pillar" for cnt in l.outers]
    assert logo.bbox_of(c_pillars)[2] > 0.15 * DEFAULT.size
    a_pillars = [cnt for l in a.layers if l.tag == "otter_pillar" for cnt in l.outers]
    assert logo.bbox_of(a_pillars)[2] < 0.0
    assert any(l.tag == "wave" and l.role == "accent" and len(l.holes) == 2 for l in c.layers)


# ---------------------------------------------------------------- 破坏结构的反例校验


def _broken_logo(kind: str) -> logo.Logo:
    base = logo.variant_a(DEFAULT)
    if kind == "empty":
        return base._replace(layers=())
    if kind == "no_otter":
        return base._replace(layers=tuple(l for l in base.layers if l.tag != "otter_pillar"))
    if kind == "no_thin":
        return base._replace(layers=tuple(l for l in base.layers if l.tag != "clef_thin"))
    if kind == "no_enso":
        return base._replace(layers=tuple(l for l in base.layers if l.tag != "enso"))
    if kind == "nan":
        idx = next(i for i, l in enumerate(base.layers) if l.tag == "clef_body")
        bad = base.layers[idx].outers[0].copy()
        bad[4, 1] = np.nan
        return base._replace(layers=(*base.layers[:idx], base.layers[idx]._replace(outers=(bad,)), *base.layers[idx + 1 :]))
    if kind == "open":
        idx = next(i for i, l in enumerate(base.layers) if l.tag == "clef_body")
        bad = base.layers[idx].outers[0][:-3]
        return base._replace(layers=(*base.layers[:idx], base.layers[idx]._replace(outers=(bad,)), *base.layers[idx + 1 :]))
    if kind == "outer_cw":
        idx = next(i for i, l in enumerate(base.layers) if l.tag == "clef_body")
        bad = base.layers[idx].outers[0][::-1]
        return base._replace(layers=(*base.layers[:idx], base.layers[idx]._replace(outers=(bad,)), *base.layers[idx + 1 :]))
    if kind == "hole_ccw":
        idx = next(i for i, l in enumerate(base.layers) if l.holes)
        lyr = base.layers[idx]
        return base._replace(
            layers=(*base.layers[:idx], lyr._replace(holes=(lyr.holes[0][::-1],)), *base.layers[idx + 1 :])
        )
    if kind == "pillar_crosses_thin":
        # 把细竖柱往左移进海獭粗柱内部，破坏左起排列顺序
        idx = next(i for i, l in enumerate(base.layers) if l.tag == "clef_thin")
        lyr = base.layers[idx]
        shifted = lyr.outers[0] - np.array([0.6, 0.0])
        return base._replace(layers=(*base.layers[:idx], lyr._replace(outers=(shifted,)), *base.layers[idx + 1 :]))
    if kind == "outside_enso":
        clean = logo.silhouette(base)
        idx = next(i for i, l in enumerate(clean.layers) if l.tag == "enso")
        lyr = clean.layers[idx]
        shrunk = lyr.outers[0] * 0.35
        return clean._replace(layers=(*clean.layers[:idx], lyr._replace(outers=(shrunk,)), *clean.layers[idx + 1 :]))
    if kind == "bad_notch":
        return base._replace(c_notch=(base.c_notch[0] + 0.5, base.c_notch[1]))
    if kind == "bad_nose":
        return base._replace(otter_nose=(3.0, 3.0))
    raise AssertionError(kind)


@pytest.mark.parametrize(
    "kind, pattern",
    [
        ("empty", "没有任何图层"),
        ("no_otter", "otter_pillar"),
        ("no_thin", "clef_thin"),
        ("no_enso", "enso"),
        ("nan", "非有限"),
        ("open", "未闭合"),
        ("outer_cw", "逆时针"),
        ("hole_ccw", "顺时针"),
        ("pillar_crosses_thin", "左起顺序"),
        ("outside_enso", "圆相印章外环之内"),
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
        dict(clef_weight=0.12),  # < 0.04 * 4.0 = 0.16
        dict(clef_weight=0.40),  # > 0.09 * 4.0 = 0.36
        dict(otter_plumpness=-0.01),
        dict(otter_plumpness=1.01),
        dict(enso_weight=-0.1),
        dict(enso_weight=1.2),
        dict(dryness=-0.1),
        dict(dryness=1.1),
        dict(bleed=-0.05),
        dict(bleed=1.05),
        dict(size=float("nan")),
        dict(clef_weight=float("inf")),
        dict(enso_weight=True),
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


def test_parameter_monotonic_effects():
    thin_p = logo.Params(clef_weight=0.16, dryness=0.0)
    bold_p = logo.Params(clef_weight=0.36, dryness=0.0)
    for fn in VARIANT_FNS:
        a_thin = sum(logo.signed_area(c) for l in fn(thin_p).layers if l.tag == "clef_thin" for c in l.outers)
        a_bold = sum(logo.signed_area(c) for l in fn(bold_p).layers if l.tag == "clef_thin" for c in l.outers)
        assert a_bold > 1.8 * a_thin

    slim = logo.variant_b(logo.Params(otter_plumpness=0.0, dryness=0.0))
    chubby = logo.variant_b(logo.Params(otter_plumpness=1.0, dryness=0.0))
    w_slim = sum(logo.signed_area(c) for l in slim.layers if l.tag == "otter_pillar" for c in l.outers)
    w_chubby = sum(logo.signed_area(c) for l in chubby.layers if l.tag == "otter_pillar" for c in l.outers)
    assert w_chubby > w_slim * 1.12

    light_e = logo.variant_a(logo.Params(enso_weight=0.0, dryness=0.0))
    heavy_e = logo.variant_a(logo.Params(enso_weight=1.0, dryness=0.0))
    e0 = sum(logo.signed_area(c) for l in light_e.layers if l.tag == "enso" for c in l.outers)
    e1 = sum(logo.signed_area(c) for l in heavy_e.layers if l.tag == "enso" for c in l.outers)
    assert e1 > e0 * 1.4


def test_dryness_bleed_and_rng_isolation():
    random.seed(99)
    np.random.seed(99)
    py_state = random.getstate()
    np_state = np.random.get_state()

    a0 = logo.variant_a(logo.Params(dryness=0.0, bleed=0.0))
    a1 = logo.variant_a(logo.Params(dryness=0.9, bleed=0.8, seed=7))
    a1_dup = logo.variant_a(logo.Params(dryness=0.9, bleed=0.8, seed=7))
    a1_other = logo.variant_a(logo.Params(dryness=0.9, bleed=0.8, seed=21))

    assert [h for l in a0.layers if l.tag != "wave" for h in l.holes] == []
    assert len([h for l in a1.layers if l.tag != "wave" for h in l.holes]) >= 5
    assert not [l for l in a0.layers if l.tag == "bleed"]
    assert [l for l in a1.layers if l.tag == "bleed"]

    assert random.getstate() == py_state
    after = np.random.get_state()
    assert after[0] == np_state[0] and np.array_equal(after[1], np_state[1]) and after[2:] == np_state[2:]
    assert all(
        np.array_equal(x, y)
        for l1, l2 in zip(a1.layers, a1_dup.layers)
        for x, y in zip(l1.outers, l2.outers)
    )
    b1 = next(l.outers[0] for l in a1.layers if l.tag == "clef_body")
    b2 = next(l.outers[0] for l in a1_other.layers if l.tag == "clef_body")
    assert not np.array_equal(b1, b2)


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

    pal = logo.PALETTES["sumi"]
    for k in VARIANT_KEYS:
        img = mpimg.imread(written[f"variant_{k}.png"])[..., :3]
        assert img.shape == (512, 512, 3)
        for col in (pal.bg, pal.fur, pal.ocean, pal.accent):
            assert (np.abs(img - to_rgb(col)).max(axis=2) < 0.03).sum() > 20

        root = ET.parse(written[f"variant_{k}.svg"]).getroot()
        assert root.get("viewBox")
        assert not root.findall(f".//{SVG_NS}image"), "SVG 必须为纯矢量，不得嵌入栅格图"
        assert len(root.findall(f".//{SVG_NS}path")) >= 6
        assert root.findall(f".//{SVG_NS}clipPath"), "墨晕应通过矢量裁切实现"


@pytest.mark.parametrize("px", [32, 64])
@pytest.mark.parametrize("fn", VARIANT_FNS)
def test_small_scale_raster_clarity(fn, px):
    rgba = logo.rasterize(fn(DEFAULT), logo.MONO, px=px)
    assert rgba.shape == (px, px, 4)
    dark_ratio = (rgba[..., :3].astype(int).sum(axis=2) < 3 * 128).mean()
    assert 0.12 < dark_ratio < 0.58
