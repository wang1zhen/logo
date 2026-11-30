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
    """验证飞白与海扇贝肋纹依靠顺时针反方向（nonzero 规则）镂空，而非依赖 even-odd。"""
    lg = logo.get_variant(key)(logo.Params(dryness=0.8))
    hole_layers = [lyr for lyr in lg.layers if lyr.holes]
    assert len(hole_layers) >= 3  # 圆相飞白、扇贝放射肋纹、谱身飞白（B 另含海獭飞白）
    for lyr in hole_layers:
        probes = np.vstack([logo.flatten(h, 6).mean(axis=0, keepdims=True) for h in lyr.holes])
        inside_hole = logo.winding(probes, lyr.holes) == -1
        probes = probes[inside_hole]
        if not len(probes):
            continue
        assert (logo.winding(probes, [*lyr.outers, *lyr.holes]) == 0).all()
        reversed_holes = [h[::-1] for h in lyr.holes]
        assert (logo.winding(probes, [*lyr.outers, *reversed_holes]) == 2).all()


# ---------------------------------------------------------------- 核心命题校验：仰泳海獭捧贝代替最左粗画 & 无朱砂小印


@pytest.mark.parametrize("key", VARIANT_KEYS)
def test_supine_otter_with_shell_replaces_leftmost_stroke_and_no_stamp(key):
    lg = logo.get_variant(key)(DEFAULT)
    pillars = [c for lyr in lg.layers if lyr.tag == "otter_pillar" for c in lyr.outers]
    shells = [lyr for lyr in lg.layers if lyr.tag == "otter_shell"]
    thins = [c for lyr in lg.layers if lyr.tag == "clef_thin" for c in lyr.outers]
    bodies = [c for lyr in lg.layers if lyr.tag == "clef_body" for c in lyr.outers]
    faces = [c for lyr in lg.layers if lyr.tag == "otter_face" for c in lyr.outers]
    ensos = [c for lyr in lg.layers if lyr.tag == "enso" for c in lyr.outers]

    assert pillars and len(shells) == 1 and len(thins) == 1 and len(bodies) == 1 and faces and len(ensos) == 1

    # 1. 海扇贝位于海獭上胸双爪之间（鼻头正下方、中央 C 略上方），且带有三道顺时针扇肋凹槽
    sh_lyr = shells[0]
    assert len(sh_lyr.holes) == 3
    assert lg.otter_nose[0] == pytest.approx(lg.shell_center[0], abs=1e-6)  # 仰泳正面中轴对称
    assert lg.c_notch[1] < lg.shell_center[1] < lg.otter_nose[1]

    # 双爪（otter_pillar 最后一层）搭叠在海扇贝左右下侧
    paw_lyr = [lyr for lyr in lg.layers if lyr.tag == "otter_pillar"][-1]
    assert len(paw_lyr.outers) == 2
    sh_poly = logo.flatten(sh_lyr.outers[0], 24)
    # 至少部分扇贝下侧顶点被深色前爪覆盖，证明双爪确实搭在扇贝上
    assert (logo.winding(sh_poly, paw_lyr.outers) >= 1).any()

    # 2. 确认已彻底删除朱砂小印：accent 角色仅出现在中部细竖画 clef_thin
    assert [lyr.tag for lyr in lg.layers if lyr.role == "accent"] == ["clef_thin"]

    # 3. 在中央 C 水平线上，从左到右严格为：海獭粗柱 → 留白 → 细竖画 → 留白 → 谱号双卷
    ny = lg.c_notch[1]
    e_box = logo.bbox_of(ensos)
    iv_p = logo._x_interval_at_y(pillars, ny, e_box[0], e_box[2])
    iv_t = logo._x_interval_at_y(thins, ny, e_box[0], e_box[2])
    iv_b = logo._x_interval_at_y(bodies, ny, e_box[0], e_box[2])
    assert iv_p is not None and iv_t is not None and iv_b is not None
    assert iv_p[1] < iv_t[0] < iv_t[1] < iv_b[0]
    assert (iv_p[1] - iv_p[0]) > 4.0 * (iv_t[1] - iv_t[0])

    # 4. 中央 C 尖凹与上下卷叶留白
    nx, _ = lg.c_notch
    d = 0.015 * lg.size
    assert logo.winding([(nx - d, ny)], bodies)[0] == 1
    assert logo.winding([(nx + d, ny)], bodies)[0] == 0
    for (cx, cy), sign in zip(lg.clef_counters, (1, -1)):
        assert (cy - ny) * sign > 0
        assert logo.winding([(cx, cy)], bodies)[0] == 0


def test_a_refined_vs_b_free_ink_distinction():
    assert set(logo.VARIANTS) == {"a", "b"}
    a, b = logo.variant_a(DEFAULT), logo.variant_b(DEFAULT)
    body_a = next(l.outers[0] for l in a.layers if l.tag == "clef_body")
    body_b = next(l.outers[0] for l in b.layers if l.tag == "clef_body")
    # A 谱身严格关于 y = c_notch[1] 上下对称；B 为非对称行草谱身且海獭腰侧带顺向飞白
    cy = a.c_notch[1]
    pa = logo.flatten(body_a, 12) - np.array([0.0, cy])
    pb = logo.flatten(body_b, 12) - np.array([0.0, cy])
    d_a = np.linalg.norm(pa[:, None] - (pa * [1, -1])[None], axis=2).min(1).max()
    d_b = np.linalg.norm(pb[:, None] - (pb * [1, -1])[None], axis=2).min(1).max()
    assert d_a < 1e-8
    assert d_b > 0.02 * DEFAULT.size
    assert any(l.holes for l in b.layers if l.tag == "otter_pillar")
    assert not any(l.holes for l in a.layers if l.tag == "otter_pillar")


# ---------------------------------------------------------------- 破坏结构的反例校验


def _broken_logo(kind: str) -> logo.Logo:
    base = logo.variant_a(DEFAULT)
    if kind == "empty":
        return base._replace(layers=())
    if kind == "no_otter":
        return base._replace(layers=tuple(l for l in base.layers if l.tag != "otter_pillar"))
    if kind == "no_shell":
        return base._replace(layers=tuple(l for l in base.layers if l.tag != "otter_shell"))
    if kind == "no_thin":
        return base._replace(layers=tuple(l for l in base.layers if l.tag != "clef_thin"))
    if kind == "extra_stamp":
        stamp = logo.Layer("accent", (logo.rounded_rect(0.9, -1.0, 1.1, -0.8, 0.03),), (), tag="wave")
        return base._replace(layers=(*base.layers, stamp))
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
        idx = next(i for i, l in enumerate(base.layers) if l.tag == "otter_shell")
        lyr = base.layers[idx]
        return base._replace(
            layers=(*base.layers[:idx], lyr._replace(holes=(lyr.holes[0][::-1],)), *base.layers[idx + 1 :])
        )
    if kind == "pillar_crosses_thin":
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
    if kind == "bad_shell":
        return base._replace(shell_center=(3.0, 3.0))
    if kind == "bad_nose":
        return base._replace(otter_nose=(3.0, 3.0))
    raise AssertionError(kind)


@pytest.mark.parametrize(
    "kind, pattern",
    [
        ("empty", "没有任何图层"),
        ("no_otter", "otter_pillar"),
        ("no_shell", "otter_shell"),
        ("no_thin", "clef_thin"),
        ("extra_stamp", "朱砂小印"),
        ("nan", "非有限"),
        ("open", "未闭合"),
        ("outer_cw", "逆时针"),
        ("hole_ccw", "顺时针"),
        ("pillar_crosses_thin", "左起顺序"),
        ("outside_enso", "圆相印章外环之内"),
        ("bad_shell", "海扇贝"),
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
        dict(clef_weight=0.12),
        dict(clef_weight=0.40),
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

    slim = logo.variant_a(logo.Params(otter_plumpness=0.0, dryness=0.0))
    chubby = logo.variant_a(logo.Params(otter_plumpness=1.0, dryness=0.0))
    w_slim = sum(logo.signed_area(c) for l in slim.layers if l.tag == "otter_pillar" for c in l.outers)
    w_chubby = sum(logo.signed_area(c) for l in chubby.layers if l.tag == "otter_pillar" for c in l.outers)
    assert w_chubby > w_slim * 1.10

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

    b0 = logo.variant_b(logo.Params(dryness=0.0, bleed=0.0))
    b1 = logo.variant_b(logo.Params(dryness=0.9, bleed=0.8, seed=7))
    b1_dup = logo.variant_b(logo.Params(dryness=0.9, bleed=0.8, seed=7))
    b1_other = logo.variant_b(logo.Params(dryness=0.9, bleed=0.8, seed=21))

    # dryness=0 时除海扇贝三道肋纹外无任何飞白镂空
    assert [h for l in b0.layers if l.tag != "otter_shell" for h in l.holes] == []
    assert len([h for l in b1.layers if l.tag != "otter_shell" for h in l.holes]) >= 5
    assert not [l for l in b0.layers if l.tag == "bleed"]
    assert [l for l in b1.layers if l.tag == "bleed"]

    assert random.getstate() == py_state
    after = np.random.get_state()
    assert after[0] == np_state[0] and np.array_equal(after[1], np_state[1]) and after[2:] == np_state[2:]
    assert all(
        np.array_equal(x, y)
        for l1, l2 in zip(b1.layers, b1_dup.layers)
        for x, y in zip(l1.outers, l2.outers)
    )
    body1 = next(l.outers[0] for l in b1.layers if l.tag == "clef_body")
    body2 = next(l.outers[0] for l in b1_other.layers if l.tag == "clef_body")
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
    assert not list(tmp_path.glob("variant_c.*"))

    pal = logo.PALETTES["sumi"]
    for k in VARIANT_KEYS:
        img = mpimg.imread(written[f"variant_{k}.png"])[..., :3]
        assert img.shape == (512, 512, 3)
        for col in (pal.bg, pal.fur, pal.ocean, pal.accent, pal.shell):
            assert (np.abs(img - to_rgb(col)).max(axis=2) < 0.03).sum() > 15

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
