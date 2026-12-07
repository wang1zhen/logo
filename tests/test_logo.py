import random
import xml.etree.ElementTree as ET

import matplotlib.image as mpimg
import numpy as np
import pytest
from matplotlib.colors import to_rgb
from matplotlib.path import Path as MplPath
from matplotlib.text import Text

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
    logo.Params(size=1.0, clef_weight=0.07),
    logo.Params(size=8.0, clef_weight=0.56),
    logo.Params(seed=0),
    logo.Params(seed=logo.SEED_MAX),
]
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


# ---------------------------------------------------------------- 默认参数、保留方案与保留配色校验


def test_locked_defaults_and_palettes():
    assert DEFAULT.clef_weight == pytest.approx(0.28)
    assert DEFAULT.otter_plumpness == pytest.approx(0.7)
    assert DEFAULT.enso_weight == pytest.approx(0.35)
    assert DEFAULT.dryness == pytest.approx(0.35)
    assert DEFAULT.seed == 42
    assert logo.DEFAULT_PALETTE == "sunset"
    assert tuple(logo.PALETTES) == ("sunset", "pacific", "mono")
    for removed in ("sumi", "kelp", "mono_dark"):
        with pytest.raises(ValueError):
            logo.get_palette(removed)
    assert not hasattr(logo, "variant_b")


# ---------------------------------------------------------------- 轮廓合法性：有限、闭合、三次 Bézier、方向与无自交


@pytest.mark.parametrize("p", EDGE_PARAMS)
def test_logo_valid_closed_cubic_bezier_across_extremes(p):
    lg = logo.build_logo(p)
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
    """验证飞白与海扇贝肋纹依靠顺时针反方向（nonzero 规则）镂空，而非依赖 even-odd。"""
    lg = logo.build_logo(logo.Params(dryness=0.8))
    hole_layers = [lyr for lyr in lg.layers if lyr.holes]
    assert len(hole_layers) >= 3  # 圆相飞白、扇贝放射肋纹、谱身飞白
    for lyr in hole_layers:
        probes = np.vstack([logo.flatten(h, 6).mean(axis=0, keepdims=True) for h in lyr.holes])
        inside_hole = logo.winding(probes, lyr.holes) == -1
        probes = probes[inside_hole]
        if not len(probes):
            continue
        assert (logo.winding(probes, [*lyr.outers, *lyr.holes]) == 0).all()
        reversed_holes = [h[::-1] for h in lyr.holes]
        assert (logo.winding(probes, [*lyr.outers, *reversed_holes]) == 2).all()


# ---------------------------------------------------------------- 核心命题校验：仰泳捧贝海獭左粗柱 + 对称双卷谱身 + 圆相印章


def test_supine_otter_with_coral_shell_replaces_leftmost_stroke():
    lg = logo.build_logo(DEFAULT)
    pillars = [c for lyr in lg.layers if lyr.tag == "otter_pillar" for c in lyr.outers]
    shells = [lyr for lyr in lg.layers if lyr.tag == "otter_shell"]
    thins = [c for lyr in lg.layers if lyr.tag == "clef_thin" for c in lyr.outers]
    bodies = [c for lyr in lg.layers if lyr.tag == "clef_body" for c in lyr.outers]
    faces = [c for lyr in lg.layers if lyr.tag == "otter_face" for c in lyr.outers]
    ensos = [c for lyr in lg.layers if lyr.tag == "enso" for c in lyr.outers]

    assert pillars and len(shells) == 1 and len(thins) == 1 and len(bodies) == 1 and faces and len(ensos) == 1

    # 海扇贝位于仰泳海獭中轴线上、鼻头正下方，含三道顺时针扇肋凹槽，且两侧前爪轻托外下缘
    sh_lyr = shells[0]
    assert len(sh_lyr.holes) == 3
    assert lg.otter_nose[0] == pytest.approx(lg.shell_center[0], abs=1e-6)
    assert lg.c_notch[1] < lg.shell_center[1] < lg.otter_nose[1]
    paw_lyr = [lyr for lyr in lg.layers if lyr.tag == "otter_pillar"][-1]
    assert (logo.winding(logo.flatten(sh_lyr.outers[0], 24), paw_lyr.outers) >= 1).any()

    # 无朱砂闲章：accent 仅用于中部细竖画
    assert [lyr.tag for lyr in lg.layers if lyr.role == "accent"] == ["clef_thin"]

    # 中央 C 高度处左起严格为：海獭粗柱 → 留白 → 细竖画 → 留白 → 上下对称双卷谱身
    ny = lg.c_notch[1]
    e_box = logo.bbox_of(ensos)
    iv_p = logo._x_interval_at_y(pillars, ny, e_box[0], e_box[2])
    iv_t = logo._x_interval_at_y(thins, ny, e_box[0], e_box[2])
    iv_b = logo._x_interval_at_y(bodies, ny, e_box[0], e_box[2])
    assert iv_p is not None and iv_t is not None and iv_b is not None
    assert iv_p[1] < iv_t[0] < iv_t[1] < iv_b[0]
    assert (iv_p[1] - iv_p[0]) > 4.0 * (iv_t[1] - iv_t[0])

    # 谱身关于 y = c_notch[1] 上下对称
    pa = logo.flatten(bodies[0], 12) - np.array([0.0, ny])
    sym_err = np.linalg.norm(pa[:, None] - (pa * [1, -1])[None], axis=2).min(1).max()
    assert sym_err < 1e-8


# ---------------------------------------------------------------- 破坏结构的反例校验


def _broken_logo(kind: str) -> logo.Logo:
    base = logo.build_logo(DEFAULT)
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
        dict(seed="42"),
    ],
)
def test_params_reject_invalid_values(kwargs):
    with pytest.raises(ValueError):
        logo.Params(**kwargs)


def test_parameter_monotonic_effects():
    thin_p = logo.Params(clef_weight=0.16, dryness=0.0)
    bold_p = logo.Params(clef_weight=0.36, dryness=0.0)
    a_thin = sum(logo.signed_area(c) for l in logo.build_logo(thin_p).layers if l.tag == "clef_thin" for c in l.outers)
    a_bold = sum(logo.signed_area(c) for l in logo.build_logo(bold_p).layers if l.tag == "clef_thin" for c in l.outers)
    assert a_bold > 1.8 * a_thin

    slim = logo.build_logo(logo.Params(otter_plumpness=0.0, dryness=0.0))
    chubby = logo.build_logo(logo.Params(otter_plumpness=1.0, dryness=0.0))
    w_slim = sum(logo.signed_area(c) for l in slim.layers if l.tag == "otter_pillar" for c in l.outers)
    w_chubby = sum(logo.signed_area(c) for l in chubby.layers if l.tag == "otter_pillar" for c in l.outers)
    assert w_chubby > w_slim * 1.10

    light_e = logo.build_logo(logo.Params(enso_weight=0.0, dryness=0.0))
    heavy_e = logo.build_logo(logo.Params(enso_weight=1.0, dryness=0.0))
    e0 = sum(logo.signed_area(c) for l in light_e.layers if l.tag == "enso" for c in l.outers)
    e1 = sum(logo.signed_area(c) for l in heavy_e.layers if l.tag == "enso" for c in l.outers)
    assert e1 > e0 * 1.4


def test_dryness_bleed_and_rng_isolation():
    random.seed(99)
    np.random.seed(99)
    py_state = random.getstate()
    np_state = np.random.get_state()

    g0 = logo.build_logo(logo.Params(dryness=0.0, bleed=0.0))
    g1 = logo.build_logo(logo.Params(dryness=0.9, bleed=0.8, seed=42))
    g1_dup = logo.build_logo(logo.Params(dryness=0.9, bleed=0.8, seed=42))
    g1_other = logo.build_logo(logo.Params(dryness=0.9, bleed=0.8, seed=7))

    assert [h for l in g0.layers if l.tag != "otter_shell" for h in l.holes] == []
    assert len([h for l in g1.layers if l.tag != "otter_shell" for h in l.holes]) >= 4
    assert not [l for l in g0.layers if l.tag == "bleed"]
    assert [l for l in g1.layers if l.tag == "bleed"]

    assert random.getstate() == py_state
    after = np.random.get_state()
    assert after[0] == np_state[0] and np.array_equal(after[1], np_state[1]) and after[2:] == np_state[2:]
    assert all(
        np.array_equal(x, y)
        for l1, l2 in zip(g1.layers, g1_dup.layers)
        for x, y in zip(l1.holes, l2.holes)
    )
    h1 = next(l.holes[0] for l in g1.layers if l.tag == "clef_body")
    h2 = next(l.holes[0] for l in g1_other.layers if l.tag == "clef_body")
    assert not np.array_equal(h1, h2)


# ---------------------------------------------------------------- 配色、纯矢量导出与小尺寸可读性


def test_mono_palette_strictly_two_colors():
    lg = logo.build_logo(DEFAULT)
    resolved = {logo.MONO.resolve(lyr.role) for lyr in lg.layers if lyr.alpha == 1.0}
    assert resolved == {logo.MONO.bg, logo.MONO.fur}


def test_export_all_pure_vector_svg_and_png(tmp_path):
    written = logo.export_all(tmp_path)
    expected = {f"logo_{k}.{ext}" for k in ("pacific", "sunset", "mono") for ext in ("png", "svg")} | {
        f"avatar_{k}.{ext}" for k in ("pacific", "sunset", "mono") for ext in ("png", "svg")
    } | {
        "compare.png",
        "breakdown.png",
        "small_scale.png",
        "avatars.png",
    }
    assert set(written) == expected
    assert not list(tmp_path.glob("variant_*"))

    for k in ("pacific", "sunset"):
        pal = logo.PALETTES[k]
        img = mpimg.imread(written[f"logo_{k}.png"])[..., :3]
        assert img.shape == (512, 512, 3)
        for col in (pal.bg, pal.fur, pal.ocean, pal.accent, pal.shell):
            assert (np.abs(img - to_rgb(col)).max(axis=2) < 0.03).sum() > 15

    for k in ("pacific", "sunset", "mono"):
        root = ET.parse(written[f"logo_{k}.svg"]).getroot()
        assert root.get("viewBox")
        assert not root.findall(f".//{SVG_NS}image"), "SVG 必须为纯矢量，不得嵌入栅格图"
        assert len(root.findall(f".//{SVG_NS}path")) >= 6
    assert ET.parse(written["logo_pacific.svg"]).getroot().findall(f".//{SVG_NS}clipPath")


def test_avatar_exports_round_1024_with_transparent_outside(tmp_path):
    written = logo.export_all(tmp_path)
    yy, xx = np.mgrid[0:1024, 0:1024]
    r = np.hypot((xx + 0.5 - 512.0) / 1024.0, (yy + 0.5 - 512.0) / 1024.0)
    for k in ("pacific", "sunset", "mono"):
        img = mpimg.imread(written[f"avatar_{k}.png"])
        assert img.shape == (1024, 1024, 4)
        assert (img[r > 0.5, 3] == 0).all(), "圆外必须完全透明"
        inside = r < 0.45
        assert (img[inside, 3] > 0.99).mean() > 0.98, "圆内背景不得透明"
        bg = to_rgb(logo.PALETTES[k].bg)
        assert (np.abs(img[inside, :3] - bg).max(axis=1) < 0.03).sum() > 10_000

        root = ET.parse(written[f"avatar_{k}.svg"]).getroot()
        assert root.get("viewBox")
        assert not root.findall(f".//{SVG_NS}image"), "SVG 必须为纯矢量"
        assert root.findall(f".//{SVG_NS}clipPath"), "SVG 必须带圆形裁切"


def test_avatar_render_keeps_layer_clips_and_has_no_title_or_border():
    lg = logo.build_logo(DEFAULT)
    fig = logo.render_avatar(lg)
    assert len(fig.axes) == 1
    assert not [t.get_text() for t in fig.findobj(Text) if t.get_text()], "独立头像不得含标题等文字"
    ax = fig.axes[0]
    assert ax.get_title() == ""
    assert all(np.asarray(p.get_edgecolor())[3] == 0 for p in ax.patches), "独立头像不得带预览边框"

    box, _ = logo.avatar_geometry(lg)
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    rad = 0.488 * (box[2] - box[0])
    (dcx, dcy), (drx, _) = ax.transData.transform([(cx, cy), (cx + rad, cy)])
    rad_px = drx - dcx
    bleeds = [p for p in ax.patches if p.get_alpha() is not None and p.get_alpha() < 1.0]
    assert len(bleeds) == 2
    for p in bleeds:
        v = p.get_clip_path().get_fully_transformed_path().vertices
        assert np.hypot(v[:, 0] - dcx, v[:, 1] - dcy).max() < 0.95 * rad_px, "图层自带墨晕裁切被圆形裁切覆盖"


@pytest.mark.parametrize("px", [32, 64])
def test_small_scale_raster_clarity(px):
    rgba = logo.rasterize(logo.build_logo(DEFAULT), logo.MONO, px=px)
    assert rgba.shape == (px, px, 4)
    dark_ratio = (rgba[..., :3].astype(int).sum(axis=2) < 3 * 128).mean()
    assert 0.12 < dark_ratio < 0.58
