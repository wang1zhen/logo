"""海獭（Enhydra lutris）× 中音谱号（Alto Clef）水墨印章 Logo 生成器。

核心创意：**以海獭取代中音谱号最左侧的粗竖画**，与中部的朱砂悬针细竖画、右侧的行草双卷叶共同构成完整的中音谱号（C 谱号），
外统摄于一笔圆相（Ensō）毛笔飞白圆环与克制的写意水纹之中。

提供同一母题下的三套精修变体：
- A 行草回眸（side）：写意侧立竖笔。海獭作四分之三侧身修长竖柱，圆头微转回望右侧谱号，前爪轻拢胸前，背脊与厚尾顺势垂落如浓墨垂露竖并带飞白，右下压白文朱砂小印。
- B 仰泳抚弦（supine）：正面仰泳竖柱。海獭正面仰浮直立化作左粗柱，低位对称小圆耳、奶油色桃心圆脸与 ω 胡须垫朝上，双爪交叠胸前静听中央 C，底部收为短厚圆尾与对称扇形后蹼。
- C 写意连波（flowing）：水尾同源印章。海獭侧拱作灵动竖笔，右前爪轻托一枚朱砂音珠遥指中央 C，下端厚尾在柱底顺势右扫，化作承托整座中音谱号的写意海浪主笔。

所有轮廓均为独立手绘的闭合三次 Bézier 复合路径：外轮廓逆时针、飞白与印章白文刻痕顺时针，按 nonzero 规则镂空，不依赖字体，SVG 不含任何栅格图。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath

SEED_MAX = 2**32 - 1
CLEF_WEIGHT_MIN, CLEF_WEIGHT_MAX = 0.04, 0.09


# ---------------------------------------------------------------- 参数与配色


@dataclass(frozen=True)
class Params:
    """水墨海獭谱号印章控制参数。"""

    size: float = 4.0  # 徽章画幅基准尺度（> 0）
    clef_weight: float = 0.24  # 谱号与海獭竖柱基础粗细 [0.04·size, 0.09·size]
    otter_plumpness: float = 0.5  # 海獭丰满圆润度 [0, 1]：0 偏修长劲瘦，1 偏圆润蓬松
    enso_weight: float = 0.5  # 圆相外环与底部水纹笔力粗细 [0, 1]
    dryness: float = 0.45  # 顺笔向飞白镂空强度 [0, 1]，0 = 无飞白纯实心
    bleed: float = 0.35  # 矢量裁切有界墨晕强度 [0, 1]，0 = 无墨晕
    seed: int = 7  # 局部随机种子 [0, 2^32 - 1]，仅作用于局部 Generator

    def __post_init__(self) -> None:
        float_fields = ("size", "clef_weight", "otter_plumpness", "enso_weight", "dryness", "bleed")
        for name in float_fields:
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float, np.floating)) or not math.isfinite(val):
                raise ValueError(f"{name} 必须是有限数值，得到 {val!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise ValueError(f"seed 必须是整数，得到 {self.seed!r}")
        if not 0 <= int(self.seed) <= SEED_MAX:
            raise ValueError(f"seed 必须在 [0, {SEED_MAX}] 内")
        if self.size <= 0:
            raise ValueError("size 必须 > 0")
        lo, hi = CLEF_WEIGHT_MIN * self.size, CLEF_WEIGHT_MAX * self.size
        if not lo - 1e-12 <= self.clef_weight <= hi + 1e-12:
            raise ValueError(
                f"clef_weight 必须在 [{CLEF_WEIGHT_MIN}·size, {CLEF_WEIGHT_MAX}·size] = [{lo:g}, {hi:g}] 内"
            )
        for name in ("otter_plumpness", "enso_weight", "dryness", "bleed"):
            val = getattr(self, name)
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} 必须在 [0, 1] 内")

    @property
    def half(self) -> float:
        return self.size / 2.0


class Palette(NamedTuple):
    """海獭×海洋水墨语义配色板；is_mono=True 时严格只输出 bg/fur 双色。"""

    name: str
    bg: str  # 宣纸 / 海沫底色
    fur: str  # 主墨 / 海獭深褐毛色（海獭左粗柱与谱号双卷同色，凝聚为一体谱号）
    cream: str  # 海獭脸颊留白 / 奶油毛色（单色下映射为 bg 负空间）
    ocean: str  # 圆相外环与海浪色（深海青 / 花青墨）
    accent: str  # 悬针细竖柱与朱砂闲章点缀色
    detail: str  # 眼眸、鼻头与胡须浓墨细节
    chest: str  # 仰泳款胸腹柔和浅褐毛色
    is_mono: bool = False

    def resolve(self, role: str) -> str:
        if self.is_mono:
            light_roles = {"bg", "cream", "eye_spark"}
            return self.bg if role in light_roles else self.fur
        mapping = {
            "bg": self.bg,
            "fur": self.fur,
            "cream": self.cream,
            "ocean": self.ocean,
            "accent": self.accent,
            "detail": self.detail,
            "chest": self.chest,
            "eye_spark": "#FFFFFF",
        }
        return mapping[role]


PALETTES: dict[str, Palette] = {
    "sumi": Palette(
        name="松烟宣纸（焦墨·宣白·朱砂·花青）",
        bg="#F6F1E5",
        fur="#1B1917",
        cream="#F4ECDC",
        ocean="#263B4D",
        accent="#BF352B",
        detail="#110F0E",
        chest="#3A3530",
    ),
    "kelp": Palette(
        name="巨藻海湾（浓褐·奶油·海青·丹珀）",
        bg="#FAF6EC",
        fur="#362218",
        cream="#F6E7CE",
        ocean="#145862",
        accent="#CC582A",
        detail="#1A110C",
        chest="#5C3B2B",
    ),
    "pacific": Palette(
        name="北太平洋（深棕·银霜·深海蓝·冰青）",
        bg="#F4F8FB",
        fur="#28201D",
        cream="#EFEAE2",
        ocean="#1B3F63",
        accent="#2B7FA6",
        detail="#14100F",
        chest="#4A3A34",
    ),
    "sunset": Palette(
        name="暖潮落日（可可·奶白·珊瑚朱·潮青）",
        bg="#FCF4E6",
        fur="#472A1C",
        cream="#FFF0D5",
        ocean="#1E6562",
        accent="#C84632",
        detail="#20120B",
        chest="#6E4430",
    ),
}

MONO = Palette(
    name="单色白底",
    bg="#FFFFFF",
    fur="#121212",
    cream="#FFFFFF",
    ocean="#121212",
    accent="#121212",
    detail="#121212",
    chest="#121212",
    is_mono=True,
)

MONO_DARK = Palette(
    name="单色深底",
    bg="#141619",
    fur="#F2EFE9",
    cream="#141619",
    ocean="#F2EFE9",
    accent="#F2EFE9",
    detail="#F2EFE9",
    chest="#F2EFE9",
    is_mono=True,
)


def get_palette(palette: str | Palette) -> Palette:
    if isinstance(palette, Palette):
        return palette
    if palette == "mono":
        return MONO
    if palette == "mono_dark":
        return MONO_DARK
    if palette not in PALETTES:
        raise ValueError(f"未知配色 {palette!r}，可选 {(*PALETTES, 'mono', 'mono_dark')}")
    return PALETTES[palette]


# ---------------------------------------------------------------- 三次 Bézier 几何工具


def _dir(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    return np.array([math.cos(rad), math.sin(rad)])


def K(x: float, y: float, a_in: float, a_out: float | None = None, k_in: float = 0.36, k_out: float | None = None):
    """三次 Bézier 锚点：(x, y, 入切角, 出切角, 入柄长比, 出柄长比)。"""
    return (
        float(x),
        float(y),
        float(a_in),
        float(a_in if a_out is None else a_out),
        float(k_in),
        float(k_in if k_out is None else k_out),
    )


def chain(anchors) -> np.ndarray:
    out = [np.array(anchors[0][:2], dtype=float)]
    for a, b in zip(anchors[:-1], anchors[1:]):
        p0, p3 = np.array(a[:2], dtype=float), np.array(b[:2], dtype=float)
        d = float(np.hypot(*(p3 - p0)))
        out.append(p0 + a[5] * d * _dir(a[3]))
        out.append(p3 - b[4] * d * _dir(b[2]))
        out.append(p3)
    return np.array(out, dtype=float)


def closed(anchors) -> np.ndarray:
    return chain([*anchors, anchors[0]])


def line(p0, p1) -> np.ndarray:
    a, b = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    return np.array([a, a + (b - a) / 3.0, a + 2.0 * (b - a) / 3.0, b], dtype=float)


def join(*chains: np.ndarray) -> np.ndarray:
    out = [chains[0]]
    for c in chains[1:]:
        if not np.allclose(out[-1][-1], c[0], atol=1e-7):
            raise ValueError(f"Bézier 链首尾未衔接：{out[-1][-1]} != {c[0]}")
        out.append(c[1:])
    return np.vstack(out)


def transform(c: np.ndarray, scale: float | tuple[float, float] = 1.0, deg: float = 0.0, shift=(0.0, 0.0)) -> np.ndarray:
    pts = np.array(c, dtype=float, copy=True)
    if isinstance(scale, (int, float)):
        pts *= float(scale)
    else:
        pts *= np.asarray(scale, dtype=float)
    if deg:
        rad = math.radians(deg)
        co, si = math.cos(rad), math.sin(rad)
        pts = pts @ np.array([[co, si], [-si, co]])
    pts += np.asarray(shift, dtype=float)
    return pts


def mirror_y_rev(c: np.ndarray) -> np.ndarray:
    return c[::-1] * np.array([1.0, -1.0])


def mirror_x_rev(c: np.ndarray) -> np.ndarray:
    return c[::-1] * np.array([-1.0, 1.0])


def catmull_closed(pts: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, dtype=float)
    pm, pn, pnn = np.roll(p, 1, axis=0), np.roll(p, -1, axis=0), np.roll(p, -2, axis=0)
    c1 = p + (pn - pm) / 6.0
    c2 = pn - (pnn - p) / 6.0
    out = np.empty((3 * len(p) + 1, 2), dtype=float)
    out[0] = p[0]
    out[1::3], out[2::3], out[3::3] = c1, c2, pn
    return out


def flatten(c: np.ndarray, n: int = 24) -> np.ndarray:
    c = np.asarray(c, dtype=float)
    t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
    p0, p1, p2, p3 = c[0:-1:3], c[1::3], c[2::3], c[3::3]
    segs = [
        (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t**2 * d + t**3 * e
        for a, b, d, e in zip(p0, p1, p2, p3)
    ]
    return np.vstack(segs)


def signed_area(c: np.ndarray) -> float:
    q = flatten(c, 20)
    x, y = q[:, 0], q[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def ensure_ccw(c: np.ndarray) -> np.ndarray:
    return c if signed_area(c) > 0 else c[::-1].copy()


def ensure_cw(c: np.ndarray) -> np.ndarray:
    return c if signed_area(c) < 0 else c[::-1].copy()


def ellipse(cx: float, cy: float, rx: float, ry: float, deg: float = 0.0) -> np.ndarray:
    kap = 0.5522847498307936
    unit = np.array([
        [1, 0], [1, kap], [kap, 1], [0, 1],
        [-kap, 1], [-1, kap], [-1, 0],
        [-1, -kap], [-kap, -1], [0, -1],
        [kap, -1], [1, -kap], [1, 0],
    ], dtype=float)
    return ensure_ccw(transform(unit, scale=(rx, ry), deg=deg, shift=(cx, cy)))


def rounded_rect(x0: float, y0: float, x1: float, y1: float, r: float) -> np.ndarray:
    r = max(1e-4, min(r, (x1 - x0) * 0.49, (y1 - y0) * 0.49))
    pts = [
        (x0 + r, y0, 0), (x1 - r, y0, 0),
        (x1, y0 + r, 90), (x1, y1 - r, 90),
        (x1 - r, y1, 180), (x0 + r, y1, 180),
        (x0, y1 - r, 270), (x0, y0 + r, 270),
    ]
    arc, straight = 0.55228475 / math.sqrt(2.0), 1.0 / 3.0
    return closed([
        K(x, y, a, a, straight if i % 2 else arc, arc if i % 2 else straight)
        for i, (x, y, a) in enumerate(pts)
    ])


def brush_stroke(backbone: np.ndarray, half_widths: np.ndarray, blunt_start: bool = False, blunt_end: bool = False) -> np.ndarray:
    """将中心骨架折线与半宽分布转为光滑闭合逆时针毛笔轮廓。"""
    pts = np.asarray(backbone, dtype=float)
    seg_len = float(np.linalg.norm(pts[-1] - pts[0]))
    min_hw = max(1e-4, 0.004 * seg_len / max(len(pts), 4))
    hw = np.maximum(np.asarray(half_widths, dtype=float), min_hw)
    tang = np.zeros_like(pts)
    tang[1:-1] = pts[2:] - pts[:-2]
    tang[0] = pts[1] - pts[0]
    tang[-1] = pts[-1] - pts[-2]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    nrm = np.column_stack([-tang[:, 1], tang[:, 0]])

    right = pts - hw[:, None] * nrm
    left = pts + hw[:, None] * nrm

    cap_e = []
    if blunt_end or hw[-1] > 0.008:
        for ang in (-45, 0, 45):
            rad = math.radians(ang)
            cap_e.append(pts[-1] + hw[-1] * (math.cos(rad) * tang[-1] + math.sin(rad) * nrm[-1]))
    else:
        cap_e.append(pts[-1] + 1.15 * hw[-1] * tang[-1])

    cap_s = []
    if blunt_start or hw[0] > 0.008:
        for ang in (135, 180, 225):
            rad = math.radians(ang)
            cap_s.append(pts[0] + hw[0] * (math.cos(rad) * tang[0] + math.sin(rad) * nrm[0]))
    else:
        cap_s.append(pts[0] - 1.15 * hw[0] * tang[0])

    ring = np.vstack([right, cap_e, left[::-1], cap_s])
    return ensure_ccw(catmull_closed(ring))


def winding(points, contours) -> np.ndarray:
    q = np.atleast_2d(np.asarray(points, dtype=float))
    total = np.zeros(len(q), dtype=int)
    for c in contours:
        poly = flatten(c, 24)
        idx = np.flatnonzero(
            (q[:, 1] >= poly[:, 1].min()) & (q[:, 1] <= poly[:, 1].max()) & (q[:, 0] <= poly[:, 0].max())
        )
        if not len(idx):
            continue
        a, b = poly, np.roll(poly, -1, axis=0)
        ax_, ay = a[:, 0][None], a[:, 1][None]
        bx, by = b[:, 0][None], b[:, 1][None]
        px, py = q[idx, :1], q[idx, 1:]
        cross = (bx - ax_) * (py - ay) - (px - ax_) * (by - ay)
        up = (ay <= py) & (by > py) & (cross > 0)
        down = (ay > py) & (by <= py) & (cross < 0)
        total[idx] += up.sum(axis=1) - down.sum(axis=1)
    return total


def to_path(contours) -> MplPath:
    verts, codes = [], []
    for c in contours:
        verts.extend([*c, c[0]])
        codes.extend([MplPath.MOVETO, *([MplPath.CURVE4] * (len(c) - 1)), MplPath.CLOSEPOLY])
    return MplPath(np.array(verts, dtype=float), codes)


def bbox_of(contours) -> tuple[float, float, float, float]:
    pts = np.vstack([flatten(c, 20) for c in contours])
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


# ---------------------------------------------------------------- 飞白与墨晕生成


def _ray_band(poly: np.ndarray, origin, direction) -> tuple[float, float] | None:
    a, b = poly, np.roll(poly, -1, axis=0)
    d = np.asarray(direction, dtype=float)
    e = b - a
    den = d[0] * e[:, 1] - d[1] * e[:, 0]
    ok = np.abs(den) > 1e-12
    oa = a - np.asarray(origin, dtype=float)
    t = np.where(ok, (oa[:, 0] * e[:, 1] - oa[:, 1] * e[:, 0]) / np.where(ok, den, 1.0), -1.0)
    u = np.where(ok, (oa[:, 0] * d[1] - oa[:, 1] * d[0]) / np.where(ok, den, 1.0), -1.0)
    hits = np.sort(t[ok & (t > 1e-9) & (u >= 0.0) & (u < 1.0)])
    return (float(hits[0]), float(hits[1])) if len(hits) >= 2 else None


def _dry_streaks(rng, outer: np.ndarray, rays_fn, n: int, length: float, width: float, lanes=(0.24, 0.84)) -> list[np.ndarray]:
    """在单层逆时针外轮廓内部沿运笔方向生成顺时针飞白镂空子路径。"""
    if n <= 0:
        return []
    poly = flatten(outer, 28)
    lo, hi = lanes
    step = (hi - lo) / n
    holes = []
    for i in range(n):
        wf = min(width * rng.uniform(0.55, 1.0), 0.56 * step)
        f0 = lo + (i + 0.5) * step + rng.uniform(-0.14, 0.14) * max(0.0, step - wf)
        u1 = rng.uniform(0.80, 0.97)
        u0 = max(0.05, u1 - length * rng.uniform(0.50, 1.0))
        us = np.linspace(u0, u1, 16)
        left, right = [], []
        for k, u in enumerate(us):
            o, d = rays_fn(float(u))
            band = _ray_band(poly, o, d)
            if band is None or band[1] - band[0] <= 1e-4:
                break
            sk = k / (len(us) - 1)
            hw = 0.5 * wf * (math.sin(math.pi * sk) ** 0.78)
            r_in, r_out = band
            od = np.asarray(d, dtype=float)
            oo = np.asarray(o, dtype=float)
            left.append(oo + (r_in + (f0 - hw) * (r_out - r_in)) * od)
            right.append(oo + (r_in + (f0 + hw) * (r_out - r_in)) * od)
        if len(left) < len(us):
            continue
        c = ensure_cw(catmull_closed(np.vstack([left, right[-2:0:-1]])))
        if abs(signed_area(c)) > 1e-6 and (winding(flatten(c, 8), [outer]) == 1).all():
            holes.append(c)
    return holes


def _wobble_blob(rng, cx: float, cy: float, rx: float, ry: float, wobble: float = 0.04, n: int = 14) -> np.ndarray:
    th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    ph1, ph2 = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
    k = 1.0 + wobble * (np.sin(2 * th + ph1) + 0.6 * np.sin(3 * th + ph2))
    pts = np.column_stack([cx + rx * k * np.cos(th), cy + ry * k * np.sin(th)])
    return ensure_ccw(catmull_closed(pts))


# ---------------------------------------------------------------- 数据结构与核心约束校验


class Layer(NamedTuple):
    """单个矢量渲染图层。

    tag 取值约定：
    - "otter_pillar"：替代中音谱号最左粗竖画的海獭主体与耳尾
    - "otter_face"：海獭面部留白面罩、眼鼻胡须与爪部高光细节
    - "clef_thin"：中音谱号中部的细竖画（悬针竖）
    - "clef_body"：中音谱号右侧的双卷叶主体
    - "enso"：外围一笔圆相毛笔圆环
    - "wave"：底部写意水纹与朱砂小印/音珠点缀
    - "bleed"：有界矢量裁切墨晕
    """

    role: str
    outers: tuple[np.ndarray, ...]
    holes: tuple[np.ndarray, ...] = ()
    alpha: float = 1.0
    clip: np.ndarray | None = None
    tag: str = ""


class Logo(NamedTuple):
    """海獭左粗柱 × 中音谱号水墨印章结构。"""

    variant: str
    name: str
    layers: tuple[Layer, ...]
    c_notch: tuple[float, float]  # 右侧谱号双卷中腰向左尖凹顶点（中央 C 高度）
    clef_counters: tuple[tuple[float, float], tuple[float, float]]  # 谱号上下卷叶内部留白探测点
    otter_nose: tuple[float, float]  # 左侧海獭粗柱的鼻头坐标
    clef_span: tuple[float, float]  # 谱号竖向起止参考 (y_bottom, y_top)
    size: float = 4.0

    @property
    def solid_outers(self) -> tuple[np.ndarray, ...]:
        return tuple(c for lyr in self.layers if lyr.alpha == 1.0 for c in lyr.outers)


def _x_interval_at_y(contours: list[np.ndarray], y_val: float, x_min: float, x_max: float, n: int = 320) -> tuple[float, float] | None:
    xs = np.linspace(x_min, x_max, n)
    pts = np.column_stack([xs, np.full(n, y_val)])
    inside = xs[winding(pts, contours) > 0]
    return (float(inside.min()), float(inside.max())) if len(inside) else None


def validate_logo(logo: Logo, tol: float = 1e-5) -> None:
    """校验几何闭合性、环绕规则、以及「海獭作最左粗竖画 + 细竖画 + 双卷谱身 + 圆相外环」核心结构。"""
    if not logo.layers:
        raise ValueError("Logo 没有任何图层")

    tags = {lyr.tag for lyr in logo.layers}
    required = {"otter_pillar", "otter_face", "clef_thin", "clef_body", "enso"}
    missing = required - tags
    if missing:
        raise ValueError(f"缺少核心结构图层：{sorted(missing)}")

    min_area = 1e-6 * (logo.size**2)
    for li, lyr in enumerate(logo.layers):
        if not 0.0 < lyr.alpha <= 1.0:
            raise ValueError(f"图层 {li} alpha 越界：{lyr.alpha}")
        if not lyr.outers:
            raise ValueError(f"图层 {li} ({lyr.tag}) 没有外轮廓")
        for oi, c in enumerate(lyr.outers):
            c = np.asarray(c, dtype=float)
            if c.ndim != 2 or c.shape[1] != 2 or len(c) < 7 or (len(c) - 1) % 3 != 0:
                raise ValueError(f"图层 {li} 外轮廓 {oi} 不是有效三次 Bézier 链")
            if not np.isfinite(c).all():
                raise ValueError(f"图层 {li} 外轮廓 {oi} 含非有限坐标")
            if not np.allclose(c[0], c[-1], atol=tol):
                raise ValueError(f"图层 {li} 外轮廓 {oi} 未闭合")
            if signed_area(c) <= min_area:
                raise ValueError(f"图层 {li} ({lyr.tag}) 外轮廓 {oi} 应为有面积的逆时针轮廓")
        for hi, h in enumerate(lyr.holes):
            h = np.asarray(h, dtype=float)
            if h.ndim != 2 or h.shape[1] != 2 or len(h) < 7 or (len(h) - 1) % 3 != 0:
                raise ValueError(f"图层 {li} 镂空 {hi} 不是有效三次 Bézier 链")
            if not np.isfinite(h).all():
                raise ValueError(f"图层 {li} 镂空 {hi} 含非有限坐标")
            if not np.allclose(h[0], h[-1], atol=tol):
                raise ValueError(f"图层 {li} 镂空 {hi} 未闭合")
            if signed_area(h) >= -1e-7 * (logo.size**2):
                raise ValueError(f"图层 {li} ({lyr.tag}) 镂空 {hi} 应为顺时针子路径")
            if not (winding(flatten(h, 8), lyr.outers) == 1).all():
                raise ValueError(f"图层 {li} ({lyr.tag}) 镂空 {hi} 必须完全落在单层外轮廓之内")
        if lyr.clip is not None:
            cl = np.asarray(lyr.clip, dtype=float)
            if cl.ndim != 2 or cl.shape[1] != 2 or len(cl) < 7 or (len(cl) - 1) % 3 != 0 or not np.allclose(cl[0], cl[-1], atol=tol):
                raise ValueError(f"图层 {li} 裁切路径不是闭合三次 Bézier 链")
            if signed_area(cl) <= min_area:
                raise ValueError(f"图层 {li} 裁切路径应为逆时针轮廓")

    # 1. 校验「海獭柱 | 细竖柱 | 谱号双卷」从左到右排列且互不粘连，且海獭粗柱显著宽于细竖柱
    pillar_c = [c for lyr in logo.layers if lyr.tag == "otter_pillar" for c in lyr.outers]
    thin_c = [c for lyr in logo.layers if lyr.tag == "clef_thin" for c in lyr.outers]
    body_c = [c for lyr in logo.layers if lyr.tag == "clef_body" for c in lyr.outers]
    body_h = [h for lyr in logo.layers if lyr.tag == "clef_body" for h in lyr.holes]

    yb, yt = logo.clef_span
    clef_h = yt - yb
    p_box, t_box, b_box = bbox_of(pillar_c), bbox_of(thin_c), bbox_of(body_c)
    if (p_box[3] - p_box[1]) < 0.85 * clef_h or (t_box[3] - t_box[1]) < 0.85 * clef_h:
        raise ValueError("海獭左粗柱与细竖柱都应纵贯谱号高度")

    x_lo, x_hi = min(p_box[0], t_box[0]), max(b_box[2], p_box[2])
    for frac in (-0.35, 0.0, 0.35):
        yv = 0.5 * (yb + yt) + frac * 0.5 * clef_h
        iv_p = _x_interval_at_y(pillar_c, yv, x_lo, x_hi)
        iv_t = _x_interval_at_y(thin_c, yv, x_lo, x_hi)
        iv_b = _x_interval_at_y(body_c, yv, x_lo, x_hi)
        if iv_p is None or iv_t is None or iv_b is None:
            raise ValueError(f"高度 y={yv:.3f} 处缺少海獭柱、细柱或谱身截面")
        if not (iv_p[1] < iv_t[0] and iv_t[1] < iv_b[0]):
            raise ValueError("左起顺序必须为：海獭粗柱 → 留白间隙 → 细竖柱 → 留白间隙 → 双卷谱身")
        if (iv_p[1] - iv_p[0]) < 2.2 * (iv_t[1] - iv_t[0]):
            raise ValueError("海獭左粗柱在腰腹段应显著粗于中部细竖柱")

    # 2. 校验中音谱号中央 C 尖凹与上下卷叶留白
    nx, ny = logo.c_notch
    d = 0.015 * logo.size
    if winding([(nx - d, ny)], body_c)[0] != 1 or winding([(nx + d, ny)], body_c)[0] != 0:
        raise ValueError("中音谱号中腰尖凹方向错误：左侧应为实心中腰、右侧应为向内切入的留白")

    span = max(b_box[2] - b_box[0], b_box[3] - b_box[1])
    (cu_x, cu_y), (cl_x, cl_y) = logo.clef_counters
    if not (cu_y > ny and cl_y < ny):
        raise ValueError("谱号上下卷叶留白探测点应分居中央 C 尖凹上下")
    for cx, cy in logo.clef_counters:
        if winding([(cx, cy)], [*body_c, *body_h])[0] != 0:
            raise ValueError("谱号卷叶内部没有留白")
        for dx, dy in ((1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
            ray = np.array([(cx + dx * t, cy + dy * t) for t in np.linspace(0.0, span, 220)])
            if not (winding(ray, body_c) > 0).any():
                raise ValueError("谱号卷叶留白未被外腹与上下回转包住")

    # 3. 校验海獭鼻子位于左侧海獭粗柱的面罩与头部内，且整座谱号收在圆相外环之内
    face_c = [c for lyr in logo.layers if lyr.tag == "otter_face" for c in lyr.outers]
    if not (winding([logo.otter_nose], face_c) >= 1).any() or not (winding([logo.otter_nose], pillar_c) >= 1).any():
        raise ValueError("海獭鼻头必须位于海獭左粗柱的面部与头部轮廓之内")

    enso_c = [c for lyr in logo.layers if lyr.tag == "enso" for c in lyr.outers]
    e_box = bbox_of(enso_c)
    inner_box = bbox_of([*pillar_c, *thin_c, *body_c])
    if not (inner_box[0] > e_box[0] and inner_box[1] > e_box[1] and inner_box[2] < e_box[2] and inner_box[3] < e_box[3]):
        raise ValueError("海獭谱号主体必须收纳在圆相印章外环之内")


# ---------------------------------------------------------------- 共享构型组件：圆相、细竖柱、谱号双卷与海獭面部


def _enso_circle(S: float, enso_weight: float, dryness: float, rng: np.random.Generator, start_deg: float = 54.0) -> tuple[np.ndarray, list[np.ndarray]]:
    """生成一笔圆相（Ensō）毛笔外环及其收笔段顺时针飞白镂空。"""
    R = 0.478 * S
    n_pts = 52
    th = np.linspace(math.radians(start_deg), math.radians(start_deg + 332.0), n_pts)
    t = np.linspace(0.0, 1.0, n_pts)
    r_mod = R * (1.0 + 0.006 * np.sin(3.0 * th + 0.4))
    pts = np.column_stack([r_mod * np.cos(th), r_mod * np.sin(th)])

    entry = np.minimum(1.0, t / 0.055 + 0.46)
    taper = np.where(
        t < 0.76,
        1.0 - 0.12 * t,
        (1.0 - 0.12 * 0.76) * (1.0 - 0.72 * (np.maximum(t - 0.76, 0.0) / 0.24) ** 1.55),
    )
    hw = (0.022 + 0.014 * enso_weight) * S * entry * taper
    ring = brush_stroke(pts, hw, blunt_start=True, blunt_end=False)

    holes = []
    if dryness > 0:
        a0 = start_deg + 275.0
        holes = _dry_streaks(
            rng,
            ring,
            lambda u: ((0.0, 0.0), (math.cos(math.radians(a0 + 50.0 * u)), math.sin(math.radians(a0 + 50.0 * u)))),
            n=1 + round(2 * dryness),
            length=0.65,
            width=0.10 + 0.06 * dryness,
            lanes=(0.24, 0.78),
        )
    return ring, holes


def _thin_needle_bar(x_center: float, cy: float, H: float, thin_w: float, needle: bool = True) -> np.ndarray:
    """生成中音谱号中部的细竖画：needle=True 为书法悬针竖（底端尖出锋），False 为温润垂露圆端竖。"""
    x0 = x_center - 0.5 * thin_w
    if not needle:
        return rounded_rect(x0, cy - H, x0 + thin_w, cy + H, 0.46 * thin_w)
    return ensure_ccw(closed([
        K(x0 + 0.46 * thin_w, cy - 1.03 * H, 282, 78, 0.30, 0.30),  # 悬针尖锋
        K(x0 + 0.96 * thin_w, cy - 0.20 * H, 92, 92, 0.40, 0.40),
        K(x0 + 0.95 * thin_w, cy + 0.86 * H, 90, 90, 0.40, 0.30),
        K(x0 + 0.50 * thin_w, cy + 1.00 * H, 172, 180, 0.32, 0.32),  # 起笔藏锋小顿
        K(x0 + 0.04 * thin_w, cy + 0.88 * H, 262, 270, 0.44, 0.40),
        K(x0 + 0.08 * thin_w, cy - 0.20 * H, 270, 270, 0.40, 0.40),
        K(x0 + 0.26 * thin_w, cy - 0.84 * H, 282, 282, 0.16, 0.30),
    ]))


def _clef_scroll_body(
    xw: float,
    x_max: float,
    cy: float,
    H: float,
    w: float,
    asymmetric: bool,
    dryness: float,
    bleed: float,
    rng: np.random.Generator,
) -> dict:
    """在 [xw, x_max] × [cy - H, cy + H] 内生成中音谱号右侧的双卷叶主体、飞白与墨晕。"""
    L = x_max - xw
    hl = 0.29 * w
    X = lambda s: xw + s * L  # noqa: E731
    Y = lambda t: cy + t * H  # noqa: E731
    c = 0.39

    if not asymmetric:
        belly = min(2.55 * w, 0.36 * L)
        rb = min(1.08 * w, 0.15 * L)
        xb, yb = X(0.135) + rb, Y(0.735)
        xi = x_max - belly
        y_cbot = Y(0.108) + 1.1 * hl
        tb = 0.68 * w
        nx = X(0.29)

        upper = [
            K(nx, cy, 62, 62, 0.30, 0.42),
            K(X(0.42), Y(0.115), 10, 10, 0.40, 0.40),
            K(X(0.62), Y(0.102), 0, 0, 0.36, 0.34),
            K(x_max, Y(0.56), 90, 90, 0.46, 0.42),
            K(X(0.53), cy + H, 180, 180, 0.45, 0.36),
            K(X(0.20), Y(0.93), 205, 205, 0.36, 0.40),
            K(xb - rb, yb, 270, 270, 0.40, c),
            K(xb, yb - rb, 0, 0, c, c),
            K(xb + rb, yb, 90, 90, c, c),
            K(xb + 0.60 * rb, yb + 0.80 * rb, 140, 140, 0.40, 0.40),
            K(xb - 0.12 * rb, yb + 1.10 * rb, 168, 12, 0.40, 0.30),
            K(X(0.45), cy + H - hl, 0, 0, 0.40, 0.40),
            K(xi, Y(0.60), 270, 270, 0.42, 0.42),
            K(X(0.50), y_cbot, 180, 180, 0.30, 0.42),
            K(X(0.235), Y(0.38), 108, 262, 0.55, 0.30),
            K(xw, cy + tb, 196, 270, 0.42, 0.30),
        ]
        up_c = chain(upper)
        lo_c = transform(mirror_y_rev(transform(up_c, shift=(0.0, -cy))), shift=(0.0, cy))
        body = ensure_ccw(join(up_c, line((xw, cy + tb), (xw, cy - tb)), lo_c))
        cu = ((xb + rb + xi) / 2.0, (y_cbot + cy + H - hl) / 2.0)
        cl = (cu[0], 2.0 * cy - cu[1])
        bellies = (((xb + rb + xi) / 2.0, Y(0.52)), ((xb + rb + xi) / 2.0, Y(-0.52)))
        balls = ((xb, yb, rb), (xb, 2.0 * cy - yb, rb))
        strength = 0.65
    else:
        j = np.clip(rng.normal(0.0, 0.008 * H, 8), -0.016 * H, 0.016 * H)
        belly = min(2.75 * w, 0.38 * L)
        rb = min(1.16 * w, 0.16 * L)
        xb, yb = X(0.11) + rb, Y(0.72)
        xi = x_max - belly
        y_cbot = Y(0.115) + 1.05 * hl + max(0.0, float(j[0]))
        nx = X(0.32)

        upper = [
            K(nx, cy, 68, 68, 0.30, 0.44),
            K(X(0.46) + j[1], Y(0.13) + j[0], 8, 8, 0.40, 0.40),
            K(X(0.68), Y(0.12), 5, 5, 0.36, 0.36),
            K(x_max, Y(0.58) + j[2], 90, 90, 0.42, 0.38),
            K(X(0.50) + j[3], cy + H, 180, 180, 0.42, 0.38),
            K(X(0.16), Y(0.91), 212, 212, 0.36, 0.40),
            K(xb - rb, yb, 268, 268, 0.40, c),
            K(xb + 0.04 * rb, yb - rb, 2, 2, c, c),
            K(xb + rb, yb + 0.04 * rb, 88, 88, c, c),
            K(xb + 0.56 * rb, yb + 0.84 * rb, 140, 140, 0.40, 0.40),
            K(xb - 0.24 * rb, yb + 1.16 * rb, 168, 16, 0.40, 0.30),
            K(X(0.45), cy + H - 1.05 * hl, 2, 2, 0.40, 0.40),
            K(xi + j[4], Y(0.60), 271, 271, 0.42, 0.42),
            K(X(0.50), y_cbot, 182, 182, 0.30, 0.42),
            K(X(0.19), Y(0.42), 112, 250, 0.56, 0.32),
            K(X(0.03), Y(0.095), 204, 204, 0.40, 0.30),
        ]
        b_r = 0.88 * rb
        xl, yl_rel = X(0.15) + b_r, 0.74 * H
        x_max_lo = x_max - 0.05 * L
        xi_lo = x_max_lo - 0.92 * belly
        y_cbot_lo = 0.115 * H + 1.1 * hl + max(0.0, float(j[5]))
        lower_pos = [
            K(nx, 0.0, 54, 54, 0.30, 0.44),
            K(X(0.45), 0.11 * H + j[5], 2, 2, 0.40, 0.40),
            K(X(0.74), 0.15 * H, 20, 20, 0.36, 0.40),
            K(x_max_lo, 0.52 * H + j[6], 90, 90, 0.42, 0.40),
            K(X(0.52), 0.98 * H, 180, 180, 0.45, 0.36),
            K(xl - 0.52 * b_r, yl_rel + 0.88 * b_r, 222, 222, 0.40, 0.40),
            K(xl - b_r, yl_rel - 0.08 * b_r, 266, 266, c, c),
            K(xl + 0.08 * b_r, yl_rel - b_r, 0, 0, c, c),
            K(xl + b_r, yl_rel + 0.08 * b_r, 92, 92, c, 0.40),
            K(xl + 0.60 * b_r, yl_rel + 1.00 * b_r, 122, 32, 0.40, 0.30),
            K(X(0.52), 0.98 * H - 1.1 * hl, 0, 0, 0.44, 0.40),
            K(xi_lo, 0.52 * H, 270, 270, 0.42, 0.42),
            K(X(0.50), y_cbot_lo, 180, 180, 0.30, 0.42),
            K(X(0.24), 0.31 * H, 118, 236, 0.50, 0.34),
            K(X(0.035), 0.085 * H, 200, 200, 0.40, 0.30),
        ]
        up_rel = transform(chain(upper), shift=(0.0, -cy))
        lo_rel = chain(lower_pos)
        tip = K(xw, 0.01 * H, 246, 294, 0.30, 0.30)
        lo_end = lower_pos[-1]
        lo_end_mir = (lo_end[0], -lo_end[1], 180.0 - lo_end[3], 180.0 - lo_end[2], lo_end[5], lo_end[4])
        u_end = upper[-1]
        u_end_rel = (u_end[0], u_end[1] - cy, *u_end[2:])
        body_rel = join(up_rel, chain([u_end_rel, tip, lo_end_mir]), mirror_y_rev(lo_rel))
        body_rel[:, 0] += 0.030 * body_rel[:, 1]
        body = ensure_ccw(transform(body_rel, shift=(0.0, cy)))

        cu = ((xb + rb + xi) / 2.0 + 0.015 * H, (y_cbot + cy + H - hl) / 2.0)
        cl = ((xl + b_r + xi_lo) / 2.0 - 0.015 * H, cy - (y_cbot_lo + 0.98 * H - hl) / 2.0)
        bellies = (((xb + rb + xi) / 2.0, cy + 0.52 * H), ((xl + b_r + xi_lo) / 2.0, cy - 0.48 * H))
        balls = ((xb + 0.030 * (yb - cy), yb, rb), (xl - 0.030 * yl_rel, cy - yl_rel, b_r))
        strength = 1.0

    holes = []
    if dryness > 0:
        d = dryness * strength
        for (bcx, bcy), a0, a1 in ((bellies[0], -45, 70), (bellies[1], 45, -70)):
            holes += _dry_streaks(
                rng,
                body,
                lambda u, cx_=bcx, cy_=bcy, s0=a0, s1=a1: (
                    (cx_, cy_),
                    (math.cos(math.radians(s0 + (s1 - s0) * u)), math.sin(math.radians(s0 + (s1 - s0) * u))),
                ),
                n=1 + round(4 * d),
                length=0.34 + 0.36 * d,
                width=0.04 + 0.05 * d,
                lanes=(0.42, 0.86),
            )

    bleeds = []
    if bleed > 0:
        b_eff = bleed * strength
        for bx, by, br in balls:
            b_clip = ellipse(bx, by, 1.45 * br, 1.45 * br)
            b_blob = _wobble_blob(rng, bx, by, br * (1.08 + 0.16 * b_eff), br * (1.08 + 0.16 * b_eff), wobble=0.04)
            bleeds.append(Layer("fur", (b_blob,), (), alpha=0.05 + 0.07 * b_eff, clip=b_clip, tag="bleed"))

    return {
        "body": body,
        "holes": tuple(holes),
        "bleeds": tuple(bleeds),
        "notch": (nx, cy),
        "counters": (cu, cl),
    }


def _otter_head_features(
    fcx: float,
    fcy: float,
    rh: float,
    tilt_deg: float = 0.0,
    with_spark: bool = False,
) -> dict:
    """构造海獭标志性的宽圆奶油色桃心脸颊面罩、双圆眼、倒三角大黑鼻、ω 胡须垫与微垂胡须。"""
    face_r = chain([
        K(0.0, -0.58 * rh, 0, 0, 0.40, 0.40),
        K(0.82 * rh, -0.14 * rh, 76, 88, 0.38, 0.38),
        K(0.74 * rh, 0.44 * rh, 116, 134, 0.36, 0.36),
        K(0.30 * rh, 0.60 * rh, 166, 188, 0.36, 0.36),
        K(0.0, 0.50 * rh, 180, 180, 0.34, 0.34),  # 额心桃心微凹
    ])
    face_local = ensure_ccw(join(face_r, mirror_x_rev(face_r)))
    face_mask = transform(face_local, deg=tilt_deg, shift=(fcx, fcy))

    def _pt(lx: float, ly: float) -> tuple[float, float]:
        p = transform(np.array([[lx, ly]]), deg=tilt_deg, shift=(fcx, fcy))[0]
        return float(p[0]), float(p[1])

    eye_l = ellipse(*_pt(-0.31 * rh, 0.17 * rh), 0.112 * rh, 0.125 * rh, deg=tilt_deg)
    eye_r = ellipse(*_pt(0.31 * rh, 0.17 * rh), 0.112 * rh, 0.125 * rh, deg=tilt_deg)
    sparks = ()
    if with_spark:
        sparks = (
            ellipse(*_pt(-0.34 * rh, 0.21 * rh), 0.040 * rh, 0.040 * rh),
            ellipse(*_pt(0.28 * rh, 0.21 * rh), 0.040 * rh, 0.040 * rh),
        )

    nx_o, ny_o = _pt(0.0, -0.02 * rh)
    nose_local = ensure_ccw(closed([
        K(0.0, -0.16 * rh, 34, 34, 0.34, 0.34),
        K(0.21 * rh, 0.06 * rh, 108, 108, 0.34, 0.34),
        K(0.0, 0.15 * rh, 180, 180, 0.38, 0.38),
        K(-0.21 * rh, 0.06 * rh, 252, 252, 0.34, 0.34),
    ]))
    nose = transform(nose_local, deg=tilt_deg, shift=(nx_o, ny_o))

    m_r = brush_stroke(
        np.array([[0.0, -0.13 * rh], [0.15 * rh, -0.27 * rh], [0.31 * rh, -0.20 * rh]]),
        np.array([0.038 * rh, 0.045 * rh, 0.030 * rh]),
    )
    mouth_1 = transform(m_r, deg=tilt_deg, shift=(nx_o, ny_o))
    mouth_2 = transform(mirror_x_rev(m_r), deg=tilt_deg, shift=(nx_o, ny_o))

    whiskers = []
    for wy, dy, lx0, lx1 in ((-0.02, -0.09, 0.30, 0.68), (-0.13, -0.14, 0.28, 0.61)):
        w_loc = brush_stroke(
            np.array([[lx0 * rh, wy * rh], [0.5 * (lx0 + lx1) * rh, (wy + 0.4 * dy) * rh], [lx1 * rh, (wy + dy) * rh]]),
            np.array([0.035 * rh, 0.028 * rh, 0.015 * rh]),
        )
        whiskers.append(transform(w_loc, deg=tilt_deg, shift=(fcx, fcy)))
        whiskers.append(transform(mirror_x_rev(w_loc), deg=tilt_deg, shift=(fcx, fcy)))

    return {
        "face_mask": face_mask,
        "details": (eye_l, eye_r, nose, mouth_1, mouth_2, *whiskers),
        "sparks": sparks,
        "nose_pt": (nx_o, ny_o),
    }


def _layout_frame(p: Params) -> dict:
    """计算圆相内三部件（海獭左粗柱、细竖柱、右双卷谱身）的黄金比例尺度（海獭宽高比约 1:4，丰满自然）。"""
    S = p.size
    cy = 0.038 * S
    clef_h = 0.575 * S
    H = 0.5 * clef_h
    w = 0.65 * p.clef_weight
    plump = p.otter_plumpness

    # 海獭左粗柱宽约 0.142S（柱高 0.575S，真实海獭约 4:1 身长比，彻底告别细长条感！）
    pillar_w = (0.105 + 0.024 * plump) * S + 1.65 * w
    gap = 0.036 * S + 0.12 * w
    thin_w = 0.42 * w
    waist_gap = 0.024 * S + 0.08 * w
    scroll_w = 0.275 * S + 0.36 * w

    total_w = pillar_w + gap + thin_w + waist_gap + scroll_w
    x_left = -0.5 * total_w + 0.01 * S
    x_pillar_c = x_left + 0.5 * pillar_w
    x_thin_c = x_left + pillar_w + gap + 0.5 * thin_w
    xw = x_left + pillar_w + gap + thin_w + waist_gap
    x_max = xw + scroll_w

    return {
        "S": S,
        "cy": cy,
        "H": H,
        "clef_h": clef_h,
        "w": w,
        "pillar_w": pillar_w,
        "thin_w": thin_w,
        "x_left": x_left,
        "x_pillar_c": x_pillar_c,
        "x_thin_c": x_thin_c,
        "xw": xw,
        "x_max": x_max,
    }


# ---------------------------------------------------------------- 方案 A：行草回眸（Side-Turn Calligraphic Pillar）


def variant_a(p: Params) -> Logo:
    """A 行草回眸：海獭作四分之三侧立浓墨竖笔，回首凝望右侧谱号，上胸拢爪、背尾带飞白，右下压白文小印。"""
    rng = np.random.default_rng([p.seed, 0xA11])
    f = _layout_frame(p)
    S, cy, H, w = f["S"], f["cy"], f["H"], f["w"]
    xc, pw = f["x_pillar_c"], f["pillar_w"]
    hw_p = 0.5 * pw

    enso_ring, enso_holes = _enso_circle(S, p.enso_weight, p.dryness, rng, start_deg=54.0)
    thin_bar = _thin_needle_bar(f["x_thin_c"], cy, H, f["thin_w"], needle=True)
    scroll = _clef_scroll_body(f["xw"], f["x_max"], cy, H, w, asymmetric=True, dryness=p.dryness, bleed=p.bleed, rng=rng)

    # 左侧海獭粗竖柱：圆润大头紧接上胸（消除高黑帽与长脖子），腰背挺拔如垂露浓墨竖，底端厚尾与扇形后蹼收笔
    hy = cy + 0.79 * H
    rh = 1.02 * hw_p
    otter_pillar = ensure_ccw(closed([
        K(xc - 0.10 * hw_p, cy - H, 0, 0, 0.40, 0.40),  # 厚尾垂露圆底
        K(xc + 0.74 * hw_p, cy - 0.85 * H, 72, 58, 0.36, 0.34),
        K(xc + 1.02 * hw_p, cy - 0.64 * H, 86, 106, 0.34, 0.36),  # 侧收的扇形后蹼外弧
        K(xc + 0.88 * hw_p, cy - 0.38 * H, 98, 92, 0.36, 0.38),
        K(xc + 0.98 * hw_p, cy + 0.08 * H, 88, 92, 0.38, 0.38),  # 蓬松圆润胸腹右缘
        K(xc + 0.88 * hw_p, cy + 0.50 * H, 95, 84, 0.36, 0.36),  # 短颈顺滑接颊
        K(xc + 1.05 * hw_p, hy, 86, 96, 0.36, 0.36),  # 丰满右颊
        K(xc + 0.68 * hw_p, cy + 0.95 * H, 138, 152, 0.36, 0.36),
        K(xc, cy + H, 180, 180, 0.38, 0.38),  # 饱满圆头顶（薄绒帽顶，绝无高尖帽感）
        K(xc - 0.98 * hw_p, hy + 0.06 * rh, 248, 268, 0.36, 0.38),
        K(xc - 1.02 * hw_p, cy + 0.24 * H, 272, 272, 0.40, 0.40),  # 书法直背上段
        K(xc - 0.92 * hw_p, cy - 0.30 * H, 268, 268, 0.40, 0.40),  # 腰背中段微收
        K(xc - 0.96 * hw_p, cy - 0.80 * H, 274, 306, 0.38, 0.40),  # 厚尾左缘收笔
    ]))

    # 低位小圆耳（严格随 -11° 头部局部坐标对称分布）
    tilt = -11.0
    fcx, fcy = xc + 0.05 * hw_p, cy + 0.78 * H

    def _a_head_pt(lx: float, ly: float) -> tuple[float, float]:
        pt = transform(np.array([[lx, ly]]), deg=tilt, shift=(fcx, fcy))[0]
        return float(pt[0]), float(pt[1])

    ear_l = ellipse(*_a_head_pt(-0.98 * rh, 0.20 * rh), 0.21 * rh, 0.17 * rh, deg=tilt + 16)
    ear_r = ellipse(*_a_head_pt(0.98 * rh, 0.20 * rh), 0.21 * rh, 0.17 * rh, deg=tilt - 16)
    ear_dot_l = ellipse(*_a_head_pt(-0.96 * rh, 0.20 * rh), 0.095 * rh, 0.075 * rh, deg=tilt + 16)
    ear_dot_r = ellipse(*_a_head_pt(0.96 * rh, 0.20 * rh), 0.095 * rh, 0.075 * rh, deg=tilt - 16)

    head = _otter_head_features(fcx, fcy, 0.88 * rh, tilt_deg=tilt, with_spark=False)

    # 上胸颌下自然轻垂的一对微侧圆润小爪（两爪留有自然间距、圆弧底边，绝不连成生硬 W 字！）
    paw_1_rim = brush_stroke(
        np.array([
            [xc - 0.50 * hw_p, cy + 0.43 * H],
            [xc - 0.34 * hw_p, cy + 0.28 * H],
            [xc - 0.08 * hw_p, cy + 0.27 * H],
            [xc - 0.02 * hw_p, cy + 0.36 * H],
        ]),
        np.array([0.0024 * S, 0.0048 * S, 0.0048 * S, 0.0026 * S]),
    )
    paw_2_rim = brush_stroke(
        np.array([
            [xc + 0.22 * hw_p, cy + 0.36 * H],
            [xc + 0.30 * hw_p, cy + 0.26 * H],
            [xc + 0.58 * hw_p, cy + 0.27 * H],
            [xc + 0.74 * hw_p, cy + 0.41 * H],
        ]),
        np.array([0.0026 * S, 0.0048 * S, 0.0048 * S, 0.0024 * S]),
    )
    flip_web_1 = brush_stroke(
        np.array([[xc + 0.80 * hw_p, cy - 0.61 * H], [xc + 0.34 * hw_p, cy - 0.69 * H]]),
        np.array([0.0046 * S, 0.0024 * S]),
    )
    flip_web_2 = brush_stroke(
        np.array([[xc + 0.74 * hw_p, cy - 0.71 * H], [xc + 0.30 * hw_p, cy - 0.77 * H]]),
        np.array([0.0046 * S, 0.0024 * S]),
    )

    # 海獭腰腹背侧下段顺笔向水墨飞白
    pillar_holes = []
    if p.dryness > 0:
        pillar_holes = _dry_streaks(
            rng,
            otter_pillar,
            lambda u: ((xc - 2.0 * hw_p, cy + (0.08 - 0.88 * u) * H), (1.0, 0.0)),
            n=1 + round(3 * p.dryness),
            length=0.38 + 0.34 * p.dryness,
            width=0.048 + 0.045 * p.dryness,
            lanes=(0.16, 0.58),
        )

    # 底部两缕写意水纹 + 右下留白处传统竖式白文朱砂压角印
    waves = []
    w1 = np.array([
        [-0.26 * S, -0.320 * S],
        [-0.11 * S, -0.370 * S],
        [0.05 * S, -0.378 * S],
        [0.20 * S, -0.342 * S],
    ])
    waves.append(brush_stroke(w1, np.array([0.003, 0.013, 0.015, 0.003]) * (0.65 + 0.5 * p.enso_weight) * S))
    if p.enso_weight > 0.2:
        w2 = np.array([[-0.14 * S, -0.406 * S], [0.01 * S, -0.424 * S], [0.14 * S, -0.400 * S]])
        waves.append(brush_stroke(w2, np.array([0.0025, 0.0095 * (0.5 + 0.5 * p.enso_weight), 0.0025]) * S))

    sx0, sy0, sx1, sy1 = 0.245 * S, -0.275 * S, 0.298 * S, -0.205 * S
    seal_box = rounded_rect(sx0, sy0, sx1, sy1, 0.009 * S)
    scx, scy = 0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1)
    seal_cut_1 = ensure_cw(rounded_rect(scx - 0.013 * S, scy - 0.020 * S, scx - 0.005 * S, scy + 0.020 * S, 0.002 * S))
    seal_cut_2 = ensure_cw(brush_stroke(
        np.array([[scx + 0.004 * S, scy + 0.017 * S], [scx + 0.013 * S, scy], [scx + 0.004 * S, scy - 0.017 * S]]),
        np.array([0.003 * S, 0.004 * S, 0.003 * S]),
    ))

    layers = (
        *scroll["bleeds"],
        Layer("ocean", (enso_ring,), tuple(enso_holes), tag="enso"),
        Layer("ocean", tuple(waves), (), tag="wave"),
        Layer("fur", (ear_l, ear_r), (), tag="otter_pillar"),
        Layer("fur", (otter_pillar,), tuple(pillar_holes), tag="otter_pillar"),
        Layer("cream", (ear_dot_l, ear_dot_r, head["face_mask"], paw_1_rim, paw_2_rim, flip_web_1, flip_web_2), (), tag="otter_face"),
        Layer("detail", head["details"], (), tag="otter_face"),
        Layer("accent", (thin_bar,), (), tag="clef_thin"),
        Layer("fur", (scroll["body"],), scroll["holes"], tag="clef_body"),
        Layer("accent", (seal_box,), (seal_cut_1, seal_cut_2), tag="wave"),
    )
    return Logo("a", "A side pillar", layers, scroll["notch"], scroll["counters"], head["nose_pt"], (cy - H, cy + H), S)


# ---------------------------------------------------------------- 方案 B：仰泳抚弦（Supine Upright Pillar）


def variant_b(p: Params) -> Logo:
    """B 仰泳抚弦：正面仰泳直立海獭化身左粗柱，上胸自然垂拢一对毛绒小圆爪，底部露短厚尾与扇形后蹼。"""
    rng = np.random.default_rng([p.seed, 0xB22])
    f = _layout_frame(p)
    S, cy, H, w = f["S"], f["cy"], f["H"], f["w"]
    xc, pw = f["x_pillar_c"], f["pillar_w"]
    hw_p = 0.5 * pw

    enso_ring, enso_holes = _enso_circle(S, p.enso_weight, p.dryness, rng, start_deg=148.0)
    thin_bar = _thin_needle_bar(f["x_thin_c"], cy, H, f["thin_w"], needle=False)
    scroll = _clef_scroll_body(f["xw"], f["x_max"], cy, H, w, asymmetric=False, dryness=p.dryness, bleed=p.bleed, rng=rng)

    # 正面仰泳丰润海獭柱体（上圆头、饱满腹柱、底部收束接尾蹼）
    hy = cy + 0.78 * H
    rh = 1.02 * hw_p
    half_col = chain([
        K(0.0, cy - 0.76 * H, 0, 0, 0.38, 0.38),
        K(0.92 * hw_p, cy - 0.54 * H, 74, 86, 0.38, 0.38),
        K(1.02 * hw_p, cy - 0.06 * H, 90, 92, 0.38, 0.38),
        K(0.94 * hw_p, cy + 0.48 * H, 94, 88, 0.36, 0.36),
        K(1.04 * rh, hy, 86, 94, 0.36, 0.36),
        K(0.72 * rh, cy + 0.95 * H, 138, 148, 0.36, 0.36),
        K(0.0, cy + H, 180, 180, 0.38, 0.38),
    ])
    torso_local = ensure_ccw(join(half_col, mirror_x_rev(half_col)))
    otter_torso = transform(torso_local, shift=(xc, 0.0))

    ear_r_loc = ellipse(1.00 * rh, hy + 0.16 * rh, 0.21 * rh, 0.17 * rh, deg=-16)
    ear_in_r_loc = ellipse(0.98 * rh, hy + 0.16 * rh, 0.095 * rh, 0.075 * rh, deg=-16)
    ears = (transform(ear_r_loc, shift=(xc, 0.0)), transform(mirror_x_rev(ear_r_loc), shift=(xc, 0.0)))
    ear_dots = (transform(ear_in_r_loc, shift=(xc, 0.0)), transform(mirror_x_rev(ear_in_r_loc), shift=(xc, 0.0)))

    tail_loc = ensure_ccw(closed([
        K(0.0, cy - H, 0, 0, 0.40, 0.40),
        K(0.28 * hw_p, cy - 0.87 * H, 82, 88, 0.36, 0.36),
        K(0.24 * hw_p, cy - 0.70 * H, 96, 180, 0.32, 0.32),
        K(-0.24 * hw_p, cy - 0.70 * H, 180, 264, 0.32, 0.32),
        K(-0.28 * hw_p, cy - 0.87 * H, 272, 278, 0.36, 0.36),
    ]))
    tail = transform(tail_loc, shift=(xc, 0.0))

    flip_r_loc = ensure_ccw(closed([
        K(0.24 * hw_p, cy - 0.75 * H, -45, -45, 0.36, 0.36),
        K(0.58 * hw_p, cy - 0.96 * H, -22, 16, 0.36, 0.36),
        K(0.90 * hw_p, cy - 0.90 * H, 38, 62, 0.36, 0.36),
        K(1.02 * hw_p, cy - 0.74 * H, 98, 128, 0.36, 0.36),
        K(0.64 * hw_p, cy - 0.64 * H, 168, 215, 0.36, 0.36),
    ]))
    flips = (transform(flip_r_loc, shift=(xc, 0.0)), transform(mirror_x_rev(flip_r_loc), shift=(xc, 0.0)))

    fw1_loc = brush_stroke(
        np.array([[0.72 * hw_p, cy - 0.89 * H], [0.48 * hw_p, cy - 0.75 * H]]),
        np.array([0.0040 * S, 0.0020 * S]),
    )
    fw2_loc = brush_stroke(
        np.array([[0.88 * hw_p, cy - 0.81 * H], [0.58 * hw_p, cy - 0.71 * H]]),
        np.array([0.0038 * S, 0.0020 * S]),
    )
    fwebs = (
        transform(fw1_loc, shift=(xc, 0.0)),
        transform(mirror_x_rev(fw1_loc), shift=(xc, 0.0)),
        transform(fw2_loc, shift=(xc, 0.0)),
        transform(mirror_x_rev(fw2_loc), shift=(xc, 0.0)),
    )

    # 温暖浅褐肚皮绒毛椭圆
    chest_patch = ellipse(xc, cy - 0.05 * H, 0.70 * hw_p, 0.44 * H)

    # 颌下上胸处对称自然下垂的一对海獭小圆爪（U 形圆手套向下轻搭，中间留有自然间隙，绝非反向括号！）
    paw_u_r = brush_stroke(
        np.array([
            [0.68 * hw_p, cy + 0.44 * H],
            [0.52 * hw_p, cy + 0.28 * H],
            [0.24 * hw_p, cy + 0.26 * H],
            [0.14 * hw_p, cy + 0.36 * H],
        ]),
        np.array([0.0026 * S, 0.0052 * S, 0.0052 * S, 0.0028 * S]),
    )
    paw_fill_r = ellipse(0.42 * hw_p, cy + 0.36 * H, 0.26 * hw_p, 0.085 * H, deg=22)
    paws = (transform(paw_fill_r, shift=(xc, 0.0)), transform(mirror_x_rev(paw_fill_r), shift=(xc, 0.0)))
    paw_rims = (transform(paw_u_r, shift=(xc, 0.0)), transform(mirror_x_rev(paw_u_r), shift=(xc, 0.0)))

    head = _otter_head_features(xc, cy + 0.78 * H, 0.86 * rh, tilt_deg=0.0, with_spark=True)

    waves = []
    w1 = np.array([[-0.24 * S, -0.335 * S], [0.0, -0.375 * S], [0.24 * S, -0.335 * S]])
    waves.append(brush_stroke(w1, np.array([0.003, 0.013 * (0.65 + 0.5 * p.enso_weight), 0.003]) * S))
    if p.enso_weight > 0.25:
        w2 = np.array([[-0.13 * S, -0.405 * S], [0.0, -0.422 * S], [0.13 * S, -0.405 * S]])
        waves.append(brush_stroke(w2, np.array([0.0025, 0.009 * (0.5 + 0.5 * p.enso_weight), 0.0025]) * S))

    layers = (
        *scroll["bleeds"],
        Layer("ocean", (enso_ring,), tuple(enso_holes), tag="enso"),
        Layer("ocean", tuple(waves), (), tag="wave"),
        Layer("fur", (*flips, tail, *ears, otter_torso), (), tag="otter_pillar"),
        Layer("chest", (chest_patch,), (), tag="otter_pillar"),
        Layer("fur", paws, (), tag="otter_pillar"),
        Layer("cream", (*ear_dots, *fwebs, head["face_mask"], *paw_rims), (), tag="otter_face"),
        Layer("detail", head["details"], (), tag="otter_face"),
        *(
            (Layer("eye_spark", head["sparks"], (), tag="otter_face"),)
            if head["sparks"]
            else ()
        ),
        Layer("accent", (thin_bar,), (), tag="clef_thin"),
        Layer("fur", (scroll["body"],), scroll["holes"], tag="clef_body"),
    )
    return Logo("b", "B supine pillar", layers, scroll["notch"], scroll["counters"], head["nose_pt"], (cy - H, cy + H), S)


# ---------------------------------------------------------------- 方案 C：写意连波（Flowing Tail-to-Wave Seal）


def variant_c(p: Params) -> Logo:
    """C 写意连波：海獭竖柱底端厚尾顺势右扫化作写意长浪（与悬针尖留出透气白隙），上胸双爪怀抱一枚朱砂扇贝。"""
    rng = np.random.default_rng([p.seed, 0xC33])
    f = _layout_frame(p)
    S, cy, H, w = f["S"], f["cy"] + 0.022 * f["S"], f["H"], f["w"]
    xc, pw = f["x_pillar_c"], f["pillar_w"]
    hw_p = 0.5 * pw

    enso_ring, enso_holes = _enso_circle(S, p.enso_weight, p.dryness, rng, start_deg=42.0)
    thin_bar = _thin_needle_bar(f["x_thin_c"], cy, H, f["thin_w"], needle=True)
    scroll = _clef_scroll_body(f["xw"], f["x_max"], cy, H, w, asymmetric=True, dryness=p.dryness, bleed=p.bleed, rng=rng)

    # 海獭左竖柱与底部海浪一笔连绵（浪尾上缘严格压在 cy - 1.15H 以下，与悬针尖 cy - 1.03H 留出清爽留白！）
    hy = cy + 0.79 * H
    rh = 1.02 * hw_p
    otter_wave_body = ensure_ccw(closed([
        K(xc, cy + H, 180, 180, 0.38, 0.38),
        K(xc - 0.98 * hw_p, hy + 0.06 * rh, 248, 266, 0.36, 0.38),
        K(xc - 1.04 * hw_p, cy + 0.20 * H, 272, 272, 0.40, 0.40),
        K(xc - 0.94 * hw_p, cy - 0.48 * H, 268, 276, 0.40, 0.40),
        K(xc - 0.54 * hw_p, cy - 1.06 * H, 310, 326, 0.38, 0.38),
        K(0.02 * S, cy - 1.32 * H, -5, -2, 0.38, 0.38),  # 饱满浪底
        K(0.255 * S, cy - 1.14 * H, 24, 202, 0.36, 0.36),  # 右侧写意浪尖收锋
        K(0.02 * S, cy - 1.20 * H, 185, 176, 0.38, 0.38),  # 浪尾上缘（距悬针尖留有充裕呼吸留白！）
        K(xc + 0.86 * hw_p, cy - 0.90 * H, 138, 102, 0.36, 0.36),
        K(xc + 0.94 * hw_p, cy - 0.32 * H, 92, 90, 0.38, 0.38),
        K(xc + 0.96 * hw_p, cy + 0.14 * H, 90, 92, 0.38, 0.38),
        K(xc + 0.88 * hw_p, cy + 0.50 * H, 95, 84, 0.36, 0.36),
        K(xc + 1.05 * hw_p, hy, 86, 96, 0.36, 0.36),
        K(xc + 0.68 * hw_p, cy + 0.95 * H, 138, 152, 0.36, 0.36),
    ]))

    flow_holes = []
    if p.dryness > 0:
        flow_holes += _dry_streaks(
            rng,
            otter_wave_body,
            lambda u: ((xc - 2.0 * hw_p, cy + (0.08 - 0.86 * u) * H), (1.0, 0.0)),
            n=1 + round(2 * p.dryness),
            length=0.36 + 0.32 * p.dryness,
            width=0.048 + 0.045 * p.dryness,
            lanes=(0.16, 0.56),
        )
        flow_holes += _dry_streaks(
            rng,
            otter_wave_body,
            lambda u: ((-0.08 * S + 0.24 * S * u, cy - 0.90 * H), (0.0, -1.0)),
            n=1 + round(2 * p.dryness),
            length=0.45 + 0.30 * p.dryness,
            width=0.06 + 0.05 * p.dryness,
            lanes=(0.28, 0.76),
        )

    tilt = -12.0
    fcx, fcy = xc + 0.05 * hw_p, cy + 0.78 * H

    def _c_head_pt(lx: float, ly: float) -> tuple[float, float]:
        pt = transform(np.array([[lx, ly]]), deg=tilt, shift=(fcx, fcy))[0]
        return float(pt[0]), float(pt[1])

    ear_l = ellipse(*_c_head_pt(-0.98 * rh, 0.20 * rh), 0.21 * rh, 0.17 * rh, deg=tilt + 16)
    ear_r = ellipse(*_c_head_pt(0.98 * rh, 0.20 * rh), 0.21 * rh, 0.17 * rh, deg=tilt - 16)
    ear_dot_l = ellipse(*_c_head_pt(-0.96 * rh, 0.20 * rh), 0.095 * rh, 0.075 * rh, deg=tilt + 16)
    ear_dot_r = ellipse(*_c_head_pt(0.96 * rh, 0.20 * rh), 0.095 * rh, 0.075 * rh, deg=tilt - 16)
    head = _otter_head_features(fcx, fcy, 0.88 * rh, tilt_deg=tilt, with_spark=False)

    # 上胸双爪捧抱的朱砂海扇贝（上宽下窄三瓣扇面 + 两侧深色小圆爪怀抱搭叠，彻底呈现「海獭抱贝」意象！）
    sh_x, sh_y = xc + 0.04 * hw_p, cy + 0.34 * H
    sh_r = 0.38 * hw_p
    clam_halo = ensure_ccw(closed([
        K(sh_x, sh_y - 0.78 * sh_r, 0, 0, 0.36, 0.36),
        K(sh_x + 1.24 * sh_r, sh_y + 0.16 * sh_r, 76, 98, 0.38, 0.36),
        K(sh_x + 0.56 * sh_r, sh_y + 0.88 * sh_r, 148, 168, 0.34, 0.34),
        K(sh_x - 0.56 * sh_r, sh_y + 0.88 * sh_r, 192, 212, 0.34, 0.34),
        K(sh_x - 1.24 * sh_r, sh_y + 0.16 * sh_r, 262, 284, 0.36, 0.38),
    ]))
    clam_shell = ensure_ccw(closed([
        K(sh_x, sh_y - 0.60 * sh_r, 0, 0, 0.34, 0.34),  # 扇贝底铰合柄
        K(sh_x + 1.04 * sh_r, sh_y + 0.16 * sh_r, 72, 108, 0.36, 0.34),
        K(sh_x + 0.52 * sh_r, sh_y + 0.68 * sh_r, 145, 175, 0.34, 0.34),
        K(sh_x, sh_y + 0.74 * sh_r, 180, 180, 0.34, 0.34),
        K(sh_x - 0.52 * sh_r, sh_y + 0.68 * sh_r, 185, 215, 0.34, 0.34),
        K(sh_x - 1.04 * sh_r, sh_y + 0.16 * sh_r, 252, 288, 0.34, 0.36),
    ]))
    clam_rib_1 = ensure_cw(brush_stroke(
        np.array([[sh_x - 0.34 * sh_r, sh_y + 0.42 * sh_r], [sh_x - 0.12 * sh_r, sh_y - 0.26 * sh_r]]),
        np.array([0.0026 * S, 0.0016 * S]),
    ))
    clam_rib_2 = ensure_cw(brush_stroke(
        np.array([[sh_x + 0.34 * sh_r, sh_y + 0.42 * sh_r], [sh_x + 0.12 * sh_r, sh_y - 0.26 * sh_r]]),
        np.array([0.0026 * S, 0.0016 * S]),
    ))
    # 两侧伸入轻抱扇贝边缘的小圆爪（叠在 clam_halo 外侧边缘之上，形成清晰抱握遮挡！）
    c_paw_l = ellipse(sh_x - 1.18 * sh_r, sh_y - 0.08 * sh_r, 0.56 * sh_r, 0.36 * sh_r, deg=-22)
    c_paw_r = ellipse(sh_x + 1.18 * sh_r, sh_y - 0.08 * sh_r, 0.56 * sh_r, 0.36 * sh_r, deg=22)

    sub_waves = []
    if p.enso_weight > 0.1:
        sw = np.array([[-0.12 * S, -0.408 * S], [0.05 * S, -0.426 * S], [0.20 * S, -0.398 * S]])
        sub_waves.append(brush_stroke(sw, np.array([0.0025, 0.010 * (0.5 + 0.5 * p.enso_weight), 0.0025]) * S))

    layers = (
        *scroll["bleeds"],
        Layer("ocean", (enso_ring,), tuple(enso_holes), tag="enso"),
        *(
            (Layer("ocean", tuple(sub_waves), (), tag="wave"),)
            if sub_waves
            else ()
        ),
        Layer("fur", (ear_l, ear_r), (), tag="otter_pillar"),
        Layer("fur", (otter_wave_body,), tuple(flow_holes), tag="otter_pillar"),
        Layer("cream", (ear_dot_l, ear_dot_r, head["face_mask"], clam_halo), (), tag="otter_face"),
        Layer("accent", (clam_shell,), (clam_rib_1, clam_rib_2), tag="wave"),
        Layer("fur", (c_paw_l, c_paw_r), (), tag="otter_pillar"),
        Layer("detail", head["details"], (), tag="otter_face"),
        Layer("accent", (thin_bar,), (), tag="clef_thin"),
        Layer("fur", (scroll["body"],), scroll["holes"], tag="clef_body"),
    )
    return Logo("c", "C flowing tail", layers, scroll["notch"], scroll["counters"], head["nose_pt"], (cy - H, cy + H), S)


# ---------------------------------------------------------------- 方案注册与查询


VARIANTS = {
    "a": ("A side pillar", variant_a),
    "b": ("B supine pillar", variant_b),
    "c": ("C flowing tail", variant_c),
}


def get_variant(key: str):
    if key not in VARIANTS:
        raise ValueError(f"未知方案 {key!r}，可选 {tuple(VARIANTS)}")
    return VARIANTS[key][1]


def silhouette(logo: Logo) -> Logo:
    """去掉飞白镂空与半透明墨晕，保留实心正负形剪影。"""
    clean_layers = tuple(lyr._replace(holes=()) for lyr in logo.layers if lyr.alpha == 1.0)
    return logo._replace(layers=clean_layers)


# ---------------------------------------------------------------- 渲染、预览画廊与导出


def logo_bbox(logo: Logo) -> tuple[float, float, float, float]:
    return bbox_of(logo.solid_outers)


def square_bbox(bbox: tuple[float, float, float, float], pad: float = 0.09) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = bbox
    side = max(x1 - x0, y1 - y0) * (1.0 + 2.0 * pad)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    return cx - 0.5 * side, cy - 0.5 * side, cx + 0.5 * side, cy + 0.5 * side


def union_bbox(boxes) -> tuple[float, float, float, float]:
    arr = np.array(list(boxes), dtype=float)
    return float(arr[:, 0].min()), float(arr[:, 1].min()), float(arr[:, 2].max()), float(arr[:, 3].max())


def common_bbox(p: Params) -> tuple[float, float, float, float]:
    return square_bbox(union_bbox(logo_bbox(fn(p)) for _, fn in VARIANTS.values()))


def draw_logo(ax, logo: Logo, palette: str | Palette = "sumi", bbox=None) -> None:
    """在指定 matplotlib Axes 上绘制水墨海獭谱号印章 Logo。"""
    pal = get_palette(palette)
    x0, y0, x1, y1 = square_bbox(logo_bbox(logo)) if bbox is None else bbox
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=pal.bg, edgecolor="none", zorder=0))

    for z, lyr in enumerate(logo.layers, start=1):
        if pal.is_mono and lyr.alpha < 1.0:
            continue
        path = to_path([*lyr.outers, *lyr.holes])
        patch = PathPatch(
            path,
            facecolor=pal.resolve(lyr.role),
            edgecolor="none",
            alpha=lyr.alpha,
            zorder=1 if lyr.alpha < 1.0 else z + 2,
        )
        ax.add_patch(patch)
        if lyr.clip is not None:
            patch.set_clip_path(to_path([lyr.clip]), ax.transData)

    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.axis("off")


def render(logo: Logo, palette: str | Palette = "sumi", fig_size: float = 4.0, bbox=None) -> Figure:
    pal = get_palette(palette)
    fig = Figure(figsize=(fig_size, fig_size), facecolor=pal.bg)
    FigureCanvasAgg(fig)
    draw_logo(fig.add_axes((0, 0, 1, 1)), logo, pal, bbox=bbox)
    return fig


def rasterize(logo: Logo, palette: str | Palette = "sumi", px: int = 64) -> np.ndarray:
    """按精确像素尺寸栅格化为 (px, px, 4) uint8 数组。"""
    fig = render(logo, palette, fig_size=1.0)
    fig.set_dpi(px)
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


def compare_figure(p: Params | None = None, palettes=None) -> Figure:
    """3 套海獭左柱变体 × 6 套配色全景矩阵。"""
    p = Params() if p is None else p
    pal_list = [*PALETTES.keys(), "mono", "mono_dark"] if palettes is None else palettes
    bbox = common_bbox(p)
    fig = Figure(figsize=(2.45 * len(pal_list), 2.65 * len(VARIANTS)), facecolor="#FFFFFF")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(VARIANTS), len(pal_list), squeeze=False)
    for row, (key, (_, fn)) in zip(axes, VARIANTS.items()):
        lg = fn(p)
        for ax, pal_key in zip(row, pal_list):
            draw_logo(ax, lg, pal_key, bbox=bbox)
            pal_label = pal_key if isinstance(pal_key, str) else pal_key.name
            ax.set_title(f"{key.upper()} · {pal_label}", fontsize=9)
    fig.tight_layout()
    return fig


def breakdown_figure(p: Params | None = None, palette: str | Palette = "sumi") -> Figure:
    """五步笔画拆解：1 左竖（海獭粗柱）→ 2 中竖与右双卷（谱身+中央C）→ 3 面罩与飞白镂空 → 4 圆相与水纹印章 → 5 完整合成。"""
    p = Params() if p is None else p
    pal = get_palette(palette)
    bbox = common_bbox(p)
    cols = [
        "1 · Otter Left Pillar",
        "2 · Thin Bar & C-Scrolls",
        "3 · Face & Dry-Brush Holes",
        "4 · Enso & Wave Accents",
        "5 · Assembled Emblem",
    ]
    fig = Figure(figsize=(2.8 * len(cols), 3.0 * len(VARIANTS)), facecolor="#FFFFFF")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(VARIANTS), len(cols), squeeze=False)

    for row, (key, (_, fn)) in zip(axes, VARIANTS.items()):
        lg = fn(p)
        for ci, (ax, title) in enumerate(zip(row, cols)):
            ax.add_patch(Rectangle(bbox[:2], bbox[2] - bbox[0], bbox[3] - bbox[1], facecolor=pal.bg, edgecolor="none", zorder=0))
            ghost = to_path(lg.solid_outers)
            ax.add_patch(PathPatch(ghost, facecolor="none", edgecolor="#C6CACF", lw=0.6, zorder=1))

            if ci == 0:
                for lyr in lg.layers:
                    if lyr.tag == "otter_pillar":
                        ax.add_patch(PathPatch(to_path([*lyr.outers, *lyr.holes]), facecolor=pal.resolve(lyr.role), edgecolor="none", zorder=2))
                ax.plot(*lg.otter_nose, "o", ms=4.5, color=pal.accent, mec="white", zorder=4)
            elif ci == 1:
                for lyr in lg.layers:
                    if lyr.tag in ("clef_thin", "clef_body"):
                        ax.add_patch(PathPatch(to_path([*lyr.outers, *lyr.holes]), facecolor=pal.resolve(lyr.role), edgecolor="none", zorder=2))
                ax.axhline(lg.c_notch[1], color=pal.accent, lw=0.8, ls="--", zorder=3)
                ax.plot(*lg.c_notch, "o", ms=5, color=pal.accent, mec="white", zorder=4)
                for cx, cy in lg.clef_counters:
                    ax.plot(cx, cy, "x", ms=5.5, mew=1.4, color=pal.accent, zorder=4)
            elif ci == 2:
                for lyr in lg.layers:
                    if lyr.tag == "otter_face":
                        ax.add_patch(PathPatch(to_path(lyr.outers), facecolor=pal.resolve(lyr.role), edgecolor="#CFC6B6", lw=0.4, zorder=2))
                    if lyr.holes:
                        ax.add_patch(PathPatch(to_path(lyr.holes), facecolor=pal.accent, edgecolor="none", zorder=3))
            elif ci == 3:
                for lyr in lg.layers:
                    if lyr.tag in ("enso", "wave", "bleed"):
                        patch = PathPatch(
                            to_path([*lyr.outers, *lyr.holes]),
                            facecolor=pal.resolve(lyr.role),
                            edgecolor="none",
                            alpha=max(lyr.alpha, 0.25) if lyr.tag == "bleed" else 1.0,
                            zorder=2,
                        )
                        ax.add_patch(patch)
                        if lyr.clip is not None:
                            patch.set_clip_path(to_path([lyr.clip]), ax.transData)
            else:
                draw_logo(ax, lg, pal, bbox=bbox)

            ax.set_xlim(bbox[0], bbox[2])
            ax.set_ylim(bbox[1], bbox[3])
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(f"{key.upper()} · {title}", fontsize=8.5)

    fig.tight_layout()
    return fig


def small_scale_figure(p: Params | None = None, palette: str | Palette = "sumi") -> Figure:
    """32px / 64px 真实像素栅格化测试图（含彩色与单色剪影）。"""
    p = Params() if p is None else p
    fig = Figure(figsize=(2.3 * 2 * len(VARIANTS), 4.6), facecolor="#FFFFFF")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2 * len(VARIANTS), squeeze=False)
    for col, (key, (_, fn)) in enumerate(VARIANTS.items()):
        lg = fn(p)
        for row, px in enumerate((32, 64)):
            for j, (pal_name, pal_obj) in enumerate((("color", palette), ("mono", MONO))):
                ax = axes[row, 2 * col + j]
                ax.imshow(rasterize(lg, pal_obj, px=px), interpolation="nearest")
                ax.set_title(f"{key.upper()} {pal_name} @ {px}px", fontsize=8.5)
                ax.axis("off")
    fig.tight_layout()
    return fig


def avatar_figure(p: Params | None = None, palette: str | Palette = "sumi") -> Figure:
    """模拟社交主页圆形头像裁切效果（上行宣纸/海洋彩色主题，下行深底单色主题）。"""
    p = Params() if p is None else p
    fig = Figure(figsize=(2.8 * len(VARIANTS), 5.4), facecolor="#F3F4F6")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, len(VARIANTS), squeeze=False)
    for col, (key, (label, fn)) in enumerate(VARIANTS.items()):
        lg = fn(p)
        box = square_bbox(logo_bbox(lg), pad=0.07)
        cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
        rad = 0.488 * (box[2] - box[0])
        disc = to_path([ellipse(cx, cy, rad, rad)])
        for row, (mode_name, pal_obj) in enumerate((("Color Avatar", palette), ("Dark Avatar", MONO_DARK))):
            ax = axes[row, col]
            draw_logo(ax, lg, pal_obj, bbox=box)
            for patch in list(ax.patches):
                patch.set_clip_path(disc, ax.transData)
            ax.add_patch(PathPatch(disc, facecolor="none", edgecolor="#D1D5DB", lw=1.2, zorder=50))
            ax.set_title(f"{label} · {mode_name}", fontsize=9)
    fig.tight_layout()
    return fig


def export_all(outdir: str | Path = "out", p: Params | None = None, palette: str = "sumi") -> dict[str, Path]:
    """导出三套海獭左粗柱水墨印章变体的 SVG / 512px PNG，以及对比图、拆解图、圆形头像与小尺寸测试图。"""
    p = Params() if p is None else p
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    for key, (_, fn) in VARIANTS.items():
        lg = fn(p)
        validate_logo(lg)
        fig = render(lg, palette, fig_size=4.0)
        for ext in ("png", "svg"):
            path = outdir / f"variant_{key}.{ext}"
            fig.savefig(
                path,
                dpi=128,
                facecolor=fig.get_facecolor(),
                metadata={"Date": None} if ext == "svg" else None,
            )
            written[path.name] = path

    for name, fig in (
        ("compare.png", compare_figure(p)),
        ("breakdown.png", breakdown_figure(p, palette)),
        ("small_scale.png", small_scale_figure(p, palette)),
        ("avatars.png", avatar_figure(p, palette)),
    ):
        path = outdir / name
        fig.savefig(path, dpi=120, facecolor="#FFFFFF")
        written[name] = path

    return written


if __name__ == "__main__":
    for path in export_all().values():
        print(path)
