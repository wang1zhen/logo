"""海獭（Enhydra lutris）× 中音谱号（Alto Clef）水墨印章个人 Logo 生成器。

定稿方案（Supine Refined）：
- **仰泳海獭取代最左粗竖画**：正面仰泳直立的海獭化作中音谱号最左侧粗竖柱——对称低位小圆耳、宽圆奶油色桃心脸与 ω 胡须垫朝上，上胸双爪轻托一片浑圆珊瑚粉海扇贝，柱底收为短厚圆尾与对称扇形后蹼。
- **三部合一成谱**：海獭左粗柱 + 中部垂露圆端细竖画 + 右侧上下对称双卷谱身（中腰向左尖凹指明中央 C），凝聚为完整的中音谱号。
- **一笔圆相印章**：外统摄于左上留白的一笔圆相（Ensō）飞白毛笔圆环与底部两缕静谧写意水纹之中。
- **三套精选配色**：`pacific`（北太平洋，默认）、`sunset`（暖潮落日）、`mono`（单色白底）。

所有图形均为独立手绘的闭合三次 Bézier 复合路径：外轮廓逆时针、飞白与扇贝肋纹顺时针，按 nonzero 规则镂空，无字体依赖，SVG 无栅格图嵌入。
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
DEFAULT_PALETTE = "pacific"


# ---------------------------------------------------------------- 参数与配色


@dataclass(frozen=True)
class Params:
    """海獭谱号水墨印章控制参数。"""

    size: float = 4.0  # 徽章画幅基准尺度（> 0）
    clef_weight: float = 0.28  # 谱号与海獭左竖柱基础粗细 [0.04·size, 0.09·size]
    otter_plumpness: float = 0.7  # 海獭横向丰满圆润度 [0, 1]：0 偏修长苗条，1 偏圆胖蓬松（身高不变）
    enso_weight: float = 0.35  # 圆相外环与底部水纹笔力粗细 [0, 1]
    dryness: float = 0.35  # 顺笔向飞白镂空强度 [0, 1]，0 = 无飞白纯实心
    bleed: float = 0.35  # 矢量裁切有界墨晕强度 [0, 1]，0 = 无墨晕
    seed: int = 42  # 局部随机种子 [0, 2^32 - 1]，仅作用于局部 Generator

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
    bg: str  # 背景底色
    fur: str  # 主墨 / 海獭深褐毛色（海獭左粗柱与谱号双卷同色，凝聚为一体谱号）
    cream: str  # 海獭脸颊留白与奶油色细节（单色下映射为 bg 负空间）
    shell: str  # 海獭掌中海扇贝珊瑚粉/樱贝色（单色下映射为 bg 负空间）
    ocean: str  # 圆相外环与海浪色
    accent: str  # 中部细竖画点缀色
    detail: str  # 眼眸、鼻头与胡须浓墨细节
    chest: str  # 胸腹柔和浅褐毛色
    paw: str  # 海獭前臂与小胖手暖棕毛色（明显亮于深色躯干，确保双手清晰醒目！）
    is_mono: bool = False

    def resolve(self, role: str) -> str:
        if self.is_mono:
            light_roles = {"bg", "cream", "shell", "eye_spark"}
            return self.bg if role in light_roles else self.fur
        mapping = {
            "bg": self.bg,
            "fur": self.fur,
            "cream": self.cream,
            "shell": self.shell,
            "ocean": self.ocean,
            "accent": self.accent,
            "detail": self.detail,
            "chest": self.chest,
            "paw": self.paw,
            "eye_spark": "#FFFFFF",
        }
        return mapping[role]


MONO = Palette(
    name="单色白底（墨黑·纯白）",
    bg="#FFFFFF",
    fur="#121212",
    cream="#FFFFFF",
    shell="#FFFFFF",
    ocean="#121212",
    accent="#121212",
    detail="#121212",
    chest="#121212",
    paw="#121212",
    is_mono=True,
)

PALETTES: dict[str, Palette] = {
    "pacific": Palette(
        name="北太平洋（深棕·银霜·樱贝粉·深海蓝）",
        bg="#F4F8FB",
        fur="#28201D",
        cream="#EFEAE2",
        shell="#F29CA3",
        ocean="#1B3F63",
        accent="#2B7FA6",
        detail="#14100F",
        chest="#463731",
        paw="#735548",
    ),
    "sunset": Palette(
        name="暖潮落日（可可·奶白·珊瑚粉·潮青）",
        bg="#FCF4E6",
        fur="#472A1C",
        cream="#FFF0D5",
        shell="#F69489",
        ocean="#1E6562",
        accent="#C84632",
        detail="#20120B",
        chest="#6A412D",
        paw="#915B3D",
    ),
    "mono": MONO,
}


def get_palette(palette: str | Palette = DEFAULT_PALETTE) -> Palette:
    if isinstance(palette, Palette):
        return palette
    if palette not in PALETTES:
        raise ValueError(f"未知或已移除的配色 {palette!r}，可选 {tuple(PALETTES)}")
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
    """单个矢量渲染图层。"""

    role: str
    outers: tuple[np.ndarray, ...]
    holes: tuple[np.ndarray, ...] = ()
    alpha: float = 1.0
    clip: np.ndarray | None = None
    tag: str = ""


class Logo(NamedTuple):
    """仰泳捧贝海獭左粗柱 × 中音谱号水墨印章结构。"""

    name: str
    layers: tuple[Layer, ...]
    c_notch: tuple[float, float]  # 右侧谱号双卷中腰向左尖凹顶点（中央 C 高度）
    clef_counters: tuple[tuple[float, float], tuple[float, float]]  # 谱号上下卷叶内部留白探测点
    otter_nose: tuple[float, float]  # 左侧海獭粗柱的鼻头坐标
    shell_center: tuple[float, float]  # 海獭掌中珊瑚粉贝壳中心坐标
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
    """校验几何闭合性、环绕规则、以及「仰泳捧贝海獭左粗柱 + 细竖画 + 对称双卷谱身 + 圆相外环」核心结构。"""
    if not logo.layers:
        raise ValueError("Logo 没有任何图层")

    tags = {lyr.tag for lyr in logo.layers}
    required = {"otter_pillar", "otter_face", "otter_shell", "clef_thin", "clef_body", "enso"}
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

    face_c = [c for lyr in logo.layers if lyr.tag == "otter_face" for c in lyr.outers]
    shell_c = [c for lyr in logo.layers if lyr.tag == "otter_shell" for c in lyr.outers]
    if not (winding([logo.otter_nose], face_c) >= 1).any() or not (winding([logo.otter_nose], pillar_c) >= 1).any():
        raise ValueError("海獭鼻头必须位于海獭左粗柱的面部与头部轮廓之内")
    if not (winding([logo.shell_center], shell_c) >= 1).any() or not (winding([logo.shell_center], pillar_c) >= 1).any():
        raise ValueError("海扇贝必须位于海獭上胸掌心范围之内")

    accent_tags = {lyr.tag for lyr in logo.layers if lyr.role == "accent"}
    if accent_tags - {"clef_thin"}:
        raise ValueError(f"不应存在额外朱砂小印图层：{accent_tags - {'clef_thin'}}")

    enso_c = [c for lyr in logo.layers if lyr.tag == "enso" for c in lyr.outers]
    e_box = bbox_of(enso_c)
    inner_box = bbox_of([*pillar_c, *thin_c, *body_c])
    if not (inner_box[0] > e_box[0] and inner_box[1] > e_box[1] and inner_box[2] < e_box[2] and inner_box[3] < e_box[3]):
        raise ValueError("海獭谱号主体必须收纳在圆相印章外环之内")


# ---------------------------------------------------------------- 构型组件：圆相、细竖画、对称双卷谱身与仰泳捧贝海獭


def _enso_circle(S: float, enso_weight: float, dryness: float, rng: np.random.Generator) -> tuple[np.ndarray, list[np.ndarray]]:
    """生成左上留白的一笔圆相（Ensō）毛笔外环及其收笔段顺时针飞白镂空。"""
    start_deg = 148.0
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


def _clef_scroll_body(
    xw: float,
    x_max: float,
    cy: float,
    H: float,
    w: float,
    dryness: float,
    bleed: float,
    rng: np.random.Generator,
) -> dict:
    """在 [xw, x_max] × [cy - H, cy + H] 内生成上下对称的中音谱号双卷谱身、克制飞白与圆团墨晕。"""
    L = x_max - xw
    hl = 0.29 * w
    X = lambda s: xw + s * L  # noqa: E731
    Y = lambda t: cy + t * H  # noqa: E731
    c = 0.39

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

    holes = []
    if dryness > 0:
        d = 0.60 * dryness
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
        b_eff = 0.60 * bleed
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


def _scallop_shell_and_paws(xc: float, sh_y: float, hw_p: float, H: float, S: float) -> dict:
    """构造仰泳海獭双爪在胸前抱握的珊瑚粉圆贝：暖棕立体胖前臂 + 外圈完整浅色包边 + 三趾圆爪搭握贝壳。"""
    sx = 0.70 * hw_p
    sy = 0.58 * hw_p

    # 饱满浑圆的珊瑚粉贝壳（上半部宽阔圆润，下半部稳稳收在两只胖小手怀抱之中）
    shell_right = chain([
        K(0.0, -0.68 * sy, 0, 0, 0.42, 0.42),
        K(0.72 * sx, -0.36 * sy, 46, 46, 0.38, 0.38),
        K(1.00 * sx, 0.20 * sy, 92, 92, 0.40, 0.40),
        K(0.70 * sx, 0.78 * sy, 148, 148, 0.34, 0.32),
        K(0.38 * sx, 0.82 * sy, 176, 176, 0.30, 0.30),
        K(0.0, 0.92 * sy, 180, 180, 0.36, 0.36),
    ])
    shell_outer = transform(ensure_ccw(join(shell_right, mirror_x_rev(shell_right))), shift=(xc, sh_y))

    # 贝壳内部三道圆头放射肋纹
    rib_mid = ensure_cw(
        transform(
            brush_stroke(
                np.array([[0.0, -0.18 * sy], [0.0, 0.18 * sy], [0.0, 0.52 * sy]]),
                np.array([0.0020 * S, 0.0029 * S, 0.0020 * S]),
                blunt_start=True,
                blunt_end=True,
            ),
            shift=(xc, sh_y),
        )
    )
    rib_r_loc = brush_stroke(
        np.array([[0.16 * sx, -0.14 * sy], [0.30 * sx, 0.16 * sy], [0.44 * sx, 0.46 * sy]]),
        np.array([0.0019 * S, 0.0027 * S, 0.0019 * S]),
        blunt_start=True,
        blunt_end=True,
    )
    rib_r = ensure_cw(transform(rib_r_loc, shift=(xc, sh_y)))
    rib_l = ensure_cw(transform(mirror_x_rev(rib_r_loc), shift=(xc, sh_y)))

    # 圆胖显眼的海獭前臂与圆手套小胖手（比原先放大一倍厚度，从身体两侧微鼓出小手肘向内抱住贝壳！）
    paw_r_loc = ensure_ccw(closed([
        K(0.24 * hw_p, -0.34 * sy, -92, -82, 0.40, 0.40),  # 抱在贝壳前侧的圆润胖手掌内端
        K(0.62 * hw_p, -0.76 * sy, -6, 20, 0.40, 0.40),  # 饱满圆润的下前臂肚
        K(1.03 * hw_p, -0.18 * sy, 78, 96, 0.38, 0.38),  # 外侧圆润小手肘（微鼓出躯干边一丁点，轮廓立现！）
        K(0.90 * hw_p, 0.32 * sy, 132, 175, 0.38, 0.38),  # 饱满上前臂肩弧
        K(0.46 * hw_p, 0.06 * sy, -155, -138, 0.38, 0.38),  # 手腕上弧搭入贝壳
    ]))
    paws = (transform(paw_r_loc, shift=(xc, sh_y)), transform(mirror_x_rev(paw_r_loc), shift=(xc, sh_y)))

    # 1) 外侧胸毛区的粗奶油白轮廓光圈（包裹整条前臂上下缘，在深色与单色黑胸毛上彻底剥离出手臂形状！）
    halo_r_loc = ensure_ccw(closed([
        K(0.32 * hw_p, -0.34 * sy, -92, -82, 0.40, 0.40),
        K(0.64 * hw_p, -0.87 * sy, -6, 20, 0.40, 0.40),
        K(0.98 * hw_p, -0.18 * sy, 78, 96, 0.38, 0.38),
        K(0.88 * hw_p, 0.43 * sy, 132, 175, 0.38, 0.38),
        K(0.46 * hw_p, 0.16 * sy, -155, -138, 0.38, 0.38),
    ]))
    arm_halos = (transform(halo_r_loc, shift=(xc, sh_y)), transform(mirror_x_rev(halo_r_loc), shift=(xc, sh_y)))

    # 2) 搭在亮粉色贝壳上的手掌深色描边衬底（让暖棕色小胖手与粉色贝壳交界处清晰锐利！）
    grip_border_r = ensure_ccw(closed([
        K(0.20 * hw_p, -0.34 * sy, -92, -82, 0.40, 0.40),
        K(0.62 * hw_p, -0.80 * sy, -6, 20, 0.40, 0.40),
        K(0.96 * hw_p, -0.18 * sy, 78, 96, 0.38, 0.38),
        K(0.86 * hw_p, 0.35 * sy, 132, 175, 0.38, 0.38),
        K(0.42 * hw_p, 0.11 * sy, -155, -138, 0.38, 0.38),
    ]))
    grip_borders = (transform(grip_border_r, shift=(xc, sh_y)), transform(mirror_x_rev(grip_border_r), shift=(xc, sh_y)))

    # 3) 小胖手掌前端清晰的三趾指缝线（上下两道饱满浅色指缝刻画出三根圆乎乎的海獭手指！）
    toe1_r = brush_stroke(
        np.array([[0.24 * hw_p, -0.20 * sy], [0.41 * hw_p, -0.15 * sy]]),
        np.array([0.0040 * S, 0.0024 * S]),
        blunt_start=True,
    )
    toe2_r = brush_stroke(
        np.array([[0.25 * hw_p, -0.44 * sy], [0.42 * hw_p, -0.40 * sy]]),
        np.array([0.0040 * S, 0.0024 * S]),
        blunt_start=True,
    )
    paw_toes = (
        transform(toe1_r, shift=(xc, sh_y)),
        transform(mirror_x_rev(toe1_r), shift=(xc, sh_y)),
        transform(toe2_r, shift=(xc, sh_y)),
        transform(mirror_x_rev(toe2_r), shift=(xc, sh_y)),
    )

    return {
        "shell_outer": shell_outer,
        "shell_holes": (rib_mid, rib_r, rib_l),
        "arm_halos": arm_halos,
        "grip_borders": grip_borders,
        "paws": paws,
        "paw_toes": paw_toes,
        "center": (xc, sh_y),
    }


def _supine_otter_pillar(f: dict) -> dict:
    """生成正面仰泳直立捧贝的海獭左粗柱。"""
    S, cy, H = f["S"], f["cy"], f["H"]
    xc, pw = f["x_pillar_c"], f["pillar_w"]
    hw_p = 0.5 * pw
    hy = cy + 0.78 * H
    rh = 1.02 * hw_p

    right_col = chain([
        K(0.0, cy - 0.76 * H, 0, 0, 0.38, 0.38),
        K(0.92 * hw_p, cy - 0.54 * H, 74, 86, 0.38, 0.38),
        K(1.02 * hw_p, cy - 0.06 * H, 90, 92, 0.38, 0.38),
        K(0.94 * hw_p, cy + 0.48 * H, 94, 88, 0.36, 0.36),
        K(1.04 * rh, hy, 86, 94, 0.36, 0.36),
        K(0.72 * rh, cy + 0.95 * H, 138, 148, 0.36, 0.36),
        K(0.0, cy + H, 180, 180, 0.38, 0.38),
    ])
    otter_torso = transform(ensure_ccw(join(right_col, mirror_x_rev(right_col))), shift=(xc, 0.0))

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

    chest_patch = ellipse(xc, cy - 0.19 * H, 0.65 * hw_p, 0.31 * H)

    rf = 0.86 * rh
    fcy = cy + 0.78 * H
    face_r = chain([
        K(0.0, -0.58 * rf, 0, 0, 0.40, 0.40),
        K(0.82 * rf, -0.14 * rf, 76, 88, 0.38, 0.38),
        K(0.74 * rf, 0.44 * rf, 116, 134, 0.36, 0.36),
        K(0.30 * rf, 0.60 * rf, 166, 188, 0.36, 0.36),
        K(0.0, 0.50 * rf, 180, 180, 0.34, 0.34),
    ])
    face_mask = transform(ensure_ccw(join(face_r, mirror_x_rev(face_r))), shift=(xc, fcy))

    eye_l = ellipse(xc - 0.31 * rf, fcy + 0.17 * rf, 0.112 * rf, 0.125 * rf)
    eye_r = ellipse(xc + 0.31 * rf, fcy + 0.17 * rf, 0.112 * rf, 0.125 * rf)
    sparks = (
        ellipse(xc - 0.34 * rf, fcy + 0.21 * rf, 0.040 * rf, 0.040 * rf),
        ellipse(xc + 0.28 * rf, fcy + 0.21 * rf, 0.040 * rf, 0.040 * rf),
    )

    ny_o = fcy - 0.02 * rf
    nose = transform(
        ensure_ccw(closed([
            K(0.0, -0.16 * rf, 34, 34, 0.34, 0.34),
            K(0.21 * rf, 0.06 * rf, 108, 108, 0.34, 0.34),
            K(0.0, 0.15 * rf, 180, 180, 0.38, 0.38),
            K(-0.21 * rf, 0.06 * rf, 252, 252, 0.34, 0.34),
        ])),
        shift=(xc, ny_o),
    )
    m_r = brush_stroke(
        np.array([[0.0, -0.13 * rf], [0.15 * rf, -0.27 * rf], [0.31 * rf, -0.20 * rf]]),
        np.array([0.038 * rf, 0.045 * rf, 0.030 * rf]),
    )
    mouths = (transform(m_r, shift=(xc, ny_o)), transform(mirror_x_rev(m_r), shift=(xc, ny_o)))

    whiskers = []
    for wy, dy, lx0, lx1 in ((-0.02, -0.09, 0.30, 0.68), (-0.13, -0.14, 0.28, 0.61)):
        w_loc = brush_stroke(
            np.array([[lx0 * rf, wy * rf], [0.5 * (lx0 + lx1) * rf, (wy + 0.4 * dy) * rf], [lx1 * rf, (wy + dy) * rf]]),
            np.array([0.035 * rf, 0.028 * rf, 0.015 * rf]),
        )
        whiskers.extend([transform(w_loc, shift=(xc, fcy)), transform(mirror_x_rev(w_loc), shift=(xc, fcy))])

    shell_pack = _scallop_shell_and_paws(xc, cy + 0.33 * H, hw_p, H, S)

    return {
        "torso": otter_torso,
        "ears": ears,
        "ear_dots": ear_dots,
        "tail": tail,
        "flips": flips,
        "fwebs": fwebs,
        "chest_patch": chest_patch,
        "face_mask": face_mask,
        "details": (eye_l, eye_r, nose, *mouths, *whiskers),
        "sparks": sparks,
        "nose_pt": (xc, ny_o),
        "shell": shell_pack,
    }


def _layout_frame(p: Params) -> dict:
    """计算圆相内三部件（仰泳海獭左粗柱、细竖柱、右双卷谱身）的黄金比例布局。"""
    S = p.size
    cy = 0.038 * S
    clef_h = 0.575 * S
    H = 0.5 * clef_h
    w = 0.65 * p.clef_weight
    plump = p.otter_plumpness

    pillar_w = (0.105 + 0.024 * plump) * S + 1.65 * w
    gap = 0.036 * S + 0.12 * w
    thin_w = 0.42 * w
    waist_gap = 0.024 * S + 0.08 * w
    scroll_w = 0.275 * S + 0.36 * w

    total_w = pillar_w + gap + thin_w + waist_gap + scroll_w
    x_left = -0.5 * total_w + 0.008 * S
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


# ---------------------------------------------------------------- 定稿主生成器


def build_logo(p: Params | None = None) -> Logo:
    """构建定稿海獭×中音谱号水墨印章 Logo（原方案 A：Supine Refined）。"""
    p = Params() if p is None else p
    rng = np.random.default_rng([p.seed, 0xA01])
    f = _layout_frame(p)
    S, cy, H, w = f["S"], f["cy"], f["H"], f["w"]

    enso_ring, enso_holes = _enso_circle(S, p.enso_weight, p.dryness, rng)
    x0_thin = f["x_thin_c"] - 0.5 * f["thin_w"]
    thin_bar = rounded_rect(x0_thin, cy - H, x0_thin + f["thin_w"], cy + H, 0.46 * f["thin_w"])
    scroll = _clef_scroll_body(f["xw"], f["x_max"], cy, H, w, dryness=p.dryness, bleed=p.bleed, rng=rng)
    otter = _supine_otter_pillar(f)
    sh = otter["shell"]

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
        Layer("fur", (*otter["flips"], otter["tail"], *otter["ears"]), (), tag="otter_pillar"),
        Layer("fur", (otter["torso"],), (), tag="otter_pillar"),
        Layer("chest", (otter["chest_patch"],), (), tag="otter_pillar"),
        Layer("cream", (*otter["ear_dots"], *otter["fwebs"], otter["face_mask"], *sh["arm_halos"]), (), tag="otter_face"),
        Layer("shell", (sh["shell_outer"],), sh["shell_holes"], tag="otter_shell"),
        Layer("detail", sh["grip_borders"], (), tag="otter_pillar"),
        Layer("paw", sh["paws"], (), tag="otter_pillar"),
        Layer("cream", sh["paw_toes"], (), tag="otter_face"),
        Layer("detail", otter["details"], (), tag="otter_face"),
        Layer("eye_spark", otter["sparks"], (), tag="otter_face"),
        Layer("accent", (thin_bar,), (), tag="clef_thin"),
        Layer("fur", (scroll["body"],), scroll["holes"], tag="clef_body"),
    )
    return Logo(
        "Supine Otter Alto Clef",
        layers,
        scroll["notch"],
        scroll["counters"],
        otter["nose_pt"],
        sh["center"],
        (cy - H, cy + H),
        S,
    )


def silhouette(logo: Logo) -> Logo:
    """去掉飞白镂空与半透明墨晕（保留扇贝放射肋纹以维持掌中贝壳识别度），用于检查实心正负形剪影。"""
    clean_layers = tuple(
        (lyr if lyr.tag == "otter_shell" else lyr._replace(holes=()))
        for lyr in logo.layers
        if lyr.alpha == 1.0
    )
    return logo._replace(layers=clean_layers)


# ---------------------------------------------------------------- 渲染、预览画廊与导出


def logo_bbox(logo: Logo) -> tuple[float, float, float, float]:
    return bbox_of(logo.solid_outers)


def square_bbox(bbox: tuple[float, float, float, float], pad: float = 0.09) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = bbox
    side = max(x1 - x0, y1 - y0) * (1.0 + 2.0 * pad)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    return cx - 0.5 * side, cy - 0.5 * side, cx + 0.5 * side, cy + 0.5 * side


def draw_logo(ax, logo: Logo, palette: str | Palette = DEFAULT_PALETTE, bbox=None) -> None:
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


def render(logo: Logo, palette: str | Palette = DEFAULT_PALETTE, fig_size: float = 4.0, bbox=None) -> Figure:
    pal = get_palette(palette)
    fig = Figure(figsize=(fig_size, fig_size), facecolor=pal.bg)
    FigureCanvasAgg(fig)
    draw_logo(fig.add_axes((0, 0, 1, 1)), logo, pal, bbox=bbox)
    return fig


def rasterize(logo: Logo, palette: str | Palette = DEFAULT_PALETTE, px: int = 64) -> np.ndarray:
    """按精确像素尺寸栅格化为 (px, px, 4) uint8 数组。"""
    fig = render(logo, palette, fig_size=1.0)
    fig.set_dpi(px)
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


def compare_figure(p: Params | None = None, palettes=None) -> Figure:
    """定稿方案在三套保留配色（pacific / sunset / mono）下的并排总览图。"""
    p = Params() if p is None else p
    pal_list = tuple(PALETTES) if palettes is None else tuple(palettes)
    lg = build_logo(p)
    bbox = square_bbox(logo_bbox(lg))
    fig = Figure(figsize=(3.4 * len(pal_list), 3.7), facecolor="#FFFFFF")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(pal_list), squeeze=False)[0]
    for ax, pal_key in zip(axes, pal_list):
        draw_logo(ax, lg, pal_key, bbox=bbox)
        pal_label = pal_key if isinstance(pal_key, str) else pal_key.name
        ax.set_title(pal_label, fontsize=10)
    fig.tight_layout()
    return fig


def breakdown_figure(p: Params | None = None, palette: str | Palette = DEFAULT_PALETTE) -> Figure:
    """五步笔画拆解：1 仰泳海獭左柱 → 2 掌中珊瑚贝与双爪 → 3 细竖画与双卷谱身 → 4 面罩与飞白镂空 → 5 完整印章。"""
    p = Params() if p is None else p
    pal = get_palette(palette)
    lg = build_logo(p)
    bbox = square_bbox(logo_bbox(lg))
    cols = [
        "1 · Supine Otter Pillar",
        "2 · Coral Shell in Paws",
        "3 · Thin Bar & C-Scrolls",
        "4 · Face & Dry-Brush Holes",
        "5 · Assembled Emblem",
    ]
    fig = Figure(figsize=(2.8 * len(cols), 3.2), facecolor="#FFFFFF")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(cols), squeeze=False)[0]

    for ci, (ax, title) in enumerate(zip(axes, cols)):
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
                if lyr.tag == "otter_pillar" and lyr.role == "fur":
                    ax.add_patch(PathPatch(to_path(lyr.outers), facecolor="#DCE3EA", edgecolor="none", zorder=2))
            for lyr in lg.layers:
                if lyr.tag == "otter_shell":
                    ax.add_patch(PathPatch(to_path([*lyr.outers, *lyr.holes]), facecolor=pal.resolve("shell"), edgecolor=pal.fur, lw=0.7, zorder=3))
            paw_idx = max(i for i, lyr in enumerate(lg.layers) if lyr.tag == "otter_pillar")
            ax.add_patch(PathPatch(to_path(lg.layers[paw_idx - 1].outers), facecolor=pal.detail, edgecolor="none", zorder=4))
            ax.add_patch(PathPatch(to_path(lg.layers[paw_idx].outers), facecolor=pal.resolve("paw"), edgecolor="none", zorder=5))
            ax.add_patch(PathPatch(to_path(lg.layers[paw_idx + 1].outers), facecolor=pal.resolve("cream"), edgecolor="none", zorder=6))
        elif ci == 2:
            for lyr in lg.layers:
                if lyr.tag in ("clef_thin", "clef_body"):
                    ax.add_patch(PathPatch(to_path([*lyr.outers, *lyr.holes]), facecolor=pal.resolve(lyr.role), edgecolor="none", zorder=2))
            ax.axhline(lg.c_notch[1], color=pal.accent, lw=0.8, ls="--", zorder=3)
            ax.plot(*lg.c_notch, "o", ms=5, color=pal.accent, mec="white", zorder=4)
            for cx, cy in lg.clef_counters:
                ax.plot(cx, cy, "x", ms=5.5, mew=1.4, color=pal.accent, zorder=4)
        elif ci == 3:
            for lyr in lg.layers:
                if lyr.tag == "otter_face":
                    ax.add_patch(PathPatch(to_path(lyr.outers), facecolor=pal.resolve(lyr.role), edgecolor="#C5CDD5", lw=0.4, zorder=2))
                if lyr.holes and lyr.tag != "otter_shell":
                    ax.add_patch(PathPatch(to_path(lyr.holes), facecolor=pal.accent, edgecolor="none", zorder=3))
        else:
            draw_logo(ax, lg, pal, bbox=bbox)

        ax.set_xlim(bbox[0], bbox[2])
        ax.set_ylim(bbox[1], bbox[3])
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=9)

    fig.tight_layout()
    return fig


def small_scale_figure(p: Params | None = None) -> Figure:
    """32px / 64px 真实像素栅格化测试图（覆盖 pacific / sunset / mono 三套配色）。"""
    p = Params() if p is None else p
    lg = build_logo(p)
    pal_keys = tuple(PALETTES)
    fig = Figure(figsize=(2.6 * len(pal_keys), 4.8), facecolor="#FFFFFF")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, len(pal_keys), squeeze=False)
    for row, px in enumerate((32, 64)):
        for col, pal_key in enumerate(pal_keys):
            ax = axes[row, col]
            ax.imshow(rasterize(lg, pal_key, px=px), interpolation="nearest")
            ax.set_title(f"{pal_key} @ {px}px", fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    return fig


def avatar_geometry(logo: Logo, pad: float = 0.07) -> tuple[tuple[float, float, float, float], MplPath]:
    """返回头像画幅与圆形裁切路径。"""
    box = square_bbox(logo_bbox(logo), pad=pad)
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    rad = 0.488 * (box[2] - box[0])
    return box, to_path([ellipse(cx, cy, rad, rad)])


def avatar_axes(ax, logo: Logo) -> tuple[float, float, float, float]:
    """将 Axes 背景换成圆形裁切路径，使新增图层自动落在圆内，且不覆盖图层自带的墨晕裁切。"""
    box, disc = avatar_geometry(logo)
    clip = PathPatch(disc, facecolor="none", edgecolor="none")
    clip.set_figure(ax.figure)
    clip.axes = ax
    clip.set_transform(ax.transData)
    ax.patch = clip
    return box


def render_avatar(logo: Logo, palette: str | Palette = DEFAULT_PALETTE, fig_size: float = 8.0) -> Figure:
    """导出用独立圆形头像：圆外透明，圆内为配色背景，无标题与预览边框。"""
    pal = get_palette(palette)
    fig = Figure(figsize=(fig_size, fig_size), facecolor=(0.0, 0.0, 0.0, 0.0))
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1))
    draw_logo(ax, logo, pal, bbox=avatar_axes(ax, logo))
    return fig


def avatar_figure(p: Params | None = None) -> Figure:
    """模拟社交主页圆形头像裁切效果（覆盖 pacific / sunset / mono 三套配色）。"""
    p = Params() if p is None else p
    lg = build_logo(p)
    pal_keys = tuple(PALETTES)

    fig = Figure(figsize=(3.1 * len(pal_keys), 3.3), facecolor="#F3F4F6")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(pal_keys), squeeze=False)[0]
    for ax, pal_key in zip(axes, pal_keys):
        draw_logo(ax, lg, pal_key, bbox=avatar_axes(ax, lg))
        ax.add_patch(PathPatch(avatar_geometry(lg)[1], facecolor="none", edgecolor="#D1D5DB", lw=1.2, zorder=50))
        ax.set_title(f"{pal_key} · Avatar", fontsize=9.5)
    fig.tight_layout()
    return fig


def export_all(outdir: str | Path = "out", p: Params | None = None) -> dict[str, Path]:
    """导出 pacific / sunset / mono 三套配色的纯矢量 SVG 与 512px PNG，以及 1024px 圆形头像、对比图、拆解图、头像拼图与小尺寸测试图。"""
    p = Params() if p is None else p
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    lg = build_logo(p)
    validate_logo(lg)

    for pal_key in PALETTES:
        fig = render(lg, pal_key, fig_size=4.0)
        for ext in ("png", "svg"):
            path = outdir / f"logo_{pal_key}.{ext}"
            fig.savefig(
                path,
                dpi=128,
                facecolor=fig.get_facecolor(),
                metadata={"Date": None} if ext == "svg" else None,
            )
            written[path.name] = path

    for pal_key in PALETTES:
        fig = render_avatar(lg, pal_key)
        for ext in ("png", "svg"):
            path = outdir / f"avatar_{pal_key}.{ext}"
            fig.savefig(
                path,
                dpi=128,
                facecolor=fig.get_facecolor(),
                metadata={"Date": None} if ext == "svg" else None,
            )
            written[path.name] = path

    for name, fig in (
        ("compare.png", compare_figure(p)),
        ("breakdown.png", breakdown_figure(p, DEFAULT_PALETTE)),
        ("small_scale.png", small_scale_figure(p)),
        ("avatars.png", avatar_figure(p)),
    ):
        path = outdir / name
        fig.savefig(path, dpi=120, facecolor="#FFFFFF")
        written[name] = path

    return written


if __name__ == "__main__":
    for path in export_all().values():
        print(path)
