"""海獭（Enhydra lutris）× 中音谱号（Alto Clef）个人 Logo 生成器。

包含三套融合构图与视觉风格各异的纯矢量方案：
- A 极简同构（minimal）：现代极简矢量 × 形态同构正负形。左侧双竖柱如海藻与谱柱，右侧中音谱号双卷叶直接化作仰浮卷曲的海獭（上卷端为海獭圆头与奶油色吻部，中腰第三线尖凹处前爪轻拢，下卷端收为厚尾与蹼足）。
- B 温暖怀抱（embrace）：温暖插画风 × 仰泳怀抱式。发挥海獭仰浮海面抱物的天性，圆脸小耳、ω 形胡须垫与毛绒胸腹仰卧碧波之上，双手怀抱一柄温润的中音谱号，底部露出标志性的扇形后蹼与短厚尾。
- C 水墨印章（ink_seal）：东方水墨版画笔意 × 圆形徽章印章式。一笔圆相（Ensō）飞白外框内，左侧行草笔意中音谱号（悬针朱砂细柱、飞白重腹）与右侧水墨海獭、底部写意海浪呈太极回环呼应。

所有图形均为独立手绘的闭合三次 Bézier 复合路径（外轮廓逆时针、镂空/飞白顺时针，按 nonzero 规则填充），无字体依赖、SVG 无栅格图嵌入。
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
CLEF_WEIGHT_MIN, CLEF_WEIGHT_MAX = 0.04, 0.095


# ---------------------------------------------------------------- 参数与配色


@dataclass(frozen=True)
class Params:
    """Logo 几何与笔意控制参数。"""

    size: float = 4.0  # 基准画幅尺度（对应谱号高度或徽章直径基准，> 0）
    clef_weight: float = 0.24  # 中音谱号基础笔画粗细，范围 [0.04·size, 0.095·size]
    otter_plumpness: float = 0.5  # 海獭丰满圆润度 [0, 1]：越大脸颊与躯干越蓬松圆润
    wave_detail: float = 0.5  # 海浪水纹与外框肌理丰富度 [0, 1]
    dryness: float = 0.4  # 水墨飞白强度 [0, 1]，0 = 无飞白
    bleed: float = 0.35  # 墨晕与水色柔晕强度 [0, 1]，0 = 无晕染
    seed: int = 7  # 局部随机种子 [0, 2^32 - 1]，用于飞白、墨晕与手绘微扰

    def __post_init__(self) -> None:
        float_fields = ("size", "clef_weight", "otter_plumpness", "wave_detail", "dryness", "bleed")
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
        for name in ("otter_plumpness", "wave_detail", "dryness", "bleed"):
            val = getattr(self, name)
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} 必须在 [0, 1] 内")

    @property
    def half(self) -> float:
        return self.size / 2.0


class Palette(NamedTuple):
    """海獭×海洋语义配色板；is_mono=True 时严格只用 fg/bg 双色，自动处理叠层反白对比。"""

    name: str
    bg: str  # 背景色
    fur: str  # 海獭深褐毛色 / 主墨色
    cream: str  # 海獭浅奶油色脸颊与胸毛（单色下自动映射为 bg 形成负空间）
    ocean: str  # 海洋深青蓝 / 谱柱色
    clef: str  # 独立谱号主色（怀抱款胸前谱号 / 重点色）
    accent: str  # 朱砂印泥 / 琥珀金点缀色
    detail: str  # 鼻头、眼眸与深色细节
    chest: str  # 怀抱款胸腹暖浅棕底衬
    is_mono: bool = False

    def resolve(self, role: str) -> str:
        if self.is_mono:
            light_roles = {"bg", "bg_cut", "cream", "clef_on_fur", "clef_bar_on_fur", "eye_spark", "wave_foam"}
            return self.bg if role in light_roles else self.fur
        mapping = {
            "bg": self.bg,
            "bg_cut": self.bg,
            "fur": self.fur,
            "fur_on_light": self.fur,
            "cream": self.cream,
            "chest": self.chest,
            "ocean": self.ocean,
            "wave_foam": self.bg,
            "clef": self.ocean,
            "clef_on_fur": self.clef,
            "clef_bar_on_fur": self.cream,
            "accent": self.accent,
            "detail": self.detail,
            "eye_spark": "#FFFFFF",
        }
        return mapping[role]


PALETTES: dict[str, Palette] = {
    "kelp": Palette(
        name="巨藻海湾（深褐·奶油·海青·琥珀）",
        bg="#FBF7EF",
        fur="#3D261C",
        cream="#F5E6CC",
        ocean="#145963",
        clef="#E0942E",
        accent="#D46A2E",
        detail="#1C120E",
        chest="#664332",
    ),
    "pacific": Palette(
        name="北太平洋（浓棕·银霜·深海蓝·冰青）",
        bg="#F5F8FB",
        fur="#2E211D",
        cream="#EFE8DE",
        ocean="#1B3F63",
        clef="#E5A93B",
        accent="#2D82A8",
        detail="#161110",
        chest="#523B33",
    ),
    "sunset": Palette(
        name="暖潮落日（可可·奶白·珊瑚红·潮青）",
        bg="#FCF4E7",
        fur="#4B2D1F",
        cream="#FFF0D4",
        ocean="#1E6663",
        clef="#F2B138",
        accent="#C84B36",
        detail="#21130D",
        chest="#754934",
    ),
    "sumi": Palette(
        name="松烟宣纸（焦墨·宣白·朱砂·花青）",
        bg="#F6F1E6",
        fur="#1B1917",
        cream="#F2EAD9",
        ocean="#2B4257",
        clef="#D59B38",
        accent="#B8332A",
        detail="#12100E",
        chest="#474039",
    ),
}

MONO = Palette(
    name="单色白底",
    bg="#FFFFFF",
    fur="#121212",
    cream="#FFFFFF",
    ocean="#121212",
    clef="#FFFFFF",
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
    clef="#141619",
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


# ---------------------------------------------------------------- 三次 Bézier 几何核心


def _dir(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    return np.array([math.cos(rad), math.sin(rad)])


def K(x: float, y: float, a_in: float, a_out: float | None = None, k_in: float = 0.36, k_out: float | None = None):
    """锚点：(x, y, 入切向角, 出切向角, 入柄长比, 出柄长比)。角度沿轮廓前进方向以度计。"""
    return (
        float(x),
        float(y),
        float(a_in),
        float(a_in if a_out is None else a_out),
        float(k_in),
        float(k_in if k_out is None else k_out),
    )


def chain(anchors) -> np.ndarray:
    """锚点序列 → 三次 Bézier 控制点链 (3n + 1, 2)。"""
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
    """对 Bézier 控制点施加缩放、旋转与平移。"""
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
    """关于 y = 0 镜像并倒序，保持逆时针环绕方向。"""
    return c[::-1] * np.array([1.0, -1.0])


def mirror_x_rev(c: np.ndarray) -> np.ndarray:
    """关于 x = 0 镜像并倒序，保持逆时针环绕方向。"""
    return c[::-1] * np.array([-1.0, 1.0])


def catmull_closed(pts: np.ndarray) -> np.ndarray:
    """闭合 Catmull-Rom 样条 → 闭合三次 Bézier 控制点链。"""
    p = np.asarray(pts, dtype=float)
    pm, pn, pnn = np.roll(p, 1, axis=0), np.roll(p, -1, axis=0), np.roll(p, -2, axis=0)
    c1 = p + (pn - pm) / 6.0
    c2 = pn - (pnn - p) / 6.0
    out = np.empty((3 * len(p) + 1, 2), dtype=float)
    out[0] = p[0]
    out[1::3], out[2::3], out[3::3] = c1, c2, pn
    return out


def ensure_ccw(c: np.ndarray) -> np.ndarray:
    return c if signed_area(c) > 0 else c[::-1].copy()


def ensure_cw(c: np.ndarray) -> np.ndarray:
    return c if signed_area(c) < 0 else c[::-1].copy()


def ellipse(cx: float, cy: float, rx: float, ry: float, deg: float = 0.0) -> np.ndarray:
    """精确四段三次 Bézier 逆时针椭圆。"""
    kap = 0.5522847498307936
    unit = np.array([
        [1, 0], [1, kap], [kap, 1], [0, 1],
        [-kap, 1], [-1, kap], [-1, 0],
        [-1, -kap], [-kap, -1], [0, -1],
        [kap, -1], [1, -kap], [1, 0],
    ], dtype=float)
    return ensure_ccw(transform(unit, scale=(rx, ry), deg=deg, shift=(cx, cy)))


def rounded_rect(x0: float, y0: float, x1: float, y1: float, r: float) -> np.ndarray:
    """逆时针圆角矩形。"""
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
    """沿中心骨架曲线与半宽序列构造闭合逆时针笔触轮廓（两端圆润或尖收）。"""
    pts = np.asarray(backbone, dtype=float)
    hw = np.maximum(np.asarray(half_widths, dtype=float), 1e-4)
    tang = np.zeros_like(pts)
    tang[1:-1] = pts[2:] - pts[:-2]
    tang[0] = pts[1] - pts[0]
    tang[-1] = pts[-1] - pts[-2]
    norms = np.linalg.norm(tang, axis=1, keepdims=True)
    tang = tang / np.maximum(norms, 1e-9)
    nrm = np.column_stack([-tang[:, 1], tang[:, 0]])

    right = pts - hw[:, None] * nrm
    left = pts + hw[:, None] * nrm

    cap_e = []
    if blunt_end or hw[-1] > 0.008:
        for ang in (-45, 0, 45):
            rad = math.radians(ang)
            cap_e.append(pts[-1] + hw[-1] * (math.cos(rad) * tang[-1] + math.sin(rad) * nrm[-1]))
    else:
        cap_e.append(pts[-1] + hw[-1] * tang[-1])

    cap_s = []
    if blunt_start or hw[0] > 0.008:
        for ang in (135, 180, 225):
            rad = math.radians(ang)
            cap_s.append(pts[0] + hw[0] * (math.cos(rad) * tang[0] + math.sin(rad) * nrm[0]))
    else:
        cap_s.append(pts[0] - hw[0] * tang[0])

    ring = np.vstack([right, cap_e, left[::-1], cap_s])
    return ensure_ccw(catmull_closed(ring))


def flatten(c: np.ndarray, n: int = 24) -> np.ndarray:
    """将闭合三次 Bézier 链细分为折线顶点（不重复末尾闭合点）。"""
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


def winding(points, contours) -> np.ndarray:
    """计算点集对一组闭合三次 Bézier 轮廓的 nonzero 环绕数之和（逆时针为 +1）。"""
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


# ---------------------------------------------------------------- 飞白与墨晕工具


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


def _dry_streaks(rng, outer: np.ndarray, rays_fn, n: int, length: float, width: float, lanes=(0.25, 0.85)) -> list[np.ndarray]:
    """在单层逆时针外轮廓内部生成顺时针飞白丝子路径。"""
    if n <= 0:
        return []
    poly = flatten(outer, 28)
    lo, hi = lanes
    step = (hi - lo) / n
    holes = []
    for i in range(n):
        wf = min(width * rng.uniform(0.55, 1.0), 0.58 * step)
        f0 = lo + (i + 0.5) * step + rng.uniform(-0.14, 0.14) * max(0.0, step - wf)
        u1 = rng.uniform(0.80, 0.98)
        u0 = max(0.04, u1 - length * rng.uniform(0.5, 1.0))
        us = np.linspace(u0, u1, 18)
        left, right = [], []
        for k, u in enumerate(us):
            o, d = rays_fn(float(u))
            band = _ray_band(poly, o, d)
            if band is None or band[1] - band[0] <= 1e-4:
                break
            sk = k / (len(us) - 1)
            hw = 0.5 * wf * (math.sin(math.pi * sk) ** 0.75)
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


def _wobble_blob(rng, cx: float, cy: float, rx: float, ry: float, wobble: float = 0.05, n: int = 14) -> np.ndarray:
    th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    ph1, ph2 = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
    k = 1.0 + wobble * (np.sin(2 * th + ph1) + 0.6 * np.sin(3 * th + ph2))
    pts = np.column_stack([cx + rx * k * np.cos(th), cy + ry * k * np.sin(th)])
    return ensure_ccw(catmull_closed(pts))


# ---------------------------------------------------------------- 数据模型与结构校验


class Layer(NamedTuple):
    """单个矢量绘制层：语义颜色角色 + 逆时针外轮廓 + 顺时针镂空子路径 + 可选透明度与裁切。"""

    role: str
    outers: tuple[np.ndarray, ...]
    holes: tuple[np.ndarray, ...] = ()
    alpha: float = 1.0
    clip: np.ndarray | None = None
    tag: str = ""  # 组件标签："clef" | "otter_body" | "otter_face" | "otter_paw" | "wave" | "frame" | "bleed"


class Logo(NamedTuple):
    """完整海獭 × 中音谱号 Logo 结构。"""

    variant: str
    name: str
    layers: tuple[Layer, ...]
    c_notch: tuple[float, float]  # 中音谱号中腰向左尖凹顶点（指示中央 C）
    clef_counters: tuple[tuple[float, float], tuple[float, float]]  # 谱号上下卷叶内部留白探测点
    otter_nose: tuple[float, float]  # 海獭鼻头中心点
    size: float = 4.0

    @property
    def solid_outers(self) -> tuple[np.ndarray, ...]:
        return tuple(c for lyr in self.layers if lyr.alpha == 1.0 and lyr.role != "bg_cut" for c in lyr.outers)


def _clef_body_contours(logo: Logo) -> list[np.ndarray]:
    return [c for lyr in logo.layers if lyr.tag == "clef_body" for c in lyr.outers]


def validate_logo(logo: Logo, tol: float = 1e-5) -> None:
    """校验海獭×中音谱号几何合法性：闭合三次 Bézier、环绕方向、谱号中央 C 尖凹与留白、海獭组件完整性。"""
    if not logo.layers:
        raise ValueError("Logo 没有任何图层")

    tags = {lyr.tag for lyr in logo.layers}
    if not ({"clef_bars", "clef_body"} <= tags):
        raise ValueError(f"缺少中音谱号核心组件（当前标签：{tags}）")
    if not ({"otter_body", "otter_face"} & tags):
        raise ValueError(f"缺少海獭核心组件（当前标签：{tags}）")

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

    # 校验中音谱号主体：尖凹左侧为实心墨、右侧为留白；上下卷叶留白分居尖凹上下且右/上/下被卷叶包围
    c_bodies = _clef_body_contours(logo)
    c_holes = [h for lyr in logo.layers if lyr.tag == "clef_body" for h in lyr.holes]
    nx, ny = logo.c_notch
    d = 0.015 * logo.size
    if winding([(nx - d, ny)], c_bodies)[0] != 1 or winding([(nx + d, ny)], c_bodies)[0] != 0:
        raise ValueError("中音谱号中腰尖凹方向错误：左侧应为实心中腰、右侧应为向内切入的留白")

    x0, y0, x1, y1 = bbox_of(c_bodies)
    span = max(x1 - x0, y1 - y0)
    (cu_x, cu_y), (cl_x, cl_y) = logo.clef_counters
    if not (cu_y > ny and cl_y < ny):
        raise ValueError("中音谱号上下卷叶留白探测点应分居中央 C 尖凹上下")
    for cx, cy in logo.clef_counters:
        if winding([(cx, cy)], [*c_bodies, *c_holes])[0] != 0:
            raise ValueError("中音谱号卷叶内部没有留白")
        for dx, dy in ((1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
            ray = np.array([(cx + dx * t, cy + dy * t) for t in np.linspace(0.0, span, 240)])
            if not (winding(ray, c_bodies) > 0).any():
                raise ValueError("中音谱号卷叶留白未被外腹与上下回转包住")

    # 校验海獭鼻子位于海獭头部/脸部范围内
    otter_contours = [c for lyr in logo.layers if lyr.tag in ("otter_body", "otter_face") for c in lyr.outers]
    if not (winding([logo.otter_nose], otter_contours) >= 1).any():
        raise ValueError("海獭鼻头不在海獭头部轮廓之内")


# ---------------------------------------------------------------- 经典中音谱号构型器（供 B、C 复用）


def _classic_alto_clef(
    cx: float,
    cy: float,
    height: float,
    weight_ratio: float = 0.062,
    asymmetric: bool = False,
    rng: np.random.Generator | None = None,
) -> dict:
    """在以 (cx, cy) 为中心（中央 C 尖凹在 y = cy）、总高 height 的局部框内生成中音谱号部件。"""
    H = height / 2.0
    W = 0.69 * height
    x_origin = cx - 0.5 * W
    w = weight_ratio * height
    gap = 0.062 * height
    thin_w = 0.42 * w
    xw_rel = 2.0 * w + gap + thin_w + 0.30 * gap
    L = W - xw_rel
    hl = 0.30 * w

    X = lambda s: x_origin + xw_rel + s * L  # noqa: E731
    Y = lambda t: cy + t * H  # noqa: E731

    if not asymmetric:
        thick = rounded_rect(x_origin, cy - H, x_origin + 2.0 * w, cy + H, 0.22 * w)
        x_thin = x_origin + 2.0 * w + gap
        thin = rounded_rect(x_thin, cy - H, x_thin + thin_w, cy + H, 0.45 * thin_w)

        belly = min(2.55 * w, 0.36 * L)
        rb = min(1.06 * w, 0.145 * L)
        xb = X(0.135) + rb
        yb = Y(0.735)
        xi = x_origin + W - belly
        y_cbot = Y(0.108) + 1.1 * hl
        tb = 0.68 * w
        c = 0.39
        xw = x_origin + xw_rel

        upper_anchors = [
            K(X(0.29), cy, 62, 62, 0.30, 0.42),
            K(X(0.42), Y(0.115), 10, 10, 0.40, 0.40),
            K(X(0.62), Y(0.102), 0, 0, 0.36, 0.34),
            K(x_origin + W, Y(0.56), 90, 90, 0.46, 0.42),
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
        up_c = chain(upper_anchors)
        lo_c = transform(mirror_y_rev(transform(up_c, shift=(0.0, -cy))), shift=(0.0, cy))
        body = ensure_ccw(join(up_c, line((xw, cy + tb), (xw, cy - tb)), lo_c))
        cu = ((xb + rb + xi) / 2.0, (y_cbot + cy + H - hl) / 2.0)
        cl = (cu[0], 2.0 * cy - cu[1])
        return {
            "thick": thick,
            "thin": thin,
            "body": body,
            "notch": (X(0.29), cy),
            "counters": (cu, cl),
            "bellies": (((xb + rb + xi) / 2.0, Y(0.52)), ((xb + rb + xi) / 2.0, Y(-0.52))),
            "balls": ((xb, yb, rb), (xb, 2.0 * cy - yb, rb)),
        }

    # 行草书法笔意版（供 C 水墨印章使用）
    j = np.zeros(10) if rng is None else np.clip(rng.normal(0.0, 0.006 * height, 10), -0.012 * height, 0.012 * height)
    thick = closed([
        K(x_origin + 0.95 * w, cy - 0.99 * H, 0, 0, 0.40, 0.40),
        K(x_origin + 2.02 * w, cy - 0.88 * H, 72, 88, 0.42, 0.32),
        K(x_origin + 1.88 * w, cy, 92, 92, 0.40, 0.40),
        K(x_origin + 1.98 * w, cy + 0.86 * H, 95, 95, 0.32, 0.40),
        K(x_origin + 1.70 * w, cy + 0.98 * H, 160, 168, 0.40, 0.40),
        K(x_origin - 0.08 * w, cy + 1.03 * H, 175, 255, 0.45, 0.35),  # 斜切起笔锋
        K(x_origin + 0.06 * w, cy + 0.78 * H, 272, 272, 0.40, 0.40),
        K(x_origin + 0.12 * w, cy, 270, 270, 0.40, 0.40),
        K(x_origin + 0.02 * w, cy - 0.88 * H, 262, 300, 0.32, 0.45),
    ])
    xt = x_origin + 2.0 * w + gap
    thin = closed([
        K(xt + 0.44 * thin_w, cy - 1.04 * H, 284, 80, 0.30, 0.30),  # 悬针出锋
        K(xt + 0.96 * thin_w, cy - 0.18 * H, 92, 92, 0.40, 0.40),
        K(xt + 0.95 * thin_w, cy + 0.86 * H, 90, 90, 0.40, 0.30),
        K(xt + 0.50 * thin_w, cy + 1.00 * H, 172, 180, 0.30, 0.30),
        K(xt + 0.04 * thin_w, cy + 0.88 * H, 262, 270, 0.45, 0.40),
        K(xt + 0.08 * thin_w, cy - 0.18 * H, 270, 270, 0.40, 0.40),
        K(xt + 0.26 * thin_w, cy - 0.84 * H, 284, 284, 0.15, 0.30),
    ])

    belly = min(2.75 * w, 0.38 * L)
    rb = min(1.15 * w, 0.16 * L)
    xb, yb = X(0.11) + rb, Y(0.72)
    xi = x_origin + W - belly
    y_cbot = Y(0.115) + 1.05 * hl + max(0.0, float(j[0]))
    nx = X(0.32)
    xw = x_origin + xw_rel
    c = 0.39

    upper = [
        K(nx, cy, 68, 68, 0.30, 0.44),
        K(X(0.46) + j[1], Y(0.13) + j[0], 8, 8, 0.40, 0.40),
        K(X(0.68), Y(0.12), 5, 5, 0.36, 0.36),
        K(x_origin + W, Y(0.58) + j[2], 90, 90, 0.42, 0.38),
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
    W_lo = W - 0.05 * L
    xi_lo = x_origin + W_lo - 0.92 * belly
    y_cbot_lo = 0.115 * H + 1.1 * hl + max(0.0, float(j[5]))
    lower_pos = [
        K(nx, 0.0, 54, 54, 0.30, 0.44),
        K(X(0.45), 0.11 * H + j[5], 2, 2, 0.40, 0.40),
        K(X(0.74), 0.15 * H, 20, 20, 0.36, 0.40),
        K(x_origin + W_lo, 0.52 * H + j[6], 90, 90, 0.42, 0.40),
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
    upper_end_rel = (*upper[-1][:2], *upper[-1][2:])
    upper_end_rel = (upper_end_rel[0], upper_end_rel[1] - cy, *upper_end_rel[2:])
    left_bridge = chain([upper_end_rel, tip, lo_end_mir])
    body_rel = join(up_rel, left_bridge, mirror_y_rev(lo_rel))
    body_rel[:, 0] += 0.035 * body_rel[:, 1]  # 微右倾笔势（y=cy 处不动）
    body = ensure_ccw(transform(body_rel, shift=(0.0, cy)))

    cu = ((xb + rb + xi) / 2.0 + 0.018 * H, (y_cbot + cy + H - hl) / 2.0)
    cl = ((xl + b_r + xi_lo) / 2.0 - 0.018 * H, cy - (y_cbot_lo + 0.98 * H - hl) / 2.0)
    return {
        "thick": ensure_ccw(thick),
        "thin": ensure_ccw(thin),
        "body": body,
        "notch": (nx, cy),
        "counters": (cu, cl),
        "bellies": (((xb + rb + xi) / 2.0, cy + 0.52 * H), ((xl + b_r + xi_lo) / 2.0, cy - 0.48 * H)),
        "balls": ((xb + 0.035 * (yb - cy), yb, rb), (xl - 0.035 * yl_rel, cy - yl_rel, b_r)),
    }


# ---------------------------------------------------------------- 方案 A：极简同构（Minimalist Isomorphic Morph）


def variant_a(p: Params) -> Logo:
    """A 极简同构：左双竖柱 + 右侧海獭卷曲身躯直接构成中音谱号双卷叶与第三线尖凹。"""
    rng = np.random.default_rng([p.seed, 0xA1])
    H = p.half
    S = p.size
    w = p.clef_weight
    plump = p.otter_plumpness
    W = (0.73 + 0.04 * plump) * S
    x0 = -0.5 * W

    # 左侧粗细竖柱（对称利落的圆角立柱；wave_detail > 0 时粗柱腰线带极轻微的海藻流线收放）
    w_thick = 1.95 * w
    gap = 0.25 * w + 0.036 * S
    w_thin = 0.44 * w
    pinch = 0.04 * p.wave_detail * w_thick
    r_bar = 0.24 * w_thick
    bar_thick = ensure_ccw(closed([
        K(x0 + r_bar, -H, 0, 0, 0.34, 0.34),
        K(x0 + w_thick - r_bar, -H, 0, 0, 0.34, 0.39),
        K(x0 + w_thick, -H + r_bar, 90, 90, 0.39, 0.35),
        K(x0 + w_thick - pinch, 0.0, 90, 90, 0.35, 0.35),
        K(x0 + w_thick, H - r_bar, 90, 90, 0.35, 0.39),
        K(x0 + w_thick - r_bar, H, 180, 180, 0.39, 0.34),
        K(x0 + r_bar, H, 180, 180, 0.34, 0.39),
        K(x0, H - r_bar, 270, 270, 0.39, 0.35),
        K(x0 + pinch, 0.0, 270, 270, 0.35, 0.35),
        K(x0, -H + r_bar, 270, 270, 0.35, 0.39),
    ]))
    xt = x0 + w_thick + gap
    bar_thin = rounded_rect(xt, -H, xt + w_thin, H, 0.48 * w_thin)

    # 右侧海獭同构双卷叶主体（流畅无折痕的逆时针闭合轮廓）
    xw = xt + w_thin + 0.36 * gap
    x_max = x0 + W
    L = x_max - xw
    X = lambda s: xw + s * L  # noqa: E731
    Y = lambda t: t * H  # noqa: E731

    belly = min((2.50 + 0.45 * plump) * w, 0.38 * L)
    hl = max(0.28 * w, 0.024 * S)
    xi = x_max - belly

    # 上卷圆团终端 = 饱满圆润的海獭头部（微朝左下方凝视中央 C，无任何颈部折角）
    rh = min((1.48 + 0.16 * plump) * w, 0.245 * L)
    xh = X(0.255)
    yh = Y(0.645)
    nx = X(0.30)

    # 下卷圆团终端 = 舒展圆润的海獭扇形后蹼与厚尾
    rf = min((1.30 + 0.14 * plump) * w, 0.215 * L)
    xf = X(0.245)
    yf = Y(-0.680)
    c_arc = 0.39

    body_anchors = [
        # 中央 C 向左尖凹顶点 (nx, 0) → 下卷厚外腹（圆臀）→ 底部厚尾外弧 → 扇形后蹼圆端
        K(nx, 0.0, -58, -58, 0.32, 0.40),
        K(X(0.55), Y(-0.108), -4, -4, 0.38, 0.38),
        K(x_max - 0.015 * L, Y(-0.54), 270, 270, 0.44, 0.44),
        K(X(0.54), -H, 180, 180, 0.44, 0.40),
        K(X(0.18), Y(-0.91), 152, 152, 0.36, 0.38),
        # 后蹼外缘至扇形蹼端（单调曲率过渡，零折角零凹痕）
        K(xf - rf, yf - 0.04 * rf, 90, 90, 0.38, c_arc),
        K(xf - 0.02 * rf, yf + 0.98 * rf, 0, 0, c_arc, c_arc),
        K(xf + 0.94 * rf, yf + 0.04 * rf, -86, -86, c_arc, 0.36),
        K(xf + 0.86 * rf, yf - 0.46 * rf, -42, -32, 0.34, 0.34),  # 蹼踝丝滑接下回转内缘
        K(X(0.55), -H + 1.12 * hl, 0, 0, 0.38, 0.42),
        K(xi + 0.015 * L, Y(-0.54), 90, 90, 0.42, 0.42),
        K(X(0.49), Y(-0.115) - 1.05 * hl, 180, 180, 0.34, 0.40),
        K(X(0.225), Y(-0.33), 252, 100, 0.48, 0.32),  # 下尖叶
        K(xw, Y(-0.082), 168, 90, 0.38, 0.32),
        K(xw, Y(0.082), 90, 12, 0.32, 0.38),
        K(X(0.225), Y(0.33), 80, -72, 0.32, 0.48),  # 上尖叶
        K(X(0.49), Y(0.115) + 1.05 * hl, 0, 0, 0.40, 0.34),
        K(xi, Y(0.56), 90, 90, 0.42, 0.42),
        K(X(0.55), H - 1.08 * hl, 180, 180, 0.42, 0.36),  # 颈部内弧丝滑接圆头右侧
        # 海獭圆润头部终端（顺畅圆弧包络，与顶部谱拱一气呵成）
        K(xh + 0.88 * rh, yh + 0.46 * rh, 218, 232, 0.34, 0.34),
        K(xh + 0.96 * rh, yh - 0.04 * rh, 268, 268, 0.36, c_arc),
        K(xh - 0.02 * rh, yh - 0.96 * rh, 178, 178, c_arc, c_arc),
        K(xh - 0.96 * rh, yh + 0.02 * rh, 86, 86, c_arc, 0.38),
        K(X(0.19), Y(0.92), 32, 32, 0.38, 0.36),
        K(X(0.55), H, 0, 0, 0.40, 0.44),  # 拱背最高处 = 上拱顶
        K(x_max, Y(0.56), 270, 270, 0.44, 0.44),
        K(X(0.55), Y(0.108), 184, 184, 0.38, 0.38),
    ]
    body = ensure_ccw(closed(body_anchors))

    # 海獭两侧对称低位小圆耳（严格沿头部倾斜局部坐标定位！）
    head_tilt = -24.0

    def _to_head(lx: float, ly: float) -> tuple[float, float]:
        pt = transform(np.array([[lx, ly]]), deg=head_tilt, shift=(xh - 0.02 * rh, yh - 0.06 * rh))[0]
        return float(pt[0]), float(pt[1])

    ear_l = ellipse(*_to_head(-0.92 * rh, 0.24 * rh), 0.23 * rh, 0.18 * rh, deg=head_tilt + 16)
    ear_r = ellipse(*_to_head(0.92 * rh, 0.24 * rh), 0.23 * rh, 0.18 * rh, deg=head_tilt - 16)
    ear_dot_l = ellipse(*_to_head(-0.90 * rh, 0.24 * rh), 0.10 * rh, 0.08 * rh, deg=head_tilt + 16)
    ear_dot_r = ellipse(*_to_head(0.90 * rh, 0.24 * rh), 0.10 * rh, 0.08 * rh, deg=head_tilt - 16)

    # 海獭标志性桃心花生形奶油色脸颊面罩（旋转 -24° 朝向中央 C，双颊丰满、额心微凹）
    face_local_r = chain([
        K(0.0, -0.68 * rh, 0, 0, 0.38, 0.38),
        K(0.76 * rh, -0.18 * rh, 78, 88, 0.38, 0.38),
        K(0.68 * rh, 0.44 * rh, 118, 135, 0.36, 0.36),
        K(0.28 * rh, 0.62 * rh, 168, 188, 0.36, 0.36),
        K(0.0, 0.52 * rh, 180, 180, 0.34, 0.34),
    ])
    face_local = ensure_ccw(join(face_local_r, mirror_x_rev(face_local_r)))
    face_mask = transform(face_local, deg=head_tilt, shift=(xh - 0.02 * rh, yh - 0.06 * rh))

    # 双圆眼 + 菱圆黑鼻 + ω 形微笑吻缝（一望即知是海獭正脸！）
    eye_1 = ellipse(*_to_head(-0.28 * rh, 0.18 * rh), 0.105 * rh, 0.115 * rh)
    eye_2 = ellipse(*_to_head(0.28 * rh, 0.18 * rh), 0.105 * rh, 0.115 * rh)
    nx_ot, ny_ot = _to_head(0.0, -0.04 * rh)
    nose_local = ensure_ccw(closed([
        K(0.0, -0.17 * rh, 34, 34, 0.34, 0.34),
        K(0.20 * rh, 0.05 * rh, 108, 108, 0.34, 0.34),
        K(0.0, 0.14 * rh, 180, 180, 0.38, 0.38),
        K(-0.20 * rh, 0.05 * rh, 252, 252, 0.34, 0.34),
    ]))
    nose = transform(nose_local, deg=head_tilt, shift=(nx_ot, ny_ot))

    mouth_local_r = brush_stroke(
        np.array([[0.0, -0.14 * rh], [0.15 * rh, -0.29 * rh], [0.32 * rh, -0.22 * rh]]),
        np.array([0.042 * rh, 0.046 * rh, 0.032 * rh]),
    )
    mouth_r_h = transform(mouth_local_r, deg=head_tilt, shift=(nx_ot, ny_ot))
    mouth_l_h = transform(mirror_x_rev(mouth_local_r), deg=head_tilt, shift=(nx_ot, ny_ot))

    # 下卷扇形后蹼内部两道利落的负空间蹼纹（不破坏外缘，强化海獭带蹼后足识别度）
    web_1 = brush_stroke(
        np.array([[xf - 0.32 * rf, yf + 0.56 * rf], [xf - 0.12 * rf, yf + 0.06 * rf]]),
        np.array([0.075 * rf, 0.032 * rf]),
    )
    web_2 = brush_stroke(
        np.array([[xf + 0.26 * rf, yf + 0.52 * rf], [xf + 0.14 * rf, yf + 0.02 * rf]]),
        np.array([0.075 * rf, 0.032 * rf]),
    )

    # 中腰内部温润的圆贝珠点缀（完全包裹在实心中腰内部，代表海獭胸前珍藏的贝壳，且指明中央 C 高度）
    clam_pearl = ellipse(X(0.145), 0.0, 0.024 * S, 0.024 * S)

    holes = []
    if p.dryness > 0.65:
        d_eff = (p.dryness - 0.65) / 0.35
        cu_center = ((xh + rh + xi) / 2.0, Y(0.52))
        holes = _dry_streaks(
            rng,
            body,
            lambda u: (cu_center, (math.cos(math.radians(-35 + 95 * u)), math.sin(math.radians(-35 + 95 * u)))),
            n=2,
            length=0.28 + 0.2 * d_eff,
            width=0.03,
            lanes=(0.55, 0.85),
        )

    bleed_layers = []
    if p.bleed > 0.5:
        b_eff = (p.bleed - 0.5) * 2.0
        clip_c = ellipse(xh, yh, 1.45 * rh, 1.45 * rh)
        blob = _wobble_blob(rng, xh, yh, rh * (1.06 + 0.10 * b_eff), rh * (1.06 + 0.10 * b_eff), wobble=0.03)
        bleed_layers.append(Layer("fur", (blob,), (), alpha=0.07 * b_eff, clip=clip_c, tag="bleed"))

    cu_probe = ((xh + rh + xi) / 2.0, (Y(0.115) + 1.05 * hl + H - 1.08 * hl) / 2.0)
    cl_probe = ((xf + rf + xi) / 2.0, (-H + 1.12 * hl + Y(-0.115) - 1.05 * hl) / 2.0)

    layers = (
        *bleed_layers,
        Layer("ocean", (bar_thick,), (), tag="clef_bars"),
        Layer("accent", (bar_thin,), (), tag="clef_bars"),
        Layer("fur", (ear_l, ear_r), (), tag="otter_body"),
        Layer("fur", (body,), tuple(holes), tag="clef_body"),
        Layer("cream", (ear_dot_l, ear_dot_r, face_mask, web_1, web_2, clam_pearl), (), tag="otter_face"),
        Layer("detail", (nose, eye_1, eye_2, mouth_r_h, mouth_l_h), (), tag="otter_body"),
    )
    return Logo("a", "A minimal morph", layers, (nx, 0.0), (cu_probe, cl_probe), (nx_ot, ny_ot), p.size)


# ---------------------------------------------------------------- 方案 B：温暖怀抱（Warm Illustrative Embrace）


def variant_b(p: Params) -> Logo:
    """B 温暖插画·仰泳怀抱：仰浮海面的海獭圆脸胡须、扇形后蹼，双手在胸前怀抱中音谱号。"""
    rng = np.random.default_rng([p.seed, 0xB2])
    S = p.size
    plump = p.otter_plumpness

    # 1. 海面柔波衬垫与涟漪弧（无任何矩形/三角破洞；单色下只保留利落水纹弧线）
    wave_layers = []
    if p.bleed > 0:
        ocean_clip = ellipse(0.0, -0.04 * S, 0.54 * S, 0.54 * S)
        ocean_halo = _wobble_blob(rng, 0.0, -0.04 * S, 0.48 * S, 0.49 * S, wobble=0.035)
        wave_layers.append(Layer("ocean", (ocean_halo,), (), alpha=0.11 * p.bleed + 0.05, clip=ocean_clip, tag="bleed"))

    if p.wave_detail > 0.05:
        wk = p.wave_detail
        ripples = []
        for side in (-1.0, 1.0):
            ang = np.linspace(-0.48, 0.40, 18)
            rx_w, ry_w = (0.365 + 0.030 * plump) * S, 0.41 * S
            pts1 = np.column_stack([side * rx_w * np.cos(ang), -0.04 * S + ry_w * np.sin(ang)])
            hw1 = (0.007 + 0.009 * wk) * S * np.sin(np.linspace(0.08, math.pi - 0.08, len(ang)))
            ripples.append(brush_stroke(pts1, hw1))
            if wk > 0.45:
                ang2 = np.linspace(-0.30, 0.24, 14)
                pts2 = np.column_stack([side * (rx_w + 0.062 * S) * np.cos(ang2), -0.06 * S + 0.35 * S * np.sin(ang2)])
                hw2 = 0.009 * wk * S * np.sin(np.linspace(0.1, math.pi - 0.1, len(ang2)))
                ripples.append(brush_stroke(pts2, hw2))
        wave_layers.append(Layer("ocean", tuple(ripples), (), tag="wave"))

    # 2. 仰泳海獭圆润梨形躯干 + 头部（颈部切线连续竖直过渡，彻底消除生硬折痕）
    bw = (0.255 + 0.030 * plump) * S
    hw_head = (0.218 + 0.022 * plump) * S
    cy_head = 0.312 * S

    right_silhouette = chain([
        K(0.0, -0.340 * S, 0, 0, 0.38, 0.38),
        K(0.88 * bw, -0.245 * S, 58, 76, 0.38, 0.38),
        K(1.02 * bw, -0.055 * S, 90, 92, 0.38, 0.38),  # 蓬松圆肚
        K(0.91 * hw_head, 0.175 * S, 96, 92, 0.36, 0.36),  # 柔和顺滑颈线（连续竖直切向，不内折！）
        K(1.01 * hw_head, cy_head - 0.005 * S, 86, 94, 0.36, 0.36),  # 丰满圆颊外缘
        K(0.74 * hw_head, cy_head + 0.132 * S, 138, 144, 0.36, 0.36),
        K(0.0, cy_head + 0.172 * S, 180, 180, 0.38, 0.38),  # 头顶圆弧
    ])
    otter_torso_head = ensure_ccw(join(right_silhouette, mirror_x_rev(right_silhouette)))

    # 低位小圆耳（圆润可爱的海獭侧耳）
    ear_r = ellipse(0.96 * hw_head, cy_head + 0.042 * S, 0.042 * S, 0.034 * S, deg=-16)
    ear_l = mirror_x_rev(ear_r)
    ear_in_r = ellipse(0.95 * hw_head, cy_head + 0.042 * S, 0.021 * S, 0.017 * S, deg=-16)
    ear_in_l = mirror_x_rev(ear_in_r)

    # 底部标志性短厚圆尾 + 圆润扇形三趾后蹼（无生硬多边形折角，内部带柔和蹼线）
    tail = ensure_ccw(closed([
        K(0.0, -0.478 * S, 0, 0, 0.40, 0.40),
        K(0.048 * S, -0.395 * S, 82, 88, 0.38, 0.38),
        K(0.042 * S, -0.315 * S, 95, 180, 0.32, 0.32),
        K(-0.042 * S, -0.315 * S, 180, 265, 0.32, 0.32),
        K(-0.048 * S, -0.395 * S, 272, 278, 0.38, 0.38),
    ]))

    flip_r = ensure_ccw(closed([
        K(0.072 * S, -0.320 * S, -42, -42, 0.36, 0.36),
        K(0.145 * S, -0.432 * S, -28, 12, 0.38, 0.36),
        K(0.198 * S, -0.428 * S, 22, 38, 0.36, 0.36),  # 柔和蹼瓣 1
        K(0.242 * S, -0.388 * S, 58, 72, 0.36, 0.36),  # 柔和蹼瓣 2
        K(0.250 * S, -0.332 * S, 108, 128, 0.36, 0.38),  # 柔和蹼瓣 3
        K(0.155 * S, -0.278 * S, 168, 215, 0.38, 0.36),
    ]))
    flip_l = mirror_x_rev(flip_r)

    # 后蹼内部细蹼纹（让后足更生动且在单色/彩色下都有精致细节）
    fweb_r1 = brush_stroke(
        np.array([[0.178 * S, -0.402 * S], [0.132 * S, -0.342 * S]]),
        np.array([0.0045 * S, 0.0025 * S]),
    )
    fweb_r2 = brush_stroke(
        np.array([[0.215 * S, -0.368 * S], [0.152 * S, -0.325 * S]]),
        np.array([0.0045 * S, 0.0025 * S]),
    )
    fwebs = (fweb_r1, fweb_r2, mirror_x_rev(fweb_r1), mirror_x_rev(fweb_r2))

    # 胸腹暖浅棕毛绒底衬
    chest_patch = ellipse(0.0, -0.052 * S, 0.74 * bw, 0.232 * S)

    # 3. 海獭奶油色圆脸面罩、圆眼、菱形鼻、ω 胡须垫与胡须
    face_r = chain([
        K(0.0, cy_head - 0.104 * S, 0, 0, 0.38, 0.38),
        K(0.80 * hw_head, cy_head - 0.034 * S, 76, 88, 0.38, 0.38),
        K(0.76 * hw_head, cy_head + 0.085 * S, 112, 128, 0.36, 0.36),
        K(0.32 * hw_head, cy_head + 0.124 * S, 165, 185, 0.36, 0.36),
        K(0.0, cy_head + 0.110 * S, 180, 180, 0.34, 0.34),
    ])
    face_mask = ensure_ccw(join(face_r, mirror_x_rev(face_r)))

    eye_r = ellipse(0.36 * hw_head, cy_head + 0.048 * S, 0.021 * S, 0.023 * S)
    eye_l = mirror_x_rev(eye_r)
    spark_r = ellipse(0.36 * hw_head - 0.006 * S, cy_head + 0.055 * S, 0.007 * S, 0.007 * S)
    spark_l = ellipse(-0.36 * hw_head - 0.006 * S, cy_head + 0.055 * S, 0.007 * S, 0.007 * S)

    ny_nose = cy_head - 0.002 * S
    nose = ensure_ccw(closed([
        K(0.0, ny_nose - 0.024 * S, 32, 32, 0.34, 0.34),
        K(0.030 * S, ny_nose + 0.008 * S, 108, 108, 0.34, 0.34),
        K(0.0, ny_nose + 0.022 * S, 180, 180, 0.38, 0.38),
        K(-0.030 * S, ny_nose + 0.008 * S, 252, 252, 0.34, 0.34),
    ]))
    mouth_r = brush_stroke(
        np.array([
            [0.0, ny_nose - 0.020 * S],
            [0.022 * S, ny_nose - 0.042 * S],
            [0.048 * S, ny_nose - 0.032 * S],
        ]),
        np.array([0.005 * S, 0.006 * S, 0.004 * S]),
    )
    mouth_l = mirror_x_rev(mouth_r)

    whiskers = []
    for wy, dy, lx0, lx1 in ((0.0, -0.018, 0.052, 0.135), (-0.020, -0.030, 0.048, 0.122)):
        pts_w = np.array([
            [lx0 * S, ny_nose + wy * S],
            [0.5 * (lx0 + lx1) * S, ny_nose + (wy + 0.38 * dy) * S],
            [lx1 * S, ny_nose + (wy + dy) * S],
        ])
        w_r = brush_stroke(pts_w, np.array([0.0052 * S, 0.0045 * S, 0.0020 * S]))
        whiskers.extend([w_r, mirror_x_rev(w_r)])

    # 4. 胸前怀抱的温润中音谱号（粗柱+主体用亮琥珀金 clef_on_fur，细柱用高对比奶油白 clef_bar_on_fur！）
    clef_cy = -0.055 * S
    clef_h = 0.365 * S
    w_ratio = 0.060 + 0.68 * (p.clef_weight / S - 0.06)
    clef_parts = _classic_alto_clef(0.0, clef_cy, clef_h, weight_ratio=max(0.044, min(0.088, w_ratio)))

    # 5. 圆润毛绒小前爪（从两侧肩臂自然弯入怀抱谱号，仅内侧爪尖带纤细柔光轮廓，绝无生硬白框贴纸感！）
    paw_r = ensure_ccw(closed([
        K(0.095 * S, clef_cy + 0.012 * S, -92, -88, 0.38, 0.38),  # 圆润爪尖最内侧
        K(0.138 * S, clef_cy - 0.038 * S, -8, 4, 0.38, 0.38),  # 小臂下弧
        K(0.242 * S, clef_cy - 0.008 * S, 42, 85, 0.38, 0.38),  # 外侧自然融入深棕肩腹
        K(0.235 * S, clef_cy + 0.092 * S, 112, 162, 0.38, 0.38),  # 上肩弧
        K(0.135 * S, clef_cy + 0.062 * S, -162, -148, 0.38, 0.38),  # 小臂上弧
    ]))
    paw_l = mirror_x_rev(paw_r)

    # 仅包裹前爪内侧半圈的柔和月牙高光边（外侧渐隐归零，使手臂与肩膀浑然一体！）
    rim_t = np.linspace(0.08, 0.92, 14)
    rim_ang = np.linspace(math.radians(118), math.radians(248), 14)
    rim_pts_r = np.column_stack([
        0.168 * S + 0.076 * S * np.cos(rim_ang),
        clef_cy + 0.014 * S + 0.054 * S * np.sin(rim_ang),
    ])
    rim_hw = 0.0055 * S * np.sin(math.pi * rim_t) ** 0.8
    paw_rim_r = brush_stroke(rim_pts_r, rim_hw)
    paw_rim_l = mirror_x_rev(paw_rim_r)

    # 爪尖两道小巧指缝微痕
    toe_r = brush_stroke(
        np.array([[0.098 * S, clef_cy + 0.018 * S], [0.118 * S, clef_cy + 0.015 * S]]),
        np.array([0.0032 * S, 0.0020 * S]),
    )
    toe_l = mirror_x_rev(toe_r)

    layers = (
        *wave_layers,
        Layer("fur", (flip_r, flip_l, tail, ear_r, ear_l, otter_torso_head), (), tag="otter_body"),
        Layer("cream", (ear_in_r, ear_in_l, *fwebs), (), tag="otter_face"),
        Layer("chest", (chest_patch,), (), tag="otter_body"),
        Layer("cream", (face_mask,), (), tag="otter_face"),
        Layer("detail", (eye_r, eye_l, nose, mouth_r, mouth_l, *whiskers), (), tag="otter_face"),
        Layer("eye_spark", (spark_r, spark_l), (), tag="otter_face"),
        Layer("clef_on_fur", (clef_parts["thick"],), (), tag="clef_bars"),
        Layer("clef_bar_on_fur", (clef_parts["thin"],), (), tag="clef_bars"),
        Layer("clef_on_fur", (clef_parts["body"],), (), tag="clef_body"),
        Layer("cream", (paw_rim_r, paw_rim_l), (), tag="otter_paw"),
        Layer("fur", (paw_r, paw_l), (), tag="otter_paw"),
        Layer("cream", (toe_r, toe_l), (), tag="otter_paw"),
    )
    return Logo(
        "b",
        "B warm embrace",
        layers,
        clef_parts["notch"],
        clef_parts["counters"],
        (0.0, ny_nose),
        p.size,
    )


# ---------------------------------------------------------------- 方案 C：水墨印章（East Asian Ink & Seal Emblem）


def variant_c(p: Params) -> Logo:
    """C 东方水墨·圆形印章：一笔圆相飞白外框内，左侧行草中音谱号与右侧水墨海獭、底部波纹回环相生。"""
    rng = np.random.default_rng([p.seed, 0xC3])
    S = p.size
    R = 0.482 * S
    plump = p.otter_plumpness

    # 1. 一笔圆相（Ensō）毛笔外环：全周笔力饱满均衡，仅在右上收笔末段自然提锋飞白
    n_enso = 48
    th_enso = np.linspace(math.radians(58), math.radians(388), n_enso)
    t_norm = np.linspace(0.0, 1.0, n_enso)
    r_wobble = R * (1.0 + 0.006 * np.sin(3 * th_enso + 0.5))
    enso_pts = np.column_stack([r_wobble * np.cos(th_enso), r_wobble * np.sin(th_enso)])
    taper = np.where(
        t_norm < 0.78,
        1.0 - 0.12 * t_norm,
        (1.0 - 0.12 * 0.78) * (1.0 - 0.72 * (np.maximum(t_norm - 0.78, 0.0) / 0.22) ** 1.6),
    )
    entry = np.minimum(1.0, (t_norm / 0.06 + 0.45))
    enso_hw = (0.025 + 0.010 * p.wave_detail) * S * entry * taper
    enso_ring = brush_stroke(enso_pts, enso_hw, blunt_start=True, blunt_end=False)

    enso_holes = []
    if p.dryness > 0:
        enso_holes = _dry_streaks(
            rng,
            enso_ring,
            lambda u: ((0.0, 0.0), (math.cos(math.radians(335 + 48 * u)), math.sin(math.radians(335 + 48 * u)))),
            n=1 + round(2 * p.dryness),
            length=0.65,
            width=0.10 + 0.06 * p.dryness,
            lanes=(0.25, 0.78),
        )

    # 2. 左侧行草笔意中音谱号（中央 C 尖凹锚定在 y = 0.02·S，悬针细柱点染朱砂）
    clef_cx, clef_cy = -0.145 * S, 0.02 * S
    clef_h = 0.52 * S
    w_ratio = 0.060 + 0.68 * (p.clef_weight / S - 0.06)
    clef_parts = _classic_alto_clef(
        clef_cx, clef_cy, clef_h, weight_ratio=max(0.044, min(0.088, w_ratio)), asymmetric=True, rng=rng
    )

    clef_holes = []
    bar_holes = []
    if p.dryness > 0:
        d = p.dryness
        bx0, by0, bx1, by1 = bbox_of([clef_parts["thick"]])
        bar_holes = _dry_streaks(
            rng,
            clef_parts["thick"],
            lambda u: ((bx0 - 0.05 * S, by1 - (0.35 + 0.55 * u) * (by1 - by0)), (1.0, 0.0)),
            n=1 + round(3 * d),
            length=0.42 + 0.30 * d,
            width=0.05 + 0.05 * d,
            lanes=(0.35, 0.82),
        )
        for (bcx, bcy), a0, a1 in ((clef_parts["bellies"][0], -45, 70), (clef_parts["bellies"][1], 45, -70)):
            clef_holes += _dry_streaks(
                rng,
                clef_parts["body"],
                lambda u, cx_=bcx, cy_=bcy, s0=a0, s1=a1: (
                    (cx_, cy_),
                    (math.cos(math.radians(s0 + (s1 - s0) * u)), math.sin(math.radians(s0 + (s1 - s0) * u))),
                ),
                n=1 + round(4 * d),
                length=0.35 + 0.35 * d,
                width=0.04 + 0.05 * d,
                lanes=(0.42, 0.86),
            )

    # 3. 右侧写意水墨海獭（一笔流畅的太极新月弧身躯 + 胸前轻拢圆爪 + 扇形后蹼，绝无生硬尖角）
    hx, hy = 0.148 * S, 0.198 * S
    rh = (0.098 + 0.010 * plump) * S

    otter_arc = ensure_ccw(closed([
        K(hx - 0.12 * rh, hy + 0.98 * rh, -8, -8, 0.38, 0.38),  # 圆润头顶
        K(hx + 0.88 * rh, hy + 0.44 * rh, -52, -52, 0.38, 0.38),  # 顺滑后颈
        K(0.352 * S + 0.018 * plump * S, 0.020 * S, -86, -86, 0.42, 0.42),  # 饱满水墨背脊
        K(0.275 * S, -0.232 * S, -128, -128, 0.40, 0.38),  # 臀尾顺收
        K(0.092 * S, -0.318 * S, -175, 175, 0.38, 0.36),  # 厚尾底弧
        K(0.032 * S, -0.258 * S, 102, 52, 0.36, 0.36),  # 圆润扇形后蹼端
        K(0.125 * S, -0.205 * S, 28, 48, 0.36, 0.38),  # 蹼踝丝滑入腹
        K(0.205 * S + 0.010 * plump * S, -0.035 * S, 88, 92, 0.40, 0.40),  # 柔顺新月胸腹内弧
        K(0.148 * S, 0.098 * S, 125, 112, 0.38, 0.38),  # 颈下颌线自然过渡
        K(hx - 0.88 * rh, hy - 0.20 * rh, 122, 95, 0.38, 0.38),
        K(hx - 0.82 * rh, hy + 0.58 * rh, 56, 30, 0.38, 0.38),
    ]))

    # 胸前自然拢起的水墨小圆爪 + 纤细月牙留白缝（如捧珠抚琴）
    c_paw = ellipse(0.148 * S, 0.036 * S, 0.056 * S, 0.032 * S, deg=18)
    c_paw_rim = brush_stroke(
        np.array([[0.118 * S, 0.008 * S], [0.092 * S, 0.032 * S], [0.118 * S, 0.062 * S]]),
        np.array([0.003 * S, 0.0055 * S, 0.003 * S]),
    )
    c_fweb = brush_stroke(
        np.array([[0.052 * S, -0.258 * S], [0.095 * S, -0.242 * S]]),
        np.array([0.004 * S, 0.0022 * S]),
    )

    # 低位水墨小圆耳（绝不用尖角猫耳！）
    c_ear_r = ellipse(hx + 0.78 * rh, hy + 0.52 * rh, 0.24 * rh, 0.19 * rh, deg=-22)
    c_ear_l = ellipse(hx - 0.78 * rh, hy + 0.54 * rh, 0.20 * rh, 0.16 * rh, deg=25)
    c_ear_dot = ellipse(hx + 0.76 * rh, hy + 0.51 * rh, 0.10 * rh, 0.08 * rh, deg=-22)

    otter_holes = []
    if p.dryness > 0:
        otter_holes = _dry_streaks(
            rng,
            otter_arc,
            lambda u: ((0.06 * S, -0.02 * S), (math.cos(math.radians(12 - 72 * u)), math.sin(math.radians(12 - 72 * u)))),
            n=1 + round(3 * p.dryness),
            length=0.45 + 0.30 * p.dryness,
            width=0.05 + 0.05 * p.dryness,
            lanes=(0.48, 0.86),
        )

    # 水墨海獭留白桃心圆脸（微倾 16° 望向中音谱号）+ 双墨点眼 + 菱圆鼻 + ω 吻 + 外颊轻柔双须
    c_tilt = 16.0
    c_face_r = chain([
        K(0.0, -0.60 * rh, 0, 0, 0.38, 0.38),
        K(0.68 * rh, -0.14 * rh, 80, 88, 0.38, 0.38),
        K(0.60 * rh, 0.42 * rh, 120, 138, 0.36, 0.36),
        K(0.24 * rh, 0.56 * rh, 168, 188, 0.36, 0.36),
        K(0.0, 0.48 * rh, 180, 180, 0.34, 0.34),
    ])
    c_face_local = ensure_ccw(join(c_face_r, mirror_x_rev(c_face_r)))
    fcx, fcy = hx - 0.12 * rh, hy + 0.02 * rh
    ink_face = transform(c_face_local, deg=c_tilt, shift=(fcx, fcy))

    def _to_c_head(lx: float, ly: float) -> tuple[float, float]:
        pt = transform(np.array([[lx, ly]]), deg=c_tilt, shift=(fcx, fcy))[0]
        return float(pt[0]), float(pt[1])

    ink_eye_1 = ellipse(*_to_c_head(-0.24 * rh, 0.16 * rh), 0.095 * rh, 0.105 * rh)
    ink_eye_2 = ellipse(*_to_c_head(0.24 * rh, 0.16 * rh), 0.095 * rh, 0.105 * rh)
    nx_c, ny_c = _to_c_head(0.0, -0.04 * rh)
    ink_nose = ellipse(nx_c, ny_c, 0.14 * rh, 0.105 * rh, deg=c_tilt)
    c_mouth_r = brush_stroke(
        np.array([[0.0, -0.12 * rh], [0.13 * rh, -0.24 * rh], [0.26 * rh, -0.18 * rh]]),
        np.array([0.036 * rh, 0.040 * rh, 0.028 * rh]),
    )
    ink_mouth_1 = transform(c_mouth_r, deg=c_tilt, shift=(nx_c, ny_c))
    ink_mouth_2 = transform(mirror_x_rev(c_mouth_r), deg=c_tilt, shift=(nx_c, ny_c))
    c_whisk_local = brush_stroke(
        np.array([[0.28 * rh, -0.06 * rh], [0.46 * rh, -0.12 * rh], [0.60 * rh, -0.20 * rh]]),
        np.array([0.032 * rh, 0.026 * rh, 0.014 * rh]),
    )
    ink_whisk_1 = transform(c_whisk_local, deg=c_tilt, shift=(fcx, fcy))
    ink_whisk_2 = transform(mirror_x_rev(c_whisk_local), deg=c_tilt, shift=(fcx, fcy))

    # 4. 底部写意水墨海浪纹 + 白文朱砂小印章（内刻顺时针月牙音弧，在单色黑白下也是精致印章而非杂点！）
    waves = []
    w1_pts = np.array([
        [-0.27 * S, -0.295 * S],
        [-0.14 * S, -0.355 * S],
        [0.01 * S, -0.375 * S],
        [0.17 * S, -0.345 * S],
        [0.27 * S, -0.285 * S],
    ])
    waves.append(brush_stroke(w1_pts, np.array([0.004, 0.015, 0.019, 0.013, 0.004]) * S))
    if p.wave_detail > 0.25:
        w2_pts = np.array([
            [-0.17 * S, -0.398 * S],
            [-0.02 * S, -0.424 * S],
            [0.14 * S, -0.400 * S],
        ])
        waves.append(brush_stroke(w2_pts, np.array([0.003, 0.012 * (0.5 + 0.5 * p.wave_detail), 0.003]) * S))

    # 传统竖式白文朱砂小印（内刻迷你双竖谱纹：左竖 + 右弧，一眼即识为传统印章而非小于号！）
    sx0, sy0, sx1, sy1 = 0.014 * S, -0.042 * S, 0.066 * S, 0.024 * S
    seal_outer = rounded_rect(sx0, sy0, sx1, sy1, 0.009 * S)
    scx, scy = 0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1)
    seal_bar = ensure_cw(rounded_rect(scx - 0.013 * S, scy - 0.018 * S, scx - 0.005 * S, scy + 0.018 * S, 0.002 * S))
    seal_arc = ensure_cw(brush_stroke(
        np.array([
            [scx + 0.004 * S, scy + 0.015 * S],
            [scx + 0.013 * S, scy],
            [scx + 0.004 * S, scy - 0.015 * S],
        ]),
        np.array([0.0032 * S, 0.0042 * S, 0.0032 * S]),
    ))

    # 5. 有界矢量裁切墨晕（克制地落在谱号上下卷圆团顿笔处，保持宣纸底色纯净）
    bleed_layers = []
    if p.bleed > 0:
        for bx, by, br in clef_parts["balls"]:
            b_clip = ellipse(bx, by, 1.45 * br, 1.45 * br)
            b_blob = _wobble_blob(rng, bx, by, br * (1.08 + 0.16 * p.bleed), br * (1.08 + 0.16 * p.bleed), wobble=0.04)
            bleed_layers.append(Layer("fur", (b_blob,), (), alpha=0.05 + 0.07 * p.bleed, clip=b_clip, tag="bleed"))

    layers = (
        *bleed_layers,
        Layer("ocean", (enso_ring,), tuple(enso_holes), tag="frame"),
        Layer("ocean", tuple(waves), (), tag="wave"),
        Layer("fur", (clef_parts["thick"],), tuple(bar_holes), tag="clef_bars"),
        Layer("accent", (clef_parts["thin"],), (), tag="clef_bars"),
        Layer("fur", (clef_parts["body"],), tuple(clef_holes), tag="clef_body"),
        Layer("fur", (c_ear_r, c_ear_l), (), tag="otter_body"),
        Layer("fur", (otter_arc,), tuple(otter_holes), tag="otter_body"),
        Layer("cream", (c_paw_rim, c_fweb, c_ear_dot, ink_face), (), tag="otter_face"),
        Layer("fur", (c_paw,), (), tag="otter_paw"),
        Layer("detail", (ink_nose, ink_eye_1, ink_eye_2, ink_mouth_1, ink_mouth_2, ink_whisk_1, ink_whisk_2), (), tag="otter_face"),
        Layer("accent", (seal_outer,), (seal_bar, seal_arc), tag="wave"),
    )
    return Logo(
        "c",
        "C ink seal",
        layers,
        clef_parts["notch"],
        clef_parts["counters"],
        (nx_c, ny_c),
        p.size,
    )


# ---------------------------------------------------------------- 方案注册与查询


VARIANTS = {
    "a": ("A minimal morph", variant_a),
    "b": ("B warm embrace", variant_b),
    "c": ("C ink seal", variant_c),
}


def get_variant(key: str):
    if key not in VARIANTS:
        raise ValueError(f"未知方案 {key!r}，可选 {tuple(VARIANTS)}")
    return VARIANTS[key][1]


def silhouette(logo: Logo) -> Logo:
    """去掉飞白镂空与半透明墨晕，保留纯粹实心正负形层（用于剪影清晰度检查）。"""
    clean_layers = tuple(
        lyr._replace(holes=()) for lyr in logo.layers if lyr.alpha == 1.0
    )
    return logo._replace(layers=clean_layers)


# ---------------------------------------------------------------- 渲染、预览画廊与导出


def logo_bbox(logo: Logo) -> tuple[float, float, float, float]:
    return bbox_of(logo.solid_outers)


def square_bbox(bbox: tuple[float, float, float, float], pad: float = 0.11) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = bbox
    side = max(x1 - x0, y1 - y0) * (1.0 + 2.0 * pad)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    return cx - 0.5 * side, cy - 0.5 * side, cx + 0.5 * side, cy + 0.5 * side


def union_bbox(boxes) -> tuple[float, float, float, float]:
    arr = np.array(list(boxes), dtype=float)
    return float(arr[:, 0].min()), float(arr[:, 1].min()), float(arr[:, 2].max()), float(arr[:, 3].max())


def common_bbox(p: Params) -> tuple[float, float, float, float]:
    return square_bbox(union_bbox(logo_bbox(fn(p)) for _, fn in VARIANTS.values()))


def draw_logo(ax, logo: Logo, palette: str | Palette = "kelp", bbox=None) -> None:
    """在指定 matplotlib Axes 上绘制海獭×中音谱号矢量 Logo。"""
    pal = get_palette(palette)
    x0, y0, x1, y1 = square_bbox(logo_bbox(logo)) if bbox is None else bbox
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=pal.bg, edgecolor="none", zorder=0))

    for z, lyr in enumerate(logo.layers, start=1):
        if pal.is_mono and lyr.alpha < 1.0:
            continue  # 单色模式保持纯粹双色剪影，不叠半透明墨晕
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


def render(logo: Logo, palette: str | Palette = "kelp", fig_size: float = 4.0, bbox=None) -> Figure:
    pal = get_palette(palette)
    fig = Figure(figsize=(fig_size, fig_size), facecolor=pal.bg)
    FigureCanvasAgg(fig)
    draw_logo(fig.add_axes((0, 0, 1, 1)), logo, pal, bbox=bbox)
    return fig


def rasterize(logo: Logo, palette: str | Palette = "kelp", px: int = 64) -> np.ndarray:
    """按精确像素尺寸栅格化为 (px, px, 4) uint8 RGBA 数组，用于小尺寸图标检查。"""
    fig = render(logo, palette, fig_size=1.0)
    fig.set_dpi(px)
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


def compare_figure(p: Params | None = None, palettes=None) -> Figure:
    """3 套方案 × 全配色（4 套海洋/水墨配色 + 白底单色 + 深底单色）全景对比图。"""
    p = Params() if p is None else p
    pal_list = [*PALETTES.keys(), "mono", "mono_dark"] if palettes is None else palettes
    fig = Figure(figsize=(2.45 * len(pal_list), 2.65 * len(VARIANTS)), facecolor="#FFFFFF")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(VARIANTS), len(pal_list), squeeze=False)
    for row, (key, (label, fn)) in zip(axes, VARIANTS.items()):
        logo = fn(p)
        box = square_bbox(logo_bbox(logo))
        for ax, pal_key in zip(row, pal_list):
            draw_logo(ax, logo, pal_key, bbox=box)
            pal_label = pal_key if isinstance(pal_key, str) else pal_key.name
            ax.set_title(f"{key.upper()} · {pal_label}", fontsize=9)
    fig.tight_layout()
    return fig


def breakdown_figure(p: Params | None = None, palette: str | Palette = "kelp") -> Figure:
    """逐层结构拆解图：谱号骨架与中央 C → 海獭体态 → 面部/抱爪/飞白细节 → 海洋/圆相背景 → 完整合成。"""
    p = Params() if p is None else p
    pal = get_palette(palette)
    cols = [
        "1 · Alto Clef & C-Notch",
        "2 · Sea Otter Form",
        "3 · Face / Paws / Dry-Brush",
        "4 · Ocean & Seal Context",
        "5 · Assembled Logo",
    ]
    fig = Figure(figsize=(2.8 * len(cols), 3.0 * len(VARIANTS)), facecolor="#FFFFFF")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(VARIANTS), len(cols), squeeze=False)

    for row, (key, (_, fn)) in zip(axes, VARIANTS.items()):
        logo = fn(p)
        box = square_bbox(logo_bbox(logo))
        for ci, (ax, title) in enumerate(zip(row, cols)):
            ax.add_patch(Rectangle(box[:2], box[2] - box[0], box[3] - box[1], facecolor=pal.bg, edgecolor="none", zorder=0))
            ghost = to_path(logo.solid_outers)
            ax.add_patch(PathPatch(ghost, facecolor="none", edgecolor="#C5C9CE", lw=0.6, zorder=1))

            if ci == 0:
                for lyr in logo.layers:
                    if lyr.tag in ("clef_bars", "clef_body"):
                        fc = pal.ocean if lyr.tag == "clef_bars" and lyr.role != "accent" else (
                            pal.accent if lyr.role == "accent" else pal.fur
                        )
                        ax.add_patch(PathPatch(to_path([*lyr.outers, *lyr.holes]), facecolor=fc, edgecolor="none", zorder=2))
                ax.axhline(logo.c_notch[1], color=pal.accent, lw=0.8, ls="--", zorder=3)
                ax.plot(*logo.c_notch, "o", ms=5, color=pal.accent, mec="white", zorder=4)
                for cx, cy in logo.clef_counters:
                    ax.plot(cx, cy, "x", ms=5.5, mew=1.4, color=pal.accent, zorder=4)
            elif ci == 1:
                for lyr in logo.layers:
                    if lyr.tag in ("otter_body", "clef_body") and not (key != "a" and lyr.tag == "clef_body"):
                        if lyr.role == "bg_cut":
                            continue
                        ax.add_patch(PathPatch(to_path(lyr.outers), facecolor=pal.fur, edgecolor="none", zorder=2))
                ax.plot(*logo.otter_nose, "o", ms=4.5, color=pal.accent, mec="white", zorder=4)
            elif ci == 2:
                for lyr in logo.layers:
                    if lyr.tag in ("otter_face", "otter_paw"):
                        fc = pal.bg if lyr.role == "bg_cut" else pal.resolve(lyr.role)
                        ax.add_patch(PathPatch(to_path(lyr.outers), facecolor=fc, edgecolor="#D0C7B8", lw=0.4, zorder=2))
                    if lyr.holes:
                        ax.add_patch(PathPatch(to_path(lyr.holes), facecolor=pal.accent, edgecolor="none", zorder=3))
            elif ci == 3:
                for lyr in logo.layers:
                    if lyr.tag in ("wave", "frame", "bleed"):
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
                draw_logo(ax, logo, pal, bbox=box)

            ax.set_xlim(box[0], box[2])
            ax.set_ylim(box[1], box[3])
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(f"{key.upper()} · {title}", fontsize=8.5)

    fig.tight_layout()
    return fig


def small_scale_figure(p: Params | None = None, palette: str | Palette = "kelp") -> Figure:
    """32px / 64px 真实像素栅格化测试图（含彩色与单色剪影）。"""
    p = Params() if p is None else p
    fig = Figure(figsize=(2.3 * 2 * len(VARIANTS), 4.6), facecolor="#FFFFFF")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2 * len(VARIANTS), squeeze=False)
    for col, (key, (_, fn)) in enumerate(VARIANTS.items()):
        logo = fn(p)
        for row, px in enumerate((32, 64)):
            for j, (pal_name, pal_obj) in enumerate((("color", palette), ("mono", MONO))):
                ax = axes[row, 2 * col + j]
                ax.imshow(rasterize(logo, pal_obj, px=px), interpolation="nearest")
                ax.set_title(f"{key.upper()} {pal_name} @ {px}px", fontsize=8.5)
                ax.axis("off")
    fig.tight_layout()
    return fig


def avatar_figure(p: Params | None = None, palette: str | Palette = "kelp") -> Figure:
    """模拟社交主页圆形头像裁切效果（上行彩色主题，下行深底单色主题）。"""
    p = Params() if p is None else p
    fig = Figure(figsize=(2.8 * len(VARIANTS), 5.4), facecolor="#F3F4F6")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, len(VARIANTS), squeeze=False)
    for col, (key, (label, fn)) in enumerate(VARIANTS.items()):
        lg = fn(p)
        box = square_bbox(logo_bbox(lg), pad=0.14)
        cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
        rad = 0.485 * (box[2] - box[0])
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


def export_all(outdir: str | Path = "out", p: Params | None = None, palette: str = "kelp") -> dict[str, Path]:
    """导出三套方案的 SVG / 512px PNG，以及对比总览图、拆解图与小尺寸图标测试图。"""
    p = Params() if p is None else p
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    for key, (_, fn) in VARIANTS.items():
        logo = fn(p)
        validate_logo(logo)
        fig = render(logo, palette, fig_size=4.0)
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
