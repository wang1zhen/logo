# 海獭 × 中音谱号（Alto Clef）水墨 Logo

一只仰泳的海獭充当中音谱号左侧的粗竖画，手捧贝壳；右边是细竖画和上下对称的双卷，外面套一个一笔圆相（Ensō）。

## 配色

- `sunset`（默认）：暖色调，可可棕 + 珊瑚粉 + 青色
- `pacific`：冷色调，深棕 + 樱粉 + 深海蓝
- `mono`：黑白双色

图形全部由闭合三次 Bézier 路径（cubic Bézier path）绘制，无字体、无位图。

## 使用

需要 [uv](https://docs.astral.sh/uv/)：

```sh
uv sync --locked                # 安装依赖
uv run pytest -q                # 运行测试
uv run python logo.py           # 导出全部图片到 out/
uv run jupyter lab logo.ipynb   # 交互式预览
```

## 参数

| 参数 | 默认值 | 范围 | 作用 |
|---|---|---|---|
| `size` | `4.0` | `> 0` | 整体尺寸 |
| `clef_weight` | `0.28` | `[0.04, 0.09] × size` | 笔画粗细 |
| `otter_plumpness` | `0.7` | `[0, 1]` | 海獭胖瘦 |
| `enso_weight` | `0.35` | `[0, 1]` | 圆环与水纹粗细 |
| `dryness` | `0.35` | `[0, 1]` | 飞白（dry brush）强度，`0` 为实心 |
| `bleed` | `0.35` | `[0, 1]` | 墨晕强度，`0` 为无 |
| `seed` | `42` | `[0, 2³² − 1]` | 随机种子 |

## 文件

- `logo.py`：生成、校验、渲染与导出
- `logo.ipynb`：预览画廊
- `tests/test_logo.py`：测试
- `out/`：导出结果（不纳入 Git）
