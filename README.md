# 海獭（Enhydra lutris）× 中音谱号（Alto Clef）水墨印章 Logo

核心构想：**以正面仰泳直立（supine）的海獭直接取代中音谱号最左边的一画（粗竖柱）**——低位对称小圆耳、宽圆奶油色桃心脸颊与 `ω` 胡须垫朝上，上胸双爪轻托一片浑圆饱满的珊瑚粉海扇贝，柱底收为短厚圆尾与对称扇形后蹼；与中部细竖画、右侧双卷谱身（中腰向左尖凹指明中央 C）凝为完整的中音谱号，外统摄于一笔圆相（Ensō）飞白毛笔圆环与写意水纹之中（不设额外朱砂闲章）。

提供同一构图下的两套笔意版本供选用：

- **A 端庄雅致（`a` / A supine refined）**  
  垂露圆端细竖画 + 上下对称双卷谱身 + 左上留白圆相外环，飞白与墨晕克制内敛。
- **B 行草水墨（`b` / B supine free ink）**  
  悬针出锋细竖画 + 上重下轻行草双卷谱身 + 海獭下腰顺笔向飞白 + 右上留白圆相外环，按 `seed` 带轻微手绘笔势微扰。

## 几何与纯矢量实现特性

- **纯闭合三次 Bézier 复合路径**：全部外轮廓均为逆时针（`signed_area > 0`），水墨飞白与海扇贝三道放射扇肋均为顺时针反向子路径（`signed_area < 0`），完全按 **nonzero 环绕规则**镂空，不依赖 `even-odd`；无任何字体依赖，SVG 不含栅格图嵌入。
- **同墨凝聚与双色自适应**：海獭左粗柱与谱号双卷同用主墨/深褐毛色（`fur`），掌中海扇贝采用温润珊瑚粉/樱贝色（`shell`），细竖画点染朱砂/丹珀/冰青（`accent`），圆相与水纹施花青/海青（`ocean`）；内置 `sumi`（松烟宣纸，默认）、`kelp`（巨藻海湾）、`pacific`（北太平洋）、`sunset`（暖潮落日）及严格双色的 `mono` / `mono_dark`。

## 快速使用

需要 [uv](https://docs.astral.sh/uv/)（自动管理 Python 3.12 环境）：

```sh
uv sync --locked                # 安装依赖
uv run pytest -q                # 运行全部几何、反例、参数边界与导出测试
uv run python logo.py           # 默认参数（sumi 配色）导出全部 SVG/PNG 到 out/
uv run jupyter lab logo.ipynb   # 打开交互式探索与参数扫描画廊
```

无界面执行整本 Notebook：

```sh
uv run jupyter nbconvert --to notebook --execute logo.ipynb \
  --output-dir out --output logo.executed.ipynb --ExecutePreprocessor.timeout=300
```

## 参数说明

| 参数 | 默认值 | 支持范围 | 含义 |
|---|---|---|---|
| `size` | `4.0` | `> 0` | 徽章画幅基准尺度 |
| `clef_weight` | `0.24` | `[0.04·size, 0.09·size]` | 谱号与海獭左竖柱基础笔画粗细 |
| `otter_plumpness` | `0.5` | `[0, 1]` | 海獭丰满圆润度：越大脸颊与躯干越蓬松圆润 |
| `enso_weight` | `0.5` | `[0, 1]` | 一笔圆相外环与底部写意水纹的笔力粗细 |
| `dryness` | `0.45` | `[0, 1]` | 顺笔向水墨飞白镂空强度（`0` = 无飞白实心） |
| `bleed` | `0.35` | `[0, 1]` | 矢量裁切有界墨晕强度（`0` = 无墨晕） |
| `seed` | `7` | 整数 `[0, 2³² − 1]` | 局部随机种子（仅作用于局部 `Generator`，不污染全局随机状态） |

## 文件说明

- `logo.py`：参数与配色系统、三次 Bézier 与毛笔笔触工具、两套仰泳捧贝海獭谱号印章方案（`variant_a` / `variant_b`）、结构校验（`validate_logo`）、对比/拆解/圆形头像/小尺寸预览与导出
- `logo.ipynb`：交互式预览画廊（同尺度对比、纯双色剪影、五步笔画拆解、全配色矩阵、圆形头像与 32/64 px 测试、参数扫描与导出）
- `tests/test_logo.py`：闭合三次 Bézier 与自交检测、nonzero 飞白与扇贝肋纹方向校验、捧贝双爪与无闲章校验、「海獭左柱 → 细竖画 → 双卷谱身」截面顺序校验、破坏反例拦截与纯矢量 SVG 校验
- `out/`：导出的 `variant_{a,b}.{svg,png}`、`compare.png`、`breakdown.png`、`avatars.png`、`small_scale.png`（已被 Git 忽略）
