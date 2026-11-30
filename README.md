# 海獭（Enhydra lutris）× 中音谱号（Alto Clef）水墨印章 Logo

以 **正面仰泳直立的海獭（*Enhydra lutris*）直接取代中音谱号最左边的一画（粗竖柱）**：对称低位小圆耳、宽圆桃心脸颊与 `ω` 胡须垫朝上，上胸双爪轻托一片浑圆饱满的珊瑚粉贝壳，柱底收为短厚圆尾与对称扇形后蹼；与中部垂露圆端细竖画、右侧上下对称双卷谱身（中腰向左尖凹指明中央 C）凝为完整的中音谱号，外统摄于左上留白的一笔圆相（Ensō）飞白毛笔圆环与底部写意水纹之中。

## 配色与纯矢量实现特性

- **三套精选配色**：
  - `pacific`（默认，北太平洋）：深棕毛色 · 银霜脸颊 · 樱贝珊瑚粉 · 深海蓝圆相 · 冰青细柱
  - `sunset`（暖潮落日）：可可毛色 · 奶白脸颊 · 暖珊瑚桃粉 · 潮青圆相 · 珊瑚朱细柱
  - `mono`（单色白底）：严格双色（`#121212` / `#FFFFFF`），叠层部位自动反白保持剪影清晰
- **纯闭合三次 Bézier 复合路径**：全部外轮廓均为逆时针（`signed_area > 0`），水墨飞白与海扇贝三道放射扇肋均为顺时针反向子路径（`signed_area < 0`），完全按 **nonzero 环绕规则**镂空，不依赖 `even-odd`；无任何字体依赖，SVG 不含栅格图嵌入。

## 快速使用

需要 [uv](https://docs.astral.sh/uv/)（自动管理 Python 3.12 环境）：

```sh
uv sync --locked                # 安装依赖
uv run pytest -q                # 运行全部几何、反例、参数边界与导出测试
uv run python logo.py           # 导出 pacific / sunset / mono 全部 SVG/PNG 及 1024px 圆形头像到 out/
uv run jupyter lab logo.ipynb   # 打开交互式预览画廊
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
| `clef_weight` | `0.28` | `[0.04·size, 0.09·size]` | 谱号与海獭左竖柱基础笔画粗细 |
| `otter_plumpness` | `0.7` | `[0, 1]` | **海獭横向胖瘦（丰满圆润度）**：`0` 时身形修长苗条（偏窄竖柱），`1` 时脸蛋与肚皮横向更宽、更圆胖蓬松，总身高保持不变 |
| `enso_weight` | `0.35` | `[0, 1]` | 一笔圆相外环与底部写意水纹的笔力粗细 |
| `dryness` | `0.35` | `[0, 1]` | 顺笔向水墨飞白镂空强度（`0` = 无飞白实心） |
| `bleed` | `0.35` | `[0, 1]` | 矢量裁切有界墨晕强度（`0` = 无墨晕） |
| `seed` | `42` | 整数 `[0, 2³² − 1]` | 局部随机种子（仅作用于局部 `Generator`，不污染全局随机状态） |

## 文件说明

- `logo.py`：参数与三套配色系统、三次 Bézier 与毛笔笔触工具、海獭谱号印章主生成器（`build_logo`）、结构校验（`validate_logo`）、圆形头像导出（`render_avatar`）、对比/拆解/圆形头像/小尺寸预览与导出
- `logo.ipynb`：交互式预览画廊（三配色并排对比、纯双色剪影、五步笔画拆解、圆形头像与 32/64 px 测试及导出）
- `tests/test_logo.py`：默认参数与保留配色锁定检查、闭合三次 Bézier 与自交检测、nonzero 飞白与扇贝肋纹方向校验、「海獭左柱 → 细竖画 → 对称双卷谱身」截面校验、破坏反例拦截与纯矢量 SVG 校验
- `out/`：导出的 `logo_{pacific,sunset,mono}.{svg,png}`、`avatar_{pacific,sunset,mono}.{svg,png}`（1024px 圆外透明头像）、`compare.png`、`breakdown.png`、`avatars.png`、`small_scale.png`（已被 Git 忽略）
