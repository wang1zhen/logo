# 海獭（Enhydra lutris）× 中音谱号（Alto Clef）个人 Logo

围绕 **海獭（*Enhydra lutris*）** 与 **中音谱号（C 谱号）** 两大核心母题重做的纯矢量个人 Logo 生成与探索项目。

项目同时探索了三种融合构图与三种视觉风格：

- **A 极简同构（`a` / Minimal Morph）** — *现代极简矢量 × 形态同构正负形*  
  左侧粗细双谱柱如海藻立柱；右侧中音谱号双卷叶直接化为卷曲的海獭身躯：上卷圆团终端为海獭圆头、低位对称小圆耳与奶油色桃心脸颊（双圆眼、菱圆鼻、ω 微笑吻），中腰第三线向左尖凹处内嵌圆贝珠，下卷圆团收为带两道蹼纹的扇形后蹼。
- **B 温暖怀抱（`b` / Supine Embrace）** — *温暖插画风 × 仰泳怀抱式*  
  发挥海獭仰浮海面抱物的天性：蓬松梨形躯干、低位小圆耳、胡须垫仰卧碧波涟漪之上，双手前爪从肩部自然弯入，在胸前怀抱温润琥珀金中音谱号，底部露出短厚圆尾与扇形三趾后蹼。
- **C 水墨印章（`c` / Ink Seal Emblem）** — *东方水墨版画笔意 × 圆形徽章印章式*  
  一笔圆相（Ensō）飞白外框内，左侧行草笔意中音谱号（斜切起笔粗柱、朱砂悬针细柱、顺笔向飞白卷腹）与右侧新月弧水墨海獭、竖式白文朱砂小印及底部写意海浪呈太极回环呼应。

## 几何与矢量特性

- **纯闭合三次 Bézier 复合路径**：所有图形外轮廓均为逆时针（`signed_area > 0`），水墨飞白与白文印章刻痕均为顺时针反向子路径（`signed_area < 0`），完全依靠 **nonzero 环绕规则**镂空，不依赖 `even-odd`，无字体依赖，导出的 SVG 不含任何栅格图嵌入。
- **多套海洋/水墨配色 + 严格双色自适应**：内置 `kelp`（巨藻海湾，默认）、`pacific`（北太平洋）、`sunset`（暖潮落日）、`sumi`（松烟宣纸）四套多角色语义配色，以及严格双色的 `mono`（单色白底）与 `mono_dark`（单色深底），叠层部位自动反白保持剪影清晰度。

## 快速使用

需要 [uv](https://docs.astral.sh/uv/)（自动管理 Python 3.12 环境）：

```sh
uv sync --locked          # 安装依赖
uv run pytest -q          # 运行几何、结构反例、参数边界与导出测试
uv run python logo.py     # 默认参数（kelp 配色）导出全部 SVG/PNG 到 out/
uv run jupyter lab logo.ipynb   # 打开交互式探索画廊
```

无界面批量执行整本 Notebook：

```sh
uv run jupyter nbconvert --to notebook --execute logo.ipynb \
  --output-dir out --output logo.executed.ipynb --ExecutePreprocessor.timeout=300
```

## 参数说明

| 参数 | 默认值 | 支持范围 | 含义 |
|---|---|---|---|
| `size` | `4.0` | `> 0` | 基准画幅尺度（对应谱号高度与圆形印章直径基准） |
| `clef_weight` | `0.24` | `[0.04·size, 0.095·size]` | 中音谱号竖柱与卷叶基础笔画粗细 |
| `otter_plumpness` | `0.5` | `[0, 1]` | 海獭丰满圆润度：越大脸颊与躯干越蓬松圆润 |
| `wave_detail` | `0.5` | `[0, 1]` | 海面涟漪、海浪笔触与圆相外环肌理丰富度 |
| `dryness` | `0.4` | `[0, 1]` | 水墨飞白镂空强度（`0` = 无飞白） |
| `bleed` | `0.35` | `[0, 1]` | 矢量裁切有界墨晕与海面水晕强度（`0` = 无晕染） |
| `seed` | `7` | 整数 `[0, 2³² − 1]` | 局部随机数种子（仅用局部 `Generator`，不污染全局随机状态） |

## 项目结构

- `logo.py`：参数与语义配色系统、三次 Bézier 几何与笔触工具、三套 Logo 方案（`variant_a` / `variant_b` / `variant_c`）、结构校验（`validate_logo`）、对比/拆解/圆形头像/小尺寸栅格预览与 SVG/PNG 导出
- `logo.ipynb`：交互式预览画廊（并排总览、双色剪影、五步拆解、全配色矩阵、圆形头像与 32/64 px 测试、参数扫描与导出）
- `tests/test_logo.py`：闭合三次 Bézier 与自交检测、nonzero 飞白方向校验、谱号中央 C 尖凹与海獭解剖特征测试、反例拦截、参数效应与 RNG 隔离、纯矢量 SVG 校验
- `out/`：导出的 `variant_{a,b,c}.{svg,png}`、`compare.png`、`breakdown.png`、`avatars.png`、`small_scale.png`（已被 Git 忽略）
