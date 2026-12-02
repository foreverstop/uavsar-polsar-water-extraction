# 全极化 UAVSAR 数据处理与水体提取实验

现代遥感技术及应用课程案例，作者：黄磊。研究区为 Aklavik Highway，使用 NASA JPL UAVSAR 全极化 SLC 数据，涵盖极化强度与 dB 表达、极化合成和水体提取。

> 本首页由发布工具根据文件名生成初稿，未执行实验脚本，也未核验报告中的定量结论。作者应核对后再作为完整复现说明发布；极化合成步骤是否完整包含在现有代码中，需检查确认。

## 1. 数据获取

- 官方入口：[NASA JPL UAVSAR](https://uavsar.jpl.nasa.gov/)。
- 本实验数据标识：`aklavi_25702_24057_004_240818`。
- 四个极化通道：HH、HV、VH、VV；使用 SLC 2×8 文件及对应 `.ann` 注释文件。
- 从官方检索该数据标识，核对日期、产品类型、极化通道和采样版本；不要混用其他景或其他采样版本。
- 原始 `.slc`、定位文件及大型中间数据不随仓库提供。按源脚本要求放置数据；具体见 [数据说明](data/README.md)。

## 2. 文件组织

| 内容 | 说明 |
|---|---|
| 根目录 `.py` | 保留原始脚本相对位置，减少路径变更 |
| `results_all/`、`results_rgb/`、`water_extraction/` | 本次实际选入的图和小型统计文件；没有内容的目录不建立 |
| 根目录 `.ann` | 已选择的数据注释文件 |
| 本人报告 | 见下方链接 |
| `requirements.txt` | 根据 import 静态推断的依赖候选，未锁定版本、未经安装验证 |
| `PUBLISH_MANIFEST.json` | 发布源文件相对路径、大小和 SHA-256；不包含原始绝对路径 |

## 3. 环境和运行步骤

建议使用原实验的 Python 3.11 环境。先核对 `requirements.txt`，再按实际需要安装；GDAL 等地理库可能需要适配本机环境，不要为发布项目随意重装已有环境。

```bash
python -m pip install -r requirements.txt
```

| 脚本 | 主要用途（待作者按实际代码核对） |
|---|---|
| `inspect_uavsar.py` | 检查数据结构、注释元数据和有效值 |
| `process_hh.py` | 极化强度处理；具体处理通道和输出以代码及报告为准 |
| `experiment_01_otsu_water.py` | 基于Otsu阈值进行水体提取 |
| `experiment_02_kmeans_water.py` | 基于K-means聚类进行水体提取 |
| `experiment_02b_refine_water.py` | 进一步处理水体提取结果 |

在仓库根目录打开终端，核对每个脚本的输入路径后依次执行：

```bash
python inspect_uavsar.py
python process_hh.py
python experiment_01_otsu_water.py
python experiment_02_kmeans_water.py
python experiment_02b_refine_water.py
```

基本原理：复数 SLC 的强度为实部平方与虚部平方之和；强度 dB 表达为 `10*log10(I)`。Otsu 使用灰度分布自适应确定阈值；K-means 按特征相似性聚类，水体类别需结合影像判读，不能直接认为某个固定聚类编号总是水体。

## 4. 报告与结果

- [黄磊-全极化UAVSAR数据处理与水体提取实验报告.docx](%E9%BB%84%E7%A3%8A-%E5%85%A8%E6%9E%81%E5%8C%96UAVSAR%E6%95%B0%E6%8D%AE%E5%A4%84%E7%90%86%E4%B8%8E%E6%B0%B4%E4%BD%93%E6%8F%90%E5%8F%96%E5%AE%9E%E9%AA%8C%E6%8A%A5%E5%91%8A.docx)

![all_polarizations_4x2_comparison](results_all/all_polarizations_4x2_comparison.png)

![ordinary_and_pauli_comparison_landscape](results_rgb/ordinary_and_pauli_comparison_landscape.png)

![experiment_01_otsu_comparison_landscape](water_extraction/experiment_01_otsu/experiment_01_otsu_comparison_landscape.png)

![experiment_02_kmeans_comparison_landscape](water_extraction/experiment_02_kmeans/experiment_02_kmeans_comparison_landscape.png)

说明：本案例为课程实验，不将两种提取结果之间的一致性当作独立真值精度验证。原始数据、实验条件与结论以作者核验后的报告为准。

## 5. 复现注意事项

- 发现可能的固定盘符路径：experiment_01_otsu_water.py（不会擅自修改）
- 发现可能的固定盘符路径：experiment_02_kmeans_water.py（不会擅自修改）
- 发现可能的固定盘符路径：experiment_02b_refine_water.py（不会擅自修改）
- 发现可能的固定盘符路径：inspect_uavsar.py（不会擅自修改）
- 发现可能的固定盘符路径：process_hh.py（不会擅自修改）

- 报告可能包含个人信息，公开前应自行检查；自动检查不能替代人工审查。
- 仓库不包含其他同学的报告、五份报告综合梳理以及无关的黑体辐射实验。
- 数据权利与引用要求以 NASA JPL 官方说明为准；未自动为代码、报告或第三方数据授予许可证。
