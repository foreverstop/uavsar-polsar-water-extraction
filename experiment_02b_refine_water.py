import gc
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from PIL import Image
from scipy.ndimage import (
    binary_closing,
    binary_opening,
)


# ==================================================
# 1. 路径设置
# ==================================================
DATA_DIR = Path(
    r"D:\学习文件\课程学习\现代遥感技术及应用"
    r"\UAVSAR\aklavi_25702_"
)

EXPERIMENT_01_DIR = (
    DATA_DIR
    / "water_extraction"
    / "experiment_01_otsu"
)

EXPERIMENT_02_DIR = (
    DATA_DIR
    / "water_extraction"
    / "experiment_02_kmeans"
)

OUTPUT_DIR = (
    EXPERIMENT_02_DIR
    / "refined"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CLUSTER_MAP_PATH = (
    EXPERIMENT_02_DIR
    / "kmeans_cluster_map.png"
)

ORIGINAL_KMEANS_MASK_PATH = (
    EXPERIMENT_02_DIR
    / "kmeans_water_mask.png"
)

OTSU_MASK_PATH = (
    EXPERIMENT_01_DIR
    / "HH_VV_fused_water_mask.png"
)

HH_DB_PATH = (
    DATA_DIR
    / "results_all"
    / "HH_intensity_db.png"
)

# 根据聚类中心和空间分布选择
WATER_CLUSTERS = [1, 4]

PREVIEW_STEP = 4

FIGURE_DPI = 200

WATER_CMAP = ListedColormap([
    "#F2F2F2",
    "#0066CC",
])


# ==================================================
# 2. 中文字体
# ==================================================
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Arial Unicode MS",
    "DejaVu Sans",
]

plt.rcParams["axes.unicode_minus"] = False


def configure_slc_axes(axis, width, height):
    """保持原始像元比例并标注SLC斜距坐标。"""
    axis.set_xlim(0, width)
    axis.set_ylim(height, 0)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("距离向像元", fontsize=9)
    axis.set_ylabel("方位向像元", fontsize=9)
    axis.tick_params(axis="both", labelsize=8)


# ==================================================
# 3. 读取原始聚类标签
# ==================================================
if not CLUSTER_MAP_PATH.exists():
    raise FileNotFoundError(
        f"没有找到聚类图：{CLUSTER_MAP_PATH}"
    )

# P模式PNG保存的是原始Cluster编号
cluster_image = Image.open(
    CLUSTER_MAP_PATH
)

cluster_map = np.asarray(
    cluster_image,
    dtype=np.uint8,
)

print("=" * 70)
print("实验二优化：多水体类别融合")
print("=" * 70)
print(f"聚类图尺寸：{cluster_map.shape}")
print(
    f"存在的类别："
    f"{np.unique(cluster_map).tolist()}"
)
print(
    f"选定水体类别：{WATER_CLUSTERS}"
)


# ==================================================
# 4. 融合Cluster 1和Cluster 4
# ==================================================
refined_mask = np.isin(
    cluster_map,
    WATER_CLUSTERS,
)

raw_ratio = (
    refined_mask.mean() * 100.0
)

print(
    f"融合前候选水体比例："
    f"{raw_ratio:.2f}%"
)


# ==================================================
# 5. 形态学处理
# ==================================================
refined_mask = binary_opening(
    refined_mask,
    structure=np.ones(
        (3, 3),
        dtype=bool,
    ),
    iterations=1,
)

refined_mask = binary_closing(
    refined_mask,
    structure=np.ones(
        (5, 5),
        dtype=bool,
    ),
    iterations=1,
)

refined_ratio = (
    refined_mask.mean() * 100.0
)

print(
    f"后处理水体比例："
    f"{refined_ratio:.2f}%"
)


# ==================================================
# 6. 读取实验一和原实验二结果
# ==================================================
otsu_mask = (
    np.asarray(
        Image.open(
            OTSU_MASK_PATH
        ).convert("L")
    ) > 0
)

original_kmeans_mask = (
    np.asarray(
        Image.open(
            ORIGINAL_KMEANS_MASK_PATH
        ).convert("L")
    ) > 0
)


# ==================================================
# 7. 与Otsu结果比较
# ==================================================
intersection = (
    otsu_mask & refined_mask
)

union = (
    otsu_mask | refined_mask
)

otsu_only = (
    otsu_mask & ~refined_mask
)

kmeans_only = (
    refined_mask & ~otsu_mask
)

agreement_iou = (
    intersection.sum()
    / max(union.sum(), 1)
)

intersection_ratio = (
    intersection.mean() * 100.0
)

otsu_only_ratio = (
    otsu_only.mean() * 100.0
)

kmeans_only_ratio = (
    kmeans_only.mean() * 100.0
)

print("\n优化结果与Otsu比较：")
print(
    f"共同提取比例："
    f"{intersection_ratio:.2f}%"
)
print(
    f"仅Otsu提取比例："
    f"{otsu_only_ratio:.2f}%"
)
print(
    f"仅优化K-means提取比例："
    f"{kmeans_only_ratio:.2f}%"
)
print(
    f"方法间IoU："
    f"{agreement_iou:.4f}"
)


# ==================================================
# 8. 保存优化水体掩膜
# ==================================================
refined_mask_path = (
    OUTPUT_DIR
    / "kmeans_clusters_1_4_water_mask.png"
)

Image.fromarray(
    refined_mask.astype(np.uint8) * 255
).save(
    refined_mask_path
)

print(f"已保存：{refined_mask_path.name}")


# ==================================================
# 9. 生成差异图
# ==================================================
# 0：两种方法都未提取
# 1：共同提取
# 2：仅Otsu提取
# 3：仅优化K-means提取
difference_map = np.zeros(
    cluster_map.shape,
    dtype=np.uint8,
)

difference_map[intersection] = 1
difference_map[otsu_only] = 2
difference_map[kmeans_only] = 3

difference_palette = [
    245, 245, 245,   # 背景
    0, 102, 204,     # 共同提取
    230, 159, 0,     # 仅Otsu
    204, 0, 153,     # 仅K-means
]

difference_palette.extend(
    [0] * (
        768 - len(difference_palette)
    )
)

difference_image = Image.fromarray(
    difference_map,
    mode="P",
)

difference_image.putpalette(
    difference_palette
)

difference_path = (
    OUTPUT_DIR
    / "refined_kmeans_vs_otsu.png"
)

difference_image.save(
    difference_path
)

print(f"已保存：{difference_path.name}")


# ==================================================
# 10. 生成水体叠加图
# ==================================================
hh_gray = np.asarray(
    Image.open(
        HH_DB_PATH
    ).convert("L")
)

overlay = np.repeat(
    hh_gray[:, :, None],
    3,
    axis=2,
)

water_color = np.array(
    [20, 110, 255],
    dtype=np.float32,
)

alpha = 0.65

for channel in range(3):
    layer = overlay[:, :, channel]

    original_values = layer[
        refined_mask
    ].astype(np.float32)

    layer[refined_mask] = np.clip(
        (1.0 - alpha) * original_values
        + alpha * water_color[channel],
        0,
        255,
    ).astype(np.uint8)

overlay_path = (
    OUTPUT_DIR
    / "refined_kmeans_water_overlay.png"
)

Image.fromarray(
    overlay
).save(
    overlay_path
)

print(f"已保存：{overlay_path.name}")


# ==================================================
# 11. 生成四图对比
# ==================================================
step = PREVIEW_STEP

original_preview = original_kmeans_mask[
    ::step,
    ::step,
]

refined_preview = refined_mask[
    ::step,
    ::step,
]

overlay_preview = overlay[
    ::step,
    ::step,
]

difference_preview = (
    difference_image.resize(
        (
            cluster_map.shape[1] // step,
            cluster_map.shape[0] // step,
        ),
        resample=Image.Resampling.NEAREST,
    ).convert("RGB")
)

fig, axes = plt.subplots(
    1,
    4,
    figsize=(22, 10),
    constrained_layout=True,
)

height, width = cluster_map.shape

axes[0].imshow(
    original_preview,
    cmap=WATER_CMAP,
    vmin=0,
    vmax=1,
    interpolation="nearest",
    extent=(0, width, height, 0),
    aspect="equal",
)
axes[0].set_title(
    "原K-means结果\n仅Cluster 1"
)
configure_slc_axes(axes[0], width, height)

axes[1].imshow(
    refined_preview,
    cmap=WATER_CMAP,
    vmin=0,
    vmax=1,
    interpolation="nearest",
    extent=(0, width, height, 0),
    aspect="equal",
)
axes[1].set_title(
    "优化K-means结果\nCluster 1 + Cluster 4"
)
configure_slc_axes(axes[1], width, height)

axes[2].imshow(
    overlay_preview,
    extent=(0, width, height, 0),
    aspect="equal",
)
axes[2].set_title(
    f"优化后的水体叠加图\n"
    f"候选水体比例={refined_ratio:.2f}%"
)
configure_slc_axes(axes[2], width, height)

axes[3].imshow(
    difference_preview,
    extent=(0, width, height, 0),
    aspect="equal",
)
axes[3].set_title(
    f"优化K-means与Otsu差异\n"
    f"方法间IoU={agreement_iou:.3f}"
)
configure_slc_axes(axes[3], width, height)

legend_elements = [
    Patch(
        facecolor=(0/255, 102/255, 204/255),
        label="共同提取",
    ),
    Patch(
        facecolor=(230/255, 159/255, 0/255),
        label="仅Otsu提取",
    ),
    Patch(
        facecolor=(204/255, 0/255, 153/255),
        label="仅优化K-means提取",
    ),
]

water_legend = fig.legend(
    handles=[
        Patch(
            facecolor="#F2F2F2",
            edgecolor="#666666",
            label="非候选水体",
        ),
        Patch(
            facecolor="#0066CC",
            label="候选水体（蓝色叠加区域）",
        ),
    ],
    loc="lower center",
    bbox_to_anchor=(0.28, 0.012),
    ncol=2,
    fontsize=9,
    title="水体分类说明",
    title_fontsize=9,
    frameon=True,
)
water_legend.get_frame().set_alpha(0.95)

difference_legend = fig.legend(
    handles=legend_elements,
    loc="lower center",
    bbox_to_anchor=(0.73, 0.012),
    ncol=3,
    fontsize=9,
    title="方法差异说明",
    title_fontsize=9,
    frameon=True,
)
difference_legend.get_frame().set_alpha(0.95)

fig.suptitle(
    "全极化K-means水体类别优化",
    fontsize=18,
    y=1.02,
)

fig.text(
    0.5,
    -0.018,
    "说明：优化结果融合Cluster 1与Cluster 4；"
    "候选水体比例为影像像元比例；"
    "IoU表示优化K-means与Otsu结果的一致程度，不代表真实分类精度。",
    ha="center",
    fontsize=10,
)

comparison_path = (
    OUTPUT_DIR
    / "experiment_02b_refined_comparison_landscape.png"
)

fig.savefig(
    comparison_path,
    dpi=FIGURE_DPI,
    bbox_inches="tight",
)

legacy_comparison_path = (
    OUTPUT_DIR
    / "experiment_02b_refined_comparison.png"
)

fig.savefig(
    legacy_comparison_path,
    dpi=FIGURE_DPI,
    bbox_inches="tight",
)

plt.close(fig)

print(f"已保存：{comparison_path.name}")
print(f"兼容旧文件名：{legacy_comparison_path.name}")


# ==================================================
# 12. 保存统计结果
# ==================================================
report_path = (
    OUTPUT_DIR
    / "experiment_02b_results.txt"
)

with report_path.open(
    "w",
    encoding="utf-8",
) as file:
    file.write(
        "实验二优化：全极化K-means"
        "多水体类别融合\n\n"
    )

    file.write(
        f"水体类别：{WATER_CLUSTERS}\n"
    )

    file.write(
        f"形态学处理前比例："
        f"{raw_ratio:.4f}%\n"
    )

    file.write(
        f"形态学处理后比例："
        f"{refined_ratio:.4f}%\n\n"
    )

    file.write(
        f"与Otsu共同提取："
        f"{intersection_ratio:.4f}%\n"
    )

    file.write(
        f"仅Otsu提取："
        f"{otsu_only_ratio:.4f}%\n"
    )

    file.write(
        f"仅优化K-means提取："
        f"{kmeans_only_ratio:.4f}%\n"
    )

    file.write(
        f"方法间IoU："
        f"{agreement_iou:.6f}\n\n"
    )

    file.write(
        "Cluster 1表示极低总后向散射水体；"
        "Cluster 4具有极低交叉极化和低RVI，"
        "结合空间形态判断为另一类候选水面。\n"
    )

    file.write(
        "方法间IoU只表示两种自动方法的"
        "一致程度，不代表真实分类精度。\n"
    )

print(f"已保存：{report_path.name}")

del overlay
del cluster_map
del refined_mask
gc.collect()

print("\n" + "=" * 70)
print("实验二优化完成")
print(f"输出目录：{OUTPUT_DIR}")
print("=" * 70)
