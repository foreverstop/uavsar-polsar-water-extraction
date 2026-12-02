import csv
import gc
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from PIL import Image
from scipy.ndimage import (
    binary_closing,
    binary_opening,
    uniform_filter,
)
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler


# ==================================================
# 1. 路径与参数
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

OUTPUT_DIR = (
    DATA_DIR
    / "water_extraction"
    / "experiment_02_kmeans"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

ROWS = 8333
COLS = 4950

POLARIZATIONS = ["HH", "HV", "VH", "VV"]

SEGMENT = "s1"
DOWNSAMPLE = "2x8"

BLOCK_ROWS = 300
FILTER_SIZE = 5
SAMPLE_STEP = 20
PREVIEW_STEP = 4

N_CLUSTERS = 5
RANDOM_STATE = 42

EPSILON = np.float32(1e-10)

FEATURE_NAMES = [
    "HH_dB",
    "VV_dB",
    "Cross_dB",
    "HH_minus_VV_dB",
    "Cross_minus_VV_dB",
    "Span_dB",
    "RVI",
    "Pauli_R_fraction",
    "Pauli_G_fraction",
    "Pauli_B_fraction",
]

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


def configure_slc_axes(axis):
    """保持原始像元比例并标注SLC斜距坐标。"""
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("距离向像元", fontsize=9)
    axis.set_ylabel("方位向像元", fontsize=9)
    axis.tick_params(axis="both", labelsize=8)


def add_pauli_legend(axis):
    """说明Pauli RGB三个颜色分量的物理含义。"""
    legend = axis.legend(
        handles=[
            Patch(color="red", label="R：双次散射"),
            Patch(color="green", label="G：体散射"),
            Patch(color="blue", label="B：表面散射"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=3,
        fontsize=8,
        frameon=True,
        title="Pauli RGB分量",
        title_fontsize=8,
    )
    legend.get_frame().set_alpha(0.95)


# ==================================================
# 3. 查找并读取四个SLC文件
# ==================================================
def find_slc_file(polarization):
    pattern = (
        f"*L090{polarization}*"
        f"{SEGMENT}_{DOWNSAMPLE}.slc"
    )

    matches = sorted(
        DATA_DIR.glob(pattern)
    )

    if len(matches) == 0:
        raise FileNotFoundError(
            f"没有找到{polarization}文件：{pattern}"
        )

    if len(matches) > 1:
        names = "\n".join(
            path.name for path in matches
        )

        raise RuntimeError(
            f"找到多个{polarization}文件：\n{names}"
        )

    return matches[0]


slc_paths = {
    pol: find_slc_file(pol)
    for pol in POLARIZATIONS
}

slc = {
    pol: np.memmap(
        path,
        dtype="<c8",
        mode="r",
        shape=(ROWS, COLS),
    )
    for pol, path in slc_paths.items()
}

print("=" * 70)
print("实验二：基于全极化多特征的K-means水体提取")
print("=" * 70)

for pol, path in slc_paths.items():
    print(f"{pol}：{path.name}")


# ==================================================
# 4. 特征计算函数
# ==================================================
def complex_power(array):
    return (
        array.real ** 2
        + array.imag ** 2
    ).astype(np.float32)


def power_to_db(power):
    return (
        10.0
        * np.log10(power + EPSILON)
    ).astype(np.float32)


def compute_feature_block(
    start_row,
    end_row,
):
    """
    读取带有上下边界重叠的影像块，
    在功率域进行5×5平滑，再计算全极化特征。
    """
    margin = FILTER_SIZE // 2

    extended_start = max(
        0,
        start_row - margin,
    )

    extended_end = min(
        ROWS,
        end_row + margin,
    )

    hh = np.asarray(
        slc["HH"][
            extended_start:extended_end, :
        ]
    )

    hv = np.asarray(
        slc["HV"][
            extended_start:extended_end, :
        ]
    )

    vh = np.asarray(
        slc["VH"][
            extended_start:extended_end, :
        ]
    )

    vv = np.asarray(
        slc["VV"][
            extended_start:extended_end, :
        ]
    )

    # 各极化通道功率
    ihh = uniform_filter(
        complex_power(hh),
        size=FILTER_SIZE,
        mode="nearest",
    )

    ihv = uniform_filter(
        complex_power(hv),
        size=FILTER_SIZE,
        mode="nearest",
    )

    ivh = uniform_filter(
        complex_power(vh),
        size=FILTER_SIZE,
        mode="nearest",
    )

    ivv = uniform_filter(
        complex_power(vv),
        size=FILTER_SIZE,
        mode="nearest",
    )

    # 交叉极化平均功率
    cross = 0.5 * (
        ihv + ivh
    )

    # Span
    span = (
        ihh + ivv + ihv + ivh
    )

    # RVI
    rvi = (
        8.0 * cross
        / (
            ihh
            + ivv
            + 2.0 * cross
            + EPSILON
        )
    )

    rvi = np.clip(
        rvi,
        0.0,
        1.0,
    ).astype(np.float32)

    # Pauli功率分量
    pauli_r = uniform_filter(
        0.5 * complex_power(hh - vv),
        size=FILTER_SIZE,
        mode="nearest",
    )

    pauli_g = uniform_filter(
        0.5 * complex_power(hv + vh),
        size=FILTER_SIZE,
        mode="nearest",
    )

    pauli_b = uniform_filter(
        0.5 * complex_power(hh + vv),
        size=FILTER_SIZE,
        mode="nearest",
    )

    pauli_sum = (
        pauli_r
        + pauli_g
        + pauli_b
        + EPSILON
    )

    pauli_r_fraction = (
        pauli_r / pauli_sum
    )

    pauli_g_fraction = (
        pauli_g / pauli_sum
    )

    pauli_b_fraction = (
        pauli_b / pauli_sum
    )

    # dB及极化差值
    hh_db = power_to_db(ihh)
    vv_db = power_to_db(ivv)
    cross_db = power_to_db(cross)
    span_db = power_to_db(span)

    hh_minus_vv_db = (
        hh_db - vv_db
    )

    cross_minus_vv_db = (
        cross_db - vv_db
    )

    # 将全部特征组合起来
    features = np.stack(
        [
            hh_db,
            vv_db,
            cross_db,
            hh_minus_vv_db,
            cross_minus_vv_db,
            span_db,
            rvi,
            pauli_r_fraction,
            pauli_g_fraction,
            pauli_b_fraction,
        ],
        axis=-1,
    ).astype(np.float32)

    # 去除为了滤波读取的重叠行
    crop_start = (
        start_row - extended_start
    )

    crop_end = (
        crop_start
        + end_row
        - start_row
    )

    features = features[
        crop_start:crop_end, :, :
    ]

    return features


# ==================================================
# 5. 抽样构建K-means训练数据
# ==================================================
print("\n正在抽样构建全极化特征……")

sample_blocks = []

for start_row in range(
    0,
    ROWS,
    BLOCK_ROWS,
):
    end_row = min(
        start_row + BLOCK_ROWS,
        ROWS,
    )

    features = compute_feature_block(
        start_row,
        end_row,
    )

    sampled = features[
        ::SAMPLE_STEP,
        ::SAMPLE_STEP,
        :
    ].reshape(
        -1,
        len(FEATURE_NAMES),
    )

    valid = np.all(
        np.isfinite(sampled),
        axis=1,
    )

    sample_blocks.append(
        sampled[valid]
    )

    print(
        f"\r抽样进度：{end_row}/{ROWS}行",
        end="",
        flush=True,
    )

    del features
    del sampled
    gc.collect()

print()

sample_features = np.concatenate(
    sample_blocks,
    axis=0,
)

del sample_blocks
gc.collect()

print(
    f"训练样本数：{sample_features.shape[0]:,}"
)

print(
    f"特征数量：{sample_features.shape[1]}"
)


# ==================================================
# 6. 异常值裁剪和标准化
# ==================================================
clip_low = np.percentile(
    sample_features,
    0.5,
    axis=0,
)

clip_high = np.percentile(
    sample_features,
    99.5,
    axis=0,
)

sample_features = np.clip(
    sample_features,
    clip_low,
    clip_high,
)

scaler = StandardScaler()

sample_standardized = (
    scaler.fit_transform(
        sample_features
    )
)


# ==================================================
# 7. 训练MiniBatch K-means
# ==================================================
print(
    f"\n正在训练{N_CLUSTERS}类别K-means……"
)

kmeans = MiniBatchKMeans(
    n_clusters=N_CLUSTERS,
    random_state=RANDOM_STATE,
    batch_size=8192,
    n_init=10,
    max_iter=300,
)

sample_labels = kmeans.fit_predict(
    sample_standardized
)

cluster_centers_raw = (
    scaler.inverse_transform(
        kmeans.cluster_centers_
    )
)

cluster_centers_standardized = (
    kmeans.cluster_centers_
)


# ==================================================
# 8. 自动识别候选水体类别
# ==================================================
# 水体通常表现为：
# HH低、VV低、交叉极化低、Span低，
# RVI相对较低。
water_scores = (
    cluster_centers_standardized[:, 0]
    + cluster_centers_standardized[:, 1]
    + cluster_centers_standardized[:, 2]
    + cluster_centers_standardized[:, 5]
    + 0.5
    * cluster_centers_standardized[:, 6]
)

water_cluster = int(
    np.argmin(water_scores)
)

print(
    f"自动识别的候选水体类别："
    f"Cluster {water_cluster}"
)


# ==================================================
# 9. 输出各聚类中心
# ==================================================
print("\n各聚类中心：")

for cluster_id in range(N_CLUSTERS):
    count = int(
        np.sum(
            sample_labels == cluster_id
        )
    )

    ratio = (
        count
        / sample_labels.size
        * 100.0
    )

    center = (
        cluster_centers_raw[cluster_id]
    )

    marker = (
        "  <-- 候选水体"
        if cluster_id == water_cluster
        else ""
    )

    print(
        f"\nCluster {cluster_id}"
        f"（样本比例{ratio:.2f}%）"
        f"{marker}"
    )

    print(
        f"  HH：{center[0]:.2f} dB"
    )
    print(
        f"  VV：{center[1]:.2f} dB"
    )
    print(
        f"  Cross：{center[2]:.2f} dB"
    )
    print(
        f"  Span：{center[5]:.2f} dB"
    )
    print(
        f"  RVI：{center[6]:.3f}"
    )


# ==================================================
# 10. 分块预测整幅影像
# ==================================================
print("\n正在进行整幅影像聚类……")

cluster_map = np.empty(
    (ROWS, COLS),
    dtype=np.uint8,
)

for start_row in range(
    0,
    ROWS,
    BLOCK_ROWS,
):
    end_row = min(
        start_row + BLOCK_ROWS,
        ROWS,
    )

    features = compute_feature_block(
        start_row,
        end_row,
    )

    height = (
        end_row - start_row
    )

    flat_features = features.reshape(
        -1,
        len(FEATURE_NAMES),
    )

    flat_features = np.clip(
        flat_features,
        clip_low,
        clip_high,
    )

    standardized = scaler.transform(
        flat_features
    )

    predicted = kmeans.predict(
        standardized
    )

    cluster_map[
        start_row:end_row, :
    ] = predicted.reshape(
        height,
        COLS,
    ).astype(np.uint8)

    print(
        f"\r聚类进度：{end_row}/{ROWS}行",
        end="",
        flush=True,
    )

    del features
    del flat_features
    del standardized
    del predicted
    gc.collect()

print()


# ==================================================
# 11. 提取水体类别并进行形态学处理
# ==================================================
raw_water_mask = (
    cluster_map == water_cluster
)

raw_water_ratio = (
    raw_water_mask.mean() * 100.0
)

print(
    f"\nK-means原始候选水体比例："
    f"{raw_water_ratio:.2f}%"
)

opening_structure = np.ones(
    (3, 3),
    dtype=bool,
)

water_mask = binary_opening(
    raw_water_mask,
    structure=opening_structure,
    iterations=1,
)

closing_structure = np.ones(
    (5, 5),
    dtype=bool,
)

water_mask = binary_closing(
    water_mask,
    structure=closing_structure,
    iterations=1,
)

final_water_ratio = (
    water_mask.mean() * 100.0
)

print(
    f"K-means后处理水体比例："
    f"{final_water_ratio:.2f}%"
)


# ==================================================
# 12. 保存聚类图
# ==================================================
# Cluster颜色表，候选水体类别会强制设为蓝色
colors = [
    (230, 159, 0),
    (0, 158, 115),
    (204, 121, 167),
    (213, 94, 0),
    (86, 180, 233),
]

colors[water_cluster] = (
    0,
    90,
    220,
)

palette = []

for color in colors:
    palette.extend(color)

palette.extend(
    [0] * (768 - len(palette))
)

cluster_image = Image.fromarray(
    cluster_map,
    mode="P",
)

cluster_image.putpalette(
    palette
)

cluster_path = (
    OUTPUT_DIR
    / "kmeans_cluster_map.png"
)

cluster_image.save(
    cluster_path
)

water_mask_path = (
    OUTPUT_DIR
    / "kmeans_water_mask.png"
)

Image.fromarray(
    water_mask.astype(np.uint8) * 255
).save(
    water_mask_path
)

print(f"已保存：{cluster_path.name}")
print(f"已保存：{water_mask_path.name}")


# ==================================================
# 13. 读取实验一结果并比较
# ==================================================
otsu_mask_path = (
    EXPERIMENT_01_DIR
    / "HH_VV_fused_water_mask.png"
)

if not otsu_mask_path.exists():
    raise FileNotFoundError(
        f"没有找到实验一掩膜：{otsu_mask_path}"
    )

otsu_mask = (
    np.asarray(
        Image.open(
            otsu_mask_path
        ).convert("L")
    ) > 0
)

if otsu_mask.shape != (
    ROWS,
    COLS,
):
    raise ValueError(
        "实验一掩膜尺寸与当前影像不一致。"
    )

intersection = (
    otsu_mask & water_mask
)

union = (
    otsu_mask | water_mask
)

otsu_only = (
    otsu_mask & ~water_mask
)

kmeans_only = (
    water_mask & ~otsu_mask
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

print("\n与实验一Otsu结果比较：")
print(
    f"两种方法共同提取："
    f"{intersection_ratio:.2f}%"
)
print(
    f"仅Otsu提取："
    f"{otsu_only_ratio:.2f}%"
)
print(
    f"仅K-means提取："
    f"{kmeans_only_ratio:.2f}%"
)
print(
    f"方法间IoU："
    f"{agreement_iou:.4f}"
)


# ==================================================
# 14. 保存方法差异图
# ==================================================
# 0：两者都不是水体
# 1：两种方法共同提取
# 2：仅Otsu提取
# 3：仅K-means提取
difference_map = np.zeros(
    (ROWS, COLS),
    dtype=np.uint8,
)

difference_map[intersection] = 1
difference_map[otsu_only] = 2
difference_map[kmeans_only] = 3

difference_palette = [
    245, 245, 245,   # 0：背景
    0, 102, 204,     # 1：共同提取，蓝色
    230, 159, 0,     # 2：仅Otsu，橙色
    204, 0, 153,     # 3：仅K-means，紫红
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
    / "otsu_kmeans_difference.png"
)

difference_image.save(
    difference_path
)

print(f"已保存：{difference_path.name}")


# ==================================================
# 15. 生成K-means水体叠加图
# ==================================================
hh_db_path = (
    DATA_DIR
    / "results_all"
    / "HH_intensity_db.png"
)

if not hh_db_path.exists():
    raise FileNotFoundError(
        f"没有找到HH dB显示图：{hh_db_path}"
    )

hh_gray = np.asarray(
    Image.open(
        hh_db_path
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

    original = layer[
        water_mask
    ].astype(np.float32)

    layer[water_mask] = np.clip(
        (1.0 - alpha) * original
        + alpha * water_color[channel],
        0,
        255,
    ).astype(np.uint8)

overlay_path = (
    OUTPUT_DIR
    / "kmeans_water_overlay.png"
)

Image.fromarray(
    overlay
).save(
    overlay_path
)

print(f"已保存：{overlay_path.name}")


# ==================================================
# 16. 保存聚类中心CSV
# ==================================================
centers_path = (
    OUTPUT_DIR
    / "cluster_centers.csv"
)

with centers_path.open(
    "w",
    newline="",
    encoding="utf-8-sig",
) as file:
    writer = csv.writer(file)

    writer.writerow(
        [
            "Cluster",
            "是否候选水体",
            "WaterScore",
        ]
        + FEATURE_NAMES
    )

    for cluster_id in range(
        N_CLUSTERS
    ):
        writer.writerow(
            [
                cluster_id,
                (
                    "是"
                    if cluster_id
                    == water_cluster
                    else "否"
                ),
                float(
                    water_scores[cluster_id]
                ),
            ]
            + cluster_centers_raw[
                cluster_id
            ].tolist()
        )

print(f"已保存：{centers_path.name}")


# ==================================================
# 17. 生成实验二综合图
# ==================================================
print("正在生成实验二综合图……")

cluster_preview = cluster_map[
    ::PREVIEW_STEP,
    ::PREVIEW_STEP,
]

cluster_cmap = ListedColormap([
    np.asarray(color, dtype=np.float32) / 255.0
    for color in colors
])

cluster_norm = BoundaryNorm(
    np.arange(-0.5, N_CLUSTERS + 0.5, 1.0),
    N_CLUSTERS,
)

difference_preview = (
    difference_image.resize(
        (
            COLS // PREVIEW_STEP,
            ROWS // PREVIEW_STEP,
        ),
        resample=Image.Resampling.NEAREST,
    ).convert("RGB")
)

overlay_preview = overlay[
    ::PREVIEW_STEP,
    ::PREVIEW_STEP,
]

otsu_preview = otsu_mask[
    ::PREVIEW_STEP,
    ::PREVIEW_STEP,
]

kmeans_preview = water_mask[
    ::PREVIEW_STEP,
    ::PREVIEW_STEP,
]

pauli_path = (
    DATA_DIR
    / "results_rgb"
    / "pauli_rgb_enhanced.png"
)

pauli_is_rgb = pauli_path.exists()

if pauli_is_rgb:
    pauli_preview = Image.open(
        pauli_path
    ).resize(
        (
            COLS // PREVIEW_STEP,
            ROWS // PREVIEW_STEP,
        ),
        resample=Image.Resampling.LANCZOS,
    )
else:
    pauli_preview = Image.open(
        hh_db_path
    ).resize(
        (
            COLS // PREVIEW_STEP,
            ROWS // PREVIEW_STEP,
        ),
        resample=Image.Resampling.LANCZOS,
    )


fig, axes = plt.subplots(
    2,
    3,
    figsize=(18, 14),
    constrained_layout=True,
)

axes[0, 0].imshow(
    pauli_preview,
    extent=(0, COLS, ROWS, 0),
    aspect="equal",
)
axes[0, 0].set_title(
    (
        "Pauli RGB特征图"
        if pauli_is_rgb
        else "HH分贝参考图"
    )
)
configure_slc_axes(axes[0, 0])

if pauli_is_rgb:
    add_pauli_legend(axes[0, 0])

cluster_plot = axes[0, 1].imshow(
    cluster_preview,
    cmap=cluster_cmap,
    norm=cluster_norm,
    interpolation="nearest",
    extent=(0, COLS, ROWS, 0),
    aspect="equal",
)
axes[0, 1].set_title(
    f"K-means五类别聚类\n"
    f"Cluster {water_cluster}为候选水体"
)
configure_slc_axes(axes[0, 1])

cluster_colorbar = fig.colorbar(
    cluster_plot,
    ax=axes[0, 1],
    ticks=np.arange(N_CLUSTERS),
    fraction=0.046,
    pad=0.025,
)
cluster_colorbar.set_label("聚类类别", fontsize=9)
cluster_colorbar.ax.set_yticklabels([
    (
        f"Cluster {cluster_id}（候选水体）"
        if cluster_id == water_cluster
        else f"Cluster {cluster_id}"
    )
    for cluster_id in range(N_CLUSTERS)
])
cluster_colorbar.ax.tick_params(labelsize=8)

axes[0, 2].imshow(
    overlay_preview,
    extent=(0, COLS, ROWS, 0),
    aspect="equal",
)
axes[0, 2].set_title(
    f"K-means水体提取结果\n"
    f"比例={final_water_ratio:.2f}%"
)
configure_slc_axes(axes[0, 2])

axes[1, 0].imshow(
    otsu_preview,
    cmap=WATER_CMAP,
    vmin=0,
    vmax=1,
    interpolation="nearest",
    extent=(0, COLS, ROWS, 0),
    aspect="equal",
)
axes[1, 0].set_title(
    "实验一：Otsu融合结果"
)
configure_slc_axes(axes[1, 0])

axes[1, 1].imshow(
    kmeans_preview,
    cmap=WATER_CMAP,
    vmin=0,
    vmax=1,
    interpolation="nearest",
    extent=(0, COLS, ROWS, 0),
    aspect="equal",
)
axes[1, 1].set_title(
    "实验二：全极化K-means结果"
)
configure_slc_axes(axes[1, 1])

axes[1, 2].imshow(
    difference_preview,
    extent=(0, COLS, ROWS, 0),
    aspect="equal",
)
axes[1, 2].set_title(
    f"两种方法差异\n"
    f"方法间IoU={agreement_iou:.3f}"
)
configure_slc_axes(axes[1, 2])

legend_elements = [
    Patch(
        facecolor=(0/255, 102/255, 204/255),
        label="两种方法共同提取",
    ),
    Patch(
        facecolor=(230/255, 159/255, 0/255),
        label="仅Otsu提取",
    ),
    Patch(
        facecolor=(204/255, 0/255, 153/255),
        label="仅K-means提取",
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
    "全极化多特征K-means水体提取实验",
    fontsize=19,
    y=1.02,
)

fig.text(
    0.5,
    -0.018,
    "说明：水体比例为影像候选水体像元比例；"
    "IoU表示K-means与Otsu结果的一致程度，不代表真实分类精度；"
    "坐标为SLC斜距像元。",
    ha="center",
    fontsize=10,
)

comparison_path = (
    OUTPUT_DIR
    / "experiment_02_kmeans_comparison_landscape.png"
)

fig.savefig(
    comparison_path,
    dpi=FIGURE_DPI,
    bbox_inches="tight",
)

legacy_comparison_path = (
    OUTPUT_DIR
    / "experiment_02_kmeans_comparison.png"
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
# 18. 保存实验报告
# ==================================================
report_path = (
    OUTPUT_DIR
    / "experiment_02_results.txt"
)

with report_path.open(
    "w",
    encoding="utf-8",
) as file:
    file.write(
        "实验二：基于全极化多特征的"
        "K-means水体提取\n\n"
    )

    file.write(
        f"聚类数量：{N_CLUSTERS}\n"
    )

    file.write(
        f"候选水体类别："
        f"Cluster {water_cluster}\n"
    )

    file.write(
        f"K-means原始候选水体比例："
        f"{raw_water_ratio:.4f}%\n"
    )

    file.write(
        f"K-means后处理水体比例："
        f"{final_water_ratio:.4f}%\n\n"
    )

    file.write(
        f"与Otsu共同提取比例："
        f"{intersection_ratio:.4f}%\n"
    )

    file.write(
        f"仅Otsu提取比例："
        f"{otsu_only_ratio:.4f}%\n"
    )

    file.write(
        f"仅K-means提取比例："
        f"{kmeans_only_ratio:.4f}%\n"
    )

    file.write(
        f"两种方法间IoU："
        f"{agreement_iou:.6f}\n\n"
    )

    file.write(
        "注意：该IoU表示两种方法之间的"
        "一致程度，不是真实分类精度。\n"
    )

print(f"已保存：{report_path.name}")

print("\n" + "=" * 70)
print("实验二处理完成")
print(f"输出目录：{OUTPUT_DIR}")
print("=" * 70)
