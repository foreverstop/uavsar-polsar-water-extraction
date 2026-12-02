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
    uniform_filter,
)


# ==================================================
# 1. 参数设置
# ==================================================
DATA_DIR = Path(
    r"D:\学习文件\课程学习\现代遥感技术及应用"
    r"\UAVSAR\aklavi_25702_"
)

OUTPUT_DIR = (
    DATA_DIR
    / "water_extraction"
    / "experiment_01_otsu"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

ROWS = 8333
COLS = 4950

SEGMENT = "s1"
DOWNSAMPLE = "2x8"

BLOCK_ROWS = 500
SAMPLE_STEP = 10
PREVIEW_STEP = 4

EPSILON = np.float32(1e-10)

# 5×5均值滤波，抑制部分SAR斑点噪声
FILTER_SIZE = 5

FIGURE_DPI = 200

# 二值结果统一配色：浅灰为非候选水体，蓝色为候选水体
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


# ==================================================
# 3. 查找SLC文件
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


hh_path = find_slc_file("HH")
vv_path = find_slc_file("VV")

print("=" * 70)
print("实验一：基于HH和VV极化的Otsu水体提取")
print("=" * 70)
print(f"HH文件：{hh_path.name}")
print(f"VV文件：{vv_path.name}")


# ==================================================
# 4. Otsu自动阈值
# ==================================================
def otsu_threshold(values, bins=512):
    """
    根据一维有效样本计算Otsu阈值。
    """
    values = values[
        np.isfinite(values)
    ]

    if values.size == 0:
        raise ValueError("没有有效样本。")

    # 排除极端异常值，防止直方图范围过大
    lower, upper = np.percentile(
        values,
        [0.5, 99.5],
    )

    values = values[
        (values >= lower)
        & (values <= upper)
    ]

    histogram, edges = np.histogram(
        values,
        bins=bins,
        range=(lower, upper),
    )

    centers = (
        edges[:-1] + edges[1:]
    ) / 2.0

    histogram = histogram.astype(
        np.float64
    )

    weight_background = np.cumsum(
        histogram
    )

    weight_foreground = (
        histogram.sum()
        - weight_background
    )

    weighted_sum = np.cumsum(
        histogram * centers
    )

    total_weighted_sum = weighted_sum[-1]

    mean_background = np.divide(
        weighted_sum,
        weight_background,
        out=np.zeros_like(weighted_sum),
        where=weight_background > 0,
    )

    mean_foreground = np.divide(
        total_weighted_sum - weighted_sum,
        weight_foreground,
        out=np.zeros_like(weighted_sum),
        where=weight_foreground > 0,
    )

    between_class_variance = (
        weight_background
        * weight_foreground
        * (
            mean_background
            - mean_foreground
        ) ** 2
    )

    valid = (
        (weight_background > 0)
        & (weight_foreground > 0)
    )

    between_class_variance[
        ~valid
    ] = -1

    threshold_index = int(
        np.argmax(between_class_variance)
    )

    return float(
        centers[threshold_index]
    )


# ==================================================
# 5. 灰度拉伸
# ==================================================
def stretch_to_uint8(
    array,
    lower_percentile=1.0,
    upper_percentile=99.5,
):
    valid = array[
        np.isfinite(array)
    ]

    minimum, maximum = np.percentile(
        valid,
        [
            lower_percentile,
            upper_percentile,
        ],
    )

    normalized = (
        (array - minimum)
        / (maximum - minimum)
    )

    normalized = np.clip(
        normalized,
        0,
        1,
    )

    image = (
        normalized * 255
    ).astype(np.uint8)

    return image, float(minimum), float(maximum)


def configure_slc_axes(axis):
    """保持原始像元比例并标注SLC斜距坐标。"""
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("距离向像元", fontsize=9)
    axis.set_ylabel("方位向像元", fontsize=9)
    axis.tick_params(axis="both", labelsize=8)


def add_db_colorbar(
    fig,
    axis,
    image,
    minimum,
    maximum,
):
    """把8位显示灰度的刻度映射回实际dB范围。"""
    ticks = np.linspace(0.0, 255.0, 5)
    values = minimum + ticks / 255.0 * (maximum - minimum)

    colorbar = fig.colorbar(
        image,
        ax=axis,
        ticks=ticks,
        fraction=0.046,
        pad=0.025,
    )
    colorbar.ax.set_yticklabels([
        f"{value:.1f}"
        for value in values
    ])
    colorbar.set_label("滤波后强度（dB）", fontsize=9)
    colorbar.ax.tick_params(labelsize=8)


# ==================================================
# 6. 处理单个极化通道
# ==================================================
def process_polarization(
    polarization,
    slc_path,
):
    print("\n" + "-" * 70)
    print(f"正在处理{polarization}极化")
    print("-" * 70)

    slc = np.memmap(
        slc_path,
        dtype="<c8",
        mode="r",
        shape=(ROWS, COLS),
    )

    # 保存完整dB数据
    db_image = np.empty(
        (ROWS, COLS),
        dtype=np.float32,
    )

    # 分块计算dB
    for start_row in range(
        0,
        ROWS,
        BLOCK_ROWS,
    ):
        end_row = min(
            start_row + BLOCK_ROWS,
            ROWS,
        )

        block = np.asarray(
            slc[start_row:end_row, :]
        )

        intensity = (
            block.real ** 2
            + block.imag ** 2
        )

        db_image[
            start_row:end_row, :
        ] = 10.0 * np.log10(
            intensity + EPSILON
        )

        print(
            f"\r{polarization}计算dB："
            f"{end_row}/{ROWS}行",
            end="",
            flush=True,
        )

    print()

    del slc
    gc.collect()

    # 进行5×5均值滤波
    print(
        f"正在对{polarization}进行"
        f"{FILTER_SIZE}×{FILTER_SIZE}平滑……"
    )

    filtered_db = uniform_filter(
        db_image,
        size=FILTER_SIZE,
        mode="nearest",
    ).astype(np.float32)

    del db_image
    gc.collect()

    # 抽样计算Otsu阈值
    threshold_sample = filtered_db[
        ::SAMPLE_STEP,
        ::SAMPLE_STEP
    ]

    threshold = otsu_threshold(
        threshold_sample
    )

    print(
        f"{polarization} Otsu阈值："
        f"{threshold:.4f} dB"
    )

    # 水体通常属于低后向散射区域
    water_mask = (
        filtered_db < threshold
    )

    water_ratio = (
        water_mask.mean() * 100.0
    )

    print(
        f"{polarization}初始水体比例："
        f"{water_ratio:.2f}%"
    )

    (
        gray_image,
        display_min,
        display_max,
    ) = stretch_to_uint8(
        filtered_db
    )

    del filtered_db
    gc.collect()

    return {
        "polarization": polarization,
        "threshold": threshold,
        "mask": water_mask,
        "gray": gray_image,
        "display_min": display_min,
        "display_max": display_max,
        "initial_ratio": water_ratio,
    }


# ==================================================
# 7. 分别处理HH和VV
# ==================================================
hh_result = process_polarization(
    "HH",
    hh_path,
)

vv_result = process_polarization(
    "VV",
    vv_path,
)


# ==================================================
# 8. HH与VV融合
# ==================================================
print("\n正在融合HH和VV水体结果……")

# 同时满足HH和VV低散射条件，
# 可以减少部分陆地和阴影误判
fused_mask = (
    hh_result["mask"]
    & vv_result["mask"]
)

initial_fused_ratio = (
    fused_mask.mean() * 100.0
)

print(
    f"融合后、形态学处理前的水体比例："
    f"{initial_fused_ratio:.2f}%"
)


# ==================================================
# 9. 形态学后处理
# ==================================================
print("正在进行形态学后处理……")

# 3×3开运算：去除孤立小噪声
opening_structure = np.ones(
    (3, 3),
    dtype=bool,
)

cleaned_mask = binary_opening(
    fused_mask,
    structure=opening_structure,
    iterations=1,
)

del fused_mask
gc.collect()

# 5×5闭运算：连接邻近水体像元和小间断
closing_structure = np.ones(
    (5, 5),
    dtype=bool,
)

cleaned_mask = binary_closing(
    cleaned_mask,
    structure=closing_structure,
    iterations=1,
)

final_water_ratio = (
    cleaned_mask.mean() * 100.0
)

print(
    f"最终水体比例："
    f"{final_water_ratio:.2f}%"
)


# ==================================================
# 10. 保存二值掩膜
# ==================================================
hh_mask_path = (
    OUTPUT_DIR
    / "HH_otsu_water_mask.png"
)

vv_mask_path = (
    OUTPUT_DIR
    / "VV_otsu_water_mask.png"
)

fused_mask_path = (
    OUTPUT_DIR
    / "HH_VV_fused_water_mask.png"
)

Image.fromarray(
    hh_result["mask"].astype(
        np.uint8
    ) * 255
).save(
    hh_mask_path
)

Image.fromarray(
    vv_result["mask"].astype(
        np.uint8
    ) * 255
).save(
    vv_mask_path
)

Image.fromarray(
    cleaned_mask.astype(
        np.uint8
    ) * 255
).save(
    fused_mask_path
)

print(f"已保存：{hh_mask_path.name}")
print(f"已保存：{vv_mask_path.name}")
print(f"已保存：{fused_mask_path.name}")


# ==================================================
# 11. 生成水体叠加图
# ==================================================
print("正在生成水体叠加图……")

# 以HH灰度图为底图
overlay = np.repeat(
    hh_result["gray"][:, :, None],
    3,
    axis=2,
)

# 使用蓝色半透明叠加水体
blue_color = np.array(
    [20, 110, 255],
    dtype=np.float32,
)

alpha = 0.65

for channel in range(3):
    layer = overlay[:, :, channel]

    original_values = layer[
        cleaned_mask
    ].astype(np.float32)

    enhanced_values = (
        (1.0 - alpha) * original_values
        + alpha * blue_color[channel]
    )

    layer[cleaned_mask] = np.clip(
        enhanced_values,
        0,
        255,
    ).astype(np.uint8)

overlay_path = (
    OUTPUT_DIR
    / "water_extraction_overlay.png"
)

Image.fromarray(overlay).save(
    overlay_path
)

print(f"已保存：{overlay_path.name}")


# ==================================================
# 12. 生成综合对比图
# ==================================================
print("正在生成综合对比图……")

step = PREVIEW_STEP

hh_gray_preview = hh_result["gray"][
    ::step,
    ::step,
]

vv_gray_preview = vv_result["gray"][
    ::step,
    ::step,
]

hh_mask_preview = hh_result["mask"][
    ::step,
    ::step,
]

vv_mask_preview = vv_result["mask"][
    ::step,
    ::step,
]

cleaned_mask_preview = cleaned_mask[
    ::step,
    ::step,
]

overlay_preview = overlay[
    ::step,
    ::step,
]


fig, axes = plt.subplots(
    2,
    3,
    figsize=(18, 14),
    constrained_layout=True,
)

hh_db_plot = axes[0, 0].imshow(
    hh_gray_preview,
    cmap="gray",
    vmin=0,
    vmax=255,
    extent=(0, COLS, ROWS, 0),
    aspect="equal",
)
axes[0, 0].set_title(
    "HH滤波后dB图"
)
configure_slc_axes(axes[0, 0])
add_db_colorbar(
    fig,
    axes[0, 0],
    hh_db_plot,
    hh_result["display_min"],
    hh_result["display_max"],
)

vv_db_plot = axes[0, 1].imshow(
    vv_gray_preview,
    cmap="gray",
    vmin=0,
    vmax=255,
    extent=(0, COLS, ROWS, 0),
    aspect="equal",
)
axes[0, 1].set_title(
    "VV滤波后dB图"
)
configure_slc_axes(axes[0, 1])
add_db_colorbar(
    fig,
    axes[0, 1],
    vv_db_plot,
    vv_result["display_min"],
    vv_result["display_max"],
)

axes[0, 2].imshow(
    overlay_preview,
    extent=(0, COLS, ROWS, 0),
    aspect="equal",
)
axes[0, 2].set_title(
    "融合水体提取结果"
)
configure_slc_axes(axes[0, 2])

axes[1, 0].imshow(
    hh_mask_preview,
    cmap=WATER_CMAP,
    vmin=0,
    vmax=1,
    interpolation="nearest",
    extent=(0, COLS, ROWS, 0),
    aspect="equal",
)
axes[1, 0].set_title(
    f"HH阈值结果\n"
    f"T={hh_result['threshold']:.2f} dB"
)
configure_slc_axes(axes[1, 0])

axes[1, 1].imshow(
    vv_mask_preview,
    cmap=WATER_CMAP,
    vmin=0,
    vmax=1,
    interpolation="nearest",
    extent=(0, COLS, ROWS, 0),
    aspect="equal",
)
axes[1, 1].set_title(
    f"VV阈值结果\n"
    f"T={vv_result['threshold']:.2f} dB"
)
configure_slc_axes(axes[1, 1])

axes[1, 2].imshow(
    cleaned_mask_preview,
    cmap=WATER_CMAP,
    vmin=0,
    vmax=1,
    interpolation="nearest",
    extent=(0, COLS, ROWS, 0),
    aspect="equal",
)
axes[1, 2].set_title(
    f"HH与VV融合掩膜\n"
    f"水体比例={final_water_ratio:.2f}%"
)
configure_slc_axes(axes[1, 2])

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
    bbox_to_anchor=(0.5, 0.015),
    ncol=2,
    frameon=True,
    fontsize=10,
    title="水体分类说明",
    title_fontsize=10,
)
water_legend.get_frame().set_alpha(0.95)

fig.suptitle(
    "基于HH和VV极化的Otsu水体提取",
    fontsize=19,
    y=1.02,
)

fig.text(
    0.5,
    -0.015,
    f"说明：采用{FILTER_SIZE}×{FILTER_SIZE}均值滤波；"
    "融合掩膜为HH与VV低散射结果的交集；"
    "坐标为SLC斜距像元，未进行地理编码。",
    ha="center",
    fontsize=10,
)

comparison_path = (
    OUTPUT_DIR
    / "experiment_01_otsu_comparison_landscape.png"
)

fig.savefig(
    comparison_path,
    dpi=FIGURE_DPI,
    bbox_inches="tight",
)

legacy_comparison_path = (
    OUTPUT_DIR
    / "experiment_01_otsu_comparison.png"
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
# 13. 保存实验参数和统计结果
# ==================================================
report_path = (
    OUTPUT_DIR
    / "experiment_01_results.txt"
)

with report_path.open(
    "w",
    encoding="utf-8",
) as file:
    file.write(
        "实验一：基于HH和VV极化的"
        "Otsu水体提取\n\n"
    )

    file.write(
        f"影像尺寸：{ROWS} × {COLS}\n"
    )

    file.write(
        f"平滑窗口："
        f"{FILTER_SIZE} × {FILTER_SIZE}\n"
    )

    file.write(
        f"HH Otsu阈值："
        f"{hh_result['threshold']:.6f} dB\n"
    )

    file.write(
        f"VV Otsu阈值："
        f"{vv_result['threshold']:.6f} dB\n"
    )

    file.write(
        f"HH初始低散射比例："
        f"{hh_result['initial_ratio']:.4f}%\n"
    )

    file.write(
        f"VV初始低散射比例："
        f"{vv_result['initial_ratio']:.4f}%\n"
    )

    file.write(
        f"HH/VV交集比例："
        f"{initial_fused_ratio:.4f}%\n"
    )

    file.write(
        f"形态学处理后水体比例："
        f"{final_water_ratio:.4f}%\n"
    )

    file.write(
        "\n说明：当前结果属于自动阈值"
        "提取的基线结果，尚未使用真实标签"
        "进行精度验证。\n"
    )

print(f"已保存：{report_path.name}")


# ==================================================
# 14. 完成
# ==================================================
del overlay
del cleaned_mask
del hh_result
del vv_result

gc.collect()

print("\n" + "=" * 70)
print("实验一处理完成")
print(f"结果目录：{OUTPUT_DIR}")
print("=" * 70)
