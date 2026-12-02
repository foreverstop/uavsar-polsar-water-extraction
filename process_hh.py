from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


# ==================================================
# 1. 参数设置
# ==================================================
DATA_DIR = Path(
    r"D:\学习文件\课程学习\现代遥感技术及应用\UAVSAR\aklavi_25702_"
)

ROWS = 8333
COLS = 4950

HH_FILE = DATA_DIR / (
    "aklavi_25702_24057_004_240818_"
    "L090HH_02_BC_s1_2x8.slc"
)

OUTPUT_DIR = DATA_DIR / "results"
OUTPUT_DIR.mkdir(exist_ok=True)

EPSILON = 1e-10

# 每次处理多少行，避免一次占用过多内存
BLOCK_ROWS = 500


# ==================================================
# 2. 读取SLC复数数据
# ==================================================
print("正在读取HH极化SLC数据……")

hh_slc = np.memmap(
    HH_FILE,
    dtype="<c8",       # 小端序complex64，每像元8字节
    mode="r",
    shape=(ROWS, COLS)
)

print(f"数据类型：{hh_slc.dtype}")
print(f"数据尺寸：{hh_slc.shape}")


# ==================================================
# 3. 使用抽样像元确定显示范围
# ==================================================
# 每隔20行、20列抽取一个像元，降低统计过程的内存占用
sample_complex = np.asarray(hh_slc[::20, ::20])

sample_intensity = (
    sample_complex.real ** 2
    + sample_complex.imag ** 2
)

# 去掉无效值、零值
valid_intensity = sample_intensity[
    np.isfinite(sample_intensity)
    & (sample_intensity > 0)
]

if valid_intensity.size == 0:
    raise ValueError("没有找到有效的HH强度值。")

# 线性强度图使用1%～99.5%进行显示拉伸
linear_min, linear_max = np.percentile(
    valid_intensity,
    [1.0, 99.5]
)

sample_db = 10.0 * np.log10(
    valid_intensity + EPSILON
)

# dB图也使用1%～99.5%进行显示拉伸
db_min, db_max = np.percentile(
    sample_db,
    [1.0, 99.5]
)

print("\n显示范围：")
print(f"线性强度：{linear_min:.6e} ～ {linear_max:.6e}")
print(f"dB强度：{db_min:.2f} ～ {db_max:.2f} dB")


# ==================================================
# 4. 分块生成8位显示图像
# ==================================================
linear_image = np.empty(
    (ROWS, COLS),
    dtype=np.uint8
)

db_image = np.empty(
    (ROWS, COLS),
    dtype=np.uint8
)


def stretch_to_uint8(array, minimum, maximum):
    """把指定范围线性拉伸到0～255。"""
    stretched = (
        (array - minimum)
        / (maximum - minimum)
    )

    stretched = np.clip(stretched, 0, 1)

    return np.round(
        stretched * 255
    ).astype(np.uint8)


print("\n正在分块计算强度和dB……")

for start_row in range(0, ROWS, BLOCK_ROWS):
    end_row = min(start_row + BLOCK_ROWS, ROWS)

    block = np.asarray(
        hh_slc[start_row:end_row, :]
    )

    # 线性强度：|S|² = Re(S)² + Im(S)²
    intensity_block = (
        block.real ** 2
        + block.imag ** 2
    )

    # dB：10log10(|S|²)
    db_block = 10.0 * np.log10(
        intensity_block + EPSILON
    )

    linear_image[start_row:end_row, :] = (
        stretch_to_uint8(
            intensity_block,
            linear_min,
            linear_max
        )
    )

    db_image[start_row:end_row, :] = (
        stretch_to_uint8(
            db_block,
            db_min,
            db_max
        )
    )

    print(
        f"\r已处理：{end_row}/{ROWS} 行",
        end="",
        flush=True
    )

print("\n计算完成。")


# ==================================================
# 5. 保存单独的灰度图
# ==================================================
linear_path = OUTPUT_DIR / "HH_linear_intensity.png"
db_path = OUTPUT_DIR / "HH_intensity_db.png"

Image.fromarray(linear_image, mode="L").save(
    linear_path
)

Image.fromarray(db_image, mode="L").save(
    db_path
)

print(f"\n线性强度图：{linear_path}")
print(f"dB强度图：{db_path}")


# ==================================================
# 6. 保存对比图
# ==================================================
# 对比图采用降采样预览，避免Matplotlib消耗过多内存
preview_step = 4

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 9)
)

axes[0].imshow(
    linear_image[::preview_step, ::preview_step],
    cmap="gray",
    vmin=0,
    vmax=255
)
axes[0].set_title("HH Linear Intensity")
axes[0].axis("off")

axes[1].imshow(
    db_image[::preview_step, ::preview_step],
    cmap="gray",
    vmin=0,
    vmax=255
)
axes[1].set_title("HH Intensity in dB")
axes[1].axis("off")

fig.suptitle(
    "UAVSAR HH Polarization",
    fontsize=16
)

plt.tight_layout()

comparison_path = (
    OUTPUT_DIR / "HH_linear_and_db_comparison.png"
)

plt.savefig(
    comparison_path,
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print(f"对比图：{comparison_path}")