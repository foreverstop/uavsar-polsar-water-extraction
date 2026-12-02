import re
from pathlib import Path


# 修改为你的实际数据目录
DATA_DIR = Path(
    r"D:\学习文件\课程学习\现代遥感技术及应用\UAVSAR\aklavi_25702_"
)

# 当前下载的数据规格
SEGMENT = 1
DOWNSAMPLE = "2x8"


def human_size(size_bytes):
    """把字节数转换为容易阅读的单位。"""
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(size_bytes)

    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.2f} {unit}"
        size /= 1024


def read_ann_text(path):
    """UAVSAR的ANN通常是ASCII文本。"""
    return path.read_text(
        encoding="utf-8",
        errors="ignore"
    )


def extract_number(text, pattern):
    """根据元数据字段名称提取等号后的数值。"""
    for line in text.splitlines():
        clean_line = line.split(";", 1)[0].strip()

        if re.search(pattern, clean_line, flags=re.IGNORECASE):
            match = re.search(
                r"=\s*([-+]?\d+(?:\.\d+)?)",
                clean_line
            )

            if match:
                return float(match.group(1)), line.strip()

    return None, None


# ==================================================
# 1. 查找文件
# ==================================================
slc_files = sorted(DATA_DIR.glob("*.slc"))
ann_files = sorted(DATA_DIR.glob("*.ann"))

print("=" * 70)
print("UAVSAR文件检查")
print("=" * 70)
print(f"数据目录：{DATA_DIR}")
print(f"SLC文件数量：{len(slc_files)}")
print(f"ANN文件数量：{len(ann_files)}")


# ==================================================
# 2. 输出SLC文件
# ==================================================
print("\n【SLC文件】")

if not slc_files:
    print("没有找到SLC文件，请检查DATA_DIR。")

for path in slc_files:
    print(f"{path.name}")
    print(f"  文件大小：{human_size(path.stat().st_size)}")


# ==================================================
# 3. 输出ANN文件
# ==================================================
print("\n【ANN文件】")

if not ann_files:
    print("没有找到ANN文件，请检查DATA_DIR。")

for path in ann_files:
    print(path.name)


# ==================================================
# 4. 检查四个极化通道
# ==================================================
print("\n【极化通道检查】")

polarizations = ["HH", "HV", "VH", "VV"]
pol_files = {}

for pol in polarizations:
    matched = [
        path for path in slc_files
        if f"L090{pol}" in path.name.upper()
    ]

    if len(matched) == 1:
        pol_files[pol] = matched[0]
        print(f"{pol}：已找到 {matched[0].name}")
    elif len(matched) == 0:
        print(f"{pol}：未找到")
    else:
        print(f"{pol}：找到多个文件")
        for path in matched:
            print(f"  - {path.name}")


# ==================================================
# 5. 从ANN读取行列数
# ==================================================
rows = None
columns = None

if ann_files:
    # 优先使用HH注释文件
    hh_ann = [
        path for path in ann_files
        if "L090HH" in path.name.upper()
    ]

    metadata_path = hh_ann[0] if hh_ann else ann_files[0]
    metadata_text = read_ann_text(metadata_path)

    row_pattern = rf"slc_{SEGMENT}_{DOWNSAMPLE}\s+rows\b"
    col_pattern = rf"slc_{SEGMENT}_{DOWNSAMPLE}\s+columns\b"

    rows_value, rows_line = extract_number(
        metadata_text,
        row_pattern
    )
    columns_value, columns_line = extract_number(
        metadata_text,
        col_pattern
    )

    if rows_value is not None:
        rows = int(rows_value)

    if columns_value is not None:
        columns = int(columns_value)

    print("\n【使用的元数据文件】")
    print(metadata_path.name)

    print("\n【影像尺寸】")
    print(f"Rows：{rows}")
    print(f"Columns：{columns}")

    if rows_line:
        print(f"原始字段：{rows_line}")

    if columns_line:
        print(f"原始字段：{columns_line}")


# ==================================================
# 6. 验证SLC文件大小
# ==================================================
if rows is not None and columns is not None:
    # complex64：每个复数像元占8字节
    expected_bytes = rows * columns * 8

    print("\n【文件完整性验证】")
    print(f"理论文件大小：{human_size(expected_bytes)}")
    print(f"理论字节数：{expected_bytes:,}")

    for pol, path in pol_files.items():
        actual_bytes = path.stat().st_size
        difference = actual_bytes - expected_bytes

        if actual_bytes == expected_bytes:
            status = "正确"
        else:
            status = f"不匹配，差值 {difference:,} 字节"

        print(
            f"{pol}：{human_size(actual_bytes)}，{status}"
        )

else:
    print("\n未能自动读取行列数。")
    print("下面输出ANN中可能相关的字段：")

    if ann_files:
        metadata_text = read_ann_text(ann_files[0])

        keywords = (
            "rows",
            "columns",
            "pixel spacing",
            "number of looks",
            "byte order",
        )

        for line in metadata_text.splitlines():
            if any(
                keyword in line.lower()
                for keyword in keywords
            ):
                print(line.strip())