import json
import copy
import shutil
from pathlib import Path
from datetime import datetime


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"

SOURCE = (
    NOTEBOOK_DIR /
    "energy_forecasting_reproduction_ABC.ipynb"
)

BACKUP_DIR = PROJECT_ROOT / "backups"

OUTPUTS = [
    "01_A_Data_FeatureSelection.ipynb",
    "02_B_EDA_Statistics.ipynb",
    "03_C_Modeling_Evaluation_SHAP.ipynb",
    "04_D_Extended_Experiments.ipynb",
]


# ============================================================
# 2. CHECK SOURCE
# ============================================================

if not SOURCE.exists():
    raise FileNotFoundError(
        f"Cannot find original notebook: {SOURCE}"
    )

if SOURCE.stat().st_size == 0:
    raise RuntimeError("Original notebook is empty.")

print("=" * 65)
print("NOTEBOOK SPLITTING")
print("=" * 65)

print("Project:", PROJECT_ROOT)
print("Source:", SOURCE)
print("Source size:", SOURCE.stat().st_size, "bytes")


# ============================================================
# 3. LOAD NOTEBOOK
# ============================================================

with open(SOURCE, "r", encoding="utf-8-sig") as f:
    notebook = json.load(f)

if notebook.get("nbformat") != 4:
    raise ValueError("Expected a Jupyter Notebook format v4.")

cells = notebook["cells"]

print("Total original cells:", len(cells))


def cell_source(cell):
    source = cell.get("source", [])

    if isinstance(source, list):
        return "".join(source)

    return source


# ============================================================
# 4. FIND EXACT STAGE HEADINGS
# ============================================================

def find_heading(heading):

    matches = []

    for i, cell in enumerate(cells):

        if cell.get("cell_type") != "markdown":
            continue

        lines = [
            line.strip()
            for line in cell_source(cell).splitlines()
        ]

        if heading in lines:
            matches.append(i)

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one heading:\n{heading}\n"
            f"Found positions: {matches}"
        )

    return matches[0]


B_START = find_heading(
    "## Giai đoạn B — Phân tích khám phá, thống kê và kiểm định đặc trưng"
)

C_START = find_heading(
    "## Giai đoạn C — Tối ưu hyperparameters, dự báo và diễn giải"
)

D_START = find_heading(
    "# GIAI ĐOẠN D — THỰC NGHIỆM MỞ RỘNG"
)


if not (0 < B_START < C_START < D_START < len(cells)):
    raise ValueError("Invalid notebook stage boundaries.")


print("\nDetected boundaries:")
print("A starts at cell 0")
print("B starts at cell", B_START)
print("C starts at cell", C_START)
print("D starts at cell", D_START)


# ============================================================
# 5. DEFINE SEGMENTS
# End index is exclusive
# ============================================================

segments = [
    (
        OUTPUTS[0],
        0,
        B_START
    ),
    (
        OUTPUTS[1],
        B_START,
        C_START
    ),
    (
        OUTPUTS[2],
        C_START,
        D_START
    ),
    (
        OUTPUTS[3],
        D_START,
        len(cells)
    ),
]


# Verify that all original cells are covered exactly once
total_segment_cells = sum(
    end - start
    for _, start, end in segments
)

if total_segment_cells != len(cells):
    raise RuntimeError(
        "Cell count mismatch. Aborting."
    )


# ============================================================
# 6. CHECK OUTPUT FILES
# Never overwrite existing notebooks
# ============================================================

targets = [
    NOTEBOOK_DIR / filename
    for filename, _, _ in segments
]

existing = [
    str(path)
    for path in targets
    if path.exists()
]

if existing:
    raise FileExistsError(
        "Output notebook already exists. "
        "No file was overwritten:\n" +
        "\n".join(existing)
    )


# ============================================================
# 7. BACKUP ORIGINAL NOTEBOOK
# ============================================================

BACKUP_DIR.mkdir(
    parents=True,
    exist_ok=True
)

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

backup_path = (
    BACKUP_DIR /
    f"MASTER_before_split_{timestamp}.ipynb"
)

shutil.copy2(
    SOURCE,
    backup_path
)

print("\nBackup created:")
print(backup_path)


# ============================================================
# 8. CREATE NEW NOTEBOOKS
# Preserve metadata, code, outputs and execution counts
# ============================================================

temporary_files = []

try:

    for filename, start, end in segments:

        new_notebook = copy.deepcopy(notebook)

        new_notebook["cells"] = copy.deepcopy(
            cells[start:end]
        )

        target = NOTEBOOK_DIR / filename

        temp = NOTEBOOK_DIR / (filename + ".tmp")

        if temp.exists():
            raise FileExistsError(
                f"Temporary file already exists: {temp}"
            )

        with open(temp, "w", encoding="utf-8") as f:

            json.dump(
                new_notebook,
                f,
                ensure_ascii=False,
                indent=1
            )

        # Verify generated notebook
        with open(temp, "r", encoding="utf-8") as f:
            verification = json.load(f)

        if len(verification["cells"]) != end - start:
            raise RuntimeError(
                f"Cell count verification failed: {filename}"
            )

        temporary_files.append(
            (temp, target, start, end)
        )

    # Move completed temporary files to final names
    for temp, target, start, end in temporary_files:
        temp.replace(target)

        print(
            f"\nCREATED: {target.name}"
        )

        print(
            f"Original cells: {start} to {end - 1}"
        )

        print(
            f"Cell count: {end - start}"
        )

except Exception:

    for temp, _, _, _ in temporary_files:
        if temp.exists():
            temp.unlink()

    raise


# ============================================================
# 9. FINAL VALIDATION
# ============================================================

print("\n" + "=" * 65)
print("SPLITTING COMPLETED SUCCESSFULLY")
print("=" * 65)

total_verified = 0

for filename, start, end in segments:

    path = NOTEBOOK_DIR / filename

    with open(path, "r", encoding="utf-8") as f:
        result = json.load(f)

    count = len(result["cells"])

    total_verified += count

    print(
        f"{filename}: {count} cells, "
        f"{path.stat().st_size:,} bytes"
    )

if total_verified != len(cells):
    raise RuntimeError(
        "Final validation failed."
    )

print("\nOriginal cells:", len(cells))
print("New notebook cells:", total_verified)
print("Original notebook: UNCHANGED")
print("Cell outputs: PRESERVED")
print("Backup:", backup_path)
