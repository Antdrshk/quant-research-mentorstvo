from __future__ import annotations

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
SPRINT_DIR = ROOT / "sprints" / "s06"
SPRINT_DIR.mkdir(parents=True, exist_ok=True)


def write_notebook(path: Path, cells: list[str]) -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_code_cell(cell) for cell in cells]
    path.write_text(nbf.writes(nb), encoding="utf-8")


COMMON_SETUP = """from pathlib import Path
import sys
from IPython.display import Image, display
import pandas as pd

ROOT = Path.cwd().resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
"""


write_notebook(
    SPRINT_DIR / "clt_failure.ipynb",
    [
        COMMON_SETUP,
        "from scripts.build_sprint9_outputs import FIG_DIR, plot_clt_outputs, simulate_clt_failure, simulate_hw10_checks",
        "hw10 = simulate_hw10_checks()\nhw10",
        "spread, hist = simulate_clt_failure()\nspread",
        "plot_clt_outputs(spread, hist)",
        "display(Image(filename=str(FIG_DIR / 'clt_spread.png')))\ndisplay(Image(filename=str(FIG_DIR / 'clt_histograms.png')))",
    ],
)

write_notebook(
    SPRINT_DIR / "noise_experiment.ipynb",
    [
        COMMON_SETUP,
        "from scripts.build_sprint9_outputs import FIG_DIR, build_noise_outputs",
        "noise = build_noise_outputs()",
        "noise['correction_summary']",
        "noise['maxima'].describe()",
        "display(Image(filename=str(FIG_DIR / 'noise_first_batch.png')))\ndisplay(Image(filename=str(FIG_DIR / 'noise_maxima.png')))",
    ],
)

write_notebook(
    SPRINT_DIR / "deflated.ipynb",
    [
        COMMON_SETUP,
        "from scripts.build_sprint9_outputs import FIG_DIR, build_deflated_outputs",
        "summary = build_deflated_outputs()\nsummary",
        "display(Image(filename=str(FIG_DIR / 'dsr_bar.png')))",
    ],
)
