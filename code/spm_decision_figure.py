"""Presentation-only renderer for the frozen multinomial decision example.

This renderer reads the existing worked-case values and exact region records.
It neither fits a model nor regenerates a scenario, policy, boundary or result.
The original study renderer, its protocol and its figures remain unchanged.

The 828 x 540 point canvas matches decision_case_components.pdf exactly.
At its existing manuscript scale (approximately 0.555), ordinary labels are
about 8.05 points and the smallest legend text is about 7.21 points.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "qrei_spm_matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "decision_explanations"
TARGET = ROOT / "figures"
NOTES = ROOT / "research" / "v6_spm" / "decision_figure_revision.json"
TASK = "multinomial_multivariate_000"
FIGURE_SIZE = (11.5, 7.5)
LABEL_FONT = 14.5
TITLE_FONT = 15.5
LEGEND_FONT = 13.0
ANNOTATION_FONT = 14.5


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_copy(source: Path, destination: Path) -> None:
    """Copy to a same-filesystem staging file before the atomic replacement."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, staging_name = tempfile.mkstemp(
        prefix=f".{destination.stem}_", suffix=".stage", dir=destination.parent
    )
    os.close(descriptor)
    staging = Path(staging_name)
    try:
        shutil.copyfile(source, staging)
        with staging.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(staging, destination)
    finally:
        staging.unlink(missing_ok=True)


def original_record(records: list[dict], run: int) -> dict:
    found = [
        record
        for record in records
        if record["state"]["law"] == "original_case"
        and record["state"]["task_id"] == TASK
        and record["state"]["run"] == run
    ]
    if len(found) != 1:
        raise ValueError(f"Expected one frozen original-case record for run {run}")
    return found[0]


def main() -> None:
    inputs = [RESULTS / "worked_case.json", RESULTS / "exact_region_certificates.json"]
    protected = inputs + [
        ROOT / "code" / "decision_explanation_study.py",
        ROOT / "protocol_decision_explanations.json",
        TARGET / "decision_case_components.pdf",
        TARGET / "decision_case_components.png",
    ]
    original_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in protected}
    cases = json.loads(inputs[0].read_text())
    regions = json.loads(inputs[1].read_text())
    c15, c16 = original_record(cases, 15), original_record(cases, 16)
    r15, r16 = original_record(regions, 15), original_record(regions, 16)

    plt.rcParams.update(
        {
            "font.size": LABEL_FONT,
            "axes.labelsize": LABEL_FONT,
            "axes.titlesize": TITLE_FONT,
            "xtick.labelsize": LABEL_FONT,
            "ytick.labelsize": LABEL_FONT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
        }
    )
    fig, axes = plt.subplots(
        2,
        2,
        figsize=FIGURE_SIZE,
        gridspec_kw={"height_ratios": [1.15, 1.0]},
    )
    fig.subplots_adjust(left=0.095, right=0.972, bottom=0.10, top=0.94, wspace=0.34, hspace=0.78)

    # Every component comes directly from the preserved run-16 audit record.
    ax = axes[0, 0]
    alternatives = c16["alternatives"]
    colors = ["#0072B2", "#E69F00", "#009E73"]
    x = np.arange(len(alternatives))
    for index, key in enumerate(["detection", "switch", "future"]):
        ax.bar(
            x + (index - 1) * 0.23,
            [alternative[key] for alternative in alternatives],
            0.23,
            label=key.capitalize(),
            color=colors[index],
        )
    ax.scatter(
        x,
        [alternative["margin"] for alternative in alternatives],
        marker="D",
        s=52,
        color="black",
        label="Total margin",
        zorder=4,
    )
    ax.set_xticks(x, ["Deviance\n− LR-CUSUM", "MEWMA\n− LR-CUSUM"])
    ax.axhline(0, color="#777777", linewidth=0.9)
    ax.set_ylabel("Alternative − selected cost")
    ax.set_ylim(-0.012, 0.225)
    ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_title("(a) Run 16: chart choice", loc="left", pad=10)
    ax.legend(
        fontsize=LEGEND_FONT,
        ncol=2,
        loc="upper right",
        handlelength=1.1,
        columnspacing=0.8,
        handletextpad=0.5,
        borderpad=0.35,
        framealpha=1,
    )

    # The original waterfall uses the signed information, token, charge and
    # net-advantage components. Only the labels' placements and sizes change.
    ax = axes[0, 1]
    query = c15["query_components"]
    values = [
        query["information_gain"],
        -query["token_opportunity"],
        -query["charge"],
        query["advantage"],
    ]
    bottoms = [0, values[0], values[0] + values[1], 0]
    ax.bar(
        range(4),
        values,
        bottom=bottoms,
        color=["#009E73", "#E69F00", "#D55E00", "#0072B2"],
        width=0.6,
    )
    for index, (value, base) in enumerate(zip(values, bottoms)):
        if index == 2:
            ax.annotate(
                f"{value:+.6f}",
                (index, base),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=ANNOTATION_FONT,
            )
        else:
            ax.annotate(
                f"{value:+.6f}",
                (index, base + value),
                xytext=(0, 7 if value >= 0 else -18),
                textcoords="offset points",
                ha="center",
                fontsize=ANNOTATION_FONT,
            )
    ax.set_xticks(range(4), ["Information", "Token\nopportunity", "Review\ncharge", "Net\nadvantage"])
    ax.set_xlim(-0.7, 3.7)
    ax.set_ylim(-0.002, max(values) * 1.28)
    ax.set_yticks([0, 0.004, 0.008, 0.012])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.axhline(0, color="#777777", linewidth=0.9)
    ax.set_ylabel("Campaign cost")
    ax.set_title("(b) Run 15: review value", loc="left", pad=10)

    # Read the exact serialized region endpoints; no boundary is recomputed.
    for ax, record, kind in [(axes[1, 0], r16, "chart"), (axes[1, 1], r15, "query")]:
        names = ["Deviance", "MEWMA", "LR-CUSUM"] if kind == "chart" else ["No\nreview", "Request\nreview"]
        palette = ["#56B4E9", "#E69F00", "#009E73"] if kind == "chart" else ["#999999", "#0072B2"]
        for region in record[kind + "_regions"]:
            left, right = region["left"]["value"], region["right"]["value"]
            if right > left:
                ax.axvspan(left, right, color=palette[region["decision"]], alpha=0.72, ymin=0.1, ymax=0.9)
                if right - left > 0.12:
                    label = names[region["decision"]]
                    label_x = (left + right) / 2
                    if kind == "chart" and label == "LR-CUSUM":
                        # Keep the label clear of the recorded-belief marker.
                        label_x = left + 0.26 * (right - left)
                        label = "LR-\nCUSUM"
                    ax.text(
                        label_x,
                        0.5,
                        label,
                        ha="center",
                        va="center",
                        fontsize=LABEL_FONT,
                        linespacing=1.1,
                    )
        belief = record["state"]["belief"]
        ax.axvline(belief, color="black", linestyle="--", linewidth=1.5)
        ax.text(
            belief,
            1.02,
            f"b = {belief:.6f}",
            ha="center",
            va="bottom",
            transform=ax.get_xaxis_transform(),
            fontsize=ANNOTATION_FONT,
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_xlabel("Prior belief in regime 1")
        ax.set_title(
            "(c) Run 16: chart regions" if kind == "chart" else "(d) Run 15: review regions",
            loc="left",
            pad=34,
        )

    with tempfile.TemporaryDirectory(prefix="qrei_spm_decision_figure_", dir="/tmp") as directory:
        temporary = Path(directory)
        for extension in ["pdf", "png"]:
            filename = f"spm_decision_case.{extension}"
            output = temporary / filename
            fig.savefig(output, dpi=200)
            atomic_copy(output, TARGET / filename)
        plt.close(fig)

        final_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in protected}
        if original_hashes != final_hashes:
            raise RuntimeError("A protected scientific or original figure file changed")
        report = {
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "purpose": "Presentation-only final-print legibility improvement for Figure3",
            "canvas_points": [828, 540],
            "canvas_matches_original": True,
            "source_font_points": {"labels_ticks_annotations": LABEL_FONT, "panel_titles": TITLE_FONT, "legend": LEGEND_FONT},
            "expected_manuscript_scale": 0.555,
            "expected_final_font_points": {"labels_ticks_annotations": LABEL_FONT * 0.555, "panel_titles": TITLE_FONT * 0.555, "legend": LEGEND_FONT * 0.555},
            "scientific_files_unchanged": True,
            "original_figures_unchanged": True,
            "protected_hashes": final_hashes,
            "renderer_sha256": sha256(Path(__file__)),
            "outputs": {str((TARGET / f"spm_decision_case.{extension}").relative_to(ROOT)): sha256(TARGET / f"spm_decision_case.{extension}") for extension in ["pdf", "png"]},
            "frozen_plotted_payload": {
                "run16_alternatives": c16["alternatives"],
                "run15_query_components": c15["query_components"],
                "run16_chart_regions": r16["chart_regions"],
                "run15_query_regions": r15["query_regions"],
                "run16_belief": r16["state"]["belief"],
                "run15_belief": r15["state"]["belief"],
            },
            "visual_inspection": "pending",
        }
        report_path = temporary / NOTES.name
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        atomic_copy(report_path, NOTES)
    print(json.dumps({"status": "rendered", "canvas_points": [828, 540], "outputs": list(report["outputs"])}))


if __name__ == "__main__":
    main()
