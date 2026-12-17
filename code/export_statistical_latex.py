"""Editable PGF/LaTeX export of frozen statistical figures.

The public export_figure(fig, name) helper writes native vector PGF, a standalone
LaTeX wrapper at the existing PDF's physical size, and compiled PDF/PNG previews.
All text is typeset by pdfLaTeX in Latin Modern Sans.  No image is embedded in
the PGF or final PDF.  Scientific plotting inputs are loaded from saved results.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.figure import Figure
from matplotlib.text import Text
import numpy as np
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT/"figures"
LATEX = FIGURES/"latex"
TEX_ENV = "{" + ",".join([str(ROOT/"revision_work/texmf"), "/usr/share/texlive/texmf-dist",
                           "/usr/share/texmf", "/etc/texmf"]) + "}"
PREAMBLE = (r"\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}"
            r"\usepackage{lmodern,amsmath,amssymb}"
            r"\providecommand{\mathdefault}[1]{#1}")
ORIGINAL_SAVEFIG = Figure.savefig
ORIGINAL_IMSHOW = Axes.imshow
TARGETS = ["attribute_confusion", "attribute_replay", "certificate_retention",
           "decision_audit", "gate_acceptance", "gate_scope", "grid_refinement",
           "matched_arl_sensitivity", "metropt_confusion", "metropt_explanation",
           "revision_cost_weights", "revision_frozen_arl", "revision_restart",
           "revision_supervised", "sensitivity", "spm_decision_case"]


def configure_latex():
    # The local supplement supplies missing TeX packages in this session only.
    # A distributed source copy inherits the recipient's ordinary TeX tree.
    if (ROOT/"revision_work/texmf").is_dir():
        os.environ["TEXMF"] = TEX_ENV
    matplotlib.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
        "pgf.preamble": PREAMBLE, "text.usetex": False, "font.family": "sans-serif"})


def vector_imshow(self, array, *args, **kwargs):
    """Represent every heatmap cell by a native vector rectangle."""
    if args:
        raise TypeError("Vector heatmap adapter expects keyword imshow options.")
    values = np.asarray(array)
    if values.ndim != 2:
        raise ValueError("Only scalar heatmaps are supported; raster photographs are not accepted.")
    origin = kwargs.pop("origin", None) or matplotlib.rcParams["image.origin"]
    aspect = kwargs.pop("aspect", None) or matplotlib.rcParams["image.aspect"]
    extent = kwargs.pop("extent", None)
    rows, cols = values.shape
    if extent is None:
        extent = (-.5, cols-.5, rows-.5, -.5) if origin == "upper" else (-.5, cols-.5, -.5, rows-.5)
    left, right, bottom, top = extent
    x = np.linspace(left, right, cols+1)
    y = np.linspace(top, bottom, rows+1) if origin == "upper" else np.linspace(bottom, top, rows+1)
    valid = {k: kwargs[k] for k in ("cmap", "norm", "vmin", "vmax", "alpha", "zorder") if k in kwargs}
    result = self.pcolormesh(x, y, values, shading="flat", edgecolors="face",
                            linewidth=0, antialiased=False, rasterized=False, **valid)
    self.set_xlim(left, right)
    self.set_ylim(bottom, top)
    self.set_aspect(aspect)
    return result


@contextmanager
def vector_heatmaps():
    old = Axes.imshow
    Axes.imshow = vector_imshow
    try:
        yield
    finally:
        Axes.imshow = old


def existing_dimensions(name, fig):
    pdf = FIGURES/(name + ".pdf")
    if pdf.is_file():
        page = PdfReader(pdf).pages[0]
        return float(page.mediabox.width), float(page.mediabox.height)
    return tuple(float(x*72) for x in fig.get_size_inches())


def _sanitize_text(text):
    # These substitutions change typography only; numerical labels are retained.
    table = {"\u2011": "-", "\u00a0": " ", "\u2009": " ",
             "≥": r"$\geq$", "≤": r"$\leq$", "γ": r"$\gamma$",
             "φ": r"$\phi$", "λ": r"$\lambda$", "σ": r"$\sigma$"}
    for source, replacement in table.items():
        text = text.replace(source, replacement)
    # Preserve LaTeX mathematics while escaping literal variable names such as
    # DV_pressure outside math mode.  PGF already makes percent/caret literal.
    pieces = re.split(r"(?<!\\)(\$)", text)
    in_math = False
    for index, piece in enumerate(pieces):
        if piece == "$":
            in_math = not in_math
        elif not in_math:
            pieces[index] = re.sub(r"(?<!\\)([_&#])", r"\\\1", piece)
    return "".join(pieces)


def export_figure(fig, name, *, png_dpi=160):
    """Export an existing Figure without changing its data or original PDF size."""
    configure_latex()
    LATEX.mkdir(parents=True, exist_ok=True)
    width, height = existing_dimensions(name, fig)
    # Materialize ticks before normalizing every Text's family.
    fig.canvas.draw()
    for text in fig.findobj(match=Text):
        text.set_fontfamily("sans-serif")
        text.set_text(_sanitize_text(text.get_text()))
    for axis in fig.axes:
        axis.set_rasterization_zorder(None)
        if axis.get_label() == "<colorbar>" or getattr(axis, "_colorbar", None) is not None:
            # Overlap adjacent vector cells slightly to prevent PDF viewers
            # from drawing hairline seams in continuous colour gradients.
            for collection in axis.collections:
                if isinstance(collection, QuadMesh):
                    collection.set_edgecolor("face")
                    collection.set_linewidth(.8)
    for artist in fig.findobj():
        if hasattr(artist, "set_rasterized"):
            artist.set_rasterized(False)
    if any(axis.images for axis in fig.axes):
        raise ValueError(f"{name}: imshow image remains; use vector_heatmaps around plotting.")
    original_canvas = np.asarray(fig.get_size_inches())*72
    tight = not np.allclose(original_canvas, [width, height], atol=.2, rtol=0)
    pgf = LATEX/(name + ".pgf")
    with matplotlib.rc_context({"savefig.bbox": None}):
        ORIGINAL_SAVEFIG(fig, pgf, format="pgf", backend="pgf",
                        bbox_inches="tight" if tight else None, pad_inches=.06)
    body = pgf.read_text()
    # Matplotlib mentions inclusion of the PGF itself in comments.  Check only
    # executable lines for raster or external-image instructions.
    commands = "\n".join(line for line in body.splitlines() if not line.lstrip().startswith("%"))
    if re.search(r"\\(?:pgfimage|includegraphics)|\.png\b|\.jpe?g\b", commands):
        raise AssertionError(f"{name}: non-native image instruction in PGF")
    wrapper = LATEX/(name + ".tex")
    wrapper.write_text(
        "% Standalone editable figure; generated from frozen plotting inputs.\n"
        + ("% Dense vector cloud: pdflatex -cnf-line=extra_mem_bot=100000000 "
           "-cnf-line=extra_mem_top=100000000 decision_audit.tex\n" if name == "decision_audit" else "")
        +
        "\\documentclass{article}\n" + PREAMBLE + "\n"
        "\\usepackage{pgf,tikz,graphicx}\n"
        f"\\usepackage[paperwidth={width:.8f}bp,paperheight={height:.8f}bp,margin=0pt]{{geometry}}\n"
        "\\pagestyle{empty}\n\\setlength{\\parindent}{0pt}\n"
        "\\begin{document}\n\\null\n"
        "\\begin{tikzpicture}[remember picture,overlay]\n"
        "\\node[anchor=south west,inner sep=0pt] at (current page.south west)"
        f" {{\\resizebox*{{{width:.8f}bp}}{{{height:.8f}bp}}{{\\input{{{name}.pgf}}}}}};\n"
        "\\end{tikzpicture}\n\\end{document}\n")
    env = os.environ.copy()
    temporary_parent = ROOT/"revision_work"
    with tempfile.TemporaryDirectory(prefix=name + "_", dir=temporary_parent if temporary_parent.is_dir() else None) as directory:
        build = Path(directory)
        memory_flags = (["-cnf-line=extra_mem_bot=100000000", "-cnf-line=extra_mem_top=100000000"]
                        if name == "decision_audit" else [])
        command = ["pdflatex", *memory_flags, "-interaction=nonstopmode", "-halt-on-error",
                   "-output-directory="+str(build), wrapper.name]
        for _ in range(2):
            # The overlay origin is resolved on the second pdfLaTeX pass.
            completed = subprocess.run(command, cwd=LATEX, env=env, capture_output=True, text=True, timeout=300)
            if completed.returncode:
                raise RuntimeError(f"LaTeX figure {name} failed:\n{completed.stdout[-6500:]}\n{completed.stderr[-1000:]}")
        pdf = build/(name + ".pdf")
        pages = PdfReader(pdf).pages
        if len(pages) != 1:
            raise AssertionError(f"{name}: expected one figure page, got {len(pages)}")
        if not np.allclose([float(pages[0].mediabox.width), float(pages[0].mediabox.height)],
                           [width, height], atol=.02, rtol=0):
            raise AssertionError(f"{name}: physical dimensions changed")
        images = subprocess.run(["pdfimages", "-list", str(pdf)], capture_output=True, text=True, check=True)
        image_rows = [line for line in images.stdout.splitlines() if re.match(r"\s*\d+\s+\d+\s+", line)]
        if image_rows:
            raise AssertionError(f"{name}: embedded raster image in compiled PDF")
        target = FIGURES/(name + ".pdf")
        target.write_bytes(pdf.read_bytes())
        subprocess.run(["pdftoppm", "-r", str(png_dpi), "-singlefile", "-png",
                        str(target), str(FIGURES/name)], check=True, capture_output=True)
    report = {"name": name, "native_pgf": str(pgf.relative_to(ROOT)),
              "standalone_tex": str(wrapper.relative_to(ROOT)), "points": [width, height],
              "pgf_bytes": pgf.stat().st_size, "pdf_bytes": target.stat().st_size,
              "embedded_images": 0, "font": "Latin Modern Sans and LaTeX mathematics",
              "additional_pdflatex_flags": memory_flags,
              "pdf_sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
    print(json.dumps(report), flush=True)
    return report


class PlotsCaptured(Exception):
    """Stop a legacy reporting function before unrelated writes occur."""


def run_group(module_name, callback, targets, reports):
    """Reuse original plotting code while redirecting only its figure outputs."""
    wanted = set(targets)
    if not wanted:
        return
    captured = set()
    with matplotlib.rc_context():
        module = importlib.import_module(module_name)
        # Re-import restores this renderer's original typography defaults when
        # it was already used by an earlier group.
        module = importlib.reload(module)

        def capture(fig, name):
            if name in wanted and name not in captured:
                reports.append(export_figure(fig, name))
                captured.add(name)
                if captured == wanted:
                    raise PlotsCaptured()
            return []

        def legacy_save(fig, name, *args, **kwargs):
            return capture(fig, Path(name).stem)

        def intercepted_savefig(fig, filename, *args, **kwargs):
            if isinstance(filename, (str, Path)):
                return capture(fig, Path(filename).stem)
            raise TypeError("Unexpected stream output; redirect the legacy save helper.")

        old_savefig = Figure.savefig
        Figure.savefig = intercepted_savefig
        if hasattr(module, "save"):
            module.save = legacy_save
        if hasattr(module, "save_figure"):
            module.save_figure = legacy_save
        try:
            with vector_heatmaps():
                callback(module)
        except PlotsCaptured:
            pass
        finally:
            Figure.savefig = old_savefig
            plt.close("all")
        if captured != wanted:
            raise AssertionError(f"{module_name}: missing plots {sorted(wanted-captured)}")


def operational_plots(module):
    """Reconstruct one fixed illustrative path; do not rerun study banks."""
    saved = module.OUT/"worked_restart.json"
    original_bytes = saved.read_bytes()
    expected = json.loads(original_bytes)
    old_execute = module.execute
    old_write_text = Path.write_text

    def checked_execute(*args, **kwargs):
        output = old_execute(*args, **kwargs)
        metrics = output[1]
        names = importlib.import_module("revision_operational").METRICS
        for chart_index, chart in enumerate(module.NAMES):
            actual = np.array([metrics[chart_index, 0, k] for k in range(len(names))])
            frozen = np.array([expected["metrics"][chart][key] for key in names])
            np.testing.assert_allclose(actual, frozen, rtol=0, atol=1e-14)
        return output

    def protect_saved_worked_record(path, data, *args, **kwargs):
        if path.resolve() == saved.resolve():
            if json.loads(data) != expected:
                raise AssertionError("The prespecified restart record changed.")
            return len(data)
        return old_write_text(path, data, *args, **kwargs)

    module.execute = checked_execute
    Path.write_text = protect_saved_worked_record
    try:
        import pandas as pd
        module.figures(pd.read_csv(module.OUT/"summary.csv"),
                       pd.read_csv(module.OUT/"contrasts.csv"),
                       pd.read_csv(module.OUT/"arl.csv"))
    finally:
        module.execute = old_execute
        Path.write_text = old_write_text
        if saved.read_bytes() != original_bytes:
            raise AssertionError("Saved restart result was modified.")


def audit_plot(module):
    import pandas as pd
    directory = ROOT/"results/decision_explanations"
    states = pd.read_csv(directory/"state_audit.csv.gz", float_precision="round_trip")
    regions = json.loads((directory/"exact_region_certificates.json").read_text())
    cases = json.loads((directory/"worked_case.json").read_text())
    module.figures(states, regions, cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=TARGETS)
    args = parser.parse_args()
    selected = set(args.only or TARGETS)
    reports = []
    choose = lambda names: [name for name in names if name in selected]
    groups = [
        ("attribute_figure", lambda m: m.main(), ["attribute_replay", "attribute_confusion"]),
        ("deployment_figures", lambda m: m.certificate(), ["certificate_retention"]),
        ("deployment_figures", lambda m: m.gate(), ["gate_acceptance"]),
        ("deployment_figures", lambda m: m.gate_scope(), ["gate_scope"]),
        ("grid_figures", lambda m: m.main(), ["grid_refinement"]),
        ("matched_arl_figures", lambda m: m.figure(), ["matched_arl_sensitivity"]),
        ("make_figures", lambda m: m.components(), ["metropt_explanation", "metropt_confusion"]),
        ("make_figures", lambda m: m.results(), ["sensitivity"]),
        ("revision_operational_report", operational_plots,
         ["revision_restart", "revision_frozen_arl", "revision_cost_weights"]),
        ("revision_supervised", lambda m: m.export_manuscript(ROOT/"results/revision_supervised"), ["revision_supervised"]),
        ("spm_decision_figure", lambda m: m.main(), ["spm_decision_case"]),
        ("decision_explanation_study", audit_plot, ["decision_audit"]),
    ]
    for module, callback, names in groups:
        run_group(module, callback, choose(names), reports)
        if reports:
            manifest = LATEX/"statistical_export_manifest.json"
            existing = json.loads(manifest.read_text()) if manifest.is_file() else {"figures": []}
            previous = {item["name"]: item for item in existing["figures"]}
            previous.update({item["name"]: item for item in reports})
            manifest.write_text(json.dumps({"method": "native Matplotlib PGF with pdfLaTeX text",
                "scientific_regeneration": "none; only the existing fixed one-path restart illustration is deterministically replayed and checked against its saved metrics",
                "figures": [previous[key] for key in sorted(previous)]}, indent=2)+"\n")
    if {item["name"] for item in reports} != selected:
        raise AssertionError("The requested figure set was not exported completely.")


if __name__ == "__main__":
    main()
