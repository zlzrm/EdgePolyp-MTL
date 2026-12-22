"""Render WO-M5-01 RESULT figures and validate plotted data and both export formats."""
import ast
import io
import math
import sys
from collections import Counter

import pymupdf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker
from matplotlib.text import Text
from PIL import Image, ImageChops
from sklearn.metrics import roc_curve

from build_m5_stats_report import (
    A1, ABLATION, ABLATIONS, ABLATION_STATS, B1, B2, B3, B4, B5, CASES, CLASSIFIERS,
    DEPLOY, M0, M1, M3, M4, M1_TESTS, MASTER, REPORT, ROOT, Sources, oof, relative, sha, utc, write_json,
)

DEST = ROOT / "outputs/figures"
PROVENANCE = DEST / "figure_provenance.json"
DPI = 600
INK, GRAY, GRID = "#243247", "#586475", "#DCE3EA"
BLUE, ORANGE, GREEN, PINK, SKY, VERMILION = "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"
REALTIME_FPS = 30
DUALS = ("Dual-Light", "Dual-ASPP", "Dual-Heavy")
NAMES = {
    M1: "EdgePolyp-MTL 352", A1: "EdgePolyp-MTL 256", M0: "Vanilla-MTL",
    B1: "UNet-MV3", B2: "DeepLabV3+-MV3", B3: "EGE-UNet", B4: "MobileNetV3 cls.", B5: "ResNet50 cls.",
}
COLORS = {M1: BLUE, A1: GREEN, M0: GRAY, B1: ORANGE, B2: VERMILION, B3: PINK,
          B4: ORANGE, B5: PINK, DUALS[0]: ORANGE, DUALS[1]: VERMILION, DUALS[2]: PINK}


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY,
        "xtick.color": GRAY, "ytick.color": GRAY, "grid.color": GRID, "grid.linewidth": .65,
        "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def heading(ax, label, title):
    ax.set_title(f"{label}   {title}", loc="left", pad=13)


def frontier(points):
    return sorted((x, y) for x, y in points if not any(
        (xx >= x and yy >= y) and (xx > x or yy > y) for xx, yy in points))


def pareto(src):
    master = src.json(MASTER)["models"]
    bench = src.json(DEPLOY)["results"]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.45))
    fig.subplots_adjust(left=.075, right=.97, bottom=.22, top=.89, wspace=.3)
    max_compute = max(r["gflops"] for r in bench.values())
    maps = ((M0, M1, A1, B1, B2, B3, *DUALS), (M0, M1, A1, *DUALS))
    offsets = (
        {M0: (6, 9), M1: (-8, 15), A1: (1, -17), B1: (7, 7), B2: (12, -17), B3: (8, 0),
         DUALS[0]: (-8, 15), DUALS[1]: (-7, 14), DUALS[2]: (1, -22)},
        {M0: (8, -13), M1: (-10, 16), A1: (0, -14),
         DUALS[0]: (1, -16), DUALS[1]: (1, 10), DUALS[2]: (7, 10)},
    )
    for i, (ax, names, metric) in enumerate(zip(axes, maps, ("bkai_mdice", "bkai_cls_auc"))):
        points = []
        for model in names:
            row = bench[model]
            source = row.get("segmentation" if i == 0 else "classification", model)
            points.append((row["ort_cpu_fps"], master[source]["summary"][metric]["mean"]))
        edge = frontier(points)
        ax.plot(*zip(*edge), color=GRAY, lw=1.15, linestyle=":", zorder=2)
        ax.axvline(REALTIME_FPS, linestyle="--", color=GRAY, lw=1)
        for model, (fps, value) in zip(names, points):
            marker = "D" if model in DUALS else ("^" if model in (B1, B2, B3) else "o")
            area = 30 + 260 * bench[model]["gflops"] / max_compute
            ax.scatter(fps, value, s=area, marker=marker, color=COLORS[model],
                       edgecolors=INK if model in (M1, A1) else "white",
                       linewidths=1.25, zorder=4)
            dx, dy = offsets[i][model]
            leader = dict(arrowstyle="-", color=GRAY, lw=.6, shrinkA=2, shrinkB=4) if i == 0 and model in (B2, *DUALS) else None
            ax.annotate(NAMES.get(model, model), (fps, value), xytext=(dx, dy), textcoords="offset points",
                        ha="right" if dx < 0 else ("left" if dx > 5 else "center"), va="center",
                        fontsize=8, fontweight="bold" if model in (M1, A1) else "normal",
                        color=COLORS[model] if model in (M1, A1) else INK, arrowprops=leader,
                        bbox=dict(boxstyle="square,pad=.12", facecolor="white", edgecolor="none", alpha=.95))
        ax.set_xscale("log")
        ax.set_xlim(6.5, 350)
        ax.xaxis.set_major_locator(ticker.FixedLocator([10, 30, 60, 120, 240]))
        ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.set_xlabel("ONNX Runtime CPU throughput (images/s)")
        ax.set_ylabel("BKAI mDice" if i == 0 else "BKAI classification AUC")
        ax.set_ylim(min(y for _, y in points) - (.065 if i == 0 else .008),
                    max(y for _, y in points) + (.045 if i == 0 else .012))
        heading(ax, "AB"[i], "Segmentation efficiency" if i == 0 else "Classification efficiency")
    fig.text(.075, .095, "Dotted line: Pareto frontier of displayed models   |   Dashed line: 30 FPS reference   |   Larger markers: greater GFLOPs", fontsize=9)
    fig.text(.075, .052, "Accuracy is the mean of five BKAI folds. Throughput uses batch 1 and fold 0 best weights. Dual models use measured serial throughput.", color=GRAY, fontsize=8.5)
    return fig, ["Five-fold mean accuracy versus measured batch-one ORT FP32 FPS.",
                 "Marker area is affine in GFLOPs. Dotted frontier maximizes both axes within each panel.",
                 "Dual-model accuracy is inherited from the matching task component. Latency is measured serial execution.",
                 "30 FPS is a reference line. The measured FPS covers model inference."]


def ablation(src):
    fold = src.json(ABLATION_STATS)["fold_values"]
    tests = src.json(REPORT)["holm_tests"]
    gain = next(r for r in tests if (r["comparator"], r["cohort"], r["metric"]) == (M0, "kvasir", "dice"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.1, 5.45), gridspec_kw={"width_ratios": (1.15, 1)})
    fig.subplots_adjust(left=.075, right=.97, bottom=.233, top=.88, wspace=.29)
    groups = (("bkai_mdice", "BKAI mDice", BLUE), ("bkai_cls_auc", "BKAI class AUC", VERMILION),
              ("kvasir_mdice", "Kvasir mDice", GREEN))
    position = np.arange(len(ABLATIONS))
    for (metric, label, color), d in zip(groups, (-.22, 0., .22)):
        values = np.array([fold[m][metric] for m in ABLATIONS])
        if values.shape != (5, 5) or not np.isfinite(values).all():
            raise ValueError(f"Incomplete fold metrics: {metric}")
        x = position + d
        a.scatter((x[:, None] + np.linspace(-.052, .052, values.shape[1])).ravel(), values.ravel(),
                  s=13, color=color, alpha=.55, linewidths=0, zorder=3)
        a.errorbar(x, values.mean(1), yerr=values.std(1, ddof=1), color=color, fmt="o",
                   mfc="white", mew=1.5, ms=6.5, capsize=3, lw=1.2, label=label, zorder=4)
    a.set_xticks(position, ["M0\nVanilla", "M1\n+ L-BADD", "M2\n+ OMF", "M3\nRaw UW", "M4\nBounded UW"])
    a.grid(axis="y")
    a.set_axisbelow(True)
    a.set_ylabel("Score")
    a.legend(loc="upper center", bbox_to_anchor=(.5, 1.02), ncols=3, frameon=False, fontsize=8.3)
    a.margins(y=.18)
    heading(a, "A", "Five-fold ablation")

    for model, name, color, ls in ((M3, "Raw UW", VERMILION, "-"), (M4, "Bounded UW", BLUE, "--")):
        weights = []
        for k in range(5):
            path = ABLATION / model / f"fold_{k}" / f"{model}_history.json"
            history = src.json(path)["epochs"]
            if [r["epoch"] for r in history] != list(range(1, 51)):
                raise ValueError(f"Invalid training trajectory {path}")
            weights.append([r["effective_weights"]["cls"] / r["effective_weights"]["seg"] for r in history])
        weight = np.array(weights)
        if not np.isfinite(weight).all() or np.any(weight <= 0) or (model == M4 and np.any(weight > 1 + 1e-7)):
            raise ValueError(f"Invalid effective task weights {model}")
        epoch = np.arange(1, 1 + weight.shape[1])
        b.fill_between(epoch, weight.min(0), weight.max(0), color=color, alpha=.18)
        b.plot(epoch, weight.mean(0), lw=2, color=color, ls=ls,
               label=f"{name}   final {weight.mean(0)[-1]:.2f}×")
    b.axhline(1, lw=1, ls=":", color=GRAY)
    b.set_xticks((1, 10, 20, 30, 40, 50))
    b.set_xlabel("Epoch")
    b.set_ylabel("Effective weight ratio (classification / segmentation)")
    b.grid(axis="y")
    b.set_axisbelow(True)
    b.legend(loc="center right", frameon=False)
    heading(b, "B", "Task weighting through training")
    fig.text(.075, .096, f"Kvasir M1 − M0: {gain['effect']:+.3f} Dice   |   exploratory Holm p = {gain['p_holm']:.2e}",
             color=GREEN, fontsize=9.5, fontweight="bold")
    fig.text(.075, .051, "A: points show individual folds and mean ± sample SD.   B: lines show fold means, with bands spanning the five-fold range.", color=GRAY, fontsize=8.5)
    return fig, ["Fold values from the archived ablation report. Points show five folds plus mean and sample SD.",
                 "Kvasir annotation uses the image-paired average Dice difference and internal-family Holm p.",
                 "Task ratio is effective cls/seg weight per fold and epoch. Lines show mean. Bands show min–max."]


def roc_and_cm(src):
    report = src.json(REPORT)["oof_classification"]
    y, pure, prob = oof(src)
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.25), gridspec_kw={"width_ratios": (1.03, 1.03, .97)})
    fig.subplots_adjust(left=.065, right=.965, bottom=.225, top=.85, wspace=.39)
    for i, (subset, mask, ax) in enumerate(zip(("all", "pure"), (np.ones(len(y), bool), pure), axes)):
        ax.plot((0, 1), (0, 1), color=GRAY, linestyle=":", lw=1)
        for model, ls in zip(CLASSIFIERS, ("-", "--", "-.", ":")):
            fpr, tpr, _ = roc_curve(y[mask], prob[model][mask], drop_intermediate=False)
            stats = report[model][subset]
            if stats["n"] != mask.sum() or not math.isclose(np.trapezoid(tpr, fpr), stats["auc"], abs_tol=1e-12):
                raise ValueError(f"ROC does not reproduce the reported AUC: {model}")
            low, high = stats["auc_ci95"]
            short = {M1: "EdgePolyp-MTL", M0: "Vanilla-MTL"}.get(model, NAMES[model])
            ax.plot(fpr, tpr, color=COLORS[model], ls=ls, lw=2 if model == M1 else 1.55,
                    label=f"{short}   {stats['auc']:.3f} [{low:.3f}, {high:.3f}]")
        ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False-positive rate", ylabel="True-positive rate")
        ax.set_aspect("equal")
        ax.grid()
        ax.set_axisbelow(True)
        ax.legend(loc="lower right", frameon=True, edgecolor="none", facecolor="white", fontsize=7.4)
        heading(ax, "AB"[i], f"{'All BKAI' if i == 0 else 'Pure-class BKAI'} (n = {mask.sum():,})")
    cm = report[M1]["all"]["confusion"]
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    count = np.zeros((2, 2), dtype=int)
    np.add.at(count, (y, (prob[M1] >= report[M1]["all"]["threshold"]).astype(int)), 1)
    np.testing.assert_array_equal(matrix, count)
    proportions = matrix / matrix.sum(1, keepdims=True)
    c = axes[2]
    cell_edges = np.arange(len(matrix) + 1) - .5
    c.pcolormesh(cell_edges, cell_edges, proportions, vmin=0, vmax=1, cmap="Blues")
    c.invert_yaxis()
    c.set_aspect("equal")
    for i, j in np.ndindex(matrix.shape):
        c.text(j, i, f"{matrix[i, j]:,}\n{proportions[i, j]:.1%}", va="center", ha="center",
               fontsize=15, fontweight="bold", color="white" if proportions[i, j] > .65 else INK)
    for spine in c.spines.values():
        spine.set_visible(False)
    c.set_xticks((0, 1), ("Non-neoplastic", "Neoplastic"))
    c.set_yticks((0, 1), ("Non-neoplastic", "Neoplastic"))
    c.tick_params(length=0, labelsize=8)
    c.set(xlabel="Predicted class", ylabel="Reference class")
    heading(c, "C", f"EdgePolyp-MTL at {report[M1]['all']['threshold']:.1f}")
    stats = report[M1]["all"]
    fig.text(.065, .085, f"OOF AUC with stratified bootstrap 95% CI. Each confusion-matrix row sums to 100%.   M1 Brier {stats['brier']:.3f}   |   ECE₁₀ {stats['ece']:.3f}.", fontsize=9, color=GRAY)
    return fig, ["OOF ROC from the aligned held-out probabilities; no per-fold ROC averaging.",
                 "AUC and stratified percentile intervals must reproduce the M5 statistical report.",
                 "Confusion matrix uses threshold ≥0.5 and normalizes by the reference-class row."]


def read_img(src, path, mode):
    with Image.open(io.BytesIO(src.bytes(path))) as image:
        return np.asarray(image.convert(mode))


def qualitative(src):
    manifest = src.json(CASES / "cases_manifest.json")
    cases = manifest["cases"]
    groups = Counter(row["group"] for row in cases)
    if (groups != {"bkai_success": 4, "bkai_failure": 3, "kvasir_gain": 2, "kvasir_failure": 2}
            or len({c["image_id"] for c in cases}) != len(cases) or not manifest["gradcam_verified"]):
        raise ValueError("Invalid or unverified case manifest")
    fig = plt.figure(figsize=(8.6, 12.5))
    grid = fig.add_gridspec(15, 6, left=.055, right=.97, bottom=.052, top=.962,
                           height_ratios=[.29, .24, *([1]*7), .37, .24, *([1]*4)],
                           width_ratios=[1.64, 1, 1, 1, 1, 1], wspace=.1, hspace=.10)
    labels = ("Original", "GT mask", "M0 prediction", "M1 prediction", "M1 Grad-CAM")
    for row, col_names, title in ((0, labels, "A   BKAI held-out cases"), (9, labels[:-1], "B   Kvasir-SEG zero-shot cases")):
        ax = fig.add_subplot(grid[row, :])
        ax.axis("off")
        ax.text(0, .4, title, ha="left", va="center", fontweight="bold", fontsize=13)
        for col, label in enumerate(col_names, start=1):
            ax = fig.add_subplot(grid[row+1, col])
            ax.axis("off")
            ax.text(.5, .45, label, ha="center", va="center", fontsize=8, fontweight="bold")

    for row, case in zip((*range(2, 9), *range(11, 15)), cases):
        bkai = case["dataset"] == "bkai"
        if bkai != (row < 9) or not case["replay_verified"]:
            raise ValueError("Unexpected case order or replay status")
        folder = CASES / case["directory"]
        names = [case["original"], "gt.png", "M0.png", "M1.png"]
        if bkai:
            names.append("gradcam.png")
        images = [read_img(src, folder / name, "L" if name in ("gt.png", "M0.png", "M1.png") else "RGB")
                  for name in names]
        truth = images[1] > 0
        for imp, key in zip(images[2:4], ("M0", "M1")):
            pred = imp > 0
            denominator = truth.sum() + pred.sum()
            dice = (2 * (truth & pred).sum() / denominator) if denominator else 1
            if not math.isclose(dice, case[key]["dice"], rel_tol=0, abs_tol=1e-12):
                raise ValueError("Dice mismatch with exported masks")
        caption = fig.add_subplot(grid[row, 0])
        caption.axis("off")
        key = case["image_id"][:8] if bkai else case["image_id"]
        display = f"Fold {case['fold']} Dice   {case['M0']['dice']:.3f} / {case['M1']['dice']:.3f}"
        if bkai:
            label = "Neoplastic" if case["M1"]["y_true"] else "Non-neoplastic"
            if case["M1"]["is_mixed"]:
                label += " (mixed)"
            note = f"GT: {label}\nM1 P(neoplastic) {case['m1_probability']:.3f}\n{display}"
        else:
            for model in ("M0", "M1"):
                np.testing.assert_allclose(np.mean(case[f"dice_{model}"]), case[f"mean_{model}"], atol=1e-12, rtol=0)
                if case[f"dice_{model}"][case["fold"]] != case[model]["dice"]:
                    raise ValueError("Manifest display fold mismatch")
            note = f"Mean Dice   {case['mean_M0']:.3f} / {case['mean_M1']:.3f}\n{display}"
        group = case["group"].split("_", 1)[1].capitalize()
        caption.text(0, .87, group, va="top", fontsize=8.3, fontweight="bold",
                     color=VERMILION if group == "Failure" else BLUE)
        caption.text(0, .66, key, va="top", fontsize=6.8 if not bkai else 8, family="monospace")
        caption.text(0, .44, note, va="top", fontsize=7.1, linespacing=1.25)
        for col, img in enumerate(images, start=1):
            ax = fig.add_subplot(grid[row, col])
            ax.axis("off")
            ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    fig.text(.055, .025, "Dice pairs are M0 / M1. Kvasir means use five fold models, with the manifest-selected fold shown.", color=GRAY, fontsize=7.7)
    return fig, ["Case order, selections and values from the verified manifest.",
                 "Each cell uses the corresponding exported image or mask. Masks are displayed as grayscale.",
                 "All panel mask Dice values independently recomputed from displayed binary masks.",
                 "BKAI uses the held-out fold. Kvasir fold means and selected-fold values are checked against the manifest."]


def source_check(path):
    """Reject deterministic-looking literal series as well as synthetic plot inputs."""
    module = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(module):
        if isinstance(node, ast.Attribute) and node.attr in ("random", "default_rng", "rand", "randn"):
            raise ValueError("RNG reference in plot module")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("scatter", "errorbar", "fill_between", "imshow", "plot", "array"):
                # The only literal coordinates used as data are the theoretical ROC diagonal.
                for arg in node.args[:2]:
                    if isinstance(arg, (ast.List, ast.Tuple)):
                        if node.func.attr == "plot" and ast.literal_eval(arg) == (0, 1):
                            continue
                        if all(isinstance(el, ast.Constant) for el in arg.elts):
                            raise ValueError(f"Literal result series at line {node.lineno}")
    return "PASS"


def check_layout(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    for artist in fig.findobj(Text):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        box = artist.get_window_extent(renderer)
        if (box.x0 < bounds.x0 - .5 or box.x1 > bounds.x1 + .5
                or box.y0 < bounds.y0 - .5 or box.y1 > bounds.y1 + .5):
            raise ValueError(f"Text clipped: {artist.get_text()}")
    for ax in fig.axes:
        labels = [(text.get_text(), Text.get_window_extent(text, renderer))
                  for text in ax.texts if isinstance(text, matplotlib.text.Annotation)]
        for i, (label, box) in enumerate(labels):
            for other, other_box in labels[:i]:
                if box.overlaps(other_box):
                    raise ValueError(f"Annotations overlap: {label}, {other}")


def export(fig, stem):
    check_layout(fig)
    png, pdf = DEST / (stem + ".png"), DEST / (stem + ".pdf")
    fig.savefig(png, dpi=DPI)
    fig.savefig(pdf, dpi=DPI)
    width, height = (round(x * DPI) for x in fig.get_size_inches())
    result = {}
    with Image.open(png) as opened:
        opened.verify()
    with Image.open(png) as opened:
        dpi = opened.info["dpi"]
        if (opened.width, opened.height) != (width, height) or any(abs(d-DPI) > .03 for d in dpi):
            raise ValueError(f"PNG size or DPI mismatch: {stem}")
        preview = opened.convert("RGB")
        preview.thumbnail((1280, 1280))
        if ImageChops.difference(preview, Image.new("RGB", preview.size, "white")).getbbox() is None:
            raise ValueError(f"Blank PNG: {stem}")
        result["png"] = dict(path=relative(png), width_px=opened.width, height_px=opened.height, dpi=list(dpi))
    with pymupdf.open(pdf) as doc:
        if len(doc) != 1:
            raise ValueError(f"Expected one PDF page: {stem}")
        page = doc[0]
        shapes = page.get_drawings()
        images = page.get_images()
        if not page.get_text().strip() or not (shapes or images) or bool(images) != stem.startswith("fig6"):
            raise ValueError(f"Unexpected vector content: {stem}")
        for actual, expected in zip((page.rect.width, page.rect.height), fig.get_size_inches()*72):
            if not math.isclose(actual, expected, abs_tol=.005):
                raise ValueError(f"PDF page size mismatch: {stem}")
        result["pdf"] = dict(path=relative(pdf), width_pt=page.rect.width, height_pt=page.rect.height,
                             vector_paths=len(shapes), raster_image_objects=len(images),
                             vector_text=True, dpi="vector; 600 dpi raster export setting" if images else "vector")
    for entry in result.values():
        path = ROOT / entry["path"]
        entry.update(bytes=path.stat().st_size, sha256=sha(path.read_bytes()))
        if entry["bytes"] <= 0:
            raise ValueError(f"Empty figure: {path}")
    return result


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    style()
    script = ROOT / "scripts/plot_m5_figures.py"
    source_status = source_check(script)
    results = {}
    jobs = {
        "fig3_pareto_efficiency": pareto, "fig4_ablation_negative_transfer": ablation,
        "fig5_roc_calibration_cm": roc_and_cm, "fig6_qualitative_panel": qualitative,
    }
    for stem, render in jobs.items():
        src = Sources()
        fig, rules = render(src)
        try:
            outputs = export(fig, stem)
        finally:
            plt.close(fig)
        direct = dict(src.hashes)
        if relative(REPORT) in direct:
            # Include upstream inputs for derived statistics that feed the panels.
            report = src.json(REPORT)
            inherited = report["source_files_sha256"]
            if stem.startswith("fig4"):
                relevant = {relative(p) for p in (M1_TESTS, MASTER)}
            else:
                relevant = {k for k in inherited if any(f"/{m}/" in k for m in CLASSIFIERS) and
                            k.endswith(("bkai.csv", "oof.csv"))}
            for name in sorted(relevant):
                if sha(src.bytes(ROOT / name)) != inherited[name]:
                    raise ValueError(f"Stale statistical report: {name}")
        results[stem] = dict(script=relative(script), script_sha256=sha(script.read_bytes()),
                             direct_input_files_sha256=direct, input_files_sha256=src.hashes, transformations=rules,
                             command="python scripts/plot_m5_figures.py", generated_at_utc=utc(),
                             automatic_qa=dict(status="PASS", numeric_source_check=source_status,
                                               png_readback="PASS", pdf_content="PASS", layout_bounds="PASS"),
                             **outputs)
        print(stem, outputs["png"]["width_px"], outputs["png"]["height_px"], flush=True)
    write_json(PROVENANCE, dict(figures=results, matplotlib=matplotlib.__version__, python=sys.version.split()[0]))


if __name__ == "__main__":
    main()
