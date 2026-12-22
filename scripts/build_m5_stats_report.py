"""Recompute WO-M5-01 statistics from the immutable CV5 and deployment archives."""
import csv
import hashlib
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
ABLATION = ROOT / "outputs/metrics/cv5_ablation"
BASELINE = ROOT / "outputs/metrics/cv5_baselines"
CASES = ROOT / "outputs/qualitative/m1_cases"
OUT = ROOT / "outputs/metrics/m5_validation"
MASTER = BASELINE / "master_comparison.json"
DEPLOY = BASELINE / "deployment_benchmark.json"
ABLATION_STATS = ABLATION / "stats_tests.json"
M1_TESTS = ABLATION / "stats_tests_m1_final.json"
REPORT = OUT / "statistical_report.json"
M0, M1, M2, M3, M4 = (
    "M0_vanilla_mtl", "M1_plus_lbadd", "M2_plus_omf", "M3_full_raw_uw", "M4_edgepolyp_proposed",
)
A1 = "A1_edgepolyp_256"
B1, B2, B3, B4, B5 = (
    "B1_unet_mv3", "B2_deeplabv3plus_mv3", "B3_ege_unet", "B4_cls_mv3", "B5_cls_resnet50",
)
ABLATIONS = (M0, M1, M2, M3, M4)
CLASSIFIERS = (M1, M0, B4, B5)
THRESHOLD, BINS, B, SEED = 0.5, 10, 2000, 42
RATES = ("sensitivity", "specificity", "ppv", "npv", "balanced_acc", "macro_f1")


def relative(path):
    return path.resolve().relative_to(ROOT).as_posix()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


class Sources:
    """Track the exact bytes consumed, including image assets when rendering."""
    def __init__(self):
        self.hashes = {}

    def bytes(self, path):
        data = path.read_bytes()
        name = relative(path)
        digest = sha(data)
        if self.hashes.setdefault(name, digest) != digest:
            raise ValueError(f"Input changed during execution: {name}")
        return data

    def json(self, path):
        return json.loads(self.bytes(path))

    def csv(self, path):
        return list(csv.DictReader(io.StringIO(self.bytes(path).decode("utf-8-sig"), newline="")))


def write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    fields = dict.fromkeys(key for row in rows for key in row)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def spread(values):
    return dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)),
                fold_values=np.asarray(values).tolist())


def ci(draws):
    return np.quantile(draws, (0.025, 0.975)).tolist()


def fold_maps(src, directory, model, cohort, value):
    paths = [directory / model / f"fold_{k}" / f"{cohort}.csv" for k in range(5)]
    result = []
    n = 200 if cohort == "bkai" else 1000
    for path in paths:
        rows = src.csv(path)
        by_id = {r["image_id"]: value(r) for r in rows}
        if len(rows) != n or len(by_id) != n or "" in by_id:
            raise ValueError(f"Incomplete or duplicated rows: {path}")
        result.append(by_id)
    all_ids = set().union(*(set(fold) for fold in result))
    if len(all_ids) != 1000 or (cohort == "kvasir" and any(set(fold) != all_ids for fold in result)):
        raise ValueError(f"Incorrect cohort coverage: {model} {cohort}")
    return result


def normalized_hd95(src, master, old):
    pixels = {}
    results = {}
    for model in dict.fromkeys((*master, *ABLATIONS)):
        if model in (B4, B5):
            continue
        size = master[model]["size"] if model in master else master[M1]["size"]
        diagonal = math.hypot(size, size)
        results[model] = dict(height=size, width=size, diagonal_px=diagonal)
        for cohort in ("bkai", "kvasir"):
            folds = fold_maps(src, ABLATION if model in ABLATIONS else BASELINE,
                              model, cohort, lambda r: float(r["hd95"]))
            values = [np.asarray(list(fold.values())) for fold in folds]
            if any(not np.all(np.isfinite(v) & (v >= 0) & (v <= math.hypot(size-1, size-1) + 1e-8))
                   for v in values):
                raise ValueError(f"Invalid HD95: {model} {cohort}")
            means = np.array([v.mean() for v in values])
            expected = (old[model][f"{cohort}_hd95"] if model in old else
                        [f["metrics"][f"{cohort}_hd95"] for f in master[model]["folds"]])
            np.testing.assert_allclose(means, expected, rtol=0, atol=1e-9)
            results[model][cohort] = spread(100 * means / diagonal)
            pixels[model, cohort] = folds
    differences = {}
    for cohort in ("bkai", "kvasir"):
        a, b = (pixels[m, cohort] for m in (M1, A1))
        if any(set(left) != set(right) for left, right in zip(a, b)):
            raise ValueError(f"Unpaired normalized HD95: {cohort}")
        paired = [np.array([100 * (f[key] / results[M1]["diagonal_px"] -
                                   g[key] / results[A1]["diagonal_px"]) for key in sorted(f)])
                  for f, g in zip(a, b)]
        delta = np.concatenate(paired) if cohort == "bkai" else np.mean(paired, axis=0)
        rng = np.random.default_rng(SEED)
        draws = delta[rng.integers(len(delta), size=(B, len(delta)))].mean(axis=1)
        differences[cohort] = dict(n=len(delta), mean_difference_pp=float(delta.mean()), ci95_pp=ci(draws),
                                   fold_mean_differences_pp=[float(x.mean()) for x in paired])
    return dict(unit="percent of input diagonal", formula="100 * HD95_px / hypot(H, W)",
                models=results, M1_minus_A1=differences)


def holm(internal, external):
    comparisons = []
    for family, group in (("internal_ablation", internal), ("external_baselines", external)):
        entries = []
        for model, cohorts in group.items():
            for cohort, tests in cohorts.items():
                for metric, source in tests.items():
                    test = source.get("wilcoxon", source)
                    p = float(test["p"])
                    if not 0 <= p <= 1:
                        raise ValueError("Invalid source p value")
                    entries.append(dict(family=family, comparison=f"M1 vs {model}", comparator=model,
                                        cohort=cohort, metric=metric, n=source["n"],
                                        test="Wilcoxon signed-rank" if "wilcoxon" in source else "centered paired bootstrap",
                                        effect=source.get("mean_diff", source.get("diff")),
                                        ci95_low=source.get("mean_ci95", source.get("ci95"))[0],
                                        ci95_high=source.get("mean_ci95", source.get("ci95"))[1],
                                        p_raw=p, exploratory=True))
        running = 0.
        for rank, row in enumerate(sorted(entries, key=lambda e: e["p_raw"])):
            running = max(running, min(1., (len(entries) - rank) * row["p_raw"]))
            row.update(p_holm=running, family_size=len(entries))
        comparisons.extend(entries)
    return comparisons


def oof(src):
    predictions = {}
    for model in CLASSIFIERS:
        archive = ABLATION if model in ABLATIONS else BASELINE
        path = archive / model / "oof.csv"

        def label(row):
            y, mixed, p = int(row["y_true"]), int(row["is_mixed"]), float(row["y_prob"])
            if y not in (0, 1) or mixed not in (0, 1) or not 0 <= p <= 1:
                raise ValueError(f"Invalid classification row for {model}")
            return y, mixed, p

        folds = fold_maps(src, archive, model, "bkai", label)
        indexed = {key: (k, *values) for k, fold in enumerate(folds) for key, values in fold.items()}
        if path.is_file():
            rows = src.csv(path)
            combined = {row["image_id"]: (int(row["fold"]), *label(row)) for row in rows}
            if len(rows) != 1000 or combined != indexed:
                raise ValueError(f"OOF differs from held-out predictions: {model}")
        predictions[model] = indexed
    ids = sorted(predictions[M1])
    truth = [predictions[M1][key][:3] for key in ids]
    for model, rows in predictions.items():
        if set(rows) != set(ids) or [rows[key][:3] for key in ids] != truth:
            raise ValueError(f"OOF fold or label mismatch: {model}")
    y = np.array([r[1] for r in truth])
    pure = np.array([r[2] == 0 for r in truth])
    if len(y) != 1000 or pure.sum() != 951:
        raise ValueError("Incorrect OOF cohort sizes")
    return y, pure, {m: np.array([rows[key][3] for key in ids]) for m, rows in predictions.items()}


def operating(tp, fp, tn, fn):
    with np.errstate(divide="ignore", invalid="ignore"):
        sens, spec = tp / (tp + fn), tn / (tn + fp)
        return (sens, spec, tp / (tp + fp), tn / (tn + fn), (sens + spec) / 2,
                tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn))


def classify(y, prob):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(SEED)
    samples = np.concatenate((rng.choice(pos, (B, len(pos))), rng.choice(neg, (B, len(neg)))), axis=1)
    pred = prob >= THRESHOLD
    tp, fp = int(pred[pos].sum()), int(pred[neg].sum())
    tn, fn = len(neg) - fp, len(pos) - tp
    tp_draw, fp_draw = pred[samples[:, :len(pos)]].sum(1), pred[samples[:, len(pos):]].sum(1)
    points = operating(*map(np.float64, (tp, fp, tn, fn)))
    draws = operating(tp_draw, fp_draw, len(neg)-fp_draw, len(pos)-tp_draw)
    metrics = {}
    for name, point, draw in zip(RATES, points, draws):
        finite = draw[np.isfinite(draw)]
        metrics[name] = dict(value=float(point) if np.isfinite(point) else None,
                             ci95=ci(finite) if len(finite) else None, bootstrap_n=len(finite))
    # Mann–Whitney form of AUC, with midranks to handle tied probabilities.
    ranks = rankdata(prob[samples], axis=1)
    auc = (ranks[:, :len(pos)].sum(1) - len(pos)*(len(pos)+1)/2) / (len(pos)*len(neg))
    bins = np.minimum((prob * BINS).astype(int), BINS - 1)
    reliability = []
    for i in range(BINS):
        in_bin = bins == i
        n = int(in_bin.sum())
        reliability.append(dict(low=i/BINS, high=(i+1)/BINS, n=n,
                                mean_probability=float(prob[in_bin].mean()) if n else None,
                                observed_fraction=float(y[in_bin].mean()) if n else None))
    ece = sum(r["n"] * abs(r["mean_probability"] - r["observed_fraction"])
              for r in reliability if r["n"]) / len(y)
    return dict(n=len(y), threshold=THRESHOLD, confusion=dict(tp=tp, fp=fp, tn=tn, fn=fn), rates=metrics,
                auc=float(roc_auc_score(y, prob)), auc_ci95=ci(auc), brier=float(np.mean((prob-y)**2)),
                ece=float(ece), reliability=reliability)


def table_row(model, metrics, hd95):
    return dict(model=model, **{k: f"{v['mean']:.6f} ± {v['sd']:.6f}" for k, v in metrics.items()},
                **{f"{k}_hd95_diag_pct": f"{v['mean']:.6f} ± {v['sd']:.6f}"
                   for k, v in hd95.get(model, {}).items() if k in ("bkai", "kvasir")})


def main():
    src = Sources()
    master = src.json(MASTER)
    old = src.json(ABLATION_STATS)
    internal = src.json(M1_TESTS)
    deployment = src.json(DEPLOY)
    hd95 = normalized_hd95(src, master["models"], old["fold_values"])
    tests = holm({m: internal[m] for m in (M0, M4)}, master["tests"])
    y, pure, prob = oof(src)
    clf = {m: dict(all=classify(y, p), pure=classify(y[pure], p[pure])) for m, p in prob.items()}
    for m in CLASSIFIERS:
        for subset, metric in (("all", "auc_all"), ("pure", "auc_pure")):
            comparison = internal[M0] if m in (M0, M1) else master["tests"][m]
            key = "auc_m1" if m == M1 else "auc_comparator"
            np.testing.assert_allclose(clf[m][subset]["auc"], comparison["bkai"][metric][key], atol=1e-12, rtol=0)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "table1_master_comparison.csv", [
        dict(size=v["size"], **table_row(m, v["summary"], hd95["models"])) for m, v in master["models"].items()])
    write_csv(OUT / "table2_ablation_summary.csv", [
        table_row(m, {k: spread(v) for k, v in values.items()}, hd95["models"])
        for m, values in old["fold_values"].items()])
    write_csv(OUT / "table3_deployment_efficiency.csv", list(deployment["results"].values()))
    write_csv(OUT / "table4_stat_tests_holm.csv", tests)
    report = dict(generated_at_utc=utc(), command="python scripts/build_m5_stats_report.py",
                  source_files_sha256=src.hashes, normalized_hd95=hd95, holm_tests=tests, oof_classification=clf,
                  methods=dict(bootstrap_reps=B, seed=SEED, fold_sd_ddof=1,
                               hd95_ci="Paired image percentile bootstrap. On Kvasir, average across five folds within each image first.",
                               holm="One exploratory family for internal comparisons and one for external comparisons. Source CIs are pointwise.",
                               operating_points="Threshold >=0.5. Percentile CI from true-label stratified image bootstrap. Undefined rates omitted from resamples.",
                               calibration="Brier mean squared probability error. ECE uses 10 equal-width probability bins, left-closed with 1 included in the last bin.",
                               limitations="Image-level resampling conditional on fitted models. Patient independence unverified. Validation folds also used for model selection. Kvasir previously used for architecture comparison."))
    write_json(REPORT, report)
    print(f"{len(tests)} Holm-adjusted tests, {len(y)} OOF images ({pure.sum()} pure), {len(src.hashes)} source files")
    print(relative(REPORT))


if __name__ == "__main__":
    main()
