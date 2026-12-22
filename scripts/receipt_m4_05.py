"""Generate the WO-M4-05 receipt only after all experiment files pass validation."""
import shutil
import yaml
import numpy as np
import cv2

from run_cv5_baselines import M0, M1, A1, B1, B2, B3, B4, B5, NAMES, ROOT, CKPT, OUT, ARCHIVE, RESNET, digest, read, csv_rows
from summarize_cv5_baselines import check_archive


def summary(arm):
    fields = ("bkai_mdice", "bkai_small_polyp_mdice", "bkai_hd95", "bkai_cls_auc", "bkai_cls_balanced_acc",
              "bkai_cls_macro_f1", "bkai_pure_auc", "kvasir_mdice", "kvasir_small_polyp_mdice")
    return {k: f"{v['mean']:.6f} ± {v['sd']:.6f}" for k in fields if (v := arm["summary"].get(k))}


def pair(tests):
    results = {}
    for cohort, field, key in (("bkai", "dice", "bkai_dice"), ("bkai", "hd95", "bkai_hd95"),
                               ("bkai", "auc_all", "bkai_oof_auc"), ("bkai", "auc_pure", "bkai_pure_auc"),
                               ("kvasir", "dice", "kvasir_dice")):
        if field not in tests.get(cohort, {}):
            continue
        t = tests[cohort][field]
        diff, ci, p = ((t["diff"], t["ci95"], t["p"]) if "diff" in t else
                       (t["mean_diff"], t["mean_ci95"], t["wilcoxon"]["p"]))
        results[key + "_diff_95ci"] = f"{diff:+.7f} [{ci[0]:+.7f}, {ci[1]:+.7f}]"
        results[key + "_p"] = float(f"{p:.10g}")
    return results


def main():
    master = read(OUT / "master_comparison.json")
    bench = read(OUT / "deployment_benchmark.json")
    previous = read(ARCHIVE / "stats_tests_m1_final.json")
    dest = ROOT / "outputs/qualitative/m1_cases"
    cases = read(dest / "cases_manifest.json")
    assert len(csv_rows(OUT / "master_comparison.csv")) == len(master["models"]) == 8
    assert len(csv_rows(OUT / "deployment_benchmark.csv")) == len(bench["results"]) == 11
    assert len(list(CKPT.rglob("*.pt"))) == 30
    assert check_archive() == master["archive_hashes_verified"]
    assert sorted(p.name for p in (ROOT / "outputs/onnx/cv5_baselines").glob("*.onnx")) == [
        "edgepolyp_mtl_256.onnx", "edgepolyp_mtl_352.onnx"]
    for name in NAMES:
        for i in range(5):
            sub = f"{name}/fold_{i}"
            h = read(OUT / sub / "history.json")
            assert len(h["epochs"]) == 50 and h["checkpoint_sha256"] == digest(CKPT / sub / "best.pt")
            assert h["best_epoch"] == read(OUT / sub / "evaluation.json")["best_epoch"]
    groups = {}
    for group, n in (("bkai_success",4),("bkai_failure",3),("kvasir_gain",2),("kvasir_failure",2)):
        ids = [r["image_id"] for r in cases["cases"] if r["group"] == group]
        assert len(set(ids)) == n
        groups[group + "_ids"] = ids
    for case in cases["cases"]:
        folder = dest / case["directory"]
        raw = np.load(folder / "gradcam_f4.npy", allow_pickle=False)
        assert np.isfinite(raw).all() and np.ptp(raw) > 0 and raw.shape == (11,11)
        assert case["replay_verified"] and cv2.imread(str(folder / case["original"])) is not None
        for image in ("gt", "M0", "M1", "comparison", "gradcam", "heatmap"):
            assert cv2.imread(str(folder / (image + ".png"))) is not None
    groups["gradcam_verified"] = cases["gradcam_verified"]
    notes = [
        "ResNet50 官方预训练下载多次超时，续传后 SHA-256 前缀 11ad3fa6 和模型键校验通过。",
        "EGE-UNet 独立实现，随机初始化预检有 4/123904 个像素超出 atol=rtol=1e-4，正式结果以最佳权重实测为准。",
        "五折均值 ± 样本 SD，HD95 为对应分辨率像素。M1 减对照，配对双侧检验，Bootstrap 2000 次，seed 42，未校正多重比较。",
        "验证折兼用于选模，图像级划分未核实患者独立性。分类为标注派生标签，Kvasir 已用于架构比较，检验属探索性。",
        "部署取第 0 折最佳权重。双模型主延迟为实测串联，sum_ms 为单独耗时之和。Kvasir 按逐图五折均值选例，显示最接近两模型均值的共同折。"]
    for line in (OUT / "run.log").read_text(encoding="utf-8").splitlines():
        if " ERROR " in line or " OOM " in line:
            notes.append(line[:145])
    labels = {M1:"EdgePolyp_MTL_352", A1:"EdgePolyp_MTL_256", "Dual-Light":"Dual_Light_B1_plus_B4",
              "Dual-ASPP":"Dual_ASPP_B2_plus_B4", "Dual-Heavy":"Dual_Heavy_B2_plus_B5"}
    profile, others = {}, {}
    failed = []
    max_diff = 0.
    for name, row in bench["results"].items():
        for stats in bench["samples"][name].values():
            assert len(stats["samples_ms"]) == 100 and min(stats["samples_ms"]) > 0
        if row["parity_violations"]:
            failed.append(name)
            notes.append(f"{name} FP32 超差元素 {row['parity_violations']}，最大绝对误差 {max(row['max_abs_diff_seg'] or 0,row['max_abs_diff_cls'] or 0):.8g}")
        max_diff = max(max_diff, row["max_abs_diff_seg"] or 0, row["max_abs_diff_cls"] or 0)
        values = {k:round(row[k],6) for k in ("params_m","gflops","onnx_mb","ort_cpu_ms","ort_cpu_fps",
                  "cuda_fp16_ms","cuda_fp16_fps","ort_cpu_sum_ms","cuda_fp16_sum_ms") if k in row}
        (profile if name in labels else others)[labels.get(name,name)] = values
    profile["others"] = others
    profile["max_abs_diff_fp32"] = max_diff
    if RESNET.is_file() and digest(RESNET) == "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca":
        RESNET.unlink()
    files = ["docs/project_state.yaml", "docs/M3_architecture_spec.md", "src/models/baselines.py",
             "scripts/summarize_cv5_stats.py", "scripts/run_cv5_baselines.py", "scripts/summarize_cv5_baselines.py",
             "scripts/benchmark_all_models.py", "scripts/export_qualitative_cases.py", "scripts/receipt_m4_05.py",
             "outputs/metrics/cv5_ablation/stats_tests_m1_final.json", "outputs/metrics/cv5_baselines/",
             "outputs/metrics/cv5_baselines/master_comparison.csv", "outputs/metrics/cv5_baselines/master_comparison.json",
             "outputs/metrics/cv5_baselines/deployment_benchmark.csv", "outputs/metrics/cv5_baselines/deployment_benchmark.json",
             "outputs/checkpoints/cv5_baselines/", "outputs/onnx/cv5_baselines/", "outputs/qualitative/m1_cases/cases_manifest.json",
             "docs/receipts/RCP-M4-05.md"]
    assert all((ROOT / path).exists() for path in files[:-1])
    receipt = dict(work_order_id="WO-M4-05", project_id="PROJ-POLYP-EDGE-01", workspace=str(ROOT),
                   status="PARTIAL" if failed else "SUCCESS", total_new_runs_completed="30 / 30",
                   m1_vs_m0_stat_tests=pair(previous[M0]), m1_vs_m4_stat_tests=pair(previous["M4_edgepolyp_proposed"]),
                   cv5_master_comparison={labels[M1] if n == M1 else n:summary(m) for n,m in master["models"].items()},
                   baseline_stat_tests_vs_M1={n:pair(t) for n,t in master["tests"].items()},
                   deployment_benchmark=profile, qualitative_cases_exported=groups,
                   disk_after_gb=dict(disk_f_free_gb=round(shutil.disk_usage(ROOT).free/2**30,3)),
                   files_created_or_updated=files, issues_or_blockers=notes)
    body = yaml.safe_dump(receipt, sort_keys=False, allow_unicode=True, width=180)
    assert yaml.safe_load(body) == receipt
    path = ROOT / files[-1]
    path.write_text("```yaml\n" + body + "```\n", encoding="utf-8")
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
