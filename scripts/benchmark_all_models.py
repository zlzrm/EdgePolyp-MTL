"""WO-M4-05. Compare trained fold-zero models on a common batch-one input."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import thop
import torch

from run_5fold_ablation import CKPT as ORIGINAL, OUT as ARCHIVE, digest, read
from run_cv5_baselines import A1, B1, B2, B3, B4, B5, CKPT, M0, M1, OUT, ROOT
from src.engine.trainer import write_json
from src.export.onnx_bench import ITERS, WARMUP, measure
from src.models.baselines import make_model
from src.models.edgepolyp_mtl import EdgePolypMTL
from summarize_cv5_stats import save_csv

DUALS = {"Dual-Light": (B1, B4), "Dual-ASPP": (B2, B4), "Dual-Heavy": (B2, B5)}
DEST = ROOT / "outputs/onnx/cv5_baselines"


def trained(name, fold=0):
    old = name in (M0, M1)
    sub = Path(name) / f"fold_{fold}"
    checkpoint = (ORIGINAL if old else CKPT) / sub / "best.pt"
    history = (ARCHIVE if old else OUT) / sub / (f"{name}_history.json" if old else "history.json")
    h = read(history)
    if digest(checkpoint) != h["checkpoint_sha256"] or len(h["epochs"]) != 50:
        raise ValueError(f"Unverified weights {sub}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["epoch"] != h["best_epoch"] or state["config"] != h["config"] or state["config"]["fold"] != fold:
        raise ValueError(f"Wrong checkpoint {sub}")
    if name in (M1, M0, A1):
        model = EdgePolypMTL(backbone=state["config"]["backbone"], **state["model_args"])
        model.load_state_dict(state["model"])
        return model.to_deploy()
    model = make_model(name)
    model.load_state_dict(state["model"])
    return model.eval()


def export(model, x, path, names):
    torch.onnx.export(model, x, str(path), input_names=["image"], output_names=names,
                      opset_version=17, dynamo=False)
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    if any("edge_head" in n.name for n in graph.graph.node) or [v.name for v in graph.graph.output] != names:
        raise ValueError("Invalid inference graph")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def as_dict(x, names):
    return x if isinstance(x, dict) else {names[0]: x}


def profile(name, model, x, path):
    names = ["cls_logits"] if name in (B4, B5) else ["seg_logits"]
    if name in (M0, M1, A1):
        names.append("cls_logits")
    session = export(model, x, path, names)
    feed = {"image": x.numpy()}
    expected = as_dict(model(x), names)
    errors = {}
    violations = 0
    for key, out in zip(names, session.run(names, feed)):
        ref = expected[key].numpy()
        if not np.isfinite(ref).all() or not np.isfinite(out).all():
            raise FloatingPointError(name)
        if out.shape != ref.shape:
            raise ValueError(f"{name} {key} shape mismatch")
        violations += int(np.count_nonzero(~np.isclose(out, ref, rtol=1e-4, atol=1e-4)))
        errors[key] = float(np.max(np.abs(out - ref)))
    macs, _ = thop.profile(deepcopy(model), inputs=(x,), verbose=False)
    params = sum(p.numel() for p in model.parameters())
    gpu, half = model.cuda().half(), x.cuda().half()
    for value in as_dict(gpu(half), names).values():
        if value.dtype != torch.float16 or not torch.isfinite(value).all():
            raise FloatingPointError(f"CUDA FP16 {name}")
    row = dict(model=name, size=x.shape[-1], params_m=params/1e6, gflops=2*macs/1e9,
               onnx_mb=path.stat().st_size/1e6, max_abs_diff_seg=errors.get("seg_logits"),
               max_abs_diff_cls=errors.get("cls_logits"), parity_violations=violations)
    return row, (lambda: session.run(names, feed), lambda: gpu(half))


def timings(row, funcs):
    samples = {}
    for backend, fn in zip(("ort_cpu", "cuda_fp16"), funcs):
        result = measure(fn, cuda=backend == "cuda_fp16")
        samples[backend] = result
        row[backend + "_ms"] = result["ms"]
        row[backend + "_fps"] = result["fps"]
    print(row, flush=True)
    return samples


def sequential(a, b):
    def run():
        return a(), b()
    return run


@torch.no_grad()
def main():
    DEST.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    inputs = {size: torch.randn(1, 3, size, size) for size in (352, 256)}
    results, samples, runners = {}, {}, {}
    with TemporaryDirectory(dir=DEST) as tmp:
        for name in (M1, A1, M0, B1, B2, B3, B4, B5):
            size = 256 if name == A1 else 352
            path = Path(tmp) / f"{name}.onnx"
            row, funcs = profile(name, trained(name), inputs[size], path)
            samples[name] = timings(row, funcs)
            results[name] = row
            if name in (B1, B2, B4, B5):
                runners[name] = funcs
            del funcs
            if name in (M1, A1):
                path.replace(DEST / f"edgepolyp_mtl_{size}.onnx")
        for name, (seg, cls) in DUALS.items():
            a, b = results[seg], results[cls]
            row = dict(model=name, size=352, segmentation=seg, classification=cls,
                       max_abs_diff_seg=a["max_abs_diff_seg"], max_abs_diff_cls=b["max_abs_diff_cls"],
                       parity_violations=a["parity_violations"] + b["parity_violations"])
            for field in ("params_m", "gflops", "onnx_mb"):
                row[field] = a[field] + b[field]
            for key in ("ort_cpu", "cuda_fp16"):
                ms = a[key + "_ms"] + b[key + "_ms"]
                row[key + "_sum_ms"] = ms
                row[key + "_sum_fps"] = 1000 / ms
            pair = [sequential(f, g) for f, g in zip(runners[seg], runners[cls])]
            samples[name] = timings(row, pair)
            results[name] = row
        del runners, pair
    report = dict(fold=0, seed=42, batch_size=1, warmup=WARMUP, iterations=ITERS,
                  device=torch.cuda.get_device_name(), torch=torch.__version__, ort=ort.__version__,
                  cpu="ORT FP32 sequential, intra 4, inter 1, spin disabled", cuda="PyTorch FP16 synchronized",
                  input="fixed normal tensor, no data transfer or preprocessing in timings",
                  units="MB=1e6 bytes. GFLOPs=2*THOP MACs/1e9, excludes uncounted functional operations",
                  parity="FP32 logits, atol=rtol=1e-4. Dual models use same two independent graphs.",
                  dual="*_sum_ms adds standalone latencies. *_ms measures sequential execution.",
                  results=results, samples=samples)
    save_csv(OUT / "deployment_benchmark.csv", list(results.values()))
    write_json(OUT / "deployment_benchmark.json", report)


if __name__ == "__main__":
    main()
