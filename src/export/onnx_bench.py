"""Measure deployment graphs with the same weights and inputs on each backend."""
import json
import statistics
import sys
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import thop
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.models.edgepolyp_mtl import EdgePolypMTL

BACKBONE = "mobilenetv3_large_100"
WARMUP = 20
ITERS = 100
OUTPUT_NAMES = ["seg_logits", "cls_logits"]


def measure(forward, *, cuda=False):
    for _ in range(WARMUP):
        forward()
    timings = []
    for _ in range(ITERS):
        if cuda:
            torch.cuda.synchronize()
        start = time.perf_counter_ns()
        forward()
        if cuda:
            torch.cuda.synchronize()
        timings.append((time.perf_counter_ns() - start) / 1e6)
    mean = statistics.fmean(timings)
    return {
        "ms": round(mean, 5), "fps": round(1000 / mean, 4),
        "median_ms": round(statistics.median(timings), 5),
        "p95_ms": round(float(np.percentile(timings, 95)), 5),
        "samples_ms": timings,
    }


def profile_resolution(model, gpu_model, size):
    x = torch.randn(1, 3, size, size)
    reference = model(x)
    macs, _ = thop.profile(deepcopy(model), inputs=(x,), verbose=False)
    path = ROOT / "outputs" / "onnx" / f"edgepolyp_mtl_{size}.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.onnx")
    try:
        torch.onnx.export(
            model, x, str(temp), input_names=["image"], output_names=OUTPUT_NAMES,
            opset_version=17, dynamo=False,
        )
        graph = onnx.load(str(temp))
        onnx.checker.check_model(graph)
        if [v.name for v in graph.graph.output] != OUTPUT_NAMES:
            raise ValueError("Unexpected ONNX outputs")
        if any("edge_head" in n.name for n in graph.graph.node):
            raise ValueError("Auxiliary edge head was exported")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(str(temp), sess_options=opts, providers=["CPUExecutionProvider"])
        feed = {"image": x.numpy()}
        outputs = session.run(OUTPUT_NAMES, feed)
        errors = {}
        for key, actual in zip(OUTPUT_NAMES, outputs):
            expected = reference[key].numpy()
            if not np.isfinite(actual).all() or not np.isfinite(expected).all():
                raise FloatingPointError(key)
            np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
            errors[key] = float(np.max(np.abs(expected - actual)))
        cpu = measure(lambda: session.run(OUTPUT_NAMES, feed))
        del session
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    gpu_input = x.cuda().half()
    for output in gpu_model(gpu_input).values():
        if output.dtype != torch.float16 or not torch.isfinite(output).all().item():
            raise FloatingPointError("Invalid CUDA FP16 output")
    cuda = measure(lambda: gpu_model(gpu_input), cuda=True)
    return {
        "shape": list(x.shape), "macs": int(macs), "gflops": 2 * macs / 1e9,
        "onnx_path": path.relative_to(ROOT).as_posix(),
        "onnx_size_mb": path.stat().st_size / 1e6,
        "onnx_max_abs_diff_seg": errors["seg_logits"],
        "onnx_max_abs_diff_cls": errors["cls_logits"],
        "ort_cpu_fp32_ms": cpu["ms"], "ort_cpu_fp32_fps": cpu["fps"],
        "torch_cuda_fp16_ms": cuda["ms"], "torch_cuda_fp16_fps": cuda["fps"],
        "timings": {"ort_cpu_fp32": cpu, "torch_cuda_fp16": cuda},
    }


@torch.no_grad()
def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    original = EdgePolypMTL(backbone=BACKBONE, pretrained=False)
    deploy = original.to_deploy()
    train_params = sum(p.numel() for p in original.parameters())
    deploy_params = sum(p.numel() for p in deploy.parameters())
    example = torch.randn(1, 3, 256, 256)
    torch.testing.assert_close(original.eval()(example), deploy(example), rtol=0, atol=0)
    gpu_model = deepcopy(deploy).cuda().half()
    report = {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backbone": BACKBONE, "weights": "random initialization, seed=42",
        "train_params_m": train_params / 1e6, "deploy_params_m": deploy_params / 1e6,
        "params_scope": "model only, excludes loss parameters",
        "gflops_convention": "2 x THOP MACs / 1e9, approximate, functional ops may be omitted",
        "onnx_opset": 17, "atol": 1e-4, "rtol": 1e-4,
        "warmup": WARMUP, "iters": ITERS, "ort_intra_threads": 4, "ort_inter_threads": 1,
        "timing": "batch 1, resident input, wall clock, CUDA synchronized before and after each iteration",
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "ort": ort.__version__,
        "onnx": onnx.__version__,
    }
    for size in (352, 256):
        result = profile_resolution(deploy, gpu_model, size)
        report[f"res_{size}"] = result
        print({k: v for k, v in result.items() if k != "timings"}, flush=True)
    output = ROOT / "outputs" / "metrics" / "edgepolyp_mtl_profile.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(output)
    print("Model parameters, train and deploy:", train_params, deploy_params)


if __name__ == "__main__":
    main()
