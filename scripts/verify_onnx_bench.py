"""Check a synthetic MobileNet export and single-image inference on this machine."""
import json
import statistics
import tempfile
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL = "mobilenetv3_large_100"
SHAPE = (1, 3, 352, 352)
WARMUP = 10
RUNS = 50


def measure(forward, synchronize=None):
    for _ in range(WARMUP):
        forward()
    if synchronize:
        synchronize()
    timings = []
    for _ in range(RUNS):
        start = time.perf_counter_ns()
        forward()
        if synchronize:
            synchronize()
        timings.append((time.perf_counter_ns() - start) / 1e6)
    mean = statistics.fmean(timings)
    return {
        "ms_per_image": round(mean, 4),
        "fps": round(1000 / mean, 3),
        "median_ms": round(statistics.median(timings), 4),
        "p95_ms": round(float(np.percentile(timings, 95)), 4),
        "samples_ms": timings,
    }


@torch.no_grad()
def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    model = timm.create_model(MODEL, pretrained=False).eval()
    x = torch.randn(SHAPE)
    reference = model(x).numpy()
    result = {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": MODEL, "pretrained": False, "shape": SHAPE, "seed": 42,
        "versions": {name: version(name) for name in ("torch", "timm", "onnx", "onnxruntime")},
        "warmup": WARMUP, "iterations": RUNS, "opset": 17,
        "timing": "Single request wall time, preallocated inputs, CUDA synchronized per image. Excludes preprocessing and device transfers.",
        "onnx_export": "FAIL",
    }
    try:
        import thop
        # Keep profiler hooks and counters out of the exported model.
        probe = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3))
        macs, params = thop.profile(probe, inputs=(torch.ones(1, 3, 8, 8),), verbose=False)
        result["thop_smoke"] = "PASS" if macs == 3888 and params == 112 else "FAIL"
    except Exception as exc:
        result["thop_smoke"] = type(exc).__name__
    try:
        onnx_dir = ROOT / "outputs" / "onnx"
        onnx_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=onnx_dir) as tmp:
            path = Path(tmp) / "mobilenet.onnx"
            torch.onnx.export(
                model, x, str(path), input_names=["image"], output_names=["logits"],
                opset_version=17, dynamo=False,
            )
            onnx.checker.check_model(str(path))
            result["onnx_export"] = "PASS"
            result["onnx_bytes"] = path.stat().st_size
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            session = ort.InferenceSession(
                str(path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            feed = {"image": x.numpy()}
            output = session.run(None, feed)[0]
            np.testing.assert_allclose(output, reference, rtol=1e-3, atol=1e-5)
            result["ort_cpu_fp32"] = {
                "providers": session.get_providers(), "intra_threads": 4, "inter_threads": 1,
                "max_abs_error_vs_torch_cpu": float(np.max(np.abs(output - reference))),
                **measure(lambda: session.run(None, feed)),
            }
            del session
    except Exception as exc:
        result["onnx_error"] = type(exc).__name__
    try:
        model.cuda().half()
        cuda_input = x.cuda().half()
        output = model(cuda_input)
        if output.dtype != torch.float16 or not torch.isfinite(output).all().item():
            raise ValueError("Invalid FP16 output")
        result["torch_cuda_fp16"] = {
            "device": torch.cuda.get_device_name(),
            **measure(lambda: model(cuda_input), torch.cuda.synchronize),
        }
    except Exception as exc:
        result["cuda_error"] = type(exc).__name__

    dest = ROOT / "docs" / "receipts" / "onnx_bench_check.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".json.tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(dest)
    for backend in ("ort_cpu_fp32", "torch_cuda_fp16"):
        result.get(backend, {}).pop("samples_ms", None)
    print(json.dumps(result))
    if "onnx_error" in result or "cuda_error" in result:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
