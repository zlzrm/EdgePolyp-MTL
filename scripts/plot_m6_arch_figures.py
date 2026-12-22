"""Audit the locked M1 architecture and render WO-M6-01 diagrams from measured shapes."""
import hashlib
import json
import math
import subprocess
import sys
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pymupdf
import yaml
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as DrawPath
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SCRIPT = Path(__file__).resolve()
MODEL = ROOT / "src/models/edgepolyp_mtl.py"
LOSS = ROOT / "src/losses/mtl_loss.py"
STATE = ROOT / "docs/project_state.yaml"
CONFIG = ROOT / "configs/ablation_5fold.yaml"
LOCAL_BENCHMARK = ROOT / "outputs/metrics/cv5_baselines/deployment_benchmark.json"
REFERENCE_BENCHMARK = ROOT / "results/deployment_benchmark.json"
BENCHMARK = LOCAL_BENCHMARK if LOCAL_BENCHMARK.is_file() else REFERENCE_BENCHMARK
FIGURES = ROOT / "outputs/figures"
PROVENANCE = FIGURES / "figure_provenance.json"
RECEIPT = ROOT / "docs/receipts/RCP-M6-01.md"
VARIANT = "M1_plus_lbadd"
DPI = 600

INK, MUTED, LINE = "#233148", "#4E5C6D", "#CED9E2"
BLUE, GREEN, ORANGE = "#0072B2", "#009E73", "#D55E00"
PALE_BLUE, PALE_GREEN, PALE_ORANGE = "#EAF5FB", "#EDF8F4", "#FFF4EB"


def relative(path):
    return path.relative_to(ROOT).as_posix()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def put_text(path, content):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def hw(shape):
    return "×".join(str(n) for n in shape)


def dimensions(layer):
    return {"in": layer.in_channels, "out": layer.out_channels,
            "kernel": list(layer.kernel_size), "groups": layer.groups}


def separable(block):
    depthwise, pointwise = dimensions(block[0]), dimensions(block[3][0])
    if depthwise["groups"] != depthwise["in"] or depthwise["out"] != pointwise["in"]:
        raise ValueError("Unexpected depthwise-separable block")
    return {"depthwise": depthwise, "pointwise": pointwise}


def forward_trace(model, image):
    import torch
    from torch.nn import functional as F

    decoder = model.decoder
    traced = dict(encoder=model.encoder, boundary=decoder.boundary,
                  gate=decoder.gate, seg=decoder.seg_head, mlp=model.classifier.mlp)
    traced.update({f"p{i}": module for i, module in zip((3, 2, 1), decoder.fusions)})
    traced.update({f"l{i}": module for i, module in enumerate(decoder.projections, 1)})
    if decoder.edge_head is not None and model.training:
        traced["edge"] = decoder.edge_head
    activations = {}

    def hook(name):
        def record(module, args, output):
            activations[name] = (args[0], output)
        return record

    with ExitStack() as stack:
        for name, module in traced.items():
            handle = module.register_forward_hook(hook(name))
            stack.callback(handle.remove)
        result = model(image)
    features = activations["encoder"][1]
    previous = activations["l4"][1]
    up_factors = []
    for level in (3, 2, 1):
        lat = activations[f"l{level}"][1]
        fusion_input, fused = activations[f"p{level}"]
        up = F.interpolate(previous, size=lat.shape[-2:], mode="bilinear", align_corners=False)
        torch.testing.assert_close(fusion_input, up + lat, rtol=0, atol=0)
        up_factors.append([int(a // b) for a, b in zip(lat.shape[-2:], previous.shape[-2:])])
        previous = fused
    p1 = previous
    b_in, boundary = activations["boundary"]
    gate_in, gate = activations["gate"]
    seg_in, logit_map = activations["seg"]
    torch.testing.assert_close(b_in, activations["l1"][1], rtol=0, atol=0)
    torch.testing.assert_close(gate_in, boundary, rtol=0, atol=0)
    torch.testing.assert_close(seg_in, p1 + p1 * gate.sigmoid(), rtol=0, atol=0)
    if torch.equal(seg_in, p1):
        raise ValueError("Residual gate probe did not exercise a nonzero feature")
    size = image.shape[-2:]
    torch.testing.assert_close(result["seg_logits"], F.interpolate(
        logit_map, size=size, mode="bilinear", align_corners=False), rtol=0, atol=0)
    mlp_in, cls = activations["mlp"]
    torch.testing.assert_close(mlp_in, features[-1].mean((-2, -1)), rtol=0, atol=0)
    torch.testing.assert_close(result["cls_logits"], cls, rtol=0, atol=0)
    if "edge" in activations:
        edge_in, edge_map = activations["edge"]
        torch.testing.assert_close(edge_in, boundary, rtol=0, atol=0)
        torch.testing.assert_close(result["edge_logits"], F.interpolate(
            edge_map, size=size, mode="bilinear", align_corners=False), rtol=0, atol=0)
    elif "edge_logits" in result:
        raise ValueError("Unexpected auxiliary output")
    return {
        "input_chw": list(image.shape[1:]),
        "features_chw": [list(x.shape[1:]) for x in features],
        "lateral_chw": [list(activations[f"l{i}"][1].shape[1:]) for i in range(1, 5)],
        "fusion_chw": [list(activations[f"p{i}"][1].shape[1:]) for i in (3, 2, 1)],
        "fusion_up_factors": up_factors,
        "boundary_chw": list(boundary.shape[1:]), "gate_chw": list(gate.shape[1:]),
        "outputs_without_batch": {name: list(x.shape[1:]) for name, x in result.items()},
        "head_up_factors": [int(a // b) for a, b in zip(size, logit_map.shape[-2:])],
    }, result


def audit(state, config, benchmark):
    import torch
    from torch import nn

    from src.losses.mtl_loss import boundary_target
    from src.models.edgepolyp_mtl import EdgePolypMTL

    spec = state["locked_config"]
    settings = config["experiments"][VARIANT]
    flags = {key: settings[key] for key in ("use_lbadd", "use_omf", "detach_mask")}
    if spec["variant"] != VARIANT or any(spec[key] != flags[key] for key in ("use_lbadd", "use_omf")):
        raise ValueError("Project state and archived ablation config disagree")
    if not flags["use_lbadd"] or flags["use_omf"] or spec["encoder"].split(".")[0] != config["backbone"]:
        raise ValueError("Expected the locked M1 MobileNetV3-Large architecture")
    torch.set_num_threads(4)
    torch.manual_seed(config["seed"])
    model = EdgePolypMTL(backbone=config["backbone"], pretrained=False, **flags).train()
    decoder = model.decoder
    rgb_channels = next(layer.in_channels for layer in model.encoder.modules() if isinstance(layer, nn.Conv2d))
    sizes = [tuple(map(int, spec[key].split("x"))) for key in ("main_resolution", "ablation_resolution")]
    if sizes[0] != (config["size"], config["size"]) or sizes[0][0] != benchmark["size"]:
        raise ValueError("Benchmark and locked input size differ")
    training, deployment, shared_parity = {}, {}, {}
    for height, width in sizes:
        name = f"{height}x{width}"
        count = rgb_channels * height * width
        image = torch.linspace(-1.0, 1.0, count).reshape(1, rgb_channels, height, width)
        training[name], train_outputs = forward_trace(model.train(), image)
        if set(train_outputs) != {"seg_logits", "edge_logits", "cls_logits"}:
            raise ValueError("Incorrect train outputs")
        copy = model.to_deploy()
        deployment[name], deploy_outputs = forward_trace(copy, image)
        if copy.training or copy.decoder.edge_head is not None or not copy.deploy_mode:
            raise ValueError("to_deploy did not strip the edge readout")
        expected = model.eval()(image)
        for key in ("seg_logits", "cls_logits"):
            torch.testing.assert_close(deploy_outputs[key], expected[key], rtol=0, atol=0)
        shared_parity[name] = max(float((expected[key] - deploy_outputs[key]).abs().max()) for key in deploy_outputs)
        if training[name]["features_chw"] != deployment[name]["features_chw"]:
            raise ValueError("Feature shapes differ between modes")
    train_params = sum(p.numel() for p in model.parameters())
    deploy_params = sum(p.numel() for p in copy.parameters())
    removed = sum(p.numel() for p in decoder.edge_head.parameters())
    if train_params - deploy_params != removed or round(benchmark["params_m"] * 1e6) != deploy_params:
        raise ValueError("Parameter counts do not match the stripped module or deployment archive")

    # Probe the training target with a binary mask. Discover its square support and
    # check max-minus-min independently on every valid window.
    probe = torch.zeros((1, 1, 11, 11))
    probe[..., 5, 5] = 1
    footprint = boundary_target(probe)[0, 0].nonzero()
    kernel = (footprint.max(0).values - footprint.min(0).values + 1).tolist()
    if kernel[0] != kernel[1] or kernel[0] % 2 != 1 or len(footprint) != math.prod(kernel):
        raise ValueError("Unexpected boundary target footprint")
    mask = torch.zeros_like(probe)
    mask[..., 2:8, 3:9] = 1
    windows = mask.unfold(-2, kernel[0], 1).unfold(-2, kernel[1], 1)
    radius = kernel[0] // 2
    torch.testing.assert_close(boundary_target(mask)[..., radius:-radius, radius:-radius],
                               windows.amax((-2, -1)) - windows.amin((-2, -1)), rtol=0, atol=0)
    base, small = [f"{h}x{w}" for h, w in sizes]
    layers = [layer for layer in model.classifier.mlp if isinstance(layer, nn.Linear)]
    strides = [model.encoder.body.feature_info.reduction()[i] for i in model.encoder.indices]
    return {
        "variant": VARIANT, "backbone": config["backbone"], "encoder_strides": strides, **flags,
        "encoder_channels": model.encoder.channels, "feat_shapes_352": training[base]["features_chw"],
        "feat_shapes_256": training[small]["features_chw"], "train_params": train_params,
        "deploy_params": deploy_params, "removed_edge_head_params": removed,
        "deploy_edge_head_is_none": copy.decoder.edge_head is None,
        "gate_formula": "x + x * sigmoid(gate(boundary))", "gate_verified_both_modes": True,
        "eval_to_deploy_max_abs_diff": shared_parity, "train": training, "deploy": deployment,
        "lbadd": {
            "lateral": [dimensions(layer[0]) for layer in decoder.projections],
            "fusions_deep_to_shallow": [separable(layer) for layer in decoder.fusions],
            "boundary_pointwise": dimensions(decoder.boundary[0][0]),
            "boundary_separable": separable(decoder.boundary[1]), "gate": dimensions(decoder.gate),
            "seg_head": dimensions(decoder.seg_head), "edge_head_train": dimensions(decoder.edge_head),
            "morph_target_kernel": kernel,
        },
        "classifier_linear": [[layer.in_features, layer.out_features] for layer in layers],
    }


class Diagram:
    def __init__(self, width, height, figsize, title, subtitle):
        self.fig, self.ax = plt.subplots(figsize=figsize)
        self.fig.subplots_adjust(left=.025, right=.975, bottom=.035, top=.965)
        self.ax.set(xlim=(0, width), ylim=(0, height))
        self.ax.axis("off")
        self.nodes = []
        self.labels = []
        self.text(.35, height-.4, title, size=16, weight="bold")
        self.text(.35, height-.82, subtitle, size=8.8, color=MUTED)

    def text(self, x, y, label, *, size=8.6, color=INK, weight="normal", align="left", zorder=5):
        artist = self.ax.text(x, y, label, ha=align, va="center", fontsize=size, color=color,
                              fontweight=weight, linespacing=1.30, zorder=zorder)
        self.labels.append(artist)
        return artist

    def box(self, x, y, width, height, title, detail="", *, color=BLUE, face="#FFFFFF", dashed=False,
            title_size=9, detail_size=8.3):
        patch = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=.10",
                               facecolor=face, edgecolor=color, linewidth=1.12,
                               linestyle=(0, (4, 2.5)) if dashed else "-", zorder=3)
        self.ax.add_patch(patch)
        center = x + width/2
        labels = [self.text(center, y + height * (.69 if detail else .5), title,
                            size=title_size, color=color, weight="bold", align="center")]
        if detail:
            labels.append(self.text(center, y + height*.32, detail, size=detail_size, align="center"))
        self.nodes.append((patch, labels))

    def arrow(self, *points, color=MUTED, dashed=False, head=True):
        patch = FancyArrowPatch(path=DrawPath(points), color=color, linewidth=1.15,
                               arrowstyle="-|>" if head else "-", mutation_scale=10.5,
                               linestyle=(0, (4, 2.5)) if dashed else "-", capstyle="round",
                               joinstyle="round", zorder=2)
        self.ax.add_patch(patch)

    def junction(self, x, y, color=MUTED):
        self.ax.plot(x, y, marker="o", markersize=3.1, color=color, zorder=4)

    def check(self):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        scale = self.fig.dpi/72
        margin = 7 * scale
        bounds = self.fig.bbox.padded(-margin)
        node_boxes = [(patch.get_window_extent(renderer), labels) for patch, labels in self.nodes]
        label_boxes = [(artist.get_window_extent(renderer), artist) for artist in self.labels]

        def contains(outer, inner):
            return outer.contains(inner.x0, inner.y0) and outer.contains(inner.x1, inner.y1)

        for index, (box, labels) in enumerate(node_boxes):
            if not contains(bounds, box) or any(box.overlaps(other) for other, _ in node_boxes[:index]):
                raise ValueError(f"Node overlap or margin violation: {labels[0].get_text()}")
            for artist in labels:
                if not contains(box.padded(-3 * scale), artist.get_window_extent(renderer)):
                    raise ValueError(f"Node text does not fit: {artist.get_text()}")
        for index, (box, artist) in enumerate(label_boxes):
            if not contains(bounds, box):
                raise ValueError(f"Label crosses canvas margin: {artist.get_text()}")
            for other, artist2 in label_boxes[:index]:
                if box.overlaps(other):
                    raise ValueError(f"Overlapping text: {artist.get_text()} and {artist2.get_text()}")
            for node, labels in node_boxes:
                if artist not in labels and box.overlaps(node):
                    raise ValueError(f"Label crosses unrelated node: {artist.get_text()}")
        return dict(text_bounds="PASS", text_overlap="PASS", node_overlap="PASS", minimum_canvas_margin_pt=7)


def overview(arch, benchmark, bench):
    size = benchmark["size"]
    run = arch["deploy"][f"{size}x{size}"]
    conv = arch["lbadd"]["edge_head_train"]
    (c4, hidden), (_, out) = arch["classifier_linear"]
    d = Diagram(16, 7.1, (14.4, 6.1), "EdgePolyp-MTL system overview",
                "M1  ·  Shared encoder with segmentation and image-level classification")
    d.text(.44, 5.69, "INPUT & SHARED ENCODER", size=8.8, color=MUTED, weight="bold")
    d.text(5.64, 5.69, "FEATURE PYRAMID", size=8.8, color=MUTED, weight="bold")
    d.text(8.23, 5.69, "SEGMENTATION", size=8.8, color=BLUE, weight="bold")
    d.box(.43, 3.12, 1.64, 1.05, "RGB image", hw(run["input_chw"]), face=PALE_BLUE)
    d.box(2.58, 2.03, 2.51, 3.34, "Shared encoder", "MobileNetV3-Large\nImageNet backbone", face=PALE_BLUE,
          title_size=9.7, detail_size=9.1)
    d.arrow((2.07, 3.645), (2.58, 3.645), color=BLUE)
    centers = (5.00, 4.12, 3.24, 2.36)
    for i, (y, shape, stride) in enumerate(zip(centers, run["features_chw"], arch["encoder_strides"]), 1):
        d.box(5.62, y-.33, 1.78, .66, f"F{i}   ·   stride {stride}", hw(shape), title_size=8.1, detail_size=8.05)
        d.arrow((5.09, y), (5.62, y), color=BLUE)
        d.arrow((7.40, y), (8.23, y), color=BLUE)
    d.box(8.23, 2.03, 2.49, 3.34, "L-BADD decoder", "Top-down fusion\nBoundary-guided gate", face=PALE_BLUE,
          title_size=10, detail_size=9.0)
    d.box(11.46, 4.38, 3.94, .99, "Polyp mask", f"{hw(run['outputs_without_batch']['seg_logits'])}   ·   Sigmoid + threshold",
          title_size=9.7, detail_size=8.45)
    d.arrow((10.72, 4.88), (11.46, 4.88), color=BLUE)
    d.box(11.46, 2.48, 3.94, 1.22, "Auxiliary edge head",
          f"edge_head   ·   {hw(conv['kernel'])} conv ({conv['in']}→{conv['out']})\nStripped in Deploy",
          color=ORANGE, face=PALE_ORANGE, dashed=True, detail_size=8.4)
    d.arrow((10.72, 3.09), (11.46, 3.09), color=ORANGE, dashed=True)
    d.text(8.23, 1.83, "CLASSIFICATION", size=8.8, color=GREEN, weight="bold")
    cy = 1.195
    d.arrow((7.72, 2.36), (7.72, cy), (8.23, cy), color=GREEN)
    d.junction(7.72, 2.36, GREEN)
    d.box(8.23, .79, 1.06, .81, "GAP", f"{c4} features", color=GREEN, face=PALE_GREEN, detail_size=7.9)
    d.arrow((9.29, cy), (9.67, cy), color=GREEN)
    d.box(9.67, .79, 2.96, .81, "MLP classifier", f"Linear({c4}, {hidden}) → ReLU → Linear({hidden}, {out})",
          color=GREEN, face=PALE_GREEN, detail_size=7.9)
    d.arrow((12.63, cy), (13.02, cy), color=GREEN)
    d.box(13.02, .79, 2.38, .81, "neoplastic_present", "Sigmoid probability", color=GREEN,
          face=PALE_GREEN, title_size=8.7)
    d.text(.43, .52, f"Batch {bench['batch_size']} · ORT CPU FP32 · Fold {bench['fold']} weights", color=MUTED, size=8)
    metrics = (f"{arch['deploy_params']/1e6:.2f}M params  |  {benchmark['gflops']:.2f} GFLOPs  |  "
               f"{benchmark['onnx_mb']:.2f} MB ONNX  |  {benchmark['ort_cpu_ms']:.2f} ms CPU ({benchmark['ort_cpu_fps']:.1f} FPS)")
    d.text(15.40, .30, metrics, size=9.2, weight="bold", color=BLUE, align="right")
    return d


def conv_label(row):
    return f"{hw(row['kernel'])} ({row['in']}→{row['out']})"


def times(layers):
    return f"×{layers[0]}" if layers[0] == layers[1] else f"×{hw(layers)}"


def lbadd(arch, benchmark):
    run = arch["train"][f"{benchmark['size']}x{benchmark['size']}"]
    modules = arch["lbadd"]
    d = Diagram(16.4, 10.25, (14, 8.5), "L-BADD decoder",
                "Lateral projection, top-down fusion and residual boundary gating")
    d.text(.46, 9.02, "ENCODER FEATURES", size=8.6, color=MUTED, weight="bold")
    d.text(2.41, 9.02, "LATERAL PROJECTION", size=8.6, color=MUTED, weight="bold")
    d.text(5.36, 9.02, "TOP-DOWN FUSION", size=8.6, color=BLUE, weight="bold")
    centers = (4.82, 6.00, 7.18, 8.36)
    for index, (y, shape, stride, lat, lat_shape) in enumerate(zip(
            centers, run["features_chw"], arch["encoder_strides"], modules["lateral"], run["lateral_chw"]), 1):
        d.box(.46, y-.365, 1.59, .73, f"F{index}  ·  stride {stride}", hw(shape),
              title_size=8.25, detail_size=8.0)
        d.arrow((2.05, y), (2.41, y), color=BLUE)
        d.box(2.41, y-.365, 2.19, .73, f"L{index}  ·  PWConv {hw(lat['kernel'])}",
              f"{lat['in']}→{lat['out']}   ·   {hw(lat_shape)}",
              face=PALE_BLUE, title_size=8.3, detail_size=8.0)
        d.arrow((4.60, y), (5.36, y), color=BLUE)
    d.box(5.36, centers[-1]-.40, 3.56, .80, "P4 = L4", hw(run["lateral_chw"][-1]), face=PALE_BLUE)
    for i, (y, up, block, shape) in enumerate(zip(reversed(centers[:-1]), run["fusion_up_factors"],
            modules["fusions_deep_to_shallow"], run["fusion_chw"])):
        level = 3-i
        prev_bottom = centers[-1]-.40 if i == 0 else y+1.18-.45
        d.arrow((7.14, prev_bottom), (7.14, y+.45), color=BLUE)
        dw = block["depthwise"]
        d.box(5.36, y-.45, 3.56, .90, f"P{level}   ·   Bilinear up {times(up)} + add L{level}",
              f"DSConv {hw(dw['kernel'])} ({dw['out']})  →  {hw(shape)}", face=PALE_BLUE,
              title_size=8.75, detail_size=8.25)

    d.box(9.59, 4.37, 2.50, .90, "Residual gate", "P1 + P1 ⊙ G", face=PALE_GREEN,
          color=GREEN, title_size=9.0)
    d.arrow((8.92, centers[0]), (9.59, centers[0]), color=BLUE)
    seg = modules["seg_head"]
    d.box(12.74, 4.37, 3.04, .90, f"Seg head  ·  {conv_label(seg)}",
          f"Bilinear up {times(run['head_up_factors'])}", face=PALE_BLUE)
    d.arrow((12.09, centers[0]), (12.74, centers[0]), color=BLUE)
    d.box(12.74, 5.64, 3.04, .74, "Polyp segmentation logits", hw(run["outputs_without_batch"]["seg_logits"]))
    d.arrow((14.26, 5.27), (14.26, 5.64), color=BLUE)

    by = 3.28
    bdw = modules["boundary_separable"]["depthwise"]
    bp = modules["boundary_pointwise"]
    stride = arch["encoder_strides"][0]
    d.box(5.36, by-.43, 3.56, .86, f"Stride-{stride} boundary features",
          f"PWConv {bp['in']}→{bp['out']}  →  DSConv {hw(bdw['kernel'])} ({bdw['out']})",
          color=GREEN, face=PALE_GREEN, detail_size=8.15)
    d.arrow((4.97, centers[0]), (4.97, by), (5.36, by), color=GREEN)
    d.junction(4.97, centers[0], GREEN)
    d.box(9.59, by-.43, 2.50, .86, "Gate map G", f"Conv {conv_label(modules['gate'])} → σ",
          color=GREEN, face=PALE_GREEN, detail_size=8.15)
    d.arrow((8.92, by), (9.59, by), color=GREEN)
    d.arrow((10.84, by+.43), (10.84, 4.37), color=GREEN)

    d.text(5.36, 2.45, "TRAIN-ONLY EDGE SUPERVISION", size=8.7, color=ORANGE, weight="bold")
    ey = 1.49
    edge = modules["edge_head_train"]
    d.box(5.36, ey-.44, 3.56, .88, f"Edge head  ·  {conv_label(edge)}",
          f"Bilinear up {times(run['head_up_factors'])}  →  {hw(run['outputs_without_batch']['edge_logits'])}",
          color=ORANGE, face=PALE_ORANGE, dashed=True)
    d.arrow((8.68, by-.43), (8.68, ey+.44), color=ORANGE, dashed=True)
    d.box(9.59, ey-.44, 2.50, .88, "Boundary loss", "BCE + soft Dice", color=ORANGE, face=PALE_ORANGE, dashed=True)
    d.arrow((8.92, ey), (9.59, ey), color=ORANGE, dashed=True)
    d.box(12.74, ey-.44, 3.04, .88, "Target B(M) from GT mask",
          f"{hw(modules['morph_target_kernel'])} morphological gradient",
          color=ORANGE, face=PALE_ORANGE, dashed=True)
    d.arrow((12.74, ey), (12.09, ey), color=ORANGE, dashed=True)
    d.text(.46, .53, "PWConv: pointwise conv + BN + ReLU.   DSConv: depthwise conv + BN + ReLU, then PWConv.",
           size=8.6, color=MUTED)
    d.text(.46, .23, "Bilinear resize uses align_corners=False.   σ is sigmoid, ⊙ is elementwise multiplication.   Dimensions omit batch.",
           size=8.5, color=MUTED)
    return d


def export(diagram, stem):
    qa = diagram.check()
    png, pdf = (FIGURES / f"{stem}.{ext}" for ext in ("png", "pdf"))
    diagram.fig.savefig(png, dpi=DPI)
    diagram.fig.savefig(pdf)
    expected = tuple(round(inches * DPI) for inches in diagram.fig.get_size_inches())
    with Image.open(png) as image:
        size, dpi = image.size, image.info["dpi"]
        image.verify()
    if size != expected or any(abs(d-DPI) > .03 for d in dpi):
        raise ValueError(f"PNG dimension or DPI error: {stem}")
    with pymupdf.open(pdf) as doc:
        page = doc[0]
        text = page.get_text()
        if (len(doc) != 1 or not text.strip() or page.get_images() or not page.get_drawings()
                or not all(abs(a-b) < .01 for a,b in zip((page.rect.width,page.rect.height),
                                                        diagram.fig.get_size_inches()*72))):
            raise ValueError(f"PDF vector or page QA failed: {stem}")
        fonts = [doc.extract_font(entry[0]) for entry in page.get_fonts()]
        if not fonts or any(not name or not binary for name, _, _, binary in fonts):
            raise ValueError(f"Missing embedded PDF font: {stem}")
        if any(not page.rect.contains(pymupdf.Rect(word[:4])) for word in page.get_text("words")):
            raise ValueError(f"PDF text bounds: {stem}")
        qa.update(pdf_vector_paths=len(page.get_drawings()), pdf_embedded_fonts=len(fonts),
                  pdf_raster_objects=len(page.get_images()), pdf_selectable_text="PASS")
    if not png.stat().st_size or not pdf.stat().st_size:
        raise ValueError(f"Empty export: {stem}")
    return {"png": relative(png), "pdf": relative(pdf), "size_px": list(size), "dpi": DPI,
            "png_bytes": png.stat().st_size, "pdf_bytes": pdf.stat().st_size, "auto_qa": "PASS"}, {
            **qa, "measured_png_dpi": list(dpi), "png_verify": "PASS",
            "output_sha256": {relative(p): digest(p) for p in (png, pdf)},
    }


def main():
    state = yaml.safe_load(STATE.read_text(encoding="utf-8"))
    bench = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    row = bench["results"][VARIANT]
    # PyTorch and matplotlib can load different Intel OpenMP runtimes in Conda.
    # Keep the CPU shape probe in its own process.
    worker = subprocess.run([sys.executable, "-X", "utf8", str(SCRIPT), "--audit-json"],
                            check=True, stdout=subprocess.PIPE, encoding="utf-8")
    arch = json.loads(worker.stdout)
    summary_keys = ("encoder_channels", "feat_shapes_352", "feat_shapes_256", "train_params", "deploy_params",
                    "deploy_edge_head_is_none", "gate_verified_both_modes")
    print("Runtime:", json.dumps({key: arch[key] for key in summary_keys}), flush=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
                         "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white"})
    FIGURES.mkdir(parents=True, exist_ok=True)
    manifest = (json.loads(PROVENANCE.read_text(encoding="utf-8"))
                if PROVENANCE.is_file() else {"figures": {}})
    figures = manifest["figures"]
    old = {k: v for k, v in figures.items() if k.startswith(("fig3", "fig4", "fig5", "fig6"))}
    preserved = {path: digest(FIGURES / Path(path).name)
                 for entry in old.values() for path in (entry["png"]["path"], entry["pdf"]["path"])}
    outputs = {}
    for stem, diagram, provenance_inputs, rules in (
        ("fig1_system_overview", overview(arch, row, bench), (MODEL, STATE, CONFIG, BENCHMARK),
         "M1 module hooks with batch-one input. Decoder output shown as a mask after external sigmoid and threshold. Metrics from the archived fold-zero benchmark."),
        ("fig2_lbadd_module", lbadd(arch, row), (MODEL, LOSS, STATE, CONFIG, BENCHMARK),
         "Module hooks verify lateral/fusion shapes, gate inputs, residual identity and head upsampling. The loss target uses a probed morphological gradient."),
    ):
        try:
            output, qa = export(diagram, stem)
        finally:
            plt.close(diagram.fig)
        outputs[stem] = output
        figures[stem] = {"script": relative(SCRIPT), "script_sha256": digest(SCRIPT),
                         "input_files_sha256": {relative(p): digest(p) for p in provenance_inputs},
                         "transformations": rules, "command": "python -X utf8 scripts/plot_m6_arch_figures.py",
                         "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                         "runtime_arch_audit": arch, "deployment_benchmark": row if stem.startswith("fig1") else None,
                         "automatic_qa": {"status": "PASS", **qa},
                         "png": {"path": output["png"], "width_px": output["size_px"][0],
                                 "height_px": output["size_px"][1], "bytes": output["png_bytes"]},
                         "pdf": {"path": output["pdf"], "bytes": output["pdf_bytes"]}}
    if any(digest(ROOT / path) != before for path, before in preserved.items()):
        raise ValueError("M5 figure changed")
    for name, record in old.items():
        if figures[name] != record:
            raise ValueError(f"M5 provenance record changed: {name}")
    report = {"work_order_id": "WO-M6-01", "project_id": state["project_id"], "status": "SUCCESS",
              "runtime_arch_audit": arch, "figures_generated": outputs,
              "files_created_or_updated": [relative(SCRIPT),
                    *[result[key] for result in outputs.values() for key in ("png", "pdf")],
                    relative(PROVENANCE), relative(RECEIPT)],
              "issues_or_blockers": [],
              "notes": [
                  "结构使用未加载权重的定型模型在 CPU 上实测。部署性能来自 M1 第 0 折归档。",
                  "部署移除辅助 Edge Head，边界特征和残差门控继续参与分割。",
                  "特征尺寸为 C×H×W，省略 batch。Fig 1 的掩膜与概率标注包含 logits 后处理。",
                  "原有 Fig 3–6 的文件哈希和溯源记录通过核对。",
              ]}
    body = yaml.safe_dump(report, sort_keys=False, allow_unicode=True, width=125)
    if yaml.safe_load(body) != report:
        raise ValueError("Receipt YAML readback failed")
    put_text(PROVENANCE, json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    if json.loads(PROVENANCE.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Provenance readback failed")
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    put_text(RECEIPT, "```yaml\n" + body + "```\n")
    print(body, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--audit-json"]:
        import torch

        state = yaml.safe_load(STATE.read_text(encoding="utf-8"))
        config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        row = json.loads(BENCHMARK.read_text(encoding="utf-8"))["results"][VARIANT]
        with torch.inference_mode():
            print(json.dumps(audit(state, config, row), allow_nan=False))
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit(f"Usage: python {SCRIPT.name} [--audit-json]")
