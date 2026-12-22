"""Inspect local Windows hardware, Python environments and dataset availability."""

import csv
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RECEIPT = PROJECT / "docs" / "receipts" / "env_check.json"
GIB = 1024 ** 3

PYTHON_PROBE = r"""
import json
import sys
from importlib.metadata import PackageNotFoundError, version

distributions = (
    "torch", "torchvision", "timm", "albumentations", "opencv-python",
    "scikit-learn", "scipy", "onnx", "onnxruntime", "onnxruntime-gpu",
    "thop", "fvcore",
)
result = {"python_version": sys.version.split()[0], "packages": {}}
for distribution in distributions:
    try:
        result["packages"][distribution] = version(distribution)
    except PackageNotFoundError:
        result["packages"][distribution] = "MISSING"

torch_check = {
    "cuda_available": None,
    "torch_cuda_version": None,
    "fp16_forward": "NOT_RUN",
}
result["torch_check"] = torch_check
try:
    import torch
    torch_check["torch_cuda_version"] = torch.version.cuda
    torch_check["cuda_available"] = torch.cuda.is_available()
    torch_check["check_status"] = "COMPLETED"
    if torch_check["cuda_available"]:
        torch_check["fp16_forward"] = "FAIL"
        with torch.inference_mode():
            layer = torch.nn.Conv2d(1, 1, 3, bias=False).to("cuda", torch.float16)
            layer.weight.fill_(1)
            inputs = torch.ones((1, 1, 8, 8), device="cuda", dtype=torch.float16)
            output = layer(inputs)
            torch.cuda.synchronize()
            if output.dtype != torch.float16 or not bool((output == 9).all().item()):
                raise ValueError("Unexpected output")
        torch_check["fp16_forward"] = "PASS"
except ImportError:
    torch_check["check_status"] = (
        "MISSING" if result["packages"]["torch"] == "MISSING" else "IMPORT_FAILED"
    )
except Exception as error:
    torch_check["check_status"] = type(error).__name__

ort_check = {"providers": [], "cpu_fp32": "NOT_RUN", "cpu_fp16": "NOT_RUN"}
result["onnxruntime_check"] = ort_check
try:
    import onnxruntime as ort
    ort_check["runtime_version"] = ort.__version__
    ort_check["providers"] = ort.get_available_providers()
    import numpy as np

    if "CPUExecutionProvider" in ort_check["providers"]:
        from onnxruntime.datasets import get_example

        try:
            session = ort.InferenceSession(
                get_example("sigmoid.onnx"), providers=["CPUExecutionProvider"]
            )
            input_info, = session.get_inputs()
            shape = [dim if isinstance(dim, int) else 1 for dim in input_info.shape]
            output, = session.run(
                None, {input_info.name: np.zeros(shape, dtype=np.float32)}
            )
            if output.dtype != np.float32 or not np.all(output == 0.5):
                raise ValueError("Unexpected output")
            ort_check["cpu_fp32"] = "PASS"
            ort_check["fp32_fixture"] = "onnxruntime.datasets/sigmoid.onnx"
        except Exception as error:
            ort_check["cpu_fp32"] = "FAIL"
            ort_check["fp32_error_type"] = type(error).__name__

        import onnx
        from onnx import TensorProto, helper

        for suffix, tensor_type, dtype in (
            ("fp32", TensorProto.FLOAT, np.float32),
            ("fp16", TensorProto.FLOAT16, np.float16),
        ):
            if ort_check["cpu_" + suffix] == "PASS":
                continue
            try:
                input_info = helper.make_tensor_value_info("x", tensor_type, [1, 4])
                output_info = helper.make_tensor_value_info("y", tensor_type, [1, 4])
                graph = helper.make_graph(
                    [helper.make_node("Add", ["x", "x"], ["y"])],
                    "cpu_smoke_test", [input_info], [output_info],
                )
                model = helper.make_model(
                    graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)]
                )
                options = ort.SessionOptions()
                options.intra_op_num_threads = 1
                options.inter_op_num_threads = 1
                session = ort.InferenceSession(
                    model.SerializeToString(), sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
                output, = session.run(None, {"x": np.ones((1, 4), dtype=dtype)})
                assert output.dtype == dtype and np.all(output == 2)
                ort_check["cpu_" + suffix] = "PASS"
            except Exception as error:
                ort_check["cpu_" + suffix] = "FAIL"
                ort_check[suffix + "_error_type"] = type(error).__name__
except ImportError:
    if "runtime_version" not in ort_check:
        ort_check["check_status"] = "RUNTIME_MISSING_OR_IMPORT_FAILED"
    else:
        ort_check["check_status"] = "MODEL_BUILDER_MISSING_OR_IMPORT_FAILED"
except Exception as error:
    ort_check["check_status"] = type(error).__name__

print("ENV_PROBE_JSON=" + json.dumps(result))
"""

DATASET_NAMES = {
    "BKAI-IGH NeoPolyp": r"neopolyp|neounet|bkai.igh",
    "PICCOLO": r"piccolo",
    "Kvasir-SEG": r"kvasir",
    "CVC-ClinicDB": r"clinic.?db",
    "CVC-ColonDB": r"colon.?db",
    "ETIS-LaribPolypDB": r"etis.{0,18}polyp|etis(?:[-_ .]w+)?$",
    "PolypGen": r"polyp.?gen",
    "SUN-SEG": r"sun[-_. ]?seg",
    "Other polyp data": r"polyp|息肉",
}
ARCHIVES = {".zip", ".7z", ".rar", ".tar", ".gz", ".tgz"}
SKIP_DIRS = {
    "$recycle.bin", ".agents", ".git", ".venv", "__pycache__", "appdata",
    "node_modules", "site-packages", "system volume information", "windows",
}


def query(args, timeout=20):
    try:
        process = subprocess.run(
            args, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return type(error).__name__, ""
    return ("OK", process.stdout) if process.returncode == 0 else (
        f"EXIT_{process.returncode}", ""
    )


def disk(drive):
    try:
        return round(shutil.disk_usage(drive).free / GIB, 2)
    except OSError:
        return None


def hardware_info():
    info = {
        "os": platform.system() + " " + platform.version(),
        "cpu": platform.processor() or None,
        "physical_cores": None,
        "logical_cores": os.cpu_count(),
        "ram_gb": None,
        "disk_f_free_gb": disk("F:/"),
        "disk_c_free_gb": disk("C:/"),
    }
    command = (
        "$ErrorActionPreference = 'Stop'; "
        "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); "
        "$osInfo = Get-CimInstance Win32_OperatingSystem; "
        "$system = Get-CimInstance Win32_ComputerSystem; "
        "$cpus = @(Get-CimInstance Win32_Processor); "
        "[pscustomobject]@{os=($osInfo.Caption + ' ' + $osInfo.Version); "
        "cpu=(($cpus.Name | Sort-Object -Unique) -join ', '); "
        "physical_cores=($cpus | Measure-Object NumberOfCores -Sum).Sum; "
        "logical_cores=($cpus | Measure-Object NumberOfLogicalProcessors -Sum).Sum; "
        "ram_bytes=$system.TotalPhysicalMemory} | ConvertTo-Json -Compress"
    )
    info["cim_status"], output = query([
        "powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command,
    ])
    if info["cim_status"] == "OK":
        try:
            info.update(json.loads(output))
            info["ram_gb"] = round(info.pop("ram_bytes") / GIB, 2)
        except (ValueError, KeyError, TypeError):
            info["cim_status"] = "UNPARSEABLE"
    return info


def gpu_info():
    command = shutil.which("nvidia-smi")
    info = {"status": "MISSING", "gpus": [], "driver_cuda_max": None}
    if not command:
        return info
    info["status"], output = query([
        command, "--query-gpu=name,driver_version,memory.total",
        "--format=csv,noheader,nounits",
    ])
    if info["status"] != "OK":
        return info
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(row) == 3:
            name, driver, memory = row
            info["gpus"].append({
                "name": name, "driver_version": driver,
                "vram_mib": int(memory) if memory.strip().isdigit() else None,
            })
    if not info["gpus"]:
        info["status"] = "NO_GPU_ROWS"
    _, output = query([command])
    match = re.search(r"CUDA Version:\s*([\d.]+)", output)
    if match:
        info["driver_cuda_max"] = match[1]
    return info


def discover_python():
    interpreters = {}

    def register(path, kind, name=None):
        if not path.is_file() or path.parent.name.lower() == "windowsapps":
            return
        key = os.path.normcase(str(path.resolve()))
        entry = interpreters.setdefault(
            key, {"executable": path, "sources": [], "env_names": []}
        )
        if kind not in entry["sources"]:
            entry["sources"].append(kind)
        if name and name not in entry["env_names"]:
            entry["env_names"].append(name)

    register(Path(sys.executable), "active")
    _, output = query(["where.exe", "python.exe"])
    for line in output.splitlines():
        register(Path(line.strip()), "PATH")
    if shutil.which("py"):
        _, output = query(["py", "-0p"])
        for line in output.splitlines():
            match = re.search(r"[A-Za-z]:[\\/].+?\.exe(?=\s*$)", line, re.I)
            if match:
                register(Path(match[0]), "py launcher")

    conda_prefixes = {}
    conda_command = os.environ.get("CONDA_EXE") or shutil.which("conda.exe")
    if conda_command:
        prefix = Path(conda_command).parent
        if prefix.name.lower() in {"scripts", "condabin"}:
            prefix = prefix.parent
        conda_prefixes[prefix] = "base"
    if os.environ.get("CONDA_PREFIX"):
        prefix = Path(os.environ["CONDA_PREFIX"])
        conda_prefixes[prefix] = os.environ.get("CONDA_DEFAULT_ENV") or prefix.name
    registry = Path.home() / ".conda" / "environments.txt"
    try:
        for line in registry.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                prefix = Path(line.strip())
                conda_prefixes.setdefault(prefix, prefix.name)
    except (OSError, UnicodeError):
        pass
    conda_env_roots = {
        prefix / "envs" for prefix, name in conda_prefixes.items() if name == "base"
    }
    conda_env_roots.add(Path.home() / ".conda" / "envs")
    for folder in os.environ.get("CONDA_ENVS_PATH", "").split(os.pathsep):
        if folder:
            conda_env_roots.add(Path(folder))
    for root in sorted(conda_env_roots):
        try:
            for prefix in root.iterdir():
                conda_prefixes.setdefault(prefix, prefix.name)
        except OSError:
            continue
    conda_envs = []
    for prefix, name in conda_prefixes.items():
        if (prefix / "conda-meta" / "history").is_file():
            name = name if re.fullmatch(r"[A-Za-z0-9._-]{1,64}", name) else "<local>"
            conda_envs.append({
                "name": name, "python_present": (prefix / "python.exe").is_file(),
            })
            register(prefix / "python.exe", "conda", name)

    venv_candidates = {Path(sys.prefix)} if sys.prefix != sys.base_prefix else set()
    if os.environ.get("VIRTUAL_ENV"):
        venv_candidates.add(Path(os.environ["VIRTUAL_ENV"]))
    venv_candidates.update(path for path in PROJECT.iterdir() if path.is_dir())
    venv_envs = []
    for prefix in sorted(venv_candidates):
        if (prefix / "pyvenv.cfg").is_file():
            name = prefix.name
            name = name if re.fullmatch(r"[A-Za-z0-9._-]{1,64}", name) else "<local>"
            executable = prefix / "Scripts" / "python.exe"
            venv_envs.append({"name": name, "python_present": executable.is_file()})
            register(executable, "venv", name)
    return interpreters.values(), bool(conda_command), conda_envs, venv_envs


def inspect_python():
    interpreters, conda_present, conda_envs, venv_envs = discover_python()
    results = []
    for entry in interpreters:
        executable = entry.pop("executable")
        status, output = query([str(executable), "-B", "-c", PYTHON_PROBE], timeout=45)
        marker = "ENV_PROBE_JSON="
        if status == "OK":
            payload = next(
                (line[len(marker):] for line in output.splitlines() if line.startswith(marker)),
                None,
            )
            try:
                entry.update(json.loads(payload))
            except (ValueError, TypeError):
                status = "UNPARSEABLE"
        results.append({**entry, "probe_status": status})
    return {
        "interpreters": results, "conda_present": conda_present,
        "conda_envs": conda_envs, "venv_envs": venv_envs,
        "discovery_scope": "active, PATH, py launcher, Conda local registry, project venvs",
    }


def inspect_download_tools():
    tools = {name: shutil.which(name) is not None
             for name in ("kaggle", "curl", "wget", "git", "aria2c")}
    roots = [Path.home() / ".kaggle"]
    configured_root = os.environ.get("KAGGLE_CONFIG_DIR")
    if configured_root:
        roots.append(Path(configured_root))
    config_present = any(
        (root / filename).is_file()
        for root in roots for filename in ("kaggle.json", "access_token")
    )
    config_present = config_present or bool(
        os.environ.get("KAGGLE_API_TOKEN")
        or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    )
    return {
        "commands_on_path": tools,
        "kaggle_config_indicator_present": config_present,
        "kaggle_cli_ready": tools["kaggle"] and config_present,
        "kaggle_authentication_tested": False,
    }


def search_local_datasets():
    scopes = [
        (PROJECT / "data", 5, "project/data"),
        (Path("F:/"), 4, "F drive"),
        (Path("C:/"), 0, "C drive root"),
        (Path("C:/Data"), 4, "C:/Data"),
        (Path("C:/Datasets"), 4, "C:/Datasets"),
    ]
    scopes.extend((Path.home() / folder, 4, "profile/" + folder)
                  for folder in ("Downloads", "Desktop", "Documents", "Datasets", "data"))
    findings = []
    summaries = []
    seen = set()
    for root, max_depth, label in scopes:
        summary = {"scope": label, "max_depth": max_depth, "visited_directories": 0,
                   "inaccessible_directories": 0, "limit_reached": False}
        summaries.append(summary)
        pending = [(root, 0)] if root.is_dir() else []
        while pending and summary["visited_directories"] < 12000:
            folder, depth = pending.pop()
            summary["visited_directories"] += 1
            try:
                with os.scandir(folder) as entries:
                    for entry in entries:
                        is_dir = entry.is_dir(follow_symlinks=False)
                        if is_dir and entry.name.lower() in SKIP_DIRS:
                            continue
                        if not is_dir and Path(entry.name).suffix.lower() not in ARCHIVES:
                            continue
                        if entry.stat(follow_symlinks=False).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                            continue
                        match = next((name for name, pattern in DATASET_NAMES.items()
                                      if re.search(pattern, entry.name, re.I)), None)
                        if match and entry.path.lower() not in seen:
                            seen.add(entry.path.lower())
                            findings.append({
                                "candidate": match, "scope": label,
                                "kind": "directory" if is_dir else "archive",
                            })
                        if is_dir and depth < max_depth:
                            pending.append((Path(entry.path), depth + 1))
            except OSError:
                summary["inaccessible_directories"] += 1
        summary["limit_reached"] = bool(pending)
    return {"matches_unverified": findings, "scopes": summaries}


def main():
    receipt = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware": hardware_info(),
        "nvidia": gpu_info(),
        "python": inspect_python(),
        "download_tools": inspect_download_tools(),
        "local_datasets": search_local_datasets(),
    }
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    temporary = RECEIPT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    temporary.replace(RECEIPT)
    print("Environment receipt written to docs/receipts/env_check.json")


if __name__ == "__main__":
    main()
