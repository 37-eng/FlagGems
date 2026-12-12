"""Run a frozen DeePMD PyTorch model through the project's FlagOS integration."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import statistics
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True,
                        help="NPZ with coord [frames,atoms,3], box [frames,3,3] or [frames,9], and types [atoms]")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--flaggems", action="store_true", help="enable bmm and addmm and record their dispatch")
    parser.add_argument("--deepmd-ops", type=Path, help="FlagGems HIP library directory for models exported with its custom operators")
    parser.add_argument("--deepmd-lib-dir", type=Path,
                        help="DeePMD shared library directory, for example the HIP build with table operators")
    parser.add_argument("--trace", action="store_true", help="record FlagGems DeePMD operator and GPU kernel names")
    parser.add_argument("--no-jit-opt", action="store_true")
    parser.add_argument("--no-gpu-neighbor", action="store_true",
                        help="disable FlagGems GPU cell-list neighbor search for .pt2 models")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=11)
    args = parser.parse_args()
    if args.warmup < 0 or args.samples < 1:
        parser.error("warmup must be nonnegative and samples must be positive")
    is_pt2 = args.model.suffix == ".pt2"
    if is_pt2:
        os.environ.setdefault("DP_INTERFACE_PREC", "high")
        os.environ.setdefault("DP_TF32_INFER", "0")
        os.environ.setdefault("DP_AMP_INFER", "0")
    else:
        os.environ.setdefault("DP_INTERFACE_PREC", "low")
        os.environ.setdefault("DP_BACKEND", "pytorch")

    import numpy as np
    import torch
    if args.deepmd_lib_dir:
        from deepmd import env

        env.SHARED_LIB_DIR = args.deepmd_lib_dir.resolve()
    from deepmd.infer import DeepPot

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.no_jit_opt:
        torch._C._set_graph_executor_optimize(False)

    flag_gems = None
    if args.flaggems or args.deepmd_ops:
        import flag_gems
    registration = None
    deepmd_context = nullcontext()
    gpu_neighbor_enabled = False
    if args.deepmd_ops:
        lib_dir = args.deepmd_ops.resolve()
        if is_pt2:
            from flag_gems.experimental_ops.deepmd import dpa4c_inference_context

            gpu_neighbor_enabled = not args.no_gpu_neighbor
            deepmd_context = dpa4c_inference_context(
                lib_dir, enable_gpu_neighbor=gpu_neighbor_enabled
            )
            registration = True
        else:
            from flag_gems.experimental_ops.deepmd import register_ops

            registration = register_ops(lib_dir)

    with np.load(args.input) as inputs:
        coords, box, types = [inputs[name] for name in ("coord", "box", "types")]
    if coords.ndim != 3 or coords.shape[-1] != 3 or types.shape != (coords.shape[1],):
        parser.error("input coordinates and types must match [frames,atoms,3] and [atoms]")
    if box.shape not in ((coords.shape[0], 3, 3), (coords.shape[0], 9)):
        parser.error("input box must have shape [frames,3,3] or [frames,9]")

    args.output.mkdir(parents=True, exist_ok=False)
    ops = ("bmm", "addmm")

    with deepmd_context:
        if is_pt2:
            model = DeepPot(str(args.model), auto_batch_size=False, neighbor_graph_method="vesin")
        else:
            model = DeepPot(str(args.model), auto_batch_size=False, nlist_backend="native")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dp_mod = getattr(getattr(model, "deep_eval", None), "dp", None)
        if dp_mod is not None and hasattr(dp_mod, "parameters"):
            first_param = next(dp_mod.parameters(), None)
            if first_param is not None:
                device = first_param.device

        def evaluate():
            start = time.perf_counter()
            values = model.eval(coords, box, types)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return 1000 * (time.perf_counter() - start), values

        context = flag_gems.use_gems(include=ops) if args.flaggems else nullcontext()
        with context:
            warmup = [evaluate()[0] for _ in range(args.warmup)]
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            latencies = []
            for _ in range(args.samples):
                elapsed, values = evaluate()
                latencies.append(elapsed)
            peak_memory_gb = (
                torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                if device.type == "cuda"
                else None
            )

        audit_path = args.output / "flaggems.log"
        if args.flaggems:
            with flag_gems.use_gems(include=ops, record=True, path=str(audit_path)):
                evaluate()
        events = []
        if args.trace:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if device.type == "cuda":
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            context = flag_gems.use_gems(include=ops) if args.flaggems else nullcontext()
            with context, torch.profiler.profile(activities=activities) as profile:
                evaluate()
            markers = (
                "flag_gems_deepmd::",
                "select_neighbors",
                "triple_kernel",
                "distance3",
                "radial_swiglu",
                "edge_film_mode_env",
                "agg_moments_",
                "emit_edges_kernel",
                "count_edges_kernel",
            )
            events = sorted({event.name for event in profile.events()
                             if any(marker in event.name for marker in markers)})

    outputs = dict(zip(("energy", "force", "virial"), values, strict=True))
    if any(not np.isfinite(value).all() for value in outputs.values()):
        raise RuntimeError("Nonfinite inference output")
    np.savez(args.output / "outputs.npz", **outputs)
    result = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "model_format": "pt2" if is_pt2 else "pth",
        "flaggems_source": flag_gems.__file__ if flag_gems else None,
        "flaggems_policy": ops if args.flaggems else (),
        "deepmd_ops_registered": registration is not None,
        "gpu_neighbor_enabled": gpu_neighbor_enabled,
        "jit_optimization": not args.no_jit_opt,
        "frames": coords.shape[0],
        "atoms": coords.shape[1],
        "coordinate_dtype": str(coords.dtype),
        "input_sha256": hashlib.sha256(b"".join(v.tobytes() for v in (coords, box, types))).hexdigest(),
        "warmup_ms": warmup,
        "median_ms": statistics.median(latencies),
        "samples_ms": latencies,
        "peak_memory_gb": round(peak_memory_gb, 3) if peak_memory_gb is not None else None,
        "operator_events": events,
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
