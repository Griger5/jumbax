import argparse
from pathlib import Path

from benchmarks.scaling.main import BASE_DIR, load_config, result_series, save_results

def merge_results(paths: list) -> dict:
    merged = {}
    idle_gpu = []

    for path in paths:
        result = load_config(path)
        if Path(path).name.startswith("idle_gpu_"):
            idle_gpu.append(result)
            continue

        config = result.pop("config")
        modes = merged.setdefault(result_series(result), {})
        series = modes.setdefault(result["scaling"], {"config": config, "results": []})
        series["results"].append(result)

    for modes in merged.values():
        for mode, series in modes.items():
            results = series["results"]
            results.sort(key=lambda result: result["ranks"])
            baseline = min((result["best_seconds"] for result in results if result["ranks"] == 1), default=None)

            for result in results:
                ranks = result["ranks"]
                speedup = None
                if baseline is not None:
                    ratio = baseline / result["best_seconds"]
                    speedup = ratio if mode == "strong" else ranks * ratio

                result["speedup"] = speedup
                result["efficiency"] = speedup / ranks if speedup is not None else None

    if idle_gpu:
        merged["idle_gpu"] = idle_gpu

    return merged

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=BASE_DIR.parent / "results")
    parser.add_argument("--output", type=Path, help="Output JSON path (defaults to scaling.json in --results-dir)")
    parser.add_argument("files", type=Path, nargs="*")
    args = parser.parse_args()

    scaling_dir = args.results_dir / "scaling"
    paths = args.files or sorted([*scaling_dir.glob("scaling_*.json"), *scaling_dir.glob("idle_gpu_*.json")])
    if not paths:
        parser.error(f"no scaling or idle GPU results in {scaling_dir}")

    results = merge_results(paths)
    output_path = args.output or args.results_dir / "scaling.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_results(results, output_path)
    print(f"Saved {output_path}")