"""Run Glue benchmarks and summarize recorded measurements."""
import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path

from aws_service import AWSService, TERMINAL
from config import load_settings


def summarize(rows):
    """Only summarize succeeded runs with independently observed executor counts."""
    groups = {}
    dataset = None
    configurations = {}
    run_ids = set()
    for row in rows:
        observed = row.get("observed_executors", "")
        if row["state"] != "SUCCEEDED" or not observed or not row.get("execution_seconds"):
            continue
        count, seconds = int(observed), float(row["execution_seconds"])
        if count < 1 or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Executor counts and execution times must be positive and finite.")
        if row.get("verification_error"):
            raise ValueError("A run failed evidence verification; inspect raw.csv before summarizing.")
        required = ("input_key", "etag", "size_bytes", "configuration_json", "glue_run_id",
                    "script_sha256", "spark_version")
        if any(not row.get(name) for name in required):
            raise ValueError("Comparable runs need input metadata, configuration, run ID, script hash and Spark version.")
        identity = tuple(str(row.get(name, "")) for name in
                         ("input_key", "etag", "version_id", "size_bytes", "script_sha256", "spark_version"))
        if dataset is not None and identity != dataset:
            raise ValueError("Do not combine different datasets, script versions or Spark runtimes.")
        dataset = identity
        config = json.dumps(json.loads(row["configuration_json"]), sort_keys=True, allow_nan=False)
        if row["task"] in configurations and config != configurations[row["task"]]:
            raise ValueError("Do not combine different parameters or preparation for the same task.")
        configurations[row["task"]] = config
        if row["glue_run_id"] in run_ids:
            raise ValueError("A Glue run appears more than once; duplicate rows are not repetitions.")
        run_ids.add(row["glue_run_id"])
        groups.setdefault((row["task"], count), []).append(seconds)
    output = []
    for (task, count), values in sorted(groups.items()):
        baseline = groups.get((task, 1))
        median = statistics.median(values)
        speedup = statistics.median(baseline) / median if baseline and median else None
        output.append({"task": task, "observed_executors": count, "successful_repetitions": len(values),
                       "median_glue_execution_seconds": median, "min_seconds": min(values), "max_seconds": max(values),
                       "speedup": speedup, "efficiency": speedup / count if speedup is not None else None})
    return output


def write_csv(path, rows):
    # Replace the file only after writing it completely; a failed write preserves the old measurements.
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    temporary.replace(path)


def save_manifest(service, item, dataset, row, rows, output):
    raw = service.result(item, "manifest.json")
    path = output / (row["glue_run_id"] + "-manifest.json")
    if path.exists() and path.read_bytes() != raw:
        raise RuntimeError("Saved manifest differs from cloud output; existing evidence was left unchanged.")
    path.write_bytes(raw)
    manifest = json.loads(raw)
    if service.register(dataset["key"]) != dataset:
        raise RuntimeError("Dataset changed during the run. Experiment stopped.")
    if (manifest["options"] != json.loads(row["configuration_json"])
            or manifest["mode"] != "analyze"
            or manifest["input_uri"] != f"s3://{service.settings.bucket}/{dataset['key']}"):
        raise RuntimeError("Cloud manifest configuration/input does not match the experiment.")
    for name in ("script_sha256", "spark_version"):
        if not manifest[name]:
            raise RuntimeError("Cloud manifest is missing script/runtime evidence.")
        for previous in rows:
            if (previous is not row and previous["state"] == "SUCCEEDED"
                    and not previous.get("verification_error") and previous.get(name)
                    and previous[name] != manifest[name]):
                raise RuntimeError("Script or Spark runtime changed during the experiment. No further runs submitted.")
    task_seconds = manifest["task_seconds"][row["task"]]
    processing_seconds = manifest["processing_seconds"]
    if any(not math.isfinite(value) or value < 0 for value in (task_seconds, processing_seconds)):
        raise RuntimeError("Cloud manifest has invalid timings.")
    row.update(task_seconds=task_seconds, processing_seconds=processing_seconds,
               script_sha256=manifest["script_sha256"], spark_version=manifest["spark_version"],
               verification_error="")


def measure_run(service, dataset, config, workers, repetition, rows, output):
    task = config["tasks"][0]
    current = service.register(dataset["key"])
    if current != dataset:
        raise RuntimeError("Dataset object changed. Experiment stopped.")
    row = {"task": task, "input_key": dataset["key"], "etag": dataset["etag"],
           "version_id": dataset["version_id"], "size_bytes": dataset["size_bytes"],
           "repetition": repetition, "total_workers": workers, "observed_executors": "",
           "glue_run_id": "", "state": "SUBMITTING", "started_at": "", "completed_at": "",
           "execution_seconds": "", "task_seconds": "", "processing_seconds": "",
           "script_sha256": "", "spark_version": "", "error": "", "verification_error": "",
           "configuration_json": json.dumps(config, sort_keys=True)}
    rows.append(row)
    write_csv(output / "raw.csv", rows)
    try:
        item = service.submit(dataset, "analyze", config, workers=workers)
    except Exception as exc:
        # A transport/history error can follow an accepted job. Do not invent a FAILED Glue state.
        row.update(state="SUBMISSION_ERROR", error=str(exc))
        write_csv(output / "raw.csv", rows)
        raise
    row.update(glue_run_id=item["glue_run_id"], state=item["state"])
    write_csv(output / "raw.csv", rows)
    print(f"Started {task} total_workers={workers} repetition={repetition}: {item['glue_run_id']}", flush=True)
    deadline = time.monotonic() + 30 * 60
    try:
        while item["state"] not in TERMINAL:
            if time.monotonic() > deadline:
                raise RuntimeError(f"Polling expired for {item['glue_run_id']}. Inspect Glue; no more runs submitted.")
            time.sleep(20)
            item = service.refresh(item)
            row.update(state=item["state"], started_at=item.get("started_at", ""),
                       completed_at=item.get("completed_at", ""),
                       execution_seconds=item.get("execution_seconds", ""), error=item.get("error", ""))
            write_csv(output / "raw.csv", rows)
        if item["state"] == "SUCCEEDED":
            save_manifest(service, item, dataset, row, rows, output)
            write_csv(output / "raw.csv", rows)
    except Exception as exc:
        row["verification_error"] = str(exc)
        write_csv(output / "raw.csv", rows)
        raise
    if item["state"] != "SUCCEEDED":
        raise RuntimeError("A run failed; stopped without retries. See raw.csv.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", help="Immutable object under datasets/ in the configured bucket")
    parser.add_argument("--options", type=Path, help="JSON config, including tasks and fixed preparation")
    parser.add_argument("--output", type=Path, default=Path("benchmark-results"))
    parser.add_argument("--workers", type=int, nargs="+", default=[2, 3, 5, 9])
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--run-approved", action="store_true", help="Owner confirms quota, Free Plan and credit budget")
    parser.add_argument("--summarize", type=Path, help="Previously measured raw CSV with verified observed_executors filled in")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.summarize:
        with args.summarize.open() as handle:
            summary = summarize(list(csv.DictReader(handle)))
        write_csv(args.output / "summary.csv", summary)
        if summary:
            import matplotlib.pyplot as plt
            for task in sorted({r["task"] for r in summary}):
                rows = [r for r in summary if r["task"] == task]
                plt.plot([r["observed_executors"] for r in rows],
                         [r["median_glue_execution_seconds"] for r in rows], marker="o", label=task)
            plt.xlabel("Observed processing executors (driver excluded)")
            plt.ylabel("Median Glue ExecutionTime (seconds)")
            plt.legend()
            plt.tight_layout()
            plt.savefig(args.output / "execution-time.png")
            plt.close()
        elif (args.output / "execution-time.png").exists():
            (args.output / "execution-time.png").unlink()  # Do not leave a chart from an earlier summary.
        print(f"Summarized {len(summary)} configurations; unverified executor counts are excluded.")
        return
    if not args.run_approved or not args.key or not args.options:
        parser.error("Real runs need --run-approved, --key and --options. No jobs started.")
    if args.output.joinpath("raw.csv").exists():
        parser.error("Use a fresh experiment directory to preserve existing measurements.")
    if (not 1 <= args.repetitions <= 3 or len(set(args.workers)) != len(args.workers)
            or any(n not in {2, 3, 5, 9} for n in args.workers)):
        parser.error("Use 1–3 repetitions and Glue worker totals 2, 3, 5, 9.")
    options = json.loads(args.options.read_text())
    tasks = options.get("tasks", [])
    if len(tasks) != 2 or len(set(tasks)) != 2 or any(t not in {"clustering", "aggregation", "regression", "correlation"} for t in tasks):
        parser.error("Select exactly two implemented tasks in the options file.")
    service = AWSService(load_settings())
    dataset = service.register(args.key)
    rows = []
    for task in tasks:
        for workers in args.workers:
            for repetition in range(1, args.repetitions + 1):
                config = dict(options, tasks=[task])
                measure_run(service, dataset, config, workers, repetition, rows, args.output)
    print("Raw measurements saved. Verify executors in Spark UI/logs, fill observed_executors, then use --summarize.")


if __name__ == "__main__":
    main()
