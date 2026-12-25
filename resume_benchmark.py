"""Recover recorded Glue runs, then submit only missing benchmark repetitions."""
import argparse
import csv
import json
import time
from pathlib import Path
from urllib.parse import urlparse

from aws_service import AWSService, TERMINAL
from benchmark import measure_run, save_manifest, write_csv
from config import load_settings


def check_rows(rows, options):
    if not rows:
        raise ValueError("raw.csv is empty; start a new experiment with benchmark.py.")
    experiments, run_ids = set(), set()
    for row in rows:
        run_id = row.get("glue_run_id", "")
        if not run_id or "/" in run_id or "\\" in run_id or run_id in {".", ".."}:
            raise ValueError("Missing or invalid run ID; inspect Glue manually before submitting again.")
        key = (row["task"], int(row["total_workers"]), int(row["repetition"]))
        if key in experiments or run_id in run_ids:
            raise ValueError("Duplicate experiment or Glue run ID in raw.csv.")
        if row["task"] not in options["tasks"] or key[1] not in {2, 3, 5, 9} or not 1 <= key[2] <= 3:
            raise ValueError("Invalid task, workers or repetition in raw.csv.")
        if json.loads(row["configuration_json"]) != dict(options, tasks=[row["task"]]):
            raise ValueError("Options differ from the recorded experiment; use the original settings.")
        for name in ("input_key", "etag", "version_id", "size_bytes"):
            if row[name] != rows[0][name]:
                raise ValueError("raw.csv contains different input dataset versions.")
        experiments.add(key)
        run_ids.add(run_id)


def recover_run(service, dataset, row, rows, output):
    raw_path = output / "raw.csv"
    deadline = time.monotonic() + 1800
    try:
        while True:
            run = service.get_run(row["glue_run_id"])
            row.update(state=run["JobRunState"], execution_seconds=run.get("ExecutionTime", ""),
                       error=run.get("ErrorMessage", ""))
            for source, target in (("StartedOn", "started_at"), ("CompletedOn", "completed_at")):
                if run.get(source):
                    row[target] = run[source].isoformat()
            write_csv(raw_path, rows)
            print(f"Recovering {row['glue_run_id']}: {row['state']}", flush=True)
            if row["state"] in TERMINAL:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("Recovery deadline reached. Inspect Glue before retrying.")
            time.sleep(30)
        if row["state"] != "SUCCEEDED":
            raise RuntimeError(f"Job ended with {row['state']}; no further jobs submitted.")
        args = run["Arguments"]
        if (args["--input_uri"] != f"s3://{service.settings.bucket}/{dataset['key']}"
                or args["--file_format"] != dataset["format"] or args["--mode"] != "analyze"
                or json.loads(args["--options"]) != json.loads(row["configuration_json"])
                or run["NumberOfWorkers"] != int(row["total_workers"]) or run["WorkerType"] != "G.1X"
                or run.get("ExecutionClass", "STANDARD") != "STANDARD"):
            raise RuntimeError("Recorded Glue run does not match the dataset, settings or workers.")
        uri = urlparse(args["--output_uri"])
        prefix = uri.path.lstrip("/").rstrip("/") + "/"
        if (uri.scheme != "s3" or uri.netloc != service.settings.bucket or uri.query or uri.fragment
                or not prefix.startswith("results/") or prefix == "results/" or ".." in prefix.split("/")):
            raise RuntimeError("Run output must be under results/ in the configured private bucket.")
        save_manifest(service, {"result_prefix": prefix}, dataset, row, rows, output)
    except Exception as exc:
        row["verification_error"] = str(exc)
        write_csv(raw_path, rows)
        raise
    write_csv(raw_path, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Existing experiment directory containing raw.csv")
    parser.add_argument("--options", type=Path, default=Path("benchmark-options.json"))
    parser.add_argument("--workers", type=int, nargs="+", default=[2, 3, 5])
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--run-approved", action="store_true", help="Owner authorizes recovery and any missing jobs")
    parser.add_argument("--recover-only", action="store_true", help="Refresh existing runs without submitting any jobs")
    args = parser.parse_args()
    if not args.run_approved:
        parser.error("Use --run-approved after checking credits and existing jobs. No AWS calls made.")
    if (not 1 <= args.repetitions <= 3 or len(set(args.workers)) != len(args.workers)
            or any(n not in {2, 3, 5, 9} for n in args.workers)):
        parser.error("Use 1–3 repetitions and unique worker totals from 2, 3, 5, 9.")
    options = json.loads(args.options.read_text())
    tasks = options.get("tasks", [])
    if len(tasks) != 2 or len(set(tasks)) != 2 or any(t not in {"clustering", "aggregation", "regression", "correlation"} for t in tasks):
        parser.error("Select exactly two implemented tasks.")
    with (args.output / "raw.csv").open() as handle:
        reader = csv.DictReader(handle)
        required = {"task", "input_key", "etag", "version_id", "size_bytes", "total_workers", "repetition",
                    "state", "glue_run_id", "configuration_json", "started_at", "completed_at", "execution_seconds",
                    "task_seconds", "processing_seconds", "script_sha256", "spark_version", "verification_error", "error",
                    "observed_executors"}
        if not required.issubset(reader.fieldnames or []):
            parser.error("raw.csv is missing benchmark fields; preserve it and inspect the original experiment.")
        rows = list(reader)
    check_rows(rows, options)
    service = AWSService(load_settings())
    dataset = service.register(rows[0]["input_key"])
    for name, source in (("input_key", "key"), ("etag", "etag"), ("version_id", "version_id"), ("size_bytes", "size_bytes")):
        if str(dataset[source]) != rows[0][name]:
            raise RuntimeError("Input dataset changed since the recorded runs. No jobs submitted.")
    for row in rows:
        recover_run(service, dataset, row, rows, args.output)
    if args.recover_only:
        print("Recorded runs recovered. No new jobs submitted.")
        return
    for task in tasks:
        for workers in args.workers:
            for repetition in range(1, args.repetitions + 1):
                if any(row["task"] == task and int(row["total_workers"]) == workers
                       and int(row["repetition"]) == repetition for row in rows):
                    print(f"Skipping completed: {task} {workers} {repetition}")
                    continue
                measure_run(service, dataset, dict(options, tasks=[task]), workers, repetition, rows, args.output)
    print("Recovery and missing experiments completed. Verify executor counts before summarizing.")


if __name__ == "__main__":
    main()
