"""Small AWS wrapper. Constructing it uses the standard boto3 credential chain."""
import csv
import io
import json
from datetime import datetime, timezone
from decimal import Decimal
from uuid import uuid4

import boto3
from botocore.config import Config

from config import file_format, safe_filename

TERMINAL = {"SUCCEEDED", "FAILED", "STOPPED", "TIMEOUT", "ERROR", "EXPIRED", "SUBMISSION_FAILED"}
STATUS_LABELS = {
    "SUBMITTING": "Submitting", "WAITING": "Queued", "STARTING": "Starting",
    "RUNNING": "Running", "STOPPING": "Stopping", "STOPPED": "Stopped",
    "SUCCEEDED": "Completed", "FAILED": "Failed", "TIMEOUT": "Timed out",
    "ERROR": "Error", "EXPIRED": "Expired", "SUBMISSION_FAILED": "Submission failed",
}


def now():
    return datetime.now(timezone.utc).isoformat()


def json_default(value):
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(type(value).__name__)


def validate_upload(name, data, max_bytes):
    """Lightweight local validation; Spark remains the authoritative parser."""
    fmt = file_format(name)
    if not data or len(data) > max_bytes:
        raise ValueError(f"File must contain data and be at most {max_bytes // 1048576} MB.")
    try:
        if fmt == "csv":
            rows = csv.reader(io.StringIO(data.decode("utf-8-sig")), strict=True)
            header = next(rows)
            if not header or any(not col.strip() for col in header) or len(set(header)) != len(header):
                raise ValueError("CSV needs a header with unique, nonempty column names.")
            count = 0
            for row in rows:
                if len(row) != len(header):
                    raise ValueError("CSV rows must have the same number of fields as the header.")
                count += 1
            if not count:
                raise ValueError("CSV contains a header but no data rows.")
        elif fmt == "json":
            text = data.decode("utf-8-sig").strip()
            try:
                parsed = json.loads(text)
                rows = parsed if isinstance(parsed, list) else [parsed]
            except json.JSONDecodeError:
                rows = [json.loads(line) for line in text.splitlines() if line.strip()]
            if not rows or any(not isinstance(row, dict) or not row for row in rows):
                raise ValueError("JSON must contain nonempty objects, as JSON lines or an array.")
        else:
            import pyarrow as pa
            import pyarrow.parquet as pq
            try:
                parquet = pq.ParquetFile(io.BytesIO(data))
            except (pa.ArrowInvalid, pa.ArrowIOError) as exc:
                raise ValueError(f"Cannot parse parquet: {exc}") from exc
            if parquet.metadata.num_rows == 0:
                raise ValueError("Parquet contains no rows.")
    except (UnicodeError, StopIteration, csv.Error, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot parse {fmt}: {exc}") from exc
    return fmt


class AWSService:
    def __init__(self, settings, session=None):
        self.settings = settings
        session = session or boto3.Session(region_name=settings.region)
        config = Config(retries={"mode": "standard", "total_max_attempts": 1}, connect_timeout=10, read_timeout=30)
        self.s3 = session.client("s3", config=config)
        self.glue = session.client("glue", config=config)
        self.table = session.resource("dynamodb", config=config).Table(settings.table)

    def upload(self, name, data):
        fmt = validate_upload(name, data, self.settings.max_upload_mb * 1048576)
        key = f"datasets/{uuid4().hex}/{safe_filename(name)}"
        self.s3.put_object(Bucket=self.settings.bucket, Key=key, Body=data, ServerSideEncryption="AES256")
        return {"key": key, "format": fmt, "filename": safe_filename(name), "size_bytes": len(data)}

    def register(self, key):
        if not key.startswith("datasets/") or ".." in key.split("/"):
            raise ValueError("Use an object key inside this bucket's datasets/ prefix.")
        fmt = file_format(key)
        head = self.s3.head_object(Bucket=self.settings.bucket, Key=key)
        if head["ContentLength"] == 0:
            raise ValueError("The S3 object is empty.")
        return {"key": key, "format": fmt, "filename": safe_filename(key),
                "size_bytes": head["ContentLength"], "etag": head["ETag"],
                "version_id": head.get("VersionId", "")}

    def submit(self, dataset, mode, options=None, workers=2):
        if mode not in {"profile", "analyze"} or workers not in {2, 3, 5, 9}:
            raise ValueError("Invalid job mode or worker configuration.")
        run_id = uuid4().hex
        item = {"run_id": run_id, "dataset": dataset, "mode": mode,
                "options_json": json.dumps(options or {}, allow_nan=False),
                "submitted_at": now(), "state": "SUBMITTING", "workers": workers,
                "result_prefix": f"results/{run_id}/"}
        self.table.put_item(Item=item)  # Do not start costly work unless history can be written.
        try:
            response = self.glue.start_job_run(
                JobName=self.settings.job, WorkerType="G.1X", NumberOfWorkers=workers,
                Timeout=15, ExecutionClass="STANDARD", JobRunQueuingEnabled=True,
                Arguments={"--input_uri": f"s3://{self.settings.bucket}/{dataset['key']}",
                           "--file_format": dataset["format"], "--mode": mode,
                           "--output_uri": f"s3://{self.settings.bucket}/{item['result_prefix']}",
                           "--options": item["options_json"]})
        except Exception as exc:
            item.update(state="SUBMISSION_FAILED", error=str(exc), completed_at=now())
            self.table.put_item(Item=item)
            raise
        item.update(glue_run_id=response["JobRunId"], state="STARTING")
        try:
            self.table.put_item(Item=item)
        except Exception as exc:
            raise RuntimeError(f"Glue started: {response['JobRunId']}; history write failed. "
                               "Inspect this run in Glue before submitting again.") from exc
        return item

    def get_run(self, run_id):
        return self.glue.get_job_run(JobName=self.settings.job, RunId=run_id)["JobRun"]

    def refresh(self, item):
        if not item.get("glue_run_id"):
            return item
        run = self.get_run(item["glue_run_id"])
        item = dict(item, state=run["JobRunState"], error=run.get("ErrorMessage", ""))
        for source, target in [("StartedOn", "started_at"), ("CompletedOn", "completed_at")]:
            if source in run:
                item[target] = run[source].isoformat()
        if "ExecutionTime" in run:
            item["execution_seconds"] = run["ExecutionTime"]
        self.table.put_item(Item=item)
        return item

    def history(self):
        items = []
        response = self.table.scan()
        items.extend(response.get("Items", []))
        while response.get("LastEvaluatedKey"):
            response = self.table.scan(ExclusiveStartKey=response["LastEvaluatedKey"])
            items.extend(response.get("Items", []))
        return sorted(items, key=lambda item: item["submitted_at"], reverse=True)

    def result(self, item, filename):
        if filename not in {"manifest.json", "profile.json", "prepared_profile.json", "preview.json",
                            "regression.json", "clustering.json", "aggregation.json", "correlation.json", "error.json"}:
            raise ValueError("Unknown result filename.")
        response = self.s3.get_object(Bucket=self.settings.bucket, Key=item["result_prefix"] + filename)
        return response["Body"].read()
