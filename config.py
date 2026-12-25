"""Non-secret settings and shared input validation."""
import os
import re
from dataclasses import dataclass
from pathlib import PurePosixPath

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    bucket: str
    table: str = "cloud-data-jobs"
    job: str = "cloud-data-analytics"
    region: str = "eu-north-1"
    max_upload_mb: int = 50

    def __post_init__(self):
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", self.bucket):
            raise ValueError("Set S3_BUCKET to your private AWS bucket name.")
        if self.bucket.startswith("replace-") or self.region != "eu-north-1":
            raise ValueError("Set the real bucket name and use AWS_REGION=eu-north-1.")
        if not self.table or not self.job or not 1 <= self.max_upload_mb <= 50:
            raise ValueError("Set the table/job names and MAX_UPLOAD_MB between 1 and 50.")


def load_settings():
    load_dotenv()
    return Settings(
        bucket=os.getenv("S3_BUCKET", ""),
        table=os.getenv("DYNAMODB_TABLE", "cloud-data-jobs"),
        job=os.getenv("GLUE_JOB_NAME", "cloud-data-analytics"),
        region=os.getenv("AWS_REGION", "eu-north-1"),
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "50")),
    )


def safe_filename(name):
    name = PurePosixPath(name.replace("\\", "/")).name
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    if not name or name in {".", ".."}:
        raise ValueError("Choose a named CSV, JSON or Parquet file.")
    return name


def file_format(name):
    extension = safe_filename(name).rsplit(".", 1)[-1].lower()
    if extension not in {"csv", "json", "parquet"}:
        raise ValueError("Supported formats: CSV, JSON (JSON lines or array), Parquet.")
    return extension
