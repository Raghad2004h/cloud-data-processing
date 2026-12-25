# Cloud Spark Analytics

SICT 4313 course project using Streamlit, AWS Glue 5.0/PySpark, a private S3 bucket and DynamoDB job history. The assignment defines the requirements; the AWS plan selects the architecture. Local tests pass, and the user reports 24 completed AWS benchmark runs. Their result files and deployed source snapshot are not in this checkout, so that evidence has not been independently reviewed here. See [status](docs/STATUS.md), [validation](docs/VALIDATION.md) and [AWS setup](docs/STAGE_B.md).

Source changes supplied from actual AWS testing are integrated; see the [comparison and recovery guide](docs/AWS_TESTING_CHANGES.md). The archive did not include cloud result files or deployment logs.

## Run locally

Use Python 3.11 and Java 17 for alignment with Glue. Python 3.12 also works with the development dependencies. Java/PySpark are only needed for local processing tests; the deployed app submits processing to Glue.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q
cp .env.example .env
# Set the private bucket, table and job names in .env.
streamlit run app.py
```

For the app alone, install `requirements.txt`. Development requirements add tests, local Spark and Matplotlib for benchmark charts. The sample files are included; regenerate them with `python scripts/make_samples.py` if needed.

Use an authorized AWS CLI/SSO session or EC2 instance role. Keep credentials out of source, `.env`, job arguments and screenshots. Installation and tests create no AWS resources. Job submission requires a button click or an explicitly approved command.

## Use the app

1. Upload CSV, JSON or Parquet, or register an existing object under `datasets/` in the configured bucket. For a JSON array or formatted object, select the multiline checkbox. Click **Upload/register and submit profile**.
2. Refresh and select the completed profile. Inspect row/column counts, inferred types, missing counts/percentages, numeric min/max/mean, approximate distinct counts and a 20-row preview.
3. Choose removal of missing values and/or duplicates. Select analyses and open their settings to choose columns. Submit once; an empty analysis selection performs preparation only.
4. Refresh to see the actual Glue state, times and errors. Completed runs show summaries, results, charts and JSON downloads. Full prepared/grouped Parquet outputs can be downloaded with the AWS CLI commands in the setup guide.
5. Previous runs are stored in DynamoDB. Selecting a run refreshes its state; other history rows show their last fetched state.

Uploads are limited to 50 MB, configurable downward through `MAX_UPLOAD_MB`. Larger datasets must already be in S3. Each dataset is one object with at most 100 columns; scalar columns are recommended. The included synthetic samples contain 82 rows and five columns, with one duplicate and one missing distance. Both preparations leave 80 rows. Use real data for performance evaluation.

| Analysis | Implementation and results |
| --- | --- |
| Regression | MLlib LinearRegression, regularization 0.01, reproducible hash split (seed 42, about 80/20); RMSE, MAE, R², coefficients and sample predictions |
| K-means | Mean-centered StandardScaler, seed 42, k=2–20; counts, scaled centers and silhouette when valid |
| Aggregation | Category or UTC hour/day/month grouping, counts and optional numeric mean |
| Correlation | Pearson matrix for 2–20 nonconstant numeric columns |

Exclude features that reveal the regression target; selecting the target as a feature is rejected. ML/correlation drop rows containing null, NaN or infinite selected values. Profiling and aggregation exclude null/NaN from numeric statistics; nonfinite JSON values become null. Invalid time values and unsuitable data produce errors. Distinct counts are approximate (relative SD 0.05); other profile measures are exact.

Spark caches input/prepared data and uses eight shuffle partitions. It collects only bounded previews/results: 20 rows for previews/predictions, up to 20 cluster summaries, 1,000 displayed aggregation groups and a small correlation matrix. Full prepared/grouped results stay in Parquet. A failed job can leave partial outputs and `error.json`; only a successful Glue run with a manifest is complete.

## Files and architecture

| File | Purpose |
| --- | --- |
| `app.py` | Upload, analysis form, monitoring and results |
| `aws_service.py`, `config.py` | AWS calls, settings and input validation |
| `spark_job.py` | Standalone Glue script with profiling, preparation and four analyses |
| `benchmark.py` | Sequential benchmark runs, raw measurements, summary and chart |
| `resume_benchmark.py`, `benchmark-options.json` | Recover interrupted benchmarks and TLC clustering/aggregation settings |
| `scripts/` | Sample generation, owner-run setup/cloud checks and app startup |
| `tests/`, `samples/`, `docs/` | Local tests, sample inputs and deployment/validation records |

```mermaid
flowchart LR
    User[Authorized user] -->|SSH tunnel| App[Streamlit on EC2]
    App -->|upload / results| S3[Private S3 bucket]
    App -->|submit / poll| Glue[Glue PySpark]
    Glue -->|read / write| S3
    App -->|run history| DDB[DynamoDB]
```

Keep Streamlit bound to `127.0.0.1:8501`, port 8501 closed externally, and SSH restricted to approved source IPs. Use the separate EC2 instance role and an authenticated SSH tunnel. The [EC2 guide](docs/EC2_DEPLOYMENT.md) documents the supplied systemd unit; the [AWS setup guide](docs/STAGE_B.md) covers private storage, scoped IAM and cleanup.

Jobs have one concurrent run, queuing enabled, zero failure retries and a 15-minute execution timeout. Queuing is set in both the job definition and each submission, matching the supplied cloud-tested change. `WAITING` displays as queued; `EXPIRED` is terminal. Queue waiting is separate from the execution timeout; scripts have a 30-minute polling deadline. API retries are disabled to limit duplicate submissions. DynamoDB records run ID, dataset, settings, Glue ID, state, timestamps, results path and errors. If submission is interrupted or history cannot be updated after Glue accepts a run, inspect Glue before retrying.

## Performance evaluation

Use the real [NYC TLC data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page). Record the actual months, source, bytes, rows, schema and immutable S3 version/ETag. Select suitable features and fixed preparation/analysis settings; taxi-specific duration derivation and filters are not included.

The supplied `benchmark-options.json` selects clustering (distance, passengers, fare; k=3) and daily pickup aggregation with mean fare. It drops missing values in those fields and removes duplicates. It comes from the user's AWS testing archive; it contains no dataset location or measured results.

The following commands are reference procedures, not a request to repeat the completed runs. Keep the measured dataset, parameters, Spark script and timing method unchanged. Any further runs need separate approval:

```bash
python benchmark.py --key datasets/taxi/immutable.parquet --options benchmark-options.json \
  --workers 2 3 5 9 --repetitions 3 --output benchmark-results/experiment-01 --run-approved
# Verify executors in Spark UI/logs, then fill raw.csv observed_executors.
python benchmark.py --summarize benchmark-results/experiment-01/raw.csv \
  --output benchmark-results/experiment-01
```

Glue totals 2/3/5/9 target 1/2/4/8 processing executors, excluding the driver; verify actual counts. Partitions are not workers. Document unsupported configurations and any missing repetitions.

Raw CSV and downloaded manifests preserve IDs, states, times, input metadata, settings, script hash and Spark version. Input/code/runtime changes and failed runs stop the experiment without retries. Summaries reject incomparable runs and duplicate IDs; unknown executor counts are excluded. Speedup is baseline median time divided by configuration median time; efficiency is speedup divided by observed executors. Without a one-executor baseline, both remain empty.

The chart and summary use median Glue `ExecutionTime`, including shared profiling/preparation overhead. Script processing/task times are recorded separately and exclude startup; task times also exclude shared preparation. Discuss these costs when interpreting scaling. Never fill missing provenance or performance values by guessing.

For an interrupted experiment, use [benchmark recovery](docs/AWS_TESTING_CHANGES.md#benchmark-recovery). It refreshes recorded run IDs and restores manifests before submitting missing repetitions. Missing IDs, changed input/settings or failed verification stop recovery; failed runs are not retried automatically.

## References

[Glue runtime versions](https://docs.aws.amazon.com/glue/latest/dg/release-notes.html), [job properties](https://docs.aws.amazon.com/glue/latest/dg/add-job.html), [StartJobRun](https://docs.aws.amazon.com/glue/latest/webapi/API_StartJobRun.html), [Spark UI](https://docs.aws.amazon.com/glue/latest/dg/monitor-spark-ui-jobs.html), [Glue IAM actions](https://docs.aws.amazon.com/service-authorization/latest/reference/list_glue.html). Account eligibility, pricing and quotas need owner verification before deployment.
