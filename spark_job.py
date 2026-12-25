"""One Glue 5.0 / Spark 3.5 job. Functions also accept local Spark DataFrames for tests."""
import argparse
import hashlib
import json
import math
import time
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlparse


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, Decimal):
        return clean_json(float(value))
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def write_json(uri, value):
    data = json.dumps(clean_json(value), indent=2, allow_nan=False).encode()
    parsed = urlparse(uri)
    if parsed.scheme == "s3":
        import boto3
        boto3.client("s3").put_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"),
                                    Body=data, ContentType="application/json", ServerSideEncryption="AES256")
    else:
        path = Path(uri)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def col(name):
    from pyspark.sql import functions as F
    return F.col("`" + name.replace("`", "``") + "`")


def numeric_columns(df):
    from pyspark.sql.types import NumericType
    return [field.name for field in df.schema if isinstance(field.dataType, NumericType)]


def require_columns(df, columns, numeric=False):
    available = numeric_columns(df) if numeric else df.columns
    if not columns or len(set(columns)) != len(columns) or any(c not in available for c in columns):
        raise ValueError("Choose unique, existing " + ("numeric " if numeric else "") + "columns.")


def missing(df, name):
    from pyspark.sql import functions as F
    expression = col(name).isNull()
    if name in numeric_columns(df):
        expression = expression | F.isnan(col(name).cast("double"))
    return expression


def read_data(spark, uri, fmt, multiline=False):
    reader = spark.read.option("mode", "FAILFAST")
    if fmt == "csv":
        df = reader.option("header", True).option("inferSchema", True).option("multiLine", True).csv(uri)
    elif fmt == "json":
        df = reader.option("multiLine", multiline).json(uri)
    elif fmt == "parquet":
        df = reader.parquet(uri)
    else:
        raise ValueError("Choose csv, json or parquet.")
    if not df.columns or len(set(df.columns)) != len(df.columns) or any(not c.strip() for c in df.columns):
        raise ValueError("Dataset needs unique, nonempty column names.")
    if len(df.columns) > 100:
        raise ValueError("This student application supports at most 100 columns.")
    if not df.take(1):
        raise ValueError("Dataset contains no rows.")
    return df


def profile(df):
    from pyspark.sql import functions as F
    expressions = [F.count(F.lit(1)).alias("rows")]
    numeric = numeric_columns(df)
    for i, name in enumerate(df.columns):
        expressions.extend([
            F.sum(F.when(missing(df, name), 1).otherwise(0)).alias(f"missing_{i}"),
            F.approx_count_distinct(col(name), 0.05).alias(f"distinct_{i}"),
        ])
        if name in numeric:
            valid = F.when(~missing(df, name), col(name))
            expressions.extend([F.min(valid).alias(f"min_{i}"), F.max(valid).alias(f"max_{i}"),
                                F.avg(valid).alias(f"mean_{i}")])
    values = df.agg(*expressions).first().asDict()
    rows = values["rows"]
    columns = []
    for i, field in enumerate(df.schema):
        count = values[f"missing_{i}"] or 0
        item = {"name": field.name, "type": field.dataType.simpleString(), "missing_count": count,
                "missing_percent": 100 * count / rows if rows else 0,
                "approx_distinct_non_null": values[f"distinct_{i}"]}
        if field.name in numeric:
            item.update({key: values[f"{key}_{i}"] for key in ("min", "max", "mean")})
        columns.append(item)
    return {"row_count": rows, "column_count": len(df.columns), "columns": columns,
            "measurement_notes": "Counts and numeric statistics exact; missing includes null and numeric NaN. "
                                 "Distinct is approximate (relative SD 0.05), excludes null; may include NaN."}


def prepare(df, options):
    selected = options.get("drop_missing", [])
    if selected:
        require_columns(df, selected)
        for name in selected:
            df = df.filter(~missing(df, name))
    if options.get("deduplicate", False):
        df = df.dropDuplicates()
    return df


def numeric_data(df, columns):
    from pyspark.sql import functions as F
    require_columns(df, columns, numeric=True)
    # Use internal aliases so dots, spaces and backticks in user columns work in MLlib.
    result = df.select(*[col(name).cast("double").alias(f"v{i}") for i, name in enumerate(columns)])
    for name in result.columns:
        result = result.filter(F.col(name).isNotNull() & ~F.isnan(name) &
                               (F.abs(F.col(name)) != float("inf")))
    return result


def regression(df, options):
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.regression import LinearRegression
    from pyspark.ml.evaluation import RegressionEvaluator
    from pyspark.sql import functions as F
    features, target = options.get("features", []), options.get("target")
    if target in features:
        raise ValueError("Exclude the target and any leakage columns from features.")
    require_columns(df, features, numeric=True)
    data = numeric_data(df, features + [target]).withColumnRenamed(f"v{len(features)}", "label")
    if data.count() < 10 or data.select("label").distinct().count() < 2:
        raise ValueError("Regression needs at least 10 usable rows and a varying target.")
    data = VectorAssembler(inputCols=[f"v{i}" for i in range(len(features))], outputCol="features").transform(data)
    # Stable hash split is independent of row order/partition count. Identical rows stay together.
    data = data.withColumn("test_row", F.pmod(F.xxhash64(*[F.col(f"v{i}") for i in range(len(features))],
                                                        F.col("label"), F.lit(42)), F.lit(5)) == 0)
    train, test = data.filter(~F.col("test_row")), data.filter("test_row")
    train_count, test_count = train.count(), test.count()
    if train_count < 3 or test_count < 2 or train.select("label").distinct().count() < 2 or test.select("label").distinct().count() < 2:
        raise ValueError("Deterministic split has insufficient rows or a constant target; use more varied data.")
    model = LinearRegression(featuresCol="features", labelCol="label", regParam=0.01, maxIter=50).fit(train)
    predicted = model.transform(test).cache()
    try:
        metrics = {metric: RegressionEvaluator(labelCol="label", metricName=metric).evaluate(predicted)
                   for metric in ("rmse", "mae", "r2")}
        if any(not math.isfinite(value) for value in metrics.values()):
            raise ValueError("Regression produced an undefined metric.")
        return {**metrics, "coefficients": dict(zip(features, model.coefficients.toArray().tolist())),
                "intercept": model.intercept, "train_count": train_count, "test_count": test_count,
                "split": "xxhash64(features, target, seed=42) modulo 5: 0=test, others=train",
                "predictions": [row.asDict() for row in predicted.select("label", "prediction").limit(20).collect()]}
    finally:
        predicted.unpersist()


def clustering(df, options):
    from pyspark.ml.feature import VectorAssembler, StandardScaler
    from pyspark.ml.clustering import KMeans
    from pyspark.ml.evaluation import ClusteringEvaluator
    features, k = options.get("features", []), options.get("k", 2)
    if isinstance(k, bool) or not isinstance(k, int) or not 2 <= k <= 20:
        raise ValueError("k must be an integer between 2 and 20.")
    data = numeric_data(df, features)
    if data.limit(k + 1).count() <= k or data.dropDuplicates().limit(k).count() < k:
        raise ValueError("K-means needs more rows than k and at least k distinct feature vectors.")
    data = VectorAssembler(inputCols=data.columns, outputCol="raw_features").transform(data)
    data = StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True).fit(data).transform(data)
    model = KMeans(k=k, seed=42, maxIter=30, featuresCol="features").fit(data)
    predicted = model.transform(data).cache()
    try:
        counts = [r.asDict() for r in predicted.groupBy("prediction").count().orderBy("prediction").collect()]
        silhouette = ClusteringEvaluator().evaluate(predicted) if len(counts) > 1 else None
        return {"cluster_counts": counts, "silhouette": silhouette,
                "silhouette_note": "Squared Euclidean; unavailable if only one populated cluster.",
                "centers_scaled": [v.tolist() for v in model.clusterCenters()], "features": features,
                "scaling": "StandardScaler with mean centering and sample standard deviation", "seed": 42}
    finally:
        predicted.unpersist()


def aggregation(df, options):
    from pyspark.sql import functions as F
    group, unit, mean = options.get("group"), options.get("time_unit"), options.get("mean")
    require_columns(df, [group])
    if mean:
        require_columns(df, [mean], numeric=True)
    if unit and unit not in {"hour", "day", "month"}:
        raise ValueError("Time unit must be hour, day or month.")
    key = F.date_trunc(unit, col(group).cast("timestamp")) if unit else col(group).cast("string")
    if unit and df.filter(col(group).isNotNull() & key.isNull()).limit(1).count():
        raise ValueError("Some non-null time values cannot be parsed as timestamps.")
    measures = [F.count(F.lit(1)).alias("count")]
    if mean:
        measures.append(F.avg(F.when(~missing(df, mean), col(mean))).alias("mean"))
    result = df.groupBy(key.alias("group")).agg(*measures).orderBy(F.col("group").asc_nulls_first())
    # Full aggregate remains distributed in Parquet; cap only the display JSON.
    rows = result.limit(1001).collect()
    return {"group": group, "time_unit": unit, "mean_column": mean,
            "rows": [row.asDict() for row in rows[:1000]], "display_truncated": len(rows) > 1000}, result


def correlation(df, options):
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.stat import Correlation
    from pyspark.sql import functions as F
    columns = options.get("columns", [])
    if not 2 <= len(columns) <= 20:
        raise ValueError("Select between 2 and 20 numeric columns for correlation.")
    data = numeric_data(df, columns)
    stats = data.agg(F.count("*").alias("n"), *[F.stddev(c).alias(c) for c in data.columns]).first()
    if stats["n"] < 3 or any(stats[c] is None or stats[c] == 0 for c in data.columns):
        raise ValueError("Correlation needs at least 3 complete rows and nonconstant columns.")
    vectors = VectorAssembler(inputCols=data.columns, outputCol="features").transform(data)
    matrix = Correlation.corr(vectors, "features", "pearson").first()[0].toArray().tolist()
    return {"columns": columns, "method": "Pearson", "complete_rows": stats["n"], "matrix": matrix}


def run(spark, input_uri, fmt, output_uri, mode, options):
    if mode not in {"profile", "analyze"}:
        raise ValueError("Mode must be profile or analyze.")
    output_uri = output_uri.rstrip("/") + "/"
    original = None
    prepared = None
    started = time.perf_counter()
    files = []

    def save(name, value):
        write_json(output_uri + name, value)
        files.append(name)

    try:
        original = read_data(spark, input_uri, fmt, options.get("json_multiline", False)).cache()
        save("profile.json", profile(original))
        prepared = prepare(original, options).cache() if mode == "analyze" else original
        if not prepared.take(1):
            raise ValueError("Preparation removed every row.")
        if mode == "analyze":
            save("prepared_profile.json", profile(prepared))
            prepared.write.mode("overwrite").parquet(output_uri + "prepared/")
        save("preview.json", [row.asDict(recursive=True) for row in prepared.limit(20).collect()])
        tasks = options.get("tasks", []) if mode == "analyze" else []
        task_seconds = {}
        for task in tasks:
            begin = time.perf_counter()
            if task == "aggregation":
                result, grouped = aggregation(prepared, options.get(task, {}))
                grouped.write.mode("overwrite").parquet(output_uri + "aggregation/")
                result["full_output"] = output_uri + "aggregation/"
            elif task == "regression":
                result = regression(prepared, options.get(task, {}))
            elif task == "clustering":
                result = clustering(prepared, options.get(task, {}))
            elif task == "correlation":
                result = correlation(prepared, options.get(task, {}))
            else:
                raise ValueError(f"Unknown task: {task}")
            save(task + ".json", {"configuration": options.get(task, {}), "result": result,
                                  "invalid_numeric_policy": "ML/correlation drop null, NaN and infinity rows."})
            task_seconds[task] = time.perf_counter() - begin
        save("manifest.json", {"mode": mode, "input_uri": input_uri, "options": options,
                               "files": list(files), "processing_seconds": time.perf_counter() - started,
                               "task_seconds": task_seconds,
                               "spark_version": spark.version,
                               "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                               "note": "Script timings exclude startup; verify executors using Spark UI/event logs."})
    except Exception as exc:
        write_json(output_uri + "error.json", {"error": str(exc), "partial_outputs": files})
        raise
    finally:
        if prepared is not None and prepared is not original:
            prepared.unpersist()
        if original is not None:
            original.unpersist()


def main():
    parser = argparse.ArgumentParser()
    for name in ("input_uri", "file_format", "output_uri", "mode"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--options", default="{}")
    args, _ = parser.parse_known_args()  # Glue adds its own arguments.
    from pyspark.sql import SparkSession
    spark = SparkSession.builder.appName("cloud-data-analytics").getOrCreate()
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    spark.conf.set("spark.sql.shuffle.partitions", "8")
    try:
        run(spark, args.input_uri, args.file_format, args.output_uri, args.mode, json.loads(args.options))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
