"""Streamlit interface; all required data processing runs in AWS Glue."""
import json

import pandas as pd
import streamlit as st

from aws_service import AWSService, STATUS_LABELS
from config import load_settings


def show_results(service, item):
    manifest_raw = service.result(item, "manifest.json")
    manifest = json.loads(manifest_raw)
    for name in manifest["files"]:
        raw = service.result(item, name)
        value = json.loads(raw)
        with st.expander(name, expanded=True):
            if name in {"profile.json", "prepared_profile.json"}:
                st.write(f"{value['row_count']} rows · {value['column_count']} columns")
                st.dataframe(value["columns"])
                st.caption(value["measurement_notes"])
            elif name == "preview.json":
                st.dataframe(value)
            else:
                result = value["result"]
                st.json(value, expanded=False)
                if name == "aggregation.json" and result["rows"]:
                    chart = pd.DataFrame(result["rows"]).set_index("group")
                    st.bar_chart(chart[["count"]])
                elif name == "clustering.json":
                    st.write("Silhouette:", result["silhouette"])
                    st.bar_chart(pd.DataFrame(result["cluster_counts"]).set_index("prediction"))
                elif name == "correlation.json":
                    st.dataframe(pd.DataFrame(result["matrix"], index=result["columns"], columns=result["columns"]))
                elif name == "regression.json":
                    st.write({metric: result[metric] for metric in ("rmse", "mae", "r2")})
                    st.scatter_chart(pd.DataFrame(result["predictions"]), x="label", y="prediction")
            st.download_button("Download " + name, raw, name, "application/json", key=item["run_id"] + name)
    st.download_button("Download run configuration", manifest_raw, "manifest.json", "application/json",
                       key=item["run_id"] + "manifest.json")
    st.caption("Prepared data and complete aggregation tables are private Parquet directories under "
               f"s3://{service.settings.bucket}/{item['result_prefix']}. Use the AWS CLI for these larger outputs.")


def analysis_form(profile, multiline):
    columns = [c["name"] for c in profile["columns"]]
    number_types = ("tinyint", "smallint", "int", "bigint", "float", "double", "decimal")
    numeric = [c["name"] for c in profile["columns"] if c["type"].startswith(number_types)]
    with st.form("analysis"):
        missing = st.multiselect("Remove rows missing values in", columns)
        dedup = st.checkbox("Remove duplicate rows")
        tasks = st.multiselect("Analyses", ["regression", "clustering", "aggregation", "correlation"])
        with st.expander("Regression settings"):
            target = st.selectbox("Regression target", numeric, index=None)
            features = st.multiselect("Regression features", numeric)
            st.caption("Exclude columns that reveal the target or are only known after the predicted event.")
        with st.expander("K-means settings"):
            cluster_features = st.multiselect("K-means features", numeric)
            k = st.number_input("Clusters (k)", min_value=2, max_value=20, value=2, step=1)
        with st.expander("Aggregation settings"):
            group = st.selectbox("Aggregation group column", columns)
            unit = st.selectbox("Aggregation grouping", ["category", "hour", "day", "month"])
            mean = st.selectbox("Optional aggregation mean column", [None] + numeric)
        with st.expander("Correlation settings"):
            corr = st.multiselect("Correlation columns (2–20)", numeric)
        submit = st.form_submit_button("Submit preparation and selected analyses")
    if not submit:
        return None
    if "regression" in tasks and (not target or not features or target in features):
        raise ValueError("Regression needs a target and separate feature columns.")
    if "clustering" in tasks and not cluster_features:
        raise ValueError("Choose numeric clustering features.")
    if "correlation" in tasks and not 2 <= len(corr) <= 20:
        raise ValueError("Choose 2–20 numeric correlation columns.")
    return {"json_multiline": multiline, "drop_missing": missing, "deduplicate": dedup, "tasks": tasks,
            "regression": {"target": target, "features": features},
            "clustering": {"features": cluster_features, "k": int(k)},
            "aggregation": {"group": group, "time_unit": None if unit == "category" else unit, "mean": mean},
            "correlation": {"columns": corr}}


def main():
    st.set_page_config(page_title="Cloud Spark Analytics", layout="wide")
    st.title("Cloud Spark Analytics")
    st.caption("Upload → AWS Glue profile → preparation and analytics → saved results. Refresh to fetch real job status.")
    try:
        settings = load_settings()
        service = AWSService(settings)
    except Exception as exc:
        st.info("Configure .env and an authenticated AWS CLI session/instance role before using cloud features.")
        st.error(str(exc))
        return
    st.caption(f"Region: {settings.region} · upload limit: {settings.max_upload_mb} MB · 2 G.1X workers per app run")
    multiline = st.checkbox("JSON is an array or formatted across multiple lines (instead of JSON lines)")
    uploaded = st.file_uploader("Dataset", type=["csv", "json", "parquet"])
    if uploaded:
        st.write({"filename": uploaded.name, "format": uploaded.name.rsplit(".", 1)[-1].lower(),
                  "size_bytes": uploaded.size})
    key = st.text_input("Or register an existing private S3 object key under datasets/", placeholder="datasets/taxi/month.parquet")
    st.caption("Each submit can start a billable Glue run. It may queue first; execution timeout is 15 minutes. No automatic resubmission.")
    if st.button("Upload/register and submit profile", disabled=not (uploaded or key)):
        with st.spinner("Submitting profile"):
            dataset = service.upload(uploaded.name, uploaded.getvalue()) if uploaded else service.register(key)
            item = service.submit(dataset, "profile", {"json_multiline": multiline})
            st.session_state["pending_run"] = item["run_id"]
            st.success("Profile submitted: " + item["glue_run_id"])

    st.button("Refresh status and history")  # A click reruns the script; never resubmits a job.
    history = service.history()
    if not history:
        st.info("No submitted runs yet.")
        return
    ids = [item["run_id"] for item in history]
    pending = st.session_state.get("pending_run")
    if pending in ids:
        st.session_state["selected_run"] = pending
        del st.session_state["pending_run"]
    if st.session_state.get("selected_run") not in ids:
        st.session_state["selected_run"] = ids[0]
    st.subheader("Run history")
    selected = st.selectbox("Inspect run", ids, key="selected_run")
    item = service.refresh(next(item for item in history if item["run_id"] == selected))
    history = [item if entry["run_id"] == selected else entry for entry in history]
    st.dataframe([{k: entry.get(k, "") for k in ("run_id", "mode", "state", "submitted_at", "started_at", "completed_at", "error")}
                  for entry in history])
    st.write({"status": STATUS_LABELS.get(item["state"], item["state"]),
              "glue_run_id": item.get("glue_run_id"), "started_at": item.get("started_at"),
              "completed_at": item.get("completed_at"), "execution_seconds": item.get("execution_seconds")})
    if item.get("error"):
        st.error(item["error"])
    if item["state"] != "SUCCEEDED":
        return
    show_results(service, item)
    if item["mode"] != "profile":
        return
    profile = json.loads(service.result(item, "profile.json"))
    st.subheader("Prepare and analyze this dataset")
    multiline = json.loads(item["options_json"]).get("json_multiline", False)
    options = analysis_form(profile, multiline)
    if options is not None:
        new = service.submit(item["dataset"], "analyze", options)
        st.session_state["pending_run"] = new["run_id"]
        st.rerun()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        st.error(f"Request failed: {exc}")
        st.caption("Check the file/settings and AWS permissions. If submission was interrupted, inspect Glue and history before retrying.")
