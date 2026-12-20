"""YouTube Trending Analytics dashboard (Streamlit + Plotly).
Run:  streamlit run app.py   (the dashboard_data folder must be next to this file)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

DATA = Path(__file__).parent / "dashboard_data"

st.set_page_config(page_title="YouTube Trending Analytics", layout="wide")


@st.cache_data
def load_data():
    d = pd.read_parquet(DATA / "observations.parquet")
    d["collection_date"] = pd.to_datetime(d["collection_date"])
    return d


@st.cache_data
def load_ml():
    meta = json.loads((DATA / "ml_metadata.json").read_text(encoding="utf-8"))
    return (meta,
            pd.read_csv(DATA / "model_metrics.csv"),
            pd.read_csv(DATA / "feature_importance.csv"))


@st.cache_resource
def load_model():
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    from pyspark.ml import PipelineModel
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.master("local[1]").appName("dashboard")
             .config("spark.sql.session.timeZone", "UTC").getOrCreate())
    return spark, PipelineModel.load((DATA / "best_model").resolve().as_uri())


def predict(inputs):
    """Builds one row with the same feature expressions used in training."""
    from pyspark.sql import functions as F
    from pyspark.ml.functions import vector_to_array
    spark, model = load_model()
    row = spark.range(1).select(*[F.lit(v).alias(k) for k, v in inputs.items()])
    row = (row
        .withColumn("has_tags", (F.col("num_tags") > 0).cast("int"))
        .withColumn("title_length", F.length("title"))
        .withColumn("title_word_count", F.size(F.split("title", r"\s+")))
        .withColumn("title_upper_ratio",
            F.length(F.regexp_replace("title", "[^A-Z]", "")) / F.length("title"))
        .withColumn("title_has_digit", F.col("title").rlike("[0-9]").cast("int"))
        .withColumn("title_has_brackets", F.col("title").rlike(r"[\(\[]").cast("int"))
        .withColumn("title_has_official",
            F.lower("title").rlike(r"\b(official|lyrics?|trailer|teaser|mv)\b").cast("int")))
    return float(model.transform(row)
                 .select(vector_to_array("probability")[1]).first()[0])


def show(fig):
    st.plotly_chart(fig, use_container_width=True)


def top_bar(data, x, y, title):
    fig = px.bar(data, x=x, y=y, orientation="h", title=title)
    fig.update_yaxes(categoryorder="total ascending", title=None)
    show(fig)


if not (DATA / "observations.parquet").exists():
    st.error("dashboard_data folder not found. Run the export cell in the notebook first.")
    st.stop()

df = load_data()

# ---------------- Filters ----------------
st.sidebar.header("Filters")
st.sidebar.caption("Empty = all. Filters apply to every tab except Machine Learning.")
countries = st.sidebar.multiselect("Country", sorted(df["country"].unique()))
categories = st.sidebar.multiselect("Category", sorted(df["category_name"].unique()))
languages = st.sidebar.multiselect("Language", sorted(df["language_group"].unique()))
first, last = df["collection_date"].min().date(), df["collection_date"].max().date()
dates = st.sidebar.date_input("Date range", (first, last), min_value=first, max_value=last)

mask = pd.Series(True, index=df.index)
for column, chosen in [("country", countries), ("category_name", categories),
                       ("language_group", languages)]:
    if chosen:
        mask &= df[column].isin(chosen)
if len(dates) == 2:   # while picking, Streamlit returns only the start date
    mask &= df["collection_date"].between(pd.Timestamp(dates[0]), pd.Timestamp(dates[1]))
f = df[mask]

st.title("YouTube Trending Videos Analytics")
tabs = st.tabs(["Overview", "Trending", "Countries", "Engagement", "Machine Learning"])

if f.empty:
    for tab in tabs[:4]:
        with tab:
            st.warning("No data matches these filters.")
else:
    # ---------------- 1. Overview ----------------
    with tabs[0]:
        c = st.columns(5)
        c[0].metric("Observations", f"{len(f):,}")
        c[1].metric("Unique videos", f"{f['video_id'].nunique():,}")
        c[2].metric("Countries", f"{f['country'].nunique()}")
        c[3].metric("Average views", f"{f['views'].mean():,.0f}")
        er = f["engagement_rate"].mean()
        c[4].metric("Average engagement", "n/a" if pd.isna(er) else f"{er:.2%}")
        st.caption(f"Median views: {f['views'].median():,.0f}. An observation is one video "
                   "in one country on one day. Engagement = (likes + comments) / views.")
        share = f["category_name"].value_counts().head(8).rename_axis("category").reset_index(name="observations")
        show(px.pie(share, names="category", values="observations", hole=0.5,
                    title="Share of observations: top categories"))

    # ---------------- 2. Trending ----------------
    with tabs[1]:
        st.subheader("Most viewed videos")
        top = (f.sort_values("views", ascending=False).drop_duplicates("video_id").head(15))
        st.dataframe(top[["title", "channel_title", "category_name", "country",
                          "views", "collection_date"]],
                     hide_index=True, use_container_width=True)

        left, right = st.columns(2)
        with left:
            cats = (f.groupby("category_name")["video_id"].nunique()
                    .nlargest(10).reset_index(name="unique_videos"))
            top_bar(cats, "unique_videos", "category_name", "Most popular categories")
        with right:
            ch = (f.groupby("channel_title")["video_id"].nunique()
                  .nlargest(15).reset_index(name="unique_videos"))
            top_bar(ch, "unique_videos", "channel_title", "Top trending channels")

        daily = (f.groupby("collection_date")
                 .agg(observations=("video_id", "size"),
                      median_views=("views", "median"),
                      avg_engagement=("engagement_rate", "mean"))
                 .reset_index())
        metric = st.selectbox("Trend over time", ["observations", "median_views", "avg_engagement"])
        show(px.line(daily, x="collection_date", y=metric, title=f"Daily {metric}"))

    # ---------------- 3. Countries ----------------
    with tabs[2]:
        by_country = (f.groupby("country")
                      .agg(observations=("video_id", "size"),
                           unique_videos=("video_id", "nunique"),
                           median_views=("views", "median"),
                           avg_engagement=("engagement_rate", "mean"))
                      .reset_index())
        metric = st.selectbox("Compare countries by",
                              ["median_views", "unique_videos", "observations", "avg_engagement"])
        show(px.bar(by_country.sort_values(metric, ascending=False), x="country", y=metric))

        top_cats = f["category_name"].value_counts().head(8).index
        pivot = pd.crosstab(f["category_name"], f["country"], normalize="columns") * 100
        pivot = pivot.reindex(top_cats)
        show(px.imshow(pivot, aspect="auto", color_continuous_scale="Blues",
                       labels={"color": "% of country"}, title="Popular categories by country"))

        show(px.bar(by_country.sort_values("avg_engagement", ascending=False),
                    x="country", y="avg_engagement", title="Engagement by country"))
        st.dataframe(by_country, hide_index=True, use_container_width=True)

    # ---------------- 4. Engagement ----------------
    with tabs[3]:
        sample = f.sample(min(len(f), 5000), random_state=42)
        left, right = st.columns(2)
        for col, y in [(left, "likes"), (right, "comments")]:
            with col:
                pts = sample[(sample["views"] > 0) & (sample[y] > 0)]
                show(px.scatter(pts, x="views", y=y, log_x=True, log_y=True, opacity=0.4,
                                hover_data=["title", "country"], title=f"Views vs. {y}"))
        st.caption(f"Scatter plots show a sample of {len(sample):,} observations on log scales; "
                   "zero or missing values are left out.")

        eng = (f.groupby("category_name")["engagement_rate"]
               .agg(["median", "count"]).reset_index())
        eng = eng[eng["count"] >= 30]
        top_bar(eng, "median", "category_name",
                "Median engagement rate by category (at least 30 observations)")

# ---------------- 5. Machine Learning ----------------
with tabs[4]:
    meta, metrics, importance = load_ml()
    best, threshold = meta["best_model"], meta["decision_threshold"]
    st.subheader(f"Best model: {best}")
    st.caption(f"high_views = at least {meta['high_views_threshold']:,.0f} views "
               f"(75th percentile of training data). Decision threshold: {threshold:.2f}. "
               "Results are on the test set.")
    row = metrics[(metrics["model"] == best) & (metrics["setting"] == "tuned")].iloc[0]
    c = st.columns(5)
    for box, (label, key) in zip(c, [("Accuracy", "accuracy"), ("Precision", "precision"),
                                     ("Recall", "recall"), ("F1-score", "f1"),
                                     ("ROC-AUC", "roc_auc")]):
        box.metric(label, f"{row[key]:.3f}")
    st.caption(f"Baseline accuracy (always 'not high'): {meta['baseline_accuracy']:.3f}")

    st.markdown("**Model comparison**")
    st.dataframe(metrics[["model", "setting", "threshold", "accuracy", "precision",
                          "recall", "f1", "roc_auc"]].round(3),
                 hide_index=True, use_container_width=True)

    left, right = st.columns(2)
    with left:
        cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]]).astype(int)
        show(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                       x=["Pred: not high", "Pred: high"],
                       y=["Actual: not high", "Actual: high"], title="Confusion matrix"))
    with right:
        top_bar(importance.nlargest(15, "importance"), "importance", "feature",
                "Feature importance")

    st.divider()
    st.subheader("Predict a new video")
    with st.form("predict"):
        title = st.text_input("Title", "Official Music Video")
        a, b, c = st.columns(3)
        category = a.selectbox("Category", meta["categories"])
        country = b.selectbox("Country", meta["countries"])
        language = c.selectbox("Language", meta["languages"])
        age = a.number_input("Video age (days)", 0, 365, 2)
        hour = b.slider("Publish hour (UTC)", 0, 23, 15)
        days = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
        day = c.selectbox("Publish day", days, index=5)
        tags = st.text_input("Tags (comma separated)", "music, official")
        go = st.form_submit_button("Predict")

    if go:
        if not title.strip():
            st.warning("Enter a title.")
        else:
            try:
                with st.spinner("Running the Spark model (the first run is slower)..."):
                    p = predict({
                        "title": title.strip(), "category_grp": category,
                        "country": country, "language_grp": language,
                        "video_age_days": int(age), "publish_hour": int(hour),
                        "publish_dow": days.index(day) + 1,   # Spark: 1 = Sunday
                        "num_tags": len([t for t in tags.split(",") if t.strip()]),
                    })
                if p >= threshold:
                    st.success(f"Predicted: HIGH views (model score {p:.0%})")
                else:
                    st.info(f"Predicted: not high views (model score {p:.0%})")
                st.caption("The model was trained only on videos that already trended, "
                           "so this is not a forecast for any uploaded video.")
            except Exception as e:
                st.error(f"Could not run the model. Check that Java 17+ and PySpark are installed.\n\n{e}")
