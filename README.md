# YouTube Trending Analytics Dashboard

Streamlit dashboard using the saved Apache Spark ML Pipeline.

## Files
- `app.py`: Streamlit application.
- `dashboard_data/`: observations, model metrics, feature importance, metadata, and saved Spark PipelineModel.
- `requirements.txt`: Python dependencies.
- `packages.txt`: Java runtime required by PySpark.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

Java 17 or newer is required. The saved pipeline was produced with Spark 4.2.1,
so the PySpark version is pinned to 4.2.1.

## Deploy on Streamlit Community Cloud
1. Push the complete repository to GitHub.
2. Create an app at https://share.streamlit.io/.
3. Select this repository, branch `main`, and entrypoint `app.py`.
4. In Advanced settings, select Python 3.12.
5. Deploy.

The dashboard data is included in this repository. Do not upload credentials or private data.
