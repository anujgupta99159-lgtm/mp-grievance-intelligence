# MP Grievance Intelligence

A deployable Streamlit MVP for grievance analytics: recurring-pattern clustering, duplicate-similarity signals, district/department trends, repeat/reopen indicators, and an intervention tracker.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository and upload `app.py` and `requirements.txt`.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Choose the repository, branch, and `app.py` as the main file.
4. Click Deploy.

## CSV format
Required: `complaint_text`
Optional: `department`, `district`, `date`, `status`, `reopened`, `category`.
Date should be parseable by pandas; `reopened` should be 0 or 1.

## Important
The default dataset is synthetic demo data, not official CM Helpline data. Use only authorized, de-identified records. This is a decision-support prototype, not an automated decision system. Validate clusters with officers before taking action.
