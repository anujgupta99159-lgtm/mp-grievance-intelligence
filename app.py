
import streamlit as st
import pandas as pd
import numpy as np
import re
from datetime import datetime, timedelta
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px

st.set_page_config(page_title="MP Grievance Intelligence", page_icon="🏛️", layout="wide")

st.markdown("""
<style>
.main {background:#f6f8fc}
[data-testid="stMetric"] {background:white;padding:16px;border-radius:12px;border:1px solid #e8edf5}
.block-container {padding-top:1.5rem}
</style>
""", unsafe_allow_html=True)

st.title("🏛️ MP Grievance Intelligence")
st.caption("AI-assisted grievance pattern detection • Root-cause exploration • Preventive action tracking")
st.warning("Prototype demonstration only. Demo records are synthetic and do not represent official CM Helpline 181 data.")

@st.cache_data
def demo_data():
    templates = [
        ("Water supply not coming for several days in our ward", "Public Health Engineering", "Bhopal", "Water Supply"),
        ("नल में कई दिनों से पानी नहीं आ रहा है", "Public Health Engineering", "Bhopal", "Water Supply"),
        ("पानी की सप्लाई बहुत कम समय के लिए आती है", "Public Health Engineering", "Indore", "Water Supply"),
        ("Street light is not working near the main road", "Urban Administration", "Indore", "Street Lighting"),
        ("हमारे इलाके की स्ट्रीट लाइट कई दिनों से बंद है", "Urban Administration", "Bhopal", "Street Lighting"),
        ("Garbage has not been collected from the locality", "Urban Administration", "Jabalpur", "Sanitation"),
        ("नाली जाम है और गंदा पानी सड़क पर बह रहा है", "Urban Administration", "Gwalior", "Drainage"),
        ("Pension payment has not been credited this month", "Social Justice", "Ujjain", "Pension"),
        ("वृद्धावस्था पेंशन खाते में जमा नहीं हुई", "Social Justice", "Bhopal", "Pension"),
        ("Ration shop is not providing full quantity of grains", "Food and Civil Supplies", "Sagar", "Ration"),
        ("राशन दुकान से पूरा अनाज नहीं दिया जा रहा", "Food and Civil Supplies", "Indore", "Ration"),
        ("Road has deep potholes and repairs are pending", "Public Works", "Rewa", "Road Repair"),
        ("सड़क पर बड़े गड्ढे हैं, कई बार शिकायत की है", "Public Works", "Jabalpur", "Road Repair"),
        ("Scholarship amount is pending despite approval", "Higher Education", "Bhopal", "Scholarship"),
        ("विद्यार्थीवृत्ति की राशि अभी तक नहीं मिली", "Higher Education", "Gwalior", "Scholarship"),
    ]
    rng = np.random.default_rng(19)
    rows=[]
    for i in range(240):
        text, dept, district, cat = templates[i % len(templates)]
        # controlled variations to simulate repeat/near-duplicate records
        suffix = ["", " कृपया जल्द समाधान करें", " since last week", " बार-बार शिकायत करने पर भी समाधान नहीं हुआ", " near our area"][int(rng.integers(0,5))]
        date = datetime.today() - timedelta(days=int(rng.integers(0,180)))
        rows.append({
            "complaint_id": f"MP{10001+i}",
            "complaint_text": text + suffix,
            "department": dept,
            "district": district if rng.random() > .12 else str(rng.choice(["Dewas","Satna","Vidisha","Mandla"])),
            "date": date.date().isoformat(),
            "status": str(rng.choice(["Resolved","Pending","In Progress"], p=[.58,.24,.18])),
            "reopened": int(rng.random() < .17),
            "category": cat
        })
    return pd.DataFrame(rows)

def clean_text(x):
    return re.sub(r"\s+", " ", str(x).lower()).strip()

def analyze(df):
    df = df.reset_index(drop=True).copy()
    texts = df["complaint_text"].fillna("").astype(str).tolist()
    if len(texts) < 2:
        df["cluster"] = 0
        return df, None, []
    vec = TfidfVectorizer(max_features=1500, ngram_range=(1,2), min_df=1, stop_words="english")
    X = vec.fit_transform(texts)
    k = min(6, max(2, int(np.sqrt(len(df)/8))))
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    df = df.copy()
    df["cluster"] = km.fit_predict(X)
    terms = np.array(vec.get_feature_names_out())
    summaries=[]
    for c in sorted(df.cluster.unique()):
        idx = np.where(df.cluster.values == c)[0]
        mean_vec = np.asarray(X[idx].mean(axis=0)).ravel()
        top = terms[mean_vec.argsort()[-5:][::-1]].tolist()
        summaries.append({"cluster": int(c), "count": int(len(idx)), "keywords": ", ".join(top),
                          "departments": ", ".join(df.iloc[idx]["department"].value_counts().head(2).index)})
    return df, (vec, X), summaries

with st.sidebar:
    st.header("Data & filters")
    uploaded = st.file_uploader("Upload grievance CSV", type=["csv"])
    st.caption("Required column: complaint_text. Optional: department, district, date, status, reopened, category.")
    if st.button("Restore demo data"):
        st.session_state.pop("uploaded_df", None)
        st.rerun()

if uploaded:
    try:
        raw = pd.read_csv(uploaded)
        if "complaint_text" not in raw.columns:
            st.error("CSV must include a complaint_text column.")
            st.stop()
        for col, default in {"department":"Unassigned","district":"Unknown","date":datetime.today().date().isoformat(),
                             "status":"Unknown","reopened":0,"category":"Unclassified"}.items():
            if col not in raw.columns: raw[col] = default
        raw["reopened"] = pd.to_numeric(raw["reopened"], errors="coerce").fillna(0).astype(int)
        df = raw.copy()
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        st.stop()
else:
    df = demo_data()

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["department"] = df["department"].fillna("Unassigned").astype(str)
df["district"] = df["district"].fillna("Unknown").astype(str)
df["status"] = df["status"].fillna("Unknown").astype(str)
df["complaint_text"] = df["complaint_text"].fillna("").astype(str)

with st.sidebar:
    departments = ["All"] + sorted(df.department.unique().tolist())
    districts = ["All"] + sorted(df.district.unique().tolist())
    dept = st.selectbox("Department", departments)
    dist = st.selectbox("District", districts)
    date_min = df.date.min().date() if df.date.notna().any() else datetime.today().date()
    date_max = df.date.max().date() if df.date.notna().any() else datetime.today().date()
    date_range = st.date_input("Date range", value=(date_min, date_max))

filtered = df.copy()
if dept != "All": filtered = filtered[filtered.department == dept]
if dist != "All": filtered = filtered[filtered.district == dist]
if isinstance(date_range, tuple) and len(date_range)==2:
    filtered = filtered[(filtered.date.dt.date >= date_range[0]) & (filtered.date.dt.date <= date_range[1])]

if filtered.empty:
    st.info("No records match these filters.")
    st.stop()

analyzed, model, summaries = analyze(filtered)
total = len(analyzed)
resolved = analyzed.status.str.lower().eq("resolved").sum()
pending = analyzed.status.str.lower().isin(["pending","in progress"]).sum()
repeat_rate = analyzed.reopened.mean() * 100 if total else 0

c1,c2,c3,c4 = st.columns(4)
c1.metric("Grievances analysed", f"{total:,}")
c2.metric("Resolved", f"{resolved:,}", f"{resolved/total*100:.1f}% of records")
c3.metric("Pending / in progress", f"{pending:,}")
c4.metric("Reopened signal", f"{repeat_rate:.1f}%")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🧩 Root-cause clusters", "🚨 Repeat & emerging issues", "🛠️ Action tracker"])

with tab1:
    left,right = st.columns(2)
    with left:
        status_counts = analyzed.status.value_counts().rename_axis("Status").reset_index(name="Count")
        st.subheader("Grievance status")
        st.plotly_chart(px.pie(status_counts, names="Status", values="Count", hole=.48), use_container_width=True)
    with right:
        dept_counts = analyzed.department.value_counts().head(10).rename_axis("Department").reset_index(name="Count")
        st.subheader("Departments with most grievances")
        st.plotly_chart(px.bar(dept_counts, x="Count", y="Department", orientation="h"), use_container_width=True)
    trend = analyzed.dropna(subset=["date"]).groupby(analyzed.dropna(subset=["date"])["date"].dt.to_period("W").astype(str)).size().reset_index(name="Count")
    trend.columns=["Week","Count"]
    st.subheader("Weekly grievance trend")
    if not trend.empty: st.plotly_chart(px.line(trend, x="Week", y="Count", markers=True), use_container_width=True)
    district_counts = analyzed.district.value_counts().head(12).rename_axis("District").reset_index(name="Count")
    st.subheader("District-wise volume")
    st.plotly_chart(px.bar(district_counts, x="District", y="Count"), use_container_width=True)

with tab2:
    st.subheader("Recurring grievance patterns")
    st.caption("Clusters are generated using TF-IDF text similarity and K-Means. Treat them as review queues, not verified root causes.")
    if summaries:
        st.dataframe(pd.DataFrame(summaries).sort_values("count", ascending=False), use_container_width=True, hide_index=True)
    cluster_choice = st.selectbox("Inspect cluster", sorted(analyzed.cluster.unique()))
    sub = analyzed[analyzed.cluster == cluster_choice]
    st.write(f"**{len(sub)} records** in this pattern")
    st.dataframe(sub[["complaint_text","department","district","date","status","reopened"]].head(30), use_container_width=True, hide_index=True)
    if model:
        vec, X = model
        if len(sub) > 1:
            sim = cosine_similarity(X[sub.index], X[sub.index])
            np.fill_diagonal(sim, 0)
            st.metric("Strongest within-cluster text similarity", f"{sim.max():.2f}")

with tab3:
    st.subheader("Repeat and emerging issue signals")
    repeat = analyzed[analyzed.reopened == 1]
    a,b = st.columns(2)
    a.metric("Records marked reopened", len(repeat))
    b.metric("Districts represented", repeat.district.nunique())
    if not repeat.empty:
        st.write("**Reopened complaints by department**")
        rdept = repeat["department"].value_counts().rename_axis("Department").reset_index(name="Count")
        st.plotly_chart(px.bar(rdept, x="Department", y="Count"), use_container_width=True)
    st.write("**Suggested review priorities**")
    for s in sorted(summaries, key=lambda x:x["count"], reverse=True)[:5]:
        st.markdown(f"- Review **{s['departments']}** for recurring terms: *{s['keywords']}* ({s['count']} records). Validate with field officers before intervention.")
    st.caption("The prototype does not infer fault or recommend punitive action against any person.")

with tab4:
    st.subheader("Preventive intervention tracker")
    st.caption("Record officer-reviewed actions against a pattern. Data remains in this browser session for this prototype.")
    if "actions" not in st.session_state:
        st.session_state.actions = []
    with st.form("action_form"):
        pattern = st.selectbox("Pattern / issue", [s["keywords"] for s in summaries] or ["General review"])
        owner = st.text_input("Responsible department / team")
        action = st.text_area("Preventive action planned")
        due = st.date_input("Target review date", value=datetime.today().date()+timedelta(days=14))
        submitted = st.form_submit_button("Add intervention")
        if submitted and action.strip():
            st.session_state.actions.append({"Pattern":pattern,"Owner":owner or "Unassigned","Action":action,"Due":str(due),"Status":"Planned"})
            st.success("Intervention added to this session.")
    if st.session_state.actions:
        adf = pd.DataFrame(st.session_state.actions)
        st.dataframe(adf, use_container_width=True, hide_index=True)
        st.download_button("Download action tracker CSV", adf.to_csv(index=False).encode(), "intervention_tracker.csv", "text/csv")
    else:
        st.info("No interventions recorded yet.")

st.divider()
st.caption("Governance: use de-identified data; aggregate locations; redact personal details; require human review; maintain audit logs; never automate adverse action.")
