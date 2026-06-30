import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from hr_analytics.cv_extractor import load_all_cvs
from hr_analytics.parser import parse_cv
from hr_analytics.ranker import rank_candidates
from hr_analytics.database import init_db, save_run, get_all_runs, get_run_results, compare_runs
from hr_analytics.rag import index_candidates, search_candidates, get_indexed_count

init_db()

# ─── Page Config ───────────────────────────────────────────
st.set_page_config(
    page_title="HR Analytics — Candidate Ranking",
    page_icon="🎯",
    layout="wide",
)

# ─── Styling ───────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #1e1e2e;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .rank-badge {
        background: #7c3aed;
        color: white;
        border-radius: 50%;
        width: 32px;
        height: 32px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ─── Header ────────────────────────────────────────────────
st.title("🎯 HR Analytics — Candidate Ranking")
st.markdown("Upload CVs, define the job, and let AI rank your candidates.")
st.divider()

# ─── Sidebar ───────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Job Configuration")

    job_title = st.text_input("Job Title", value="AI Engineer")

    job_description = st.text_area(
        "Job Description",
        height=150,
        value="""Looking for an AI Engineer with experience in
machine learning, NLP, Python, and data analytics.
Knowledge of networking and cloud is a plus."""
    )

    required_skills_input = st.text_input(
        "Required Skills (comma-separated)",
        value="python, machine learning, nlp, data analytics"
    )

    min_exp = st.slider("Minimum Experience (years)", 0, 10, 0)

    cv_folder = st.text_input("CVs Folder Path", value="data/raw")

    run_btn = st.button("🚀 Run Ranking", type="primary", use_container_width=True)

    st.divider()

    # ─── RAG Section in Sidebar ────────────────────────────
    st.subheader("🔍 RAG Search")

    index_btn = st.button("📥 Index CVs in Weaviate", use_container_width=True)

    search_query = st.text_input(
        "Search Query",
        placeholder="عطيني مرشح عنده Python وخبرة networking"
    )
    search_btn = st.button("🔍 Search", use_container_width=True)

    try:
        indexed_count = get_indexed_count()
        st.caption(f"📊 {indexed_count} candidates indexed")
    except Exception:
        st.caption("📊 Weaviate not connected")

# ─── Session State للـ parsed candidates ───────────────────
if "parsed" not in st.session_state:
    st.session_state.parsed = []

# ─── Main Logic ────────────────────────────────────────────
if run_btn:
    folder = Path(cv_folder)
    if not folder.exists():
        st.error(f"❌ Folder not found: {cv_folder}")
        st.stop()

    required_skills = [s.strip() for s in required_skills_input.split(",") if s.strip()]

    with st.spinner("Loading and analyzing CVs..."):
        raw_cvs = load_all_cvs(cv_folder)
        if not raw_cvs:
            st.error("❌ No CVs found in the folder.")
            st.stop()

        parsed = [parse_cv(cv) for cv in raw_cvs]
        ranked = rank_candidates(parsed, job_description, required_skills, min_exp)
        df = pd.DataFrame(ranked)

        # احفظ parsed في session state عشان نستخدمه في الـ indexing
        st.session_state.parsed = parsed

    st.success(f"✅ Analyzed {len(df)} candidates for: **{job_title}**")

    # ─── Save to DB ────────────────────────────────────────
    run_id = save_run(
        job_title=job_title,
        job_description=job_description,
        required_skills=required_skills,
        min_experience=min_exp,
        ranked_candidates=ranked,
    )
    st.toast(f"💾 Saved as Run #{run_id}", icon="✅")

    st.divider()

    # ─── KPI Cards ─────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("👥 Total Candidates", len(df))
    with col2:
        top_score = df["total_score"].max()
        st.metric("🏆 Top Score", f"{top_score:.1f} / 100")
    with col3:
        avg_skills = df["skills_count"].mean()
        st.metric("🛠️ Avg Skills", f"{avg_skills:.0f}")
    with col4:
        avg_exp = df["experience_years"].dropna().mean()
        st.metric("📅 Avg Experience", f"{avg_exp:.1f} yrs" if not pd.isna(avg_exp) else "N/A")

    st.divider()

    # ─── Top Candidates Table ──────────────────────────────
    st.subheader("🏅 Candidate Rankings")

    display_cols = [
        "rank", "file_name", "language", "skills_count",
        "experience_years", "education_level", "total_score", "email"
    ]
    display_df = df[display_cols].copy()
    display_df.columns = [
        "Rank", "CV File", "Language", "Skills",
        "Experience (yrs)", "Education", "Score", "Email"
    ]

    def color_score(val):
        if val >= 70:
            return "background-color: #14532d; color: white"
        elif val >= 50:
            return "background-color: #713f12; color: white"
        else:
            return "background-color: #7f1d1d; color: white"

    styled_df = display_df.style.map(color_score, subset=["Score"])
    st.dataframe(styled_df, use_container_width=True, hide_index=True)

    st.divider()

    # ─── Charts Row ────────────────────────────────────────
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("📊 Score Breakdown")
        score_df = df[["file_name", "skill_score", "experience_score",
                        "education_score", "required_skills_score"]].copy()
        score_df.columns = ["Candidate", "Skills", "Experience", "Education", "Required Skills"]
        score_df["Candidate"] = score_df["Candidate"].str.replace(".docx", "").str.replace(".pdf", "")

        fig_bar = px.bar(
            score_df.melt(id_vars="Candidate", var_name="Category", value_name="Score"),
            x="Candidate", y="Score", color="Category",
            barmode="stack",
            color_discrete_sequence=["#7c3aed", "#2563eb", "#059669", "#d97706"],
        )
        fig_bar.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="white",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_right:
        st.subheader("🎓 Education Distribution")
        edu_counts = df["education_level"].value_counts().reset_index()
        edu_counts.columns = ["Education", "Count"]

        fig_pie = px.pie(
            edu_counts, values="Count", names="Education",
            color_discrete_sequence=["#7c3aed", "#2563eb", "#059669", "#d97706"],
            hole=0.4,
        )
        fig_pie.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="white",
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    st.divider()

    # ─── Candidate Detail Cards ────────────────────────────
    st.subheader("🔍 Candidate Details")

    CATEGORY_EMOJI = {
        "programming":     "💻",
        "ai_ml":           "🤖",
        "frameworks":      "🔧",
        "data":            "📊",
        "networking":      "🌐",
        "cloud_devops":    "☁️",
        "hr_business":     "👥",
        "soft_skills":     "🤝",
        "engineering":     "⚡",
        "detected_entity": "🔍",
    }

    for _, row in df.iterrows():
        with st.expander(f"#{int(row['rank'])} — {row['file_name']} | Score: {row['total_score']:.1f}"):
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Score", f"{row['total_score']:.1f}")
            c2.metric("Skills Found", row['skills_count'])
            c3.metric("Experience", f"{row['experience_years']} yrs" if pd.notna(row.get('experience_years')) else "N/A")

            import ast

            skills_cat = row.get("skills_categorized", {})
            if isinstance(skills_cat, str):
                try:
                    skills_cat = ast.literal_eval(skills_cat)
                except Exception:
                    skills_cat = {}

            if skills_cat:
                st.markdown("**📂 Skills by Category:**")
                for category, skills_list in skills_cat.items():
                    if skills_list:
                        emoji = CATEGORY_EMOJI.get(category, "📌")
                        label = category.replace("_", " ").title()
                        tags  = ", ".join(f"`{s}`" for s in skills_list)
                        st.markdown(f"**{emoji} {label}:** {tags}")
            else:
                st.markdown("**🛠️ Skills Detected:**")
                skills = row.get("skills", [])
                if isinstance(skills, str):
                    try:
                        skills = ast.literal_eval(skills)
                    except Exception:
                        skills = []
                cols = st.columns(5)
                for i, skill in enumerate(skills):
                    cols[i % 5].markdown(f"`{skill}`")

            if row.get("email"):
                st.markdown(f"**📧 Email:** {row['email']}")

    st.divider()

    # ─── Export ────────────────────────────────────────────
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Results CSV",
        data=csv,
        file_name=f"ranking_{job_title.replace(' ', '_')}.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.divider()

    # ─── Previous Runs ─────────────────────────────────────
    st.subheader("📜 Previous Runs")
    all_runs = get_all_runs()
    if all_runs:
        runs_df = pd.DataFrame(all_runs)
        st.dataframe(runs_df, use_container_width=True, hide_index=True)

        if len(all_runs) >= 2:
            st.subheader("⚖️ Compare Runs")
            run_options = {
                f"Run #{r['id']} — {r['job_title']} ({r['created_at']})": r["id"]
                for r in all_runs
            }
            selected = st.multiselect("Select runs to compare", list(run_options.keys()))

            if len(selected) >= 2:
                selected_ids = [run_options[s] for s in selected]
                comparison = compare_runs(selected_ids)

                comp_data = []
                for rid, data in comparison.items():
                    comp_data.append({
                        "Run":           f"#{rid}",
                        "Job":           data["job_title"],
                        "Date":          data["created_at"],
                        "Top Candidate": data["top_candidate"],
                        "Top Score":     data["top_score"],
                        "Avg Score":     round(data["avg_score"], 1),
                    })
                st.dataframe(pd.DataFrame(comp_data), use_container_width=True, hide_index=True)

# ─── RAG Index ─────────────────────────────────────────────
if index_btn:
    if not st.session_state.parsed:
        st.warning("⚠️ Run Ranking first to load CVs, then index.")
    else:
        with st.spinner("Indexing CVs in Weaviate..."):
            try:
                from hr_analytics.rag import reset_schema
                reset_schema()
                count = index_candidates(st.session_state.parsed)
                st.success(f"✅ Indexed {count} candidates in Weaviate!")
            except Exception as e:
                st.error(f"❌ Weaviate error: {e}\nMake sure Docker is running: `docker-compose up -d`")

# ─── RAG Search ────────────────────────────────────────────
if search_btn and search_query:
    st.divider()
    st.subheader(f"🔍 Search Results: '{search_query}'")

    try:
        results = search_candidates(search_query, top_k=5)

        if not results:
            st.warning("No results found. Make sure CVs are indexed first.")
        else:
            for i, r in enumerate(results):
                with st.expander(
                    f"#{i+1} — {r['file_name']} | "
                    f"Similarity: {r['similarity']}% | "
                    f"Score: {r['total_score']}"
                ):
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Similarity", f"{r['similarity']}%")
                    col2.metric("Experience", f"{r['experience_years']} yrs" if r.get('experience_years') else "N/A")
                    col3.metric("Education", r.get('education_level', 'N/A'))

                    if r.get("skills"):
                        st.markdown("**🛠️ Skills:**")
                        cols = st.columns(4)
                        for j, skill in enumerate(r["skills"][:20]):
                            cols[j % 4].markdown(f"`{skill}`")

                    if r.get("email"):
                        st.markdown(f"**📧** {r['email']}")
    except Exception as e:
        st.error(f"❌ Search error: {e}\nMake sure Weaviate is running: `docker-compose up -d`")

if not run_btn and not index_btn and not search_btn:
    st.info("👈 Configure the job in the sidebar and click **Run Ranking** to start.")
    st.image("https://img.icons8.com/clouds/200/resume.png", width=150)