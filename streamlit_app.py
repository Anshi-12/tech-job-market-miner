import os
import streamlit as st
import pandas as pd
import plotly.express as px
import networkx as nx
import plotly.graph_objects as go

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"

st.set_page_config(
    page_title="Tech Job Market Miner",
    page_icon="📊",
    layout="wide"
)

@st.cache_data
def load_data():
    jobs = pd.read_parquet(DATA / "postings_clean.parquet")
    skills = pd.read_parquet(DATA / "skills_long.parquet")
    return jobs, skills

jobs, skills = load_data()

def show_figure(name):
    path = FIG / name
    if path.exists():
        st.image(str(path), use_container_width=True)

def show_table(name):
    path = DATA / name
    if path.exists():
        st.dataframe(
            pd.read_csv(path),
            use_container_width=True,
            hide_index=True
        )

@st.cache_resource
def load_agent():
    from part2_patterns import rag_career_agent
    rag_career_agent.initialize_agent()
    return rag_career_agent

st.sidebar.title("Tech Job Market Miner")

page = st.sidebar.radio(
    "Navigation",
    [
        "Market Overview",
        "Skill Analysis",
        "Association Rules",
        "Skill Network",
        "Job Role Clusters",
        "Trends & Geography",
        "Model Evaluation",
        "AI Career Agent",
        "Career Chat",
        "Part 3 Model Integration"
    ]
)

st.sidebar.divider()
st.sidebar.caption("CMPE 255 — Data Mining")
st.sidebar.caption("Historical dataset: April 2024")

st.title(page)

st.caption(
    "Analysis of historical job postings from April 2024. "
    "Not a live job vacancy platform."
)

if page == "Market Overview":

    a, b, c, d = st.columns(4)

    a.metric("Job Postings", f"{len(jobs):,}")
    b.metric("Skill Records", f"{len(skills):,}")
    c.metric("Technical Skills", skills["skill"].nunique())
    d.metric("Salary Records",
             f"{jobs['salary_yearly_usd'].count():,}")

    st.subheader("Most In-Demand Technical Skills")

    counts = (
        skills["skill"].value_counts()
        .head(20).reset_index()
    )
    counts.columns = ["Skill", "Postings"]

    st.plotly_chart(
        px.bar(
            counts,
            x="Postings",
            y="Skill",
            orientation="h",
            color="Postings"
        ).update_layout(
            yaxis={"autorange": "reversed"}
        ),
        use_container_width=True
    )

    st.subheader("Geographical Job Distribution")
    show_figure("state_job_distribution.png")

elif page == "Skill Analysis":

    st.subheader("Technical Skill Demand")

    show_figure("top_20_technical_skills.png")
    show_figure("top_skill_categories.png")

    st.subheader("Dimensionality Reduction")

    a, b = st.columns(2)

    with a:
        show_figure("umap_job_roles.png")

    with b:
        show_figure("t-sne_job_roles.png")

elif page == "Association Rules":

    st.subheader("Frequently Co-occurring Skills")
    show_figure("top_skill_combinations.png")

    st.subheader("Association Rule Analysis")
    show_figure("technical_association_rules.png")

    st.subheader("Algorithm Runtime Comparison")
    show_figure("algorithm_runtime.png")

elif page == "Skill Network":

    st.subheader("Technical Skill Communities")

    graph_files = [
        p for p in DATA.glob("*.gexf")
        if "raw" not in p.name
    ]

    if len(graph_files) == 1:

        G = nx.read_gexf(graph_files[0])
        G.remove_nodes_from(list(nx.isolates(G)))
        pos = nx.spring_layout(G, seed=42)

        edge_x, edge_y = [], []

        for u, v in G.edges():
            edge_x.extend([pos[u][0], pos[v][0], None])
            edge_y.extend([pos[u][1], pos[v][1], None])

        edges = go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=0.5, color="#aaaaaa"),
            hoverinfo="skip"
        )

        nodes = list(G.nodes())

        points = go.Scatter(
            x=[pos[n][0] for n in nodes],
            y=[pos[n][1] for n in nodes],
            text=nodes,
            mode="markers+text",
            textposition="top center",
            marker=dict(
                size=[8 + G.degree(n) for n in nodes],
                color=[G.degree(n) for n in nodes],
                colorscale="Viridis",
                showscale=True
            )
        )

        fig = go.Figure(data=[edges, points])

        fig.update_layout(
            height=750,
            showlegend=False,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False)
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("Displaying the saved skill network.")
        show_figure("skill_graph.png")

    st.subheader("Skill Communities versus Job Roles")
    show_figure("community_role_comparison.png")
    show_table("community_role_comparison.csv")

elif page == "Job Role Clusters":

    st.subheader("Eight Discovered Job Role Groups")
    show_figure("job_role_clusters.png")
    show_figure("cluster_distribution.png")
    show_figure("cluster_salary_comparison.png")

    st.subheader("Cluster Selection")
    show_figure("clustering_elbow.png")
    show_figure("clustering_silhouette.png")

    st.info(
        "Eight clusters were selected for interpretability. "
        "Low silhouette scores indicate overlapping job roles."
    )


    st.subheader("HDBSCAN Parameter Tuning")
    show_table("hdbscan_tuning.csv")
    show_figure("hdbscan_tuning.png")

elif page == "Trends & Geography":

    st.subheader("Daily Job Posting Trends")
    show_figure("daily_job_volume.png")
    show_figure("daily_skill_trends.png")

    st.subheader("State-Level Analysis")

    show_figure("state_job_distribution.png")
    show_figure("state_salary_comparison.png")
    show_figure("state_skill_heatmap.png")
    show_table("state_summary.csv")

    st.info(
        "The dataset covers a short period in April 2024. "
        "Salary availability varies across states."
    )


    st.subheader("Top 20 Weekly Skill Counts")
    show_figure("weekly_top20_skill_counts.png")
    show_table("weekly_top20_skill_counts.csv")
    show_table("weekly_top20_coverage.csv")
    st.subheader("Exponential Smoothing versus Naive Baseline")
    st.caption("Only three observed weeks; boundary weeks are incomplete. Results are experimental.")
    show_table("weekly_top20_forecast_evaluation.csv")
    show_figure("top20_smoothing_evaluation.png")
    show_table("top20_daily_smoothing_evaluation.csv")

    st.subheader("Weekly Skill Demand")
    show_table("weekly_skill_trends.csv")
    show_figure("weekly_skill_trends.png")

    st.subheader("Seven-Day Skill Demand Forecast")
    st.caption("Experimental forecast based on April 2024 data.")
    show_figure("skill_demand_forecast.png")
    show_table("skill_demand_forecast.csv")
    show_table("forecast_evaluation.csv")

    st.subheader("Interactive State Salary Map")

    salary_map = pd.read_csv(DATA / "state_summary.csv")
    salary_map = salary_map[salary_map["salary_count"] >= 30]

    map_fig = px.choropleth(
        salary_map,
        locations="state",
        locationmode="USA-states",
        color="median_salary",
        scope="usa",
        hover_data=["job_count", "salary_count", "salary_coverage"],
        color_continuous_scale="Viridis"
    )

    st.plotly_chart(map_fig, use_container_width=True)
    show_figure("state_salary_top15.png")

    st.subheader("Remote, Hybrid and On-site Analysis")
    st.caption("Work arrangements inferred using text-based heuristics.")
    show_table("work_arrangement_summary.csv")
    show_figure("work_arrangement_analysis.png")

elif page == "Model Evaluation":

    st.subheader("Teacher–Student Distillation")
    show_table("distillation_results.csv")
    show_table("distillation_cost_comparison.csv")
    show_figure("distillation_performance.png")
    show_figure("distillation_speed.png")
    show_figure("student_threshold_optimization.png")

    st.subheader("RAG Evaluation")
    show_table("rag_evaluation_v2.csv")

    st.caption(
        "Citation validity checks source IDs, "
        "not the correctness of every generated claim."
    )


    st.subheader("Final Ten-Question RAG Evaluation")

    evaluation_path = DATA / "rag_evaluation_faiss_rechecked.csv"
    if not evaluation_path.exists():
        st.caption("Historical NumPy retrieval evaluation; FAISS evaluation not yet run.")
        evaluation_path = DATA / "rag_evaluation_10_questions.csv"

    if evaluation_path.exists():
        evaluation = pd.read_csv(evaluation_path)

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Questions Passed",
            f"{evaluation['Passed'].sum()}/{len(evaluation)}"
        )

        c2.metric(
            "Citation Validity",
            f"{evaluation['Citation Accuracy (%)'].mean():.1f}%"
        )

        c3.metric(
            "Average Response Time",
            f"{evaluation['Response Time (s)'].mean():.2f} s"
        )

        st.dataframe(evaluation, use_container_width=True)
        st.caption("Citation validity measures retrieved job ID matching, not complete factual accuracy.")

elif page == "AI Career Agent":

    st.subheader("Personalized Career Recommendations")

    st.write(
        "Search historical job postings, discover skill gaps "
        "and generate a personalized learning roadmap."
    )

    query = st.text_input(
        "Target Career",
        value="Machine Learning Engineer"
    )

    existing = st.text_input(
        "Your Existing Skills (comma-separated)",
        value="Python, SQL, Git"
    )

    states = sorted(
        jobs["state"].dropna().astype(str).unique()
    )

    location = st.selectbox(
        "Preferred State",
        ["All Locations"] + states
    )

    top_k = st.slider(
        "Number of Relevant Postings",
        5, 30, 20
    )

    use_ai = st.checkbox(
        "Generate Gemini AI Career Roadmap",
        value=False
    )

    if st.button("Analyze Career", type="primary"):

        if not query.strip():
            st.warning("Please enter a target career.")

        else:

            user_skills = [
                s.strip() for s in existing.split(",")
                if s.strip()
            ]

            state = (
                None if location == "All Locations"
                else location
            )

            try:

                with st.spinner("Analyzing job postings..."):

                    agent = load_agent()

                    if use_ai and agent.client is not None:

                        advice, results, gaps = (
                            agent.generate_career_advice(
                                query, user_skills,
                                top_k=top_k, state=state
                            )
                        )

                    else:

                        results, gaps, elapsed = (
                            agent.analyze_skill_gap(
                                query, user_skills,
                                top_k=top_k, state=state
                            )
                        )

                        advice = None

                        if use_ai:
                            st.warning(
                                "Gemini API key is not configured."
                            )

                st.subheader("Relevant Historical Job Postings")

                if results.empty:
                    st.warning("No matching postings found.")
                else:

                    st.dataframe(
                        results[[
                            "job_id",
                            "title_clean",
                            "company_name",
                            "state",
                            "salary_yearly_usd",
                            "similarity"
                        ]],
                        use_container_width=True
                    )

                    st.subheader("Recommended Skills to Learn")

                    missing = gaps[
                        gaps["Status"] == "Recommended to Learn"
                    ]

                    st.dataframe(
                        missing,
                        use_container_width=True
                    )

                    if not missing.empty:

                        st.plotly_chart(
                            px.bar(
                                missing.head(15),
                                x="Demand (%)",
                                y="Skill",
                                orientation="h"
                            ).update_layout(
                                yaxis={"autorange": "reversed"}
                            ),
                            use_container_width=True
                        )

                    if advice:

                        verification = agent.verify_citations(
                            advice, results
                        )

                        st.subheader("AI Learning Roadmap")

                        if (
                            verification["job_citations"] == 0
                            or verification["invalid_citations"] > 0
                        ):
                            st.warning(
                                "Citation verification failed. "
                                "Treat the advice as unverified."
                            )
                        else:
                            st.success(
                                "All detected citation IDs verified."
                            )

                        st.markdown(advice)

                        st.metric(
                            "Citation Validity",
                            f"{verification['citation_accuracy']:.0%}"
                        )

            except Exception as e:
                st.error(f"Analysis failed: {type(e).__name__}")



elif page == "Career Chat":

    st.header("Career Analyst Chat")

    st.caption(
        "Conversational AI powered by FAISS and Gemini. "
        "Historical April 2024 job data."
    )

    existing = st.text_input(
        "Your current skills",
        "Python, SQL, Git",
        key="chat_skills"
    )

    if "career_messages" not in st.session_state:
        st.session_state.career_messages = []

    if st.button("Clear conversation"):
        st.session_state.career_messages = []
        st.session_state.pop("career_topic", None)
        st.rerun()

    messages = st.session_state.career_messages

    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask me about your career")

    if question:

        history = messages[-6:].copy()

        messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        normalized = question.lower().strip(" !?.")

        greetings = {
            "hi", "hello", "hey",
            "good morning", "good evening"
        }

        followups = {
            "tell me more", "more", "continue",
            "elaborate", "explain more",
            "why", "how", "what else"
        }

        with st.chat_message("assistant"):

            if normalized in greetings:

                answer = (
                    "Hi! How can I help with your career today? "
                    "You can ask me about skills, job roles, "
                    "salary patterns or learning roadmaps."
                )

            elif (
                normalized in followups
                and "career_topic" not in st.session_state
            ):

                answer = (
                    "Of course! Which career or skill "
                    "would you like to explore?"
                )

            else:

                if normalized not in followups:
                    st.session_state.career_topic = question

                topic = st.session_state.career_topic

                try:
                    agent = load_agent()

                    if agent.client is None:

                        answer = "Please configure GEMINI_API_KEY."

                    else:

                        with st.spinner("Analyzing your question..."):

                            answer = agent.conversational_reply(
                                topic,
                                question,
                                [x.strip() for x in existing.split(",")
                                 if x.strip()],
                                history
                            )

                except Exception as exc:

                    answer = f"Chat error: {type(exc).__name__}"

            st.markdown(answer)

            messages.append({
                "role": "assistant",
                "content": answer
            })


elif page == "Part 3 Model Integration":
    st.header("Predictive Models — Team Integration")
    st.subheader("Salary Estimator")
    st.info("Requires Part 3's salary predictor and prediction interval interface.")
    st.subheader("Fake-Posting Checker")
    st.info("Requires Part 3's calibrated fraud model and SHAP explanation interface.")
    st.caption("These are explicit integration placeholders, not model predictions.")
