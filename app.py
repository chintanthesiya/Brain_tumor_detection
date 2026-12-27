from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from course_recommender import load_courses, recommend_courses


PROFILE_FILE = Path(__file__).resolve().with_name("student_profiles.csv")
PROFILE_COLUMNS = [
    "email",
    "full_name",
    "current_course",
    "interests",
    "skills",
    "learning_goal",
    "updated_at",
]


st.set_page_config(
    page_title="Coursewise | Learning dashboard",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        color-scheme: light;
        --ink: #17324d;
        --muted: #647b91;
        --navy: #0b2e4f;
        --teal: #0d96aa;
        --line: #d8e5ef;
    }
    [data-testid="stAppViewContainer"] {
        background: #f2f7fb;
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: rgba(242, 247, 251, .92); }
    .main .block-container {
        max-width: 1440px;
        padding: 2rem 2.5rem 3rem;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b2e4f 0%, #105472 100%);
    }
    [data-testid="stSidebar"] * { color: #f5fbff; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        border-radius: 8px;
        padding: .35rem .5rem;
    }
    .eyebrow {
        color: #a6dce7;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .18em;
        text-transform: uppercase;
        margin-bottom: .55rem;
    }
    .hero {
        background: linear-gradient(115deg, #0b2e4f, #087f9a);
        border-radius: 18px;
        color: white;
        padding: 1.7rem 2rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 12px 28px rgba(11, 46, 79, .12);
    }
    .hero h1 { color: white; margin: 0; font-size: 2rem; }
    .hero p { color: #d6eaf2; margin: .45rem 0 0; }
    [data-testid="stMetric"] {
        background: #fff;
        border: 1px solid var(--line);
        border-radius: 13px;
        padding: 1rem 1.1rem;
        box-shadow: 0 5px 16px rgba(26, 68, 97, .04);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: #126284; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: white;
        border-color: var(--line);
        border-radius: 13px;
    }
    [data-testid="stForm"] {
        background: white;
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 1.2rem 1.35rem;
    }
    .section-heading {
        border-left: 4px solid #12a6b5;
        padding-left: .75rem;
        margin: 1.5rem 0 .9rem;
    }
    .section-heading h2 { font-size: 1.2rem; margin: 0; color: #173d59; }
    .section-heading p { color: var(--muted); margin: .25rem 0 0; }
    .stButton button, [data-testid="stFormSubmitButton"] button {
        background: #087f9a;
        color: white;
        border: 0;
        border-radius: 8px;
        font-weight: 650;
    }
    .stButton button:hover, [data-testid="stFormSubmitButton"] button:hover {
        background: #08647c;
        color: white;
    }
    a { color: #087f9a !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_catalogue() -> pd.DataFrame:
    return load_courses()


def show_hero(title: str, subtitle: str, section: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="eyebrow">COURSEWISE / {section}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="section-heading"><h2>{title}</h2><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def load_profiles() -> pd.DataFrame:
    if not PROFILE_FILE.exists():
        return pd.DataFrame(columns=PROFILE_COLUMNS)
    profiles = pd.read_csv(PROFILE_FILE, dtype=str).fillna("")
    missing_columns = set(PROFILE_COLUMNS) - set(profiles.columns)
    if missing_columns:
        raise ValueError(
            "Student profile data is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    return profiles[PROFILE_COLUMNS]


def find_profile(profiles: pd.DataFrame, email: str) -> dict[str, str] | None:
    normalized_email = email.strip().casefold()
    if not normalized_email:
        return None
    matches = profiles[profiles["email"].str.casefold() == normalized_email]
    if matches.empty:
        return None
    return matches.iloc[0].to_dict()


def save_profile(profile: dict[str, str]) -> pd.DataFrame:
    profiles = load_profiles()
    email = profile["email"].strip().casefold()
    profile["email"] = email
    profile["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    matches = profiles["email"].str.casefold() == email
    if matches.any():
        for column in PROFILE_COLUMNS:
            profiles.loc[matches, column] = profile[column]
    else:
        profiles = pd.concat(
            [profiles, pd.DataFrame([profile], columns=PROFILE_COLUMNS)],
            ignore_index=True,
        )
    profiles.to_csv(PROFILE_FILE, index=False)
    return profiles


def skill_text(skills: str) -> str:
    return " ".join(skill.strip() for skill in skills.split(",") if skill.strip())


def render_recommendations(results: pd.DataFrame) -> None:
    section_heading(
        "Recommended for you",
        "Ranked by textual relevance to your interests, skills, and goal.",
    )
    for _, course in results.iterrows():
        with st.container(border=True):
            title_column, rating_column, match_column = st.columns([5, 1.3, 1.5])
            with title_column:
                st.markdown(f"### {course['Course Name']}")
                st.write(f"**Provider:** {course['University'] or 'Not specified'}")
                st.write(f"**Level:** {course['Difficulty Level']}")
            with rating_column:
                st.metric("Rating", f"{course['Course Rating']:.1f} / 5")
            with match_column:
                st.metric("Text match", f"{course['Match']:.0%}")
            st.progress(float(course["Match"]))
            if course["Course URL"]:
                st.link_button("View course", course["Course URL"])
    st.caption("Text match is a relevance score, not a probability of success or course quality.")


courses = get_catalogue()
try:
    profiles = load_profiles()
except (OSError, pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
    st.error(f"Unable to read saved student profiles: {error}")
    st.stop()

with st.sidebar:
    st.markdown("# 📘 Coursewise")
    st.caption("STUDENT LEARNING DASHBOARD")
    st.divider()
    st.markdown("**WORKSPACE**")
    page = st.radio(
        "Workspace",
        ["Data Overview", "Course Recommendations", "Student Profile"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**CATALOGUE**")
    st.caption(f"{len(courses):,} courses · {courses['University'].nunique():,} providers")
    st.caption("Coursera course catalogue")


if page == "Data Overview":
    show_hero(
        "Student learning dashboard",
        "Explore the course catalogue, compare learning levels, and discover your next course.",
        "01 · OVERVIEW",
    )

    first, second, third, fourth = st.columns(4)
    first.metric("Courses", f"{len(courses):,}")
    second.metric("Universities & providers", f"{courses['University'].nunique():,}")
    third.metric("Average course rating", f"{courses['Course Rating'].mean():.2f} / 5")
    fourth.metric("Learning levels", f"{courses['Difficulty Level'].nunique():,}")

    section_heading("Catalogue analytics", "A snapshot of courses available in the Coursera dataset.")
    left, right = st.columns(2)

    level_order = ["Beginner", "Intermediate", "Advanced", "Conversant", "Unknown"]
    level_counts = (
        courses["Difficulty Level"]
        .value_counts()
        .reindex(level_order, fill_value=0)
        .rename("Courses")
        .to_frame()
    )
    with left:
        with st.container(border=True):
            st.markdown("#### Courses by difficulty")
            st.bar_chart(level_counts, color="#0d96aa", height=300)

    rating_bins = pd.cut(
        courses["Course Rating"],
        bins=[0, 3, 3.5, 4, 4.5, 5.01],
        labels=["Up to 3.0", "3.0–3.5", "3.5–4.0", "4.0–4.5", "4.5–5.0"],
    )
    rating_counts = (
        rating_bins.value_counts(sort=False)
        .rename("Courses")
        .to_frame()
    )
    with right:
        with st.container(border=True):
            st.markdown("#### Course rating distribution")
            st.bar_chart(rating_counts, color="#6d74d8", height=300)

    providers = (
        courses["University"].replace("", "Not specified").value_counts().head(10)
        .rename("Courses")
        .to_frame()
    )
    section_heading("Course catalogue", "Filter and browse a sample of the available courses.")
    selected_level = st.selectbox(
        "Filter by difficulty",
        ["All levels"] + sorted(courses["Difficulty Level"].unique().tolist()),
    )
    filtered_courses = courses
    if selected_level != "All levels":
        filtered_courses = courses[courses["Difficulty Level"] == selected_level]
    left, right = st.columns([1.15, 1])
    with left:
        st.dataframe(
            filtered_courses[
                ["Course Name", "University", "Difficulty Level", "Course Rating", "Course URL"]
            ].head(25),
            column_config={
                "Course URL": st.column_config.LinkColumn("Course link", display_text="Open course")
            },
            hide_index=True,
        )
    with right:
        with st.container(border=True):
            st.markdown("#### Providers with most courses")
            st.bar_chart(providers, color="#17a982", height=390)


elif page == "Course Recommendations":
    show_hero(
        "Find your next course",
        "Share your interests and goals to get personalized suggestions from the Coursera catalogue.",
        "02 · RECOMMENDATIONS",
    )
    st.markdown(
        "### Tell us what you want to learn\n"
        "The recommendation model compares your interests with course titles, skills, and descriptions."
    )

    profile_email = st.text_input(
        "Load interests from a saved profile (email)",
        key="recommendation_profile_email",
        placeholder="Enter the email used when saving your profile",
    )
    if st.button("Use saved profile"):
        st.session_state.pop("recommendation_error", None)
        st.session_state.pop("recommendations", None)
        profile = find_profile(profiles, profile_email)
        if profile is None:
            st.error("No saved profile was found for that email.")
        else:
            st.session_state["recommendation_interest"] = profile["interests"]
            st.session_state["recommendation_skill"] = skill_text(profile["skills"])
            st.session_state["recommendation_goal"] = profile["learning_goal"]
            st.session_state.pop("recommendation_error", None)
            st.session_state.pop("recommendations", None)
            st.success(f"Loaded profile for {profile['full_name']}. Review or edit the inputs below.")

    with st.form("course_preferences"):
        course_interest = st.text_input(
            "Course or topic of interest",
            placeholder="For example: data science",
            key="recommendation_interest",
        )
        skill = st.text_input(
            "Your skill or a skill you want to learn",
            placeholder="For example: python programming",
            key="recommendation_skill",
        )
        goal = st.text_input(
            "Your learning or career goal",
            placeholder="For example: become a data analyst",
            key="recommendation_goal",
        )
        submitted = st.form_submit_button("Recommend courses", type="primary")

    if submitted:
        results, error_message = recommend_courses(course_interest, skill, goal)
        st.session_state["recommendation_error"] = error_message
        st.session_state["recommendations"] = results

    error_message = st.session_state.get("recommendation_error")
    results = st.session_state.get("recommendations")
    if error_message:
        st.error(error_message)
    elif results is not None:
        render_recommendations(results)
    else:
        section_heading("How to get a useful match", "A few specific words help the model find relevant courses.")
        st.info(
            "Try a topic, a skill, and a concrete learning goal. "
            "Example: data science · Python programming · become a data analyst."
        )


else:
    show_hero(
        "Your student profile",
        "Save your learning interests and skills to get personalized course suggestions.",
        "03 · PROFILE",
    )
    st.info(
        "This demo stores profile details locally in `student_profiles.csv`. "
        "It has no sign-in or password protection; use test data for public demos."
    )

    def clear_profile_fields() -> None:
        for field in ("profile_name", "profile_course", "profile_interests", "profile_skills", "profile_goal"):
            st.session_state[field] = ""
        st.session_state["active_profile_email"] = ""
        st.session_state.pop("profile_recommendation_error", None)
        st.session_state.pop("profile_recommendations", None)

    profile_email = st.text_input(
        "Student email (profile lookup)",
        key="profile_email",
        on_change=clear_profile_fields,
        placeholder="Enter the email you want to use for this profile",
    )
    load_column, _ = st.columns([1, 3])
    with load_column:
        load_clicked = st.button("Load saved profile")
    if load_clicked:
        profile = find_profile(profiles, profile_email)
        if profile is None:
            st.session_state["active_profile_email"] = ""
            st.session_state.pop("profile_recommendation_error", None)
            st.session_state.pop("profile_recommendations", None)
            st.warning("No profile was found. Add your details below to create one.")
        else:
            st.session_state["profile_name"] = profile["full_name"]
            st.session_state["profile_course"] = profile["current_course"]
            st.session_state["profile_interests"] = profile["interests"]
            st.session_state["profile_skills"] = profile["skills"]
            st.session_state["profile_goal"] = profile["learning_goal"]
            st.session_state["active_profile_email"] = profile["email"]
            st.session_state.pop("profile_recommendation_error", None)
            st.session_state.pop("profile_recommendations", None)
            st.success(f"Profile loaded for {profile['full_name']}.")

    for field in ("profile_name", "profile_course", "profile_interests", "profile_skills", "profile_goal"):
        st.session_state.setdefault(field, "")
    with st.form("student_profile"):
        full_name = st.text_input("Full name", key="profile_name")
        current_course = st.text_input(
            "Current course or field of study",
            key="profile_course",
            placeholder="For example: computer science",
        )
        interests = st.text_input(
            "Course topic or learning interest",
            key="profile_interests",
            placeholder="For example: data science",
        )
        skills = st.text_input(
            "Skills (comma-separated)",
            key="profile_skills",
            placeholder="For example: Python, data analysis, SQL",
        )
        learning_goal = st.text_input(
            "Learning or career goal",
            key="profile_goal",
            placeholder="For example: become a data analyst",
        )
        save_clicked = st.form_submit_button("Save student profile", type="primary")

    if save_clicked:
        normalized_email = profile_email.strip()
        profile_values = {
            "email": normalized_email,
            "full_name": full_name.strip(),
            "current_course": current_course.strip(),
            "interests": interests.strip(),
            "skills": ", ".join(item.strip() for item in skills.split(",") if item.strip()),
            "learning_goal": learning_goal.strip(),
            "updated_at": "",
        }
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", normalized_email):
            st.error("Enter a valid email address to save and reopen this profile.")
        elif not profile_values["full_name"]:
            st.error("Enter your full name before saving the profile.")
        else:
            try:
                profiles = save_profile(profile_values)
            except OSError as error:
                st.error(f"Unable to save the student profile: {error}")
            else:
                st.session_state["active_profile_email"] = normalized_email.casefold()
                st.session_state.pop("profile_recommendation_error", None)
                st.session_state.pop("profile_recommendations", None)
                st.success("Student profile saved. You can load it again with this email.")

    active_email = st.session_state.get("active_profile_email", "")
    active_profile = find_profile(profiles, active_email) if active_email else None
    if active_profile:
        section_heading("Saved profile", "Your saved details are available to the recommender.")
        first, second = st.columns(2)
        with first:
            st.write(f"**Name:** {active_profile['full_name']}")
            st.write(f"**Current course or field:** {active_profile['current_course'] or 'Not provided'}")
            st.write(f"**Skills:** {active_profile['skills'] or 'Not provided'}")
        with second:
            st.write(f"**Interests:** {active_profile['interests'] or 'Not provided'}")
            st.write(f"**Learning goal:** {active_profile['learning_goal'] or 'Not provided'}")
            st.caption(f"Last updated: {active_profile['updated_at']}")
        if st.button("Recommend courses from my profile"):
            results, error_message = recommend_courses(
                active_profile["interests"],
                skill_text(active_profile["skills"]),
                active_profile["learning_goal"],
            )
            st.session_state["profile_recommendation_error"] = error_message
            st.session_state["profile_recommendations"] = results

        profile_error = st.session_state.get("profile_recommendation_error")
        profile_results = st.session_state.get("profile_recommendations")
        if profile_error:
            st.error(profile_error)
        elif profile_results is not None:
            render_recommendations(profile_results)
