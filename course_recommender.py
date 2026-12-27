import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DATA_FILE = "Coursera.csv"
LETTERS = "abcdefghijklmnopqrstuvwxyz"
NUMBERS = "0123456789"

saved_model = {}


def clean_input(text):
    text = " ".join(text.split())
    text = text.lower()

    if text == "":
        return None

    for ch in text:
        if ch not in LETTERS + " ":
            return None

    return text


def clean_text(text):
    text = text.lower()
    result = ""
    for ch in text:
        if ch in LETTERS + NUMBERS + " ":
            result = result + ch
        else:
            result = result + " "
    return result


def load_courses():
    courses = pd.read_csv(DATA_FILE)
    courses = courses.drop_duplicates(subset="Course Name").reset_index(drop=True)

    courses["Course Rating"] = pd.to_numeric(courses["Course Rating"], errors="coerce")
    courses["Course Rating"] = courses["Course Rating"].fillna(courses["Course Rating"].median())

    courses["Difficulty Level"] = courses["Difficulty Level"].fillna("Unknown")
    courses["Difficulty Level"] = courses["Difficulty Level"].replace("Not Calibrated", "Unknown")

    for column in ["Course Name", "Skills", "Course Description", "University", "Course URL"]:
        courses[column] = courses[column].fillna("")

    return courses


def build_model():
    courses = load_courses()

    text = courses["Course Name"] + " " + courses["Skills"] + " " + courses["Course Description"]
    courses["search_text"] = text.apply(clean_text)

    vectorizer = TfidfVectorizer(stop_words="english")
    course_vectors = vectorizer.fit_transform(courses["search_text"])

    return courses, vectorizer, course_vectors


def get_model():
    if "model" not in saved_model:
        saved_model["model"] = build_model()
    return saved_model["model"]


def recommend_courses(course, skill, goal):
    course = clean_input(course)
    skill = clean_input(skill)
    goal = clean_input(goal)

    if course is None or skill is None or goal is None:
        return None, (
            "Please enter valid input for all three fields. "
            "Use letters and spaces only; numbers and special characters are not allowed."
        )

    courses, vectorizer, course_vectors = get_model()

    user_text = course + " " + skill + " " + goal
    user_vector = vectorizer.transform([user_text])

    if user_vector.nnz == 0:
        return None, "No matching course words found. Please try different input."

    scores = cosine_similarity(user_vector, course_vectors)[0]

    results = courses.copy()
    results["Match"] = scores
    results = results.sort_values("Match", ascending=False).head(5)

    return results[["Course Name", "University", "Difficulty Level", "Course Rating", "Course URL", "Match"]], None