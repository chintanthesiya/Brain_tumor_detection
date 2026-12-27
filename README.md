# Intelligent Course Recommendation System

A Streamlit student dashboard for exploring the Coursera catalogue and getting
course suggestions based on a learner's interests, skills, and goals.

## Features

- **Data Overview:** catalogue totals, rating and difficulty charts, provider
  summaries, and a filterable course list.
- **Course Recommendations:** enter a topic, a skill, and a learning or career
  goal or load those values from a saved student profile to receive five
  matching courses with ratings and course links.
- **Student Profile:** create, load, and update a profile with your name,
  current course, interests, skills, and learning goal. You can request
  recommendations directly from the saved profile.

The match score describes text relevance; it is not a probability of success
or a validated accuracy metric. The recommender uses course titles, skills,
and descriptions from `Coursera.csv`.

Student profiles are stored separately in the local `student_profiles.csv`
file; the course catalogue is not modified. This demo has no authentication or
password protection, so do not use real personal information when exposing it
publicly.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```
