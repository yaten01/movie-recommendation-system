# Movie Recommendation System

A movie recommendation web app built with Python and Streamlit. It suggests movies using a hybrid of **content-based filtering** (genres) and **collaborative filtering** (user ratings) on the MovieLens Small dataset.

## Features

- Search or select a movie and get 10 similar movie recommendations
- Each recommendation shows title, genres, average rating and number of ratings
- Browse movies by genre, sorted by rating or popularity
- Top-rated movies list with a minimum rating-count filter
- Basic data insights (total movies, total ratings, popular genres, highest-rated movies)
- Fallback recommendations when a movie has too little rating data

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Streamlit
- Matplotlib

## How the Recommendation Algorithm Works

**1. Content-based filtering**
Each movie's genres are converted to numbers with TF-IDF. Cosine similarity then measures how close two movies' genres are (1 = same genres, 0 = nothing in common).

**2. Collaborative filtering (item-item)**
A movie-user table is built from the ratings. Each rating has the user's average rating subtracted, so harsh and generous raters are treated fairly. Empty cells are filled with 0 ("no opinion"). Cosine similarity between two movie rows shows whether the same users liked or disliked both.

**3. Hybrid score**

```text
final score = (1 - w) * content score + w * collaborative score
```

`w` defaults to 0.5 and can be changed with a slider in the app.

**4. Fallbacks**
- Movies with fewer than 5 ratings are never recommended.
- If the selected movie has fewer than 5 ratings, only genre similarity is used.
- If nothing similar is found, the most-rated movies are shown.

## Dataset

[MovieLens Small Dataset](https://grouplens.org/datasets/movielens/latest/) (`ml-latest-small`) from GroupLens Research, University of Minnesota: about 100,000 ratings on about 9,700 movies from 610 users.

The dataset is not included in this repository (GroupLens does not allow redistribution). Download it as described below.

## Installation

```bash
git clone https://github.com/<your-username>/Movie-Recommendation-System.git
cd Movie-Recommendation-System

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
```

Download the dataset from https://files.grouplens.org/datasets/movielens/ml-latest-small.zip, extract it, and copy `movies.csv` and `ratings.csv` into the `data` folder.

## How to Run

```bash
streamlit run app.py
```

The app opens at http://localhost:8501

## Project Structure

```text
Movie-Recommendation-System/
├── data/
│   ├── movies.csv
│   └── ratings.csv
├── screenshots/
├── app.py
├── data_loader.py
├── recommender.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Screenshots

![Home Page](screenshots/home.png)
![Recommendations](screenshots/recommendations.png)
![Data Insights](screenshots/insights.png)

## Future Improvements

- Use movie release year and tags as extra content features
- Add user-based collaborative filtering
- Evaluate the model (for example RMSE or precision@k)
- Show movie posters using a free movie API
- Deploy the app on Streamlit Community Cloud

## Acknowledgement

Dataset: F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM TiiS 5, 4, Article 19.