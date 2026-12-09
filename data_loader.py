"""
data_loader.py
Loads the MovieLens CSV files and prepares them for the recommender.
"""

import os
import pandas as pd

# Build the data folder path from this file's location so it works on Windows
# no matter which folder the command is run from.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER = os.path.join(BASE_DIR, "data")


def load_raw_data(data_folder=DATA_FOLDER):
    """Read movies.csv and ratings.csv from the data folder."""
    movies_path = os.path.join(data_folder, "movies.csv")
    ratings_path = os.path.join(data_folder, "ratings.csv")

    if not os.path.exists(movies_path) or not os.path.exists(ratings_path):
        raise FileNotFoundError(
            "Dataset files not found. Please place movies.csv and ratings.csv "
            "inside the 'data' folder (see README for download steps)."
        )

    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)
    return movies, ratings


def check_columns(movies, ratings):
    """Make sure the CSV files have the columns we need."""
    movie_columns = {"movieId", "title", "genres"}
    rating_columns = {"userId", "movieId", "rating"}

    if not movie_columns.issubset(movies.columns):
        raise ValueError("movies.csv must contain: movieId, title, genres")
    if not rating_columns.issubset(ratings.columns):
        raise ValueError("ratings.csv must contain: userId, movieId, rating")


def clean_movies(movies):
    """Remove bad rows and create genre columns used by the recommender."""
    movies = movies.copy()

    # Rows without an id or title are useless
    movies = movies.dropna(subset=["movieId", "title"])

    # Each movie should appear only once
    movies = movies.drop_duplicates(subset="movieId")

    # Missing genres (or the "no genres listed" label) become "Unknown"
    movies["genres"] = movies["genres"].fillna("Unknown")
    movies["genres"] = movies["genres"].replace("(no genres listed)", "Unknown")

    # A list of genres, e.g. ["Action", "Sci-Fi"] (used for genre filtering)
    movies["genres_list"] = movies["genres"].str.split("|")

    # A text version for TF-IDF: "Action|Sci-Fi" -> "Action SciFi"
    # The hyphen is removed so "Sci-Fi" stays a single word.
    movies["genres_text"] = (
        movies["genres"]
        .str.replace("-", "", regex=False)
        .str.replace("|", " ", regex=False)
    )

    # Reset the index so row numbers match the recommender's matrices
    return movies.reset_index(drop=True)


def clean_ratings(ratings, movies):
    """Remove bad ratings and keep only ratings for movies we know about."""
    ratings = ratings[["userId", "movieId", "rating"]].copy()

    ratings = ratings.dropna()

    # A user should rate a movie only once
    ratings = ratings.drop_duplicates(subset=["userId", "movieId"])

    # MovieLens ratings go from 0.5 to 5.0
    ratings = ratings[(ratings["rating"] >= 0.5) & (ratings["rating"] <= 5.0)]

    # Keep only ratings for movies that exist in movies.csv
    ratings = ratings[ratings["movieId"].isin(movies["movieId"])]

    return ratings.reset_index(drop=True)


def add_rating_stats(movies, ratings):
    """Add avg_rating and rating_count columns to the movies table."""
    stats = ratings.groupby("movieId")["rating"].agg(["mean", "count"]).reset_index()
    stats.columns = ["movieId", "avg_rating", "rating_count"]

    movies = movies.merge(stats, on="movieId", how="left")

    # Movies nobody has rated get 0 instead of NaN
    movies["rating_count"] = movies["rating_count"].fillna(0).astype(int)
    movies["avg_rating"] = movies["avg_rating"].fillna(0).round(2)
    return movies


def load_and_prepare_data():
    """Main function used by the app: returns (movies, ratings) ready to use."""
    movies, ratings = load_raw_data()
    check_columns(movies, ratings)

    movies = clean_movies(movies)
    ratings = clean_ratings(ratings, movies)
    movies = add_rating_stats(movies, ratings)
    return movies, ratings