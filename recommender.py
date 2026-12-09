"""
recommender.py
Content-based, collaborative and hybrid movie recommendations.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# A movie needs at least this many ratings to be recommended, and to use
# collaborative filtering. Movies with 1 or 2 ratings give unreliable results.
MIN_RATINGS = 5


# ---------------------------------------------------------------
# Building the models (done once when the app starts)
# ---------------------------------------------------------------

def build_content_features(movies):
    """Turn each movie's genres into TF-IDF numbers."""
    vectorizer = TfidfVectorizer()
    return vectorizer.fit_transform(movies["genres_text"])


def build_movie_user_matrix(movies, ratings):
    """
    Build a table with one row per movie and one column per user.

    Handling missing ratings: most users rate only a few movies, so most cells
    are empty. We subtract each user's average rating from their ratings
    (so a 4 from a harsh rater and a 4 from a generous rater are not treated
    the same) and then fill the empty cells with 0, which means "no opinion".
    """
    user_means = ratings.groupby("userId")["rating"].mean()

    ratings = ratings.copy()
    ratings["centered_rating"] = ratings["rating"] - ratings["userId"].map(user_means)

    # Rows = users, columns = movies
    user_movie = ratings.pivot(index="userId", columns="movieId", values="centered_rating")

    # Same movie order as the movies table, so row numbers match
    user_movie = user_movie.reindex(columns=movies["movieId"])
    user_movie = user_movie.fillna(0)

    # Flip it so each row is a movie
    return user_movie.T.values.astype("float32")


def build_models(movies, ratings):
    """Prepare everything the recommendation functions need."""
    return {
        "content_features": build_content_features(movies),
        "movie_user_matrix": build_movie_user_matrix(movies, ratings),
    }


# ---------------------------------------------------------------
# Helpers for finding movies
# ---------------------------------------------------------------

def search_movies(movies, search_text):
    """Return movies whose title contains the search text (case-insensitive)."""
    search_text = search_text.strip()
    if search_text == "":
        return movies.sort_values("title")

    matches = movies[movies["title"].str.contains(search_text, case=False, regex=False)]
    return matches.sort_values("title")


def get_movie_index(movies, movie_id):
    """Find the row number of a movie. Returns None if it does not exist."""
    matches = movies.index[movies["movieId"] == movie_id]
    if len(matches) == 0:
        return None
    return matches[0]


# ---------------------------------------------------------------
# Similarity scores
# ---------------------------------------------------------------

def get_content_scores(models, movie_index):
    """Genre similarity between the selected movie and every movie (0 to 1)."""
    features = models["content_features"]
    return cosine_similarity(features[movie_index], features).flatten()


def get_collaborative_scores(models, movie_index):
    """
    Rating-pattern similarity between the selected movie and every movie.
    Movies that the same users liked or disliked in the same way score high.
    """
    matrix = models["movie_user_matrix"]
    selected_movie = matrix[movie_index].reshape(1, -1)
    scores = cosine_similarity(selected_movie, matrix).flatten()

    # Negative similarity means "opposite taste", so treat it as 0
    return np.clip(scores, 0, 1)


# ---------------------------------------------------------------
# Hybrid recommendations
# ---------------------------------------------------------------

def get_popular_movies(movies, top_n=10):
    """Fallback: the most-rated movies."""
    return movies.sort_values("rating_count", ascending=False).head(top_n)


def get_hybrid_recommendations(movies, models, movie_id, top_n=10, collab_weight=0.5):
    """
    Combine genre similarity and rating similarity:

        final score = (1 - collab_weight) * content score
                      + collab_weight * collaborative score

    Returns (recommendations_table, message_for_the_user).
    """
    movie_index = get_movie_index(movies, movie_id)
    if movie_index is None:
        return pd.DataFrame(), "Movie not found in the dataset."

    content_scores = get_content_scores(models, movie_index)

    # Collaborative filtering needs enough ratings for the selected movie
    selected_rating_count = movies.loc[movie_index, "rating_count"]
    if selected_rating_count >= MIN_RATINGS:
        collab_scores = get_collaborative_scores(models, movie_index)
        final_scores = (1 - collab_weight) * content_scores + collab_weight * collab_scores
        message = "Recommendations use both genre similarity and user ratings."
    else:
        collab_scores = np.zeros(len(movies))
        final_scores = content_scores
        message = (
            "This movie has too few ratings, so only genre similarity was used."
        )

    result = movies.copy()
    result["content_score"] = content_scores
    result["collab_score"] = collab_scores
    result["final_score"] = final_scores

    # Remove the selected movie and movies with too few ratings
    result = result.drop(index=movie_index)
    result = result[result["rating_count"] >= MIN_RATINGS]
    result = result[result["final_score"] > 0]

    # Fallback when nothing similar is found
    if result.empty:
        message = "No similar movies found, so popular movies are shown instead."
        return get_popular_movies(movies, top_n), message

    # Highest score first; ties are broken by number of ratings
    result = result.sort_values(["final_score", "rating_count"], ascending=[False, False])
    return result.head(top_n), message


# ---------------------------------------------------------------
# Genre, top-rated and insight helpers
# ---------------------------------------------------------------

def has_genre(genre_list, genre):
    """True if the genre is in a movie's list of genres."""
    return genre in genre_list


def get_genre_list(movies):
    """All genres in the dataset, sorted alphabetically."""
    all_genres = movies["genres_list"].explode().unique()
    return sorted([genre for genre in all_genres if genre != "Unknown"])


def get_movies_by_genre(movies, genre, sort_by="rating", min_ratings=10, top_n=20):
    """Movies in one genre, sorted by average rating or by popularity."""
    in_genre = movies[movies["genres_list"].apply(has_genre, args=(genre,))]
    in_genre = in_genre[in_genre["rating_count"] >= min_ratings]

    if sort_by == "popularity":
        in_genre = in_genre.sort_values("rating_count", ascending=False)
    else:
        in_genre = in_genre.sort_values(["avg_rating", "rating_count"], ascending=[False, False])
    return in_genre.head(top_n)


def get_top_rated_movies(movies, min_ratings=50, top_n=20):
    """Highest-rated movies that have at least min_ratings ratings."""
    enough_ratings = movies[movies["rating_count"] >= min_ratings]
    enough_ratings = enough_ratings.sort_values(
        ["avg_rating", "rating_count"], ascending=[False, False]
    )
    return enough_ratings.head(top_n)


def get_genre_popularity(movies):
    """Total number of ratings received by each genre (most popular first)."""
    genre_table = movies[["genres_list", "rating_count"]].explode("genres_list")
    genre_table = genre_table[genre_table["genres_list"] != "Unknown"]
    totals = genre_table.groupby("genres_list")["rating_count"].sum()
    return totals.sort_values(ascending=False)