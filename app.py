"""
app.py
Streamlit interface for the Movie Recommendation System.
Theme: black (main) with blue (accent).
Run with:  streamlit run app.py
"""

import html

import streamlit as st
import matplotlib.pyplot as plt

import data_loader
import recommender

st.set_page_config(page_title="Movie Recommendation System", layout="wide")

# Colours used by the matplotlib chart (same values as in the CSS below)
BG_COLOR = "#0b0b0b"
BORDER_COLOR = "#262626"
TEXT_COLOR = "#e8e8e8"
BLUE_COLOR = "#3b82f6"


# ---------------------------------------------------------------
# Custom CSS: black background, blue only for accents
# ---------------------------------------------------------------

CUSTOM_CSS = """
<style>
:root {
    --bg: #0b0b0b;
    --panel: #151515;
    --border: #262626;
    --text: #e8e8e8;
    --muted: #9a9a9a;
    --blue: #3b82f6;
    --blue-dark: #2563eb;
}

/* Main page */
.stApp { background-color: var(--bg); }
[data-testid="stHeader"] { background-color: var(--bg); }
.block-container { max-width: 1100px; padding-top: 2rem; }

/* Text */
.stApp, .stApp p, .stApp li, .stApp label, .stApp span { color: var(--text); }
h1, h2, h3, h4 { color: #ffffff !important; }
h1 { border-bottom: 3px solid var(--blue); padding-bottom: 10px; }
[data-testid="stCaptionContainer"] * { color: var(--muted) !important; }

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #050505;
    border-right: 1px solid var(--border);
}

/* Buttons */
.stButton > button {
    background-color: var(--blue);
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 0.5rem 1.4rem;
    font-weight: 600;
}
.stButton > button:hover { background-color: var(--blue-dark); color: #ffffff; }
.stButton > button p { color: #ffffff; }

/* Text box and dropdowns */
.stTextInput input {
    background-color: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
}
div[data-baseweb="select"] > div {
    background-color: var(--panel);
    border: 1px solid var(--border);
    color: var(--text);
}
div[data-baseweb="popover"] ul { background-color: var(--panel); }
div[data-baseweb="popover"] li { color: var(--text); }

/* Slider */
div[data-baseweb="slider"] div[role="slider"] { background-color: var(--blue); }

/* Info / warning boxes */
[data-testid="stAlert"] {
    background-color: var(--panel);
    border: 1px solid var(--border);
    border-radius: 6px;
}

/* Metric boxes (Data Insights page) */
[data-testid="stMetric"] {
    background-color: var(--panel);
    border: 1px solid var(--border);
    border-left: 4px solid var(--blue);
    border-radius: 6px;
    padding: 12px 16px;
}
[data-testid="stMetricValue"] { color: var(--blue); }

/* Movie cards */
.movie-card {
    background-color: var(--panel);
    border: 1px solid var(--border);
    border-left: 4px solid var(--blue);
    border-radius: 6px;
    padding: 12px 16px;
    margin-bottom: 10px;
}
.movie-title { color: #ffffff; font-size: 1.05rem; font-weight: 600; }
.movie-genres { color: var(--muted); font-size: 0.9rem; margin-top: 2px; }
.movie-info { color: var(--text); font-size: 0.9rem; margin-top: 6px; }
.badge {
    background-color: var(--blue);
    color: #ffffff;
    border-radius: 4px;
    padding: 2px 8px;
    margin-left: 10px;
    font-size: 0.8rem;
    font-weight: 600;
}

/* Info boxes on the home page */
.step-box {
    background-color: var(--panel);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 14px 16px;
    margin-bottom: 12px;
    min-height: 120px;
}
.step-title { color: var(--blue); font-weight: 700; margin-bottom: 4px; }
.step-text { color: var(--text); font-size: 0.92rem; }

/* Movie tables */
.table-wrapper { overflow-x: auto; }
.movie-table { width: 100%; border-collapse: collapse; }
.movie-table th {
    background-color: #000000;
    color: var(--blue);
    text-align: left;
    padding: 10px 8px;
    border-bottom: 2px solid var(--blue);
}
.movie-table td {
    color: var(--text);
    padding: 9px 8px;
    border-bottom: 1px solid var(--border);
}
.movie-table tr:hover td { background-color: #1b1b1b; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------
# Loading data (cached so it only runs once)
# ---------------------------------------------------------------

@st.cache_data
def load_data():
    return data_loader.load_and_prepare_data()


# The underscores tell Streamlit not to hash these large tables
@st.cache_resource
def load_models(_movies, _ratings):
    return recommender.build_models(_movies, _ratings)


# ---------------------------------------------------------------
# Small display helpers
# ---------------------------------------------------------------

def show_movie_table(movie_table):
    """Show movies as a simple dark table."""
    rows = ""
    rank = 1
    for _, movie in movie_table.iterrows():
        # html.escape stops special characters in titles from breaking the page
        title = html.escape(movie["title"])
        genres = html.escape(movie["genres"].replace("|", ", "))
        rows += (
            "<tr>"
            f"<td>{rank}</td>"
            f"<td>{title}</td>"
            f"<td>{genres}</td>"
            f"<td>{movie['avg_rating']:.2f}</td>"
            f"<td>{movie['rating_count']}</td>"
            "</tr>"
        )
        rank += 1

    table_html = (
        "<div class='table-wrapper'><table class='movie-table'>"
        "<thead><tr><th>#</th><th>Title</th><th>Genres</th>"
        "<th>Average Rating</th><th>Number of Ratings</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def show_movie_card(movie, rank):
    """Show one recommended movie as a dark card with a blue left edge."""
    title = html.escape(movie["title"])
    genres = html.escape(movie["genres"].replace("|", ", "))

    # The fallback list has no match score, so check first
    score_html = ""
    if "final_score" in movie.index:
        score_html = f"<span class='badge'>Match {movie['final_score'] * 100:.0f}%</span>"

    card_html = (
        "<div class='movie-card'>"
        f"<div class='movie-title'>{rank}. {title}</div>"
        f"<div class='movie-genres'>{genres}</div>"
        f"<div class='movie-info'>Average rating: {movie['avg_rating']:.2f} / 5"
        f" &nbsp;|&nbsp; Number of ratings: {movie['rating_count']}{score_html}</div>"
        "</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)


def show_step_box(title, text):
    """Small information box used on the home page."""
    box_html = (
        "<div class='step-box'>"
        f"<div class='step-title'>{title}</div>"
        f"<div class='step-text'>{text}</div>"
        "</div>"
    )
    st.markdown(box_html, unsafe_allow_html=True)


# ---------------------------------------------------------------
# Pages
# ---------------------------------------------------------------

def show_home_page():
    st.title("Movie Recommendation System")
    st.write(
        "A simple Python project that suggests movies you might like, "
        "using the MovieLens Small dataset."
    )

    st.subheader("How it works")
    col1, col2 = st.columns(2)
    with col1:
        show_step_box(
            "1. Content-based filtering",
            "Finds movies with similar genres using TF-IDF and cosine similarity.",
        )
        show_step_box(
            "3. Hybrid score",
            "Combines both scores with a simple weighted average.",
        )
    with col2:
        show_step_box(
            "2. Collaborative filtering",
            "Finds movies that the same users rated in a similar way "
            "(item-item cosine similarity).",
        )
        show_step_box(
            "4. Fallback",
            "If a movie has too few ratings, only genre similarity is used. "
            "If nothing similar is found, popular movies are shown.",
        )

    st.write("Use the menu on the left to explore the app.")


def show_recommendation_page(movies, models):
    st.header("Movie Recommendations")

    search_text = st.text_input("Search for a movie (optional)", placeholder="e.g. Toy Story")
    matches = recommender.search_movies(movies, search_text)

    if matches.empty:
        st.warning("No movie found with that name. Try a different spelling.")
        return

    # Dictionary: movieId -> title (some titles repeat, so we use ids as options)
    title_lookup = dict(zip(matches["movieId"], matches["title"]))
    selected_id = st.selectbox(
        "Select a movie",
        options=list(title_lookup.keys()),
        format_func=lambda movie_id: title_lookup[movie_id],
    )

    collab_weight = st.slider(
        "Importance of user ratings (collaborative filtering)", 0.0, 1.0, 0.5, 0.1
    )
    st.caption(f"Importance of genre similarity: {1 - collab_weight:.1f}")

    if st.button("Show Recommendations"):
        recommendations, message = recommender.get_hybrid_recommendations(
            movies, models, selected_id, top_n=10, collab_weight=collab_weight
        )

        if recommendations.empty:
            st.warning(message)
            return

        st.info(message)
        st.subheader("Recommended for you")
        rank = 1
        for _, movie in recommendations.iterrows():
            show_movie_card(movie, rank)
            rank += 1


def show_genre_page(movies):
    st.header("Genre-Based Discovery")

    genre = st.selectbox("Choose a genre", recommender.get_genre_list(movies))
    sort_choice = st.radio(
        "Sort movies by", ["Highest average rating", "Most popular (most ratings)"]
    )
    min_ratings = st.slider("Minimum number of ratings", 1, 100, 10)

    if sort_choice == "Most popular (most ratings)":
        sort_by = "popularity"
    else:
        sort_by = "rating"

    genre_movies = recommender.get_movies_by_genre(
        movies, genre, sort_by=sort_by, min_ratings=min_ratings, top_n=20
    )

    if genre_movies.empty:
        st.warning("No movies match these settings. Try lowering the minimum ratings.")
    else:
        st.write(f"Top {len(genre_movies)} {genre} movies:")
        show_movie_table(genre_movies)


def show_top_rated_page(movies):
    st.header("Top-Rated Movies")
    st.write(
        "Movies with only a few ratings can have a misleadingly high average, "
        "so a minimum number of ratings is required."
    )

    min_ratings = st.slider("Minimum number of ratings", 10, 200, 50)
    top_movies = recommender.get_top_rated_movies(movies, min_ratings=min_ratings, top_n=20)

    if top_movies.empty:
        st.warning("No movies have that many ratings. Try a lower number.")
    else:
        show_movie_table(top_movies)


def show_genre_chart(genre_totals):
    """Horizontal bar chart with a black background and blue bars."""
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    # [::-1] reverses the order so the biggest bar is at the top
    ax.barh(genre_totals.index[::-1], genre_totals.values[::-1], color=BLUE_COLOR)

    ax.set_xlabel("Number of ratings", color=TEXT_COLOR)
    ax.tick_params(colors=TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_color(BORDER_COLOR)

    st.pyplot(fig)
    plt.close(fig)


def show_insights_page(movies, ratings):
    st.header("Basic Data Insights")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total movies", f"{len(movies):,}")
    col2.metric("Total ratings", f"{len(ratings):,}")
    col3.metric("Total users", f"{ratings['userId'].nunique():,}")

    st.subheader("Most popular genres")
    st.caption("Popularity = total number of ratings given to movies in that genre.")
    genre_totals = recommender.get_genre_popularity(movies).head(10)
    show_genre_chart(genre_totals)

    st.subheader("Highest-rated movies (at least 50 ratings)")
    show_movie_table(recommender.get_top_rated_movies(movies, min_ratings=50, top_n=10))


# ---------------------------------------------------------------
# Main program
# ---------------------------------------------------------------

try:
    movies, ratings = load_data()
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()

with st.spinner("Preparing recommendation models..."):
    models = load_models(movies, ratings)

st.sidebar.title("Movie Recommender")
page = st.sidebar.radio(
    "Menu",
    ["Home", "Movie Recommendations", "Genre Discovery", "Top-Rated Movies", "Data Insights"],
)

if page == "Home":
    show_home_page()
elif page == "Movie Recommendations":
    show_recommendation_page(movies, models)
elif page == "Genre Discovery":
    show_genre_page(movies)
elif page == "Top-Rated Movies":
    show_top_rated_page(movies)
else:
    show_insights_page(movies, ratings)