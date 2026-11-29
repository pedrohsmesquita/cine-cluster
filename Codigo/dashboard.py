import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd
import streamlit as st

from Service.RecomendadorService import RecomendadorService


DB_PATH = Path(__file__).resolve().parent / "banco.db"
TOP_N = 5
NON_GENRE_COLUMNS = {"experiment_id", "cluster_id", "n_users"}


def query(sql: str, params: tuple = ()) -> pd.DataFrame:
    with closing(sqlite3.connect(DB_PATH)) as conn:
        return pd.read_sql(sql, conn, params=params)


def load_model() -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    if not DB_PATH.is_file():
        raise FileNotFoundError(f"Banco não encontrado: {DB_PATH}")

    # O modelo final é o único experimento com model_path preenchido
    experiments = query(
        """
        SELECT experiment_id, k_clusters, min_ratings
        FROM experiments
        WHERE model_path IS NOT NULL
        ORDER BY experiment_id DESC
        LIMIT 1
        """
    )
    if experiments.empty:
        raise ValueError("Modelo final não encontrado no banco. Rode o criar_modelo.py.")
    experiment = experiments.iloc[0]
    experiment_id = int(experiment["experiment_id"])

    user_clusters = query(
        "SELECT user_id, cluster_id FROM user_cluster WHERE experiment_id = ? ORDER BY user_id",
        (experiment_id,),
    )
    centroids = query(
        "SELECT * FROM centroids WHERE experiment_id = ?",
        (experiment_id,),
    )
    if user_clusters.empty or centroids.empty:
        raise ValueError("O modelo final não tem usuários ou centróides gravados.")

    return experiment, user_clusters, centroids


def recommend(
    user_id: int,
    cluster_id: int,
    experiment_id: int,
    min_ratings: int,
) -> pd.DataFrame:
    watched = query(
        "SELECT user_id, movie_id, rating FROM ratings WHERE user_id = ?",
        (user_id,),
    )
    cluster_stats = query(
        """
        SELECT s.movie_id, m.title, s.cluster_id, s.avg_rating, s.n_ratings
        FROM movie_cluster_stats s
        JOIN movies m ON m.movie_id = s.movie_id
        WHERE s.experiment_id = ? AND s.cluster_id = ?
        """,
        (experiment_id, cluster_id),
    )
    return RecomendadorService(min_ratings).recomendar(
        user_id, cluster_id, watched, cluster_stats, top_n=TOP_N
    )


def main() -> None:
    st.set_page_config(page_title="Cine Cluster", page_icon="🎬")
    st.title("Recomendações de filmes")
    st.caption(
        "Demonstração com usuários do dataset e recomendações calculadas pelo modelo."
    )

    try:
        experiment, user_clusters, centroids = load_model()
    except (
        FileNotFoundError,
        ValueError,
        sqlite3.Error,
        pd.errors.DatabaseError,
    ) as error:
        st.error(str(error))
        st.stop()

    experiment_id = int(experiment["experiment_id"])
    min_ratings = int(experiment["min_ratings"])

    selected_user_id = st.selectbox(
        "Escolha um usuário",
        user_clusters["user_id"].tolist(),
        format_func=lambda user_id: f"Usuário {int(user_id)}",
    )
    selected_user_id = int(selected_user_id)
    cluster_id = int(
        user_clusters.loc[
            user_clusters["user_id"] == selected_user_id, "cluster_id"
        ].iloc[0]
    )
    cluster_rows = centroids[centroids["cluster_id"] == cluster_id]

    st.write(f"Cluster atribuído: **Cluster {cluster_id}**")
    if cluster_rows.empty:
        st.error(f"Não encontrei o perfil do cluster {cluster_id} na tabela centroids.")
        st.stop()

    cluster_row = cluster_rows.iloc[0]
    st.caption(f"Há {int(cluster_row['n_users'])} usuários nesse cluster.")
    genre_columns = [
        column for column in centroids.columns if column not in NON_GENRE_COLUMNS
    ]
    genre_means = pd.to_numeric(
        cluster_row[genre_columns], errors="coerce"
    ).dropna()
    top_genres = genre_means.sort_values(ascending=False).head(5).sort_values()
    top_genres.index = [
        genre.replace("_", " ").title()
        for genre in top_genres.index
    ]

    st.subheader("Gêneros mais bem avaliados nesse cluster")
    st.bar_chart(top_genres)

    st.subheader("Filmes recomendados")

    user_recommendations = recommend(
        selected_user_id, cluster_id, experiment_id, min_ratings
    )
    if user_recommendations.empty:
        st.warning("Não há filmes para recomendar a esse usuário.")
        st.stop()

    displayed_recommendations = user_recommendations[
        ["title", "avg_rating", "n_ratings"]
    ].rename(
        columns={
            "title": "Filme",
            "avg_rating": "Média no cluster",
            "n_ratings": "Avaliações no cluster",
        }
    ).copy()
    displayed_recommendations["Média no cluster"] = displayed_recommendations[
        "Média no cluster"
    ].round(2)
    st.dataframe(
        displayed_recommendations,
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "As recomendações são calculadas na hora com o modelo salvo no banco "
        f"(k={int(experiment['k_clusters'])}, mínimo de {min_ratings} avaliações "
        "por filme/cluster). Filmes que o usuário já avaliou não são recomendados."
    )


if __name__ == "__main__":
    main()