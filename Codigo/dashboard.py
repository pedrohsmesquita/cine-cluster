from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RECOMMENDATIONS_PATH = (
    PROJECT_ROOT / "arquivos_orange" / "recomendacoes_todos_teste.csv"
)
CENTROIDS_PATH = PROJECT_ROOT / "arquivos_orange" / "centroides.csv"
REQUIRED_COLUMNS = {
    "user_id",
    "cluster",
    "title",
    "avg_rating",
    "n_ratings",
}
CENTROID_COLUMNS = {"cluster_id", "n_users", "cluster"}


def load_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    missing_files = [
        path.name
        for path in (RECOMMENDATIONS_PATH, CENTROIDS_PATH)
        if not path.is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            "Arquivos não encontrados em "
            f"{RECOMMENDATIONS_PATH.parent}: {', '.join(missing_files)}"
        )

    recommendations = pd.read_csv(RECOMMENDATIONS_PATH)
    centroids = pd.read_csv(CENTROIDS_PATH)

    missing_columns = REQUIRED_COLUMNS - set(recommendations.columns)
    if missing_columns:
        raise ValueError(
            "Colunas ausentes no arquivo de recomendações: "
            + ", ".join(sorted(missing_columns))
        )
    if recommendations.empty:
        raise ValueError("O arquivo de recomendações não contém dados.")
    if recommendations["user_id"].isna().any():
        raise ValueError("Há user_id vazio no arquivo de recomendações.")

    missing_centroid_columns = CENTROID_COLUMNS - set(centroids.columns)
    if missing_centroid_columns:
        raise ValueError(
            "Colunas ausentes em centroides.csv: "
            + ", ".join(sorted(missing_centroid_columns))
        )

    return recommendations, centroids


def main() -> None:
    st.set_page_config(page_title="Cine Cluster", page_icon="🎬")
    st.title("Recomendações de filmes")
    st.caption(
        "Demonstração com usuários de teste e resultados calculados pelo modelo."
    )

    try:
        recommendations, centroids = load_results()
    except (
        FileNotFoundError,
        ValueError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
    ) as error:
        st.error(str(error))
        st.stop()

    user_ids = sorted(recommendations["user_id"].unique(), key=int)
    selected_user_id = st.selectbox(
        "Escolha um usuário de teste",
        user_ids,
        format_func=lambda user_id: f"Usuário {int(user_id)}",
    )
    user_recommendations = recommendations[
        recommendations["user_id"] == selected_user_id
    ]
    cluster = str(user_recommendations["cluster"].iloc[0])
    cluster_rows = centroids[centroids["cluster"].astype(str) == cluster]

    st.write(f"Cluster atribuído: **{cluster}**")
    if cluster_rows.empty:
        st.error(f"Não encontrei o perfil de {cluster} em centroides.csv.")
        st.stop()

    cluster_row = cluster_rows.iloc[0]
    st.caption(
        "No treino e validação, há "
        f"{int(cluster_row['n_users'])} usuários nesse cluster."
    )
    genre_columns = [
        column
        for column in centroids.columns
        if column not in {"cluster_id", "n_users", "cluster"}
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
        "As recomendações foram calculadas previamente com k=6 e mínimo de "
        "5 avaliações por filme/cluster. Esta tela apenas filtra os usuários "
        "disponíveis no arquivo."
    )


if __name__ == "__main__":
    main()
