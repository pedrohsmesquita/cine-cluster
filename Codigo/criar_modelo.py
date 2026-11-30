import sqlite3
from pathlib import Path

import joblib
from sklearn.metrics import silhouette_score

from Service.CargaService import CargaService
from Service.ClusterService import ClusterService
from Service.PreProcessamentoService import PreProcessamentoService
from Service.RecomendadorService import RecomendadorService

K = 6
MIN_RATINGS = 10
SEED = 42
CAMINHO_MODELO = Path("../modelo/kmeans_final.joblib")
CAMINHO_CSV = Path("../arquivos_orange/usuarios_clusters.csv")

conn = sqlite3.connect("banco.db")
carga = CargaService(conn)
pre = PreProcessamentoService()
cluster = ClusterService()
recomendador = RecomendadorService(MIN_RATINGS)

carga.criar_schema("../tabelas-sqlite.sql")
carga.carregar_dados("../ml-1m")
carga.criar_split()

# Notas de todos os usuários (treino, validação e teste) e gêneros dos filmes
notas = carga.carregar_notas(["train", "validation", "test"])
generos = carga.carregar_generos_filmes()

# Matriz de gêneros
matriz = pre.matriz_generos(notas, generos, preencher_com_zero=False, centralizar=False)

# Treinar o K-means com todos os usuários
kmeans, cluster_usuarios, centroides = cluster.treinar(matriz, K, SEED)

# Nota média de cada filme em cada cluster (todas as células, com a contagem)
stats = recomendador.calcular_estatisticas_cluster(notas, cluster_usuarios)

# Cluster de cada usuário junto com o vetor de gêneros, com os nomes de coluna do schema
usuarios = matriz.copy()
usuarios.columns = [g.lower().replace("-", "_").replace("'", "") for g in usuarios.columns]
usuarios.insert(0, "cluster_id", cluster_usuarios["cluster_id"].to_numpy())
usuarios = usuarios.reset_index()

# Salvar o modelo em disco
CAMINHO_MODELO.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(kmeans, CAMINHO_MODELO)

# Salvar no banco
with conn:
    cursor = conn.execute(
        """
        INSERT INTO experiments
            (created_at, seed, k_clusters, min_ratings, model_path,
             fill_zero, centered, silhouette, wcss, is_final)
        VALUES (datetime('now'), ?, ?, ?, ?, 0, 0, ?, ?, 1)
        """,
        (
            SEED,
            K,
            MIN_RATINGS,
            str(CAMINHO_MODELO),
            float(silhouette_score(matriz, kmeans.labels_)),
            float(kmeans.inertia_),
        ),
    )
    experiment_id = cursor.lastrowid

    usuarios.assign(experiment_id=experiment_id).to_sql("user_cluster", conn, if_exists="append", index=False)
    centroides.assign(experiment_id=experiment_id).to_sql("centroids", conn, if_exists="append", index=False)
    stats.assign(experiment_id=experiment_id).to_sql("movie_cluster_stats", conn, if_exists="append", index=False)

print(f"Modelo final utilizando todo o dataset foi gravado com experiment_id = {experiment_id}.")

# Salvar o CSV com o vetor de gêneros e o cluster de cada usuário
csv_usuarios = matriz.copy()
csv_usuarios["cluster"] = cluster_usuarios["cluster_id"].map(lambda c: f"Cluster {c}").to_numpy()
CAMINHO_CSV.parent.mkdir(parents=True, exist_ok=True)
csv_usuarios.reset_index().to_csv(CAMINHO_CSV, index=False)

print(f"Arquivo {CAMINHO_CSV} gerado.")