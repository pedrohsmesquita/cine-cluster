import sqlite3
from datetime import datetime
from typing import NamedTuple

import pandas as pd
from sklearn.metrics import silhouette_score

from Service.CargaService import CargaService
from Service.ClusterService import ClusterService
from Service.PreProcessamentoService import PreProcessamentoService
from Service.RecomendadorService import RecomendadorService

# Configurações da matriz de gêneros: nome -> (preencher_com_zero, centralizar).
# A combinação "zero + centralizado" fica de fora: ao centralizar, o gênero não avaliado
# vira 0.0 de qualquer jeito, então ela daria o mesmo resultado que "centralizado".
CONFIGURACOES = {
    "media": (False, False),
    "zero": (True, False),
    "centralizado": (False, True),
}

NOMES_CONFIGURACOES = {valores: nome for nome, valores in CONFIGURACOES.items()}

CONSULTA_COMPARACAO = """
    SELECT e.fill_zero, e.centered, e.k_clusters AS k, e.min_ratings,
           e.silhouette AS silhueta,
           rk.mae_common AS mae_kmeans,
           rb.mae_common AS mae_baseline,
           rk.coverage   AS cobertura
    FROM experiments e
    JOIN results rk ON rk.experiment_id = e.experiment_id
                   AND rk.method = 'kmeans' AND rk.eval_subset = 'validation'
    JOIN results rb ON rb.experiment_id = e.experiment_id
                   AND rb.method = 'baseline_media_filme' AND rb.eval_subset = 'validation'
    WHERE e.seed = ?
    ORDER BY e.min_ratings, e.fill_zero, e.centered, e.k_clusters
"""


class DadosValidacao(NamedTuple):
    """Dados em memória usados por todos os experimentos."""
    notas_treino: pd.DataFrame
    visiveis: pd.DataFrame
    escondidas: pd.DataFrame
    generos: pd.DataFrame


class ExperimentoService:
    def __init__(
        self,
        conn: sqlite3.Connection,
        carga: CargaService,
        pre: PreProcessamentoService,
        cluster: ClusterService,
        seed: int = 42,
        k_min: int = 2,
        k_max: int = 256,
        min_ratings_lista: tuple[int, ...] = (5, 10, 15, 20),
    ):
        self.conn = conn
        self.carga = carga
        self.pre = pre
        self.cluster = cluster
        self.seed = seed
        self.k_min = k_min
        self.k_max = k_max
        self.min_ratings_lista = min_ratings_lista

    def _carregar_dados(self) -> DadosValidacao:
        """Carrega do banco os dados do treino e da validação.

        O modelo é construído só com os usuários de treino. Os usuários de validação
        mostram parte das notas (visíveis) para achar o cluster e escondem o resto para
        conferir a estimativa. O conjunto de teste não é tocado.

        Returns:
            Notas de treino, notas visíveis e escondidas da validação e gêneros dos filmes.
        """
        notas_treino = self.carga.carregar_notas(["train"])
        notas_validacao = self.carga.carregar_notas(["validation"])
        generos = self.carga.carregar_generos_filmes()

        visiveis, escondidas = self.pre.dividir_visivel_escondido(notas_validacao)

        return DadosValidacao(notas_treino, visiveis, escondidas, generos)

    def _min_ratings_pendentes(self, fill_zero: bool, centered: bool, k: int) -> list[int]:
        """Descobre quais valores de min_ratings ainda não foram gravados para (configuração, k).

        Args:
            fill_zero: configuração de preenchimento com zero.
            centered: configuração de centralização.
            k: número de clusters.

        Returns:
            Lista de min_ratings que ainda precisam ser avaliados.
        """
        existentes = {
            linha[0]
            for linha in self.conn.execute(
                """
                SELECT min_ratings FROM experiments
                WHERE fill_zero = ? AND centered = ? AND k_clusters = ? AND seed = ?
                """,
                (int(fill_zero), int(centered), k, self.seed),
            )
        }
        return [m for m in self.min_ratings_lista if m not in existentes]

    def _treinar_e_medir(self, matriz_treino: pd.DataFrame, k: int):
        """Treina o K-means com k clusters e calcula WCSS e silhueta.

        Args:
            matriz_treino: DataFrame indexado por user_id com os 18 gêneros.
            k: número de clusters.

        Returns:
            Tupla com o modelo KMeans, o DataFrame ['user_id', 'cluster_id'], o WCSS e a silhueta.
        """
        kmeans, cluster_usuarios, _ = self.cluster.treinar(matriz_treino, k, self.seed)
        wcss = kmeans.inertia_
        silhueta = silhouette_score(matriz_treino, kmeans.labels_)
        return kmeans, cluster_usuarios, wcss, silhueta

    def _salvar_experimento(
        self,
        fill_zero: bool,
        centered: bool,
        k: int,
        min_ratings: int,
        silhueta: float,
        wcss: float,
        resultados: pd.DataFrame,
    ) -> None:
        """Grava um experimento e os resultados dos seus dois métodos no banco.

        Os dois inserts ocorrem na mesma transação: um experimento nunca fica gravado sem
        resultados, e é isso que permite pular os já feitos ao rodar o script de novo.

        Args:
            fill_zero: configuração de preenchimento com zero.
            centered: configuração de centralização.
            k: número de clusters.
            min_ratings: mínimo de avaliações por célula (filme x cluster).
            silhueta: silhueta do agrupamento no treino.
            wcss: soma dos quadrados intra-cluster do agrupamento no treino.
            resultados: retorno de RecomendadorService.avaliar.
        """
        with self.conn:
            cursor = self.conn.execute(
                """
                INSERT INTO experiments
                    (created_at, seed, k_clusters, min_ratings, fill_zero, centered, silhouette, wcss)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().isoformat(timespec="seconds"),
                    self.seed,
                    k,
                    min_ratings,
                    int(fill_zero),
                    int(centered),
                    float(silhueta),
                    float(wcss),
                ),
            )
            experiment_id = cursor.lastrowid

            linhas = [
                (
                    experiment_id,
                    r["method"],
                    "validation",
                    float(r["mae"]),
                    float(r["coverage"]),
                    int(r["n_users"]),
                    int(r["n_ratings"]),
                    float(r["mae_common"]),
                    int(r["n_common"]),
                )
                for r in resultados.to_dict("records")
            ]
            self.conn.executemany(
                """
                INSERT INTO results
                    (experiment_id, method, eval_subset, mae, coverage,
                     n_users, n_ratings, mae_common, n_common)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                linhas,
            )

    def _rodar_k(
        self,
        fill_zero: bool,
        centered: bool,
        k: int,
        pendentes: list[int],
        dados: DadosValidacao,
        matriz_treino: pd.DataFrame,
        matriz_validacao: pd.DataFrame,
    ) -> None:
        """Treina o K-means para um k e avalia, na validação, cada min_ratings pendente.

        O agrupamento e a tabela filme x cluster não dependem do min_ratings, então são
        calculados uma vez. O min_ratings só muda quais células são aceitas na estimativa.

        Args:
            fill_zero: configuração de preenchimento com zero.
            centered: configuração de centralização.
            k: número de clusters.
            pendentes: valores de min_ratings ainda não gravados.
            dados: notas de treino, visíveis, escondidas e gêneros.
            matriz_treino: matriz de gêneros dos usuários de treino.
            matriz_validacao: matriz de gêneros dos usuários de validação (notas visíveis).
        """
        kmeans, cluster_usuarios, wcss, silhueta = self._treinar_e_medir(matriz_treino, k)

        # O min_ratings não influencia estas duas etapas, então o valor padrão basta aqui
        base = RecomendadorService()
        clusters_validacao = base.prever_clusters(kmeans, matriz_validacao)
        stats_cluster = base.calcular_estatisticas_cluster(dados.notas_treino, cluster_usuarios)

        for min_ratings in pendentes:
            recomendador = RecomendadorService(min_ratings)
            resultados = recomendador.avaliar(
                dados.notas_treino, dados.escondidas, clusters_validacao, stats_cluster
            )
            self._salvar_experimento(
                fill_zero, centered, k, min_ratings, silhueta, wcss, resultados
            )

        print(f"  k={k:>2}  silhueta={silhueta:.3f}  wcss={wcss:.0f}  min_ratings={pendentes}")

    def executar_grade(self) -> None:
        """Roda todos os experimentos (configuração x k x min_ratings) e grava no banco.

        Para cada configuração da matriz de gêneros e cada k, o K-means é treinado no
        conjunto de treino e avaliado nas notas escondidas do conjunto de validação.
        Experimentos já gravados são pulados, então o script pode ser executado de novo
        ou retomado se for interrompido.
        """
        dados = self._carregar_dados()

        for nome, (fill_zero, centered) in CONFIGURACOES.items():
            print(f"Configuração: {nome}")

            # A mesma configuração precisa valer para o treino e para a validação
            matriz_treino = self.pre.matriz_generos(
                dados.notas_treino,
                dados.generos,
                preencher_com_zero=fill_zero,
                centralizar=centered,
            )
            matriz_validacao = self.pre.matriz_generos(
                dados.visiveis,
                dados.generos,
                preencher_com_zero=fill_zero,
                centralizar=centered,
            )

            for k in range(self.k_min, self.k_max + 1):
                pendentes = self._min_ratings_pendentes(fill_zero, centered, k)
                if not pendentes:
                    continue

                self._rodar_k(
                    fill_zero, centered, k, pendentes, dados, matriz_treino, matriz_validacao
                )

    def exportar_csv(self, caminho: str) -> pd.DataFrame:
        """Exporta a comparação entre configurações para um CSV.

        O ganho é a diferença entre o MAE do baseline e o do K-means, calculados sobre as
        mesmas notas (interseção). Ganho positivo significa que o agrupamento ajuda. Só
        compare ganhos de linhas com o mesmo min_ratings.

        Args:
            caminho: caminho do CSV de saída, relativo a onde se executa o programa python.

        Returns:
            DataFrame com colunas ['config', 'k', 'min_ratings', 'mae_kmeans', 'mae_baseline',
            'ganho', 'cobertura', 'silhueta'].
        """
        tabela = pd.read_sql(CONSULTA_COMPARACAO, self.conn, params=(self.seed,))

        tabela["config"] = [
            NOMES_CONFIGURACOES[(bool(fill_zero), bool(centered))]
            for fill_zero, centered in zip(tabela["fill_zero"], tabela["centered"])
        ]
        tabela["ganho"] = tabela["mae_baseline"] - tabela["mae_kmeans"]

        colunas = [
            "config", "k", "min_ratings",
            "mae_kmeans", "mae_baseline", "ganho",
            "cobertura", "silhueta",
        ]
        tabela = tabela[colunas].round(4)
        tabela.to_csv(caminho, index=False)
        return tabela