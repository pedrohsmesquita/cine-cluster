import sqlite3

from Service.CargaService import CargaService
from Service.ClusterService import ClusterService
from Service.ExperimentoService import ExperimentoService
from Service.PreProcessamentoService import PreProcessamentoService

conn = sqlite3.connect("banco.db")
carga = CargaService(conn)
pre = PreProcessamentoService()
cluster = ClusterService()

carga.criar_schema("../tabelas-sqlite.sql")
carga.carregar_dados("../ml-1m")
carga.criar_split()

experimentos = ExperimentoService(conn, carga, pre, cluster)
experimentos.executar_grade()

tabela = experimentos.exportar_csv("comparacao_configuracoes.csv")
print(f"CSV gerado com {len(tabela)} linhas.")