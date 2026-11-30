# cine-cluster
Sistema de recomendação de filmes com clustering.

#### Como executar?

```bash
# Instalar pacotes python
pip install -r requirements.txt

# Executar os comandos abaixo dentro da pasta Codigo
cd Codigo

# Rodar validação (se quiser)
python experimento.py

# Criar modelo
python cirar_modelo.py


# Rodar aplicação de recomendação
streamlit run dashboard.py
```