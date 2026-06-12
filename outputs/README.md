# Módulo 18 - Pratique: Regressão Linear

Projeto finalizado para o exercício de regressão linear simples e múltipla usando a base `ALUGUEL_MOD12.csv`.

## Estrutura

- `data/ALUGUEL_MOD12.csv`: base original usada no exercício.
- `src/analise_regressao.py`: script reprodutível que gera métricas, gráficos e notebook.
- `Modulo_18_Regressao_Linear.ipynb`: notebook final com respostas, código e insights.
- `figures/`: gráficos gerados pela análise.
- `outputs/`: cópia dos artefatos finais.

## Principais resultados

| Modelo | R² treino | R² teste |
|---|---:|---:|
| Regressão linear simples (`Metragem`) | 0.3252 | 0.3384 |
| Regressão linear múltipla | 0.4361 | 0.4258 |

O modelo múltiplo apresentou melhor desempenho porque considera mais características do imóvel, além da metragem.

## Como executar

```bash
pip install pandas seaborn matplotlib scikit-learn nbformat tabulate plotly
python src/analise_regressao.py
```
