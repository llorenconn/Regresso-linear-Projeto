from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import nbformat as nbf
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
OUTPUT_DIR = ROOT / "outputs"
CSV_PATH = DATA_DIR / "ALUGUEL_MOD12.csv"

sns.set_theme(style="whitegrid", palette="deep")


def money(value: float) -> str:
    return f"R$ {value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fit_iqr_filter(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    bounds = []
    mask = pd.Series(True, index=df.index)

    for col in cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        col_mask = df[col].between(lower, upper)
        mask &= col_mask
        bounds.append(
            {
                "variavel": col,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "limite_inferior": lower,
                "limite_superior": upper,
                "outliers": int((~col_mask).sum()),
            }
        )

    return df.loc[mask].copy(), pd.DataFrame(bounds)


def save_chart(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def create_notebook(
    metrics: dict,
    describe_md: str,
    missing_md: str,
    dtypes_md: str,
    corr_md: str,
    outlier_md: str,
    coeff_simple_md: str,
    coeff_multi_md: str,
) -> None:
    nb = nbf.v4.new_notebook()
    code_imports = """import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_csv("data/ALUGUEL_MOD12.csv", delimiter=';')
df.head(10)"""

    cells = [
        nbf.v4.new_markdown_cell("# Módulo 18 - Pratique: Regressão Linear\n\nProjeto completo de regressão linear simples e múltipla para previsão de `Valor_Aluguel`."),
        nbf.v4.new_markdown_cell("## 1. Primeira etapa de pré-processamento"),
        nbf.v4.new_code_cell(code_imports),
        nbf.v4.new_markdown_cell("### 1A. Tipos de dados\n\n" + dtypes_md),
        nbf.v4.new_code_cell("df.info()\ndf.dtypes"),
        nbf.v4.new_markdown_cell("### 1B. Dados faltantes\n\n" + missing_md),
        nbf.v4.new_code_cell("df.isna().sum()"),
        nbf.v4.new_markdown_cell("## 2. Segunda etapa de pré-processamento"),
        nbf.v4.new_markdown_cell("### 2A. Describe\n\n" + describe_md),
        nbf.v4.new_code_cell("df.describe().T"),
        nbf.v4.new_markdown_cell("### 2B. Tratamento de outliers\n\n" + outlier_md),
        nbf.v4.new_code_cell(
            """colunas_outliers = ['Valor_Aluguel', 'Metragem']

def remover_outliers_iqr(base, colunas):
    base_filtrada = base.copy()
    for coluna in colunas:
        q1 = base_filtrada[coluna].quantile(0.25)
        q3 = base_filtrada[coluna].quantile(0.75)
        iqr = q3 - q1
        limite_inferior = q1 - 1.5 * iqr
        limite_superior = q3 + 1.5 * iqr
        base_filtrada = base_filtrada[
            (base_filtrada[coluna] >= limite_inferior) &
            (base_filtrada[coluna] <= limite_superior)
        ]
    return base_filtrada

df_modelo = remover_outliers_iqr(df, colunas_outliers)
df.shape, df_modelo.shape"""
        ),
        nbf.v4.new_markdown_cell("### 2C. Análise bivariada\n\nForam usados quatro gráficos para observar relações entre as variáveis."),
        nbf.v4.new_code_cell(
            """fig, axes = plt.subplots(2, 2, figsize=(14, 10))
sns.scatterplot(data=df_modelo, x='Metragem', y='Valor_Aluguel', ax=axes[0, 0])
sns.boxplot(data=df_modelo, x='N_Quartos', y='Valor_Aluguel', ax=axes[0, 1])
sns.scatterplot(data=df_modelo, x='Valor_Condominio', y='Valor_Aluguel', ax=axes[1, 0])
sns.boxplot(data=df_modelo, x='N_Vagas', y='Valor_Aluguel', ax=axes[1, 1])
plt.tight_layout()
plt.show()"""
        ),
        nbf.v4.new_markdown_cell(
            "Insights da análise bivariada:\n\n"
            "- A relação entre `Metragem` e `Valor_Aluguel` é positiva: imóveis maiores tendem a custar mais.\n"
            "- O valor de condomínio também cresce junto com o aluguel, mas com dispersão maior.\n"
            "- Imóveis com mais vagas e mais quartos tendem a ter aluguel maior, embora as categorias tenham bastante variação interna.\n"
            "- A dispersão indica que uma regressão simples com apenas `Metragem` explica parte do preço, mas não toda a variação."
        ),
        nbf.v4.new_markdown_cell("## 3. Terceira etapa de pré-processamento"),
        nbf.v4.new_markdown_cell("### 3A. Correlação\n\n" + corr_md),
        nbf.v4.new_code_cell(
            """corr = df_modelo.corr(numeric_only=True)
plt.figure(figsize=(10, 7))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
plt.show()
corr['Valor_Aluguel'].sort_values(ascending=False)"""
        ),
        nbf.v4.new_markdown_cell("### 3B. Separação treino e teste"),
        nbf.v4.new_code_cell(
            """X = df_modelo.drop(columns=['Valor_Aluguel'])
y = df_modelo['Valor_Aluguel']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

X_train.shape, X_test.shape, y_train.shape, y_test.shape"""
        ),
        nbf.v4.new_markdown_cell("## 4. Regressão linear simples"),
        nbf.v4.new_markdown_cell("### 4A. Modelo simples com `Metragem`"),
        nbf.v4.new_code_cell(
            """modelo_simples = LinearRegression()
modelo_simples.fit(X_train[['Metragem']], y_train)"""
        ),
        nbf.v4.new_markdown_cell("### 4B. Intercepto, coeficiente e equação\n\n" + coeff_simple_md),
        nbf.v4.new_code_cell(
            """print('Intercepto:', modelo_simples.intercept_)
print('Coeficiente:', modelo_simples.coef_[0])
print(f"Equação: Valor_Aluguel = {modelo_simples.intercept_:.2f} + {modelo_simples.coef_[0]:.2f} * Metragem")"""
        ),
        nbf.v4.new_markdown_cell(
            f"### 4C. R² de treinamento\n\nO R² no treino foi **{metrics['simple_train_r2']:.4f}**. "
            "Esse resultado mostra que a metragem sozinha explica uma parte relevante do aluguel, mas ainda deixa bastante variação sem explicação."
        ),
        nbf.v4.new_code_cell("r2_treino_simples = modelo_simples.score(X_train[['Metragem']], y_train)\nr2_treino_simples"),
        nbf.v4.new_markdown_cell("### 4D. Reta de regressão\n\nA reta acompanha a tendência geral, mas a dispersão dos pontos confirma que outros atributos do imóvel também influenciam o preço."),
        nbf.v4.new_code_cell(
            """plt.figure(figsize=(9, 6))
sns.scatterplot(x=X_train['Metragem'], y=y_train, alpha=0.65)
ordem = X_train['Metragem'].sort_values()
plt.plot(ordem, modelo_simples.predict(pd.DataFrame({'Metragem': ordem})), color='red')
plt.xlabel('Metragem')
plt.ylabel('Valor_Aluguel')
plt.title('Regressão linear simples: Valor_Aluguel x Metragem')
plt.show()"""
        ),
        nbf.v4.new_markdown_cell(
            f"### 4E e 4F. Aplicação na base de teste\n\nO R² no teste foi **{metrics['simple_test_r2']:.4f}**. "
            "Como treino e teste ficaram próximos, não há sinal forte de superajuste. O modelo simples generaliza de forma razoável, "
            "mas sua capacidade explicativa é limitada porque usa apenas uma variável."
        ),
        nbf.v4.new_code_cell(
            """X_test_simples = X_test[['Metragem']]
previsoes_simples = modelo_simples.predict(X_test_simples)
r2_teste_simples = modelo_simples.score(X_test_simples, y_test)
print("Coeficiente de Determinação (R²) nos Dados de Teste:", r2_teste_simples)"""
        ),
        nbf.v4.new_markdown_cell("## 5. Regressão linear múltipla"),
        nbf.v4.new_markdown_cell("### 5A e 5B. Modelo múltiplo com todas as variáveis independentes"),
        nbf.v4.new_code_cell(
            """modelo_multiplo = LinearRegression()
modelo_multiplo.fit(X_train, y_train)"""
        ),
        nbf.v4.new_markdown_cell("### 5C. R² de treinamento\n\n" + f"O R² de treino da regressão múltipla foi **{metrics['multi_train_r2']:.4f}**, maior que o modelo simples."),
        nbf.v4.new_code_cell("r2_treino_multiplo = modelo_multiplo.score(X_train, y_train)\nr2_treino_multiplo"),
        nbf.v4.new_markdown_cell("### Coeficientes do modelo múltiplo\n\n" + coeff_multi_md),
        nbf.v4.new_code_cell("pd.DataFrame({'Variavel': X_train.columns, 'Coeficiente': modelo_multiplo.coef_})"),
        nbf.v4.new_markdown_cell(
            f"### 5D. Aplicação na base de teste\n\nO R² de teste da regressão múltipla foi **{metrics['multi_test_r2']:.4f}**."
        ),
        nbf.v4.new_code_cell(
            """previsoes_multiplo = modelo_multiplo.predict(X_test)
r2_teste_multiplo = modelo_multiplo.score(X_test, y_test)
print("Coeficiente de Determinação (R²) nos Dados de Teste:", r2_teste_multiplo)"""
        ),
        nbf.v4.new_markdown_cell(
            "### 5E. Comparação final\n\n"
            f"- Regressão simples: R² treino = **{metrics['simple_train_r2']:.4f}** e R² teste = **{metrics['simple_test_r2']:.4f}**.\n"
            f"- Regressão múltipla: R² treino = **{metrics['multi_train_r2']:.4f}** e R² teste = **{metrics['multi_test_r2']:.4f}**.\n\n"
            "O modelo múltiplo parece melhor porque usa mais informações relevantes do imóvel, como condomínio, quartos, banheiros, suítes e vagas. "
            "Isso reduz a parcela da variação do aluguel que ficava sem explicação no modelo com apenas metragem."
        ),
    ]

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }

    for path in [ROOT / "Modulo_18_Regressao_Linear.ipynb", OUTPUT_DIR / "Modulo_18_Regressao_Linear.ipynb"]:
        with path.open("w", encoding="utf-8") as f:
            nbf.write(nb, f)


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(CSV_PATH, delimiter=";")
    df_modelo, outlier_table = fit_iqr_filter(df, ["Valor_Aluguel", "Metragem"])

    X = df_modelo.drop(columns=["Valor_Aluguel"])
    y = df_modelo["Valor_Aluguel"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    simple = LinearRegression()
    simple.fit(X_train[["Metragem"]], y_train)
    simple_train_r2 = simple.score(X_train[["Metragem"]], y_train)
    simple_test_r2 = simple.score(X_test[["Metragem"]], y_test)

    multi = LinearRegression()
    multi.fit(X_train, y_train)
    multi_train_r2 = multi.score(X_train, y_train)
    multi_test_r2 = multi.score(X_test, y_test)

    predictions = pd.DataFrame(
        {
            "y_real": y_test,
            "previsao_simples": simple.predict(X_test[["Metragem"]]),
            "previsao_multipla": multi.predict(X_test),
        }
    )
    predictions["erro_simples"] = predictions["y_real"] - predictions["previsao_simples"]
    predictions["erro_multiplo"] = predictions["y_real"] - predictions["previsao_multipla"]
    predictions.to_csv(OUTPUT_DIR / "previsoes_teste.csv", index=False)

    corr = df_modelo.corr(numeric_only=True)
    target_corr = corr["Valor_Aluguel"].sort_values(ascending=False)
    strongest = target_corr.drop("Valor_Aluguel").abs().sort_values(ascending=False).head(3)

    plt.figure(figsize=(9, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.4)
    plt.title("Mapa de correlação")
    save_chart(FIG_DIR / "correlacao.png")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    sns.scatterplot(data=df_modelo, x="Metragem", y="Valor_Aluguel", ax=axes[0, 0], alpha=0.7)
    axes[0, 0].set_title("Aluguel x Metragem")
    sns.boxplot(data=df_modelo, x="N_Quartos", y="Valor_Aluguel", ax=axes[0, 1])
    axes[0, 1].set_title("Aluguel por número de quartos")
    sns.scatterplot(data=df_modelo, x="Valor_Condominio", y="Valor_Aluguel", ax=axes[1, 0], alpha=0.7)
    axes[1, 0].set_title("Aluguel x Condomínio")
    sns.boxplot(data=df_modelo, x="N_Vagas", y="Valor_Aluguel", ax=axes[1, 1])
    axes[1, 1].set_title("Aluguel por número de vagas")
    save_chart(FIG_DIR / "analise_bivariada.png")

    plt.figure(figsize=(9, 6))
    sns.scatterplot(x=X_train["Metragem"], y=y_train, alpha=0.65)
    ordem = X_train["Metragem"].sort_values()
    reta = simple.predict(pd.DataFrame({"Metragem": ordem}))
    plt.plot(ordem, reta, color="red", linewidth=2)
    plt.title("Reta de regressão linear simples")
    plt.xlabel("Metragem")
    plt.ylabel("Valor_Aluguel")
    save_chart(FIG_DIR / "reta_regressao_simples.png")

    plt.figure(figsize=(9, 6))
    sns.scatterplot(x=y_test, y=multi.predict(X_test), alpha=0.7)
    min_v = min(y_test.min(), multi.predict(X_test).min())
    max_v = max(y_test.max(), multi.predict(X_test).max())
    plt.plot([min_v, max_v], [min_v, max_v], color="red", linewidth=2)
    plt.title("Regressão múltipla: valores reais x previstos")
    plt.xlabel("Valor real")
    plt.ylabel("Valor previsto")
    save_chart(FIG_DIR / "real_vs_previsto_multiplo.png")

    metrics = {
        "rows_original": int(df.shape[0]),
        "rows_model": int(df_modelo.shape[0]),
        "removed_rows": int(df.shape[0] - df_modelo.shape[0]),
        "simple_intercept": float(simple.intercept_),
        "simple_coef_metragem": float(simple.coef_[0]),
        "simple_train_r2": float(simple_train_r2),
        "simple_test_r2": float(simple_test_r2),
        "multi_intercept": float(multi.intercept_),
        "multi_train_r2": float(multi_train_r2),
        "multi_test_r2": float(multi_test_r2),
        "strongest_correlations": strongest.to_dict(),
    }

    with (OUTPUT_DIR / "metricas_modelos.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    dtypes_md = df.dtypes.astype(str).to_frame("tipo").to_markdown()
    missing = df.isna().sum().to_frame("faltantes")
    missing["percentual"] = (missing["faltantes"] / len(df) * 100).round(2)
    missing_md = (
        missing.to_markdown()
        + "\n\nNão foram encontrados dados faltantes. Por isso, não foi necessário substituir ou remover registros por ausência de informação."
    )
    describe_md = df.describe().T.round(2).to_markdown()
    outlier_md = (
        outlier_table.round(2).to_markdown(index=False)
        + f"\n\nFoi usado o método do intervalo interquartil (IQR) em `Valor_Aluguel` e `Metragem`, removendo {metrics['removed_rows']} registros. "
        "Escolhi remover esses pontos porque são extremos capazes de distorcer a reta de regressão, principalmente em uma base didática. "
        "Em um projeto de produção, eu validaria esses imóveis extremos com a área de negócio antes da remoção definitiva."
    )
    corr_md = (
        target_corr.round(3).to_markdown()
        + "\n\nAs variáveis mais fortes para explicar o aluguel, em módulo, foram: "
        + ", ".join([f"`{idx}` ({val:.3f})" for idx, val in strongest.items()])
        + "."
    )
    coeff_simple_md = (
        f"Intercepto: **{simple.intercept_:.2f}**. Coeficiente da metragem: **{simple.coef_[0]:.2f}**.\n\n"
        f"Equação da reta: `Valor_Aluguel = {simple.intercept_:.2f} + {simple.coef_[0]:.2f} * Metragem`.\n\n"
        f"Interpretação: mantendo apenas essa variável no modelo, cada metro quadrado adicional aumenta o aluguel previsto em aproximadamente **{money(simple.coef_[0])}**."
    )
    coeff_multi = pd.DataFrame({"Variavel": X_train.columns, "Coeficiente": multi.coef_})
    coeff_multi_md = (
        f"Intercepto: **{multi.intercept_:.2f}**.\n\n"
        + coeff_multi.round(4).to_markdown(index=False)
    )

    create_notebook(metrics, describe_md, missing_md, dtypes_md, corr_md, outlier_md, coeff_simple_md, coeff_multi_md)

    readme = f"""# Módulo 18 - Pratique: Regressão Linear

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
| Regressão linear simples (`Metragem`) | {simple_train_r2:.4f} | {simple_test_r2:.4f} |
| Regressão linear múltipla | {multi_train_r2:.4f} | {multi_test_r2:.4f} |

O modelo múltiplo apresentou melhor desempenho porque considera mais características do imóvel, além da metragem.

## Como executar

```bash
pip install pandas seaborn matplotlib scikit-learn nbformat tabulate plotly
python src/analise_regressao.py
```
"""
    (ROOT / "README.md").write_text(readme, encoding="utf-8")
    (OUTPUT_DIR / "README.md").write_text(readme, encoding="utf-8")

    report = f"""# Relatório final - Módulo 18

## Pré-processamento

A base possui {df.shape[0]} linhas e {df.shape[1]} colunas. Não foram encontrados dados faltantes.

Foram removidos {metrics['removed_rows']} registros pelo método IQR nas variáveis `Valor_Aluguel` e `Metragem`, ficando {df_modelo.shape[0]} linhas para modelagem.

## Correlação

As variáveis com maior força de correlação com `Valor_Aluguel` foram: {", ".join([f"{idx} ({val:.3f})" for idx, val in strongest.items()])}.

## Modelos

Regressão simples:
- Equação: `Valor_Aluguel = {simple.intercept_:.2f} + {simple.coef_[0]:.2f} * Metragem`
- R² treino: {simple_train_r2:.4f}
- R² teste: {simple_test_r2:.4f}

Regressão múltipla:
- R² treino: {multi_train_r2:.4f}
- R² teste: {multi_test_r2:.4f}

## Conclusão

O modelo de regressão múltipla é o melhor entre os dois, pois apresentou maior R² tanto no treino quanto no teste. Isso ocorreu porque o aluguel não depende apenas da metragem; variáveis como condomínio, quartos, banheiros, suítes e vagas também ajudam a explicar o preço.
"""
    (OUTPUT_DIR / "relatorio_final.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
