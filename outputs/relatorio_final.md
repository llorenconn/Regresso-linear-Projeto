# Relatório final - Módulo 18

## Pré-processamento

A base possui 7203 linhas e 7 colunas. Não foram encontrados dados faltantes.

Foram removidos 970 registros pelo método IQR nas variáveis `Valor_Aluguel` e `Metragem`, ficando 6233 linhas para modelagem.

## Correlação

As variáveis com maior força de correlação com `Valor_Aluguel` foram: Metragem (0.573), Valor_Condominio (0.541), N_Vagas (0.479).

## Modelos

Regressão simples:
- Equação: `Valor_Aluguel = 600.57 + 21.03 * Metragem`
- R² treino: 0.3252
- R² teste: 0.3384

Regressão múltipla:
- R² treino: 0.4361
- R² teste: 0.4258

## Conclusão

O modelo de regressão múltipla é o melhor entre os dois, pois apresentou maior R² tanto no treino quanto no teste. Isso ocorreu porque o aluguel não depende apenas da metragem; variáveis como condomínio, quartos, banheiros, suítes e vagas também ajudam a explicar o preço.
