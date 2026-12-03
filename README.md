# Trabalho 05 — Comparação de classificadores supervisionados

Trabalho final de Estatística sobre Planejamento e Análise de Experimentos (DoE). O estudo compara Árvore de Decisão, Random Forest, SVM e k-NN na classificação das variedades de arroz Cammeo e Osmancik. A comparação usa validação cruzada estratificada e avalia F1 macro, acurácia e tempo de treinamento.

| Informação | Detalhes |
| --- | --- |
| **Instituição** | Universidade Federal do Piauí (UFPI), Campus Senador Helvídio Nunes de Barros |
| **Curso** | Bacharelado em Sistemas de Informação |
| **Disciplina** | Estatística |
| **Professor** | Evandro J. R. Silva |
| **Grupo (04)** | Luciano Sousa Barbosa, Pedro Henrique Silva Rodrigues e Tiago Lima de Moura |

- [Repositório no GitHub](https://github.com/phsrod/doe-classificadores-estatistica)
- [Apresentação de slides](https://docs.google.com/presentation/d/1lGr84jRF0OqOr47K0BeBCtUQ4q2cWcPh15xEJH6oeSE/edit?usp=sharing)
- [Relatório no Overleaf](https://www.overleaf.com/project/6b0a12e294937c8033a5de02/share#c0e644034902c2291873c905abca18e23d6a1f3b561696be)

## Árvore de arquivos

```text
.                                     # Raiz do repositório
├── .gitignore                        # Arquivos e pastas ignorados pelo Git
├── LICENSE                           # Licença do projeto
├── README.md                         # Guia de navegação do Trabalho 05
├── dataset/                          # Dados de entrada do experimento
│   └── Rice_Cammeo_Osmancik.arff     # Base de dados das variedades de arroz
├── docs/                             # Documentação do trabalho
│   ├── relatório/                    # Pasta reservada para o relatório
│   │    └── Relatorio_Estatistica_TrabalhoFinal_Grupo4.pdf # Relatório em PDF
│   └── slides/                       # Pasta reservada para a apresentação de slides
│        └── apresentacao_estatistica_classificadores_v3.pdf # Apresentação de slides em PDF
├── resultados/                       # Registros da execução do experimento
│   └── experimento/                  # Arquivos da execução usada nas análises
│       ├── ambiente.json             # Versões, hardware e parâmetros da execução
│       ├── resultados_brutos.csv     # Métricas por bloco e algoritmo
│       ├── resultados_grade.csv      # Avaliação das configurações de hiperparâmetros
│       └── tempos_brutos.csv         # Medições individuais de tempo de treinamento
├── saida/                            # Arquivos gerados pelas análises
│   ├── csv/                          # Tabelas em formato CSV
│   │   ├── anova_rm.csv              # Tabela da ANOVA de medidas repetidas
│   │   ├── decisao_teste_global.csv  # Escolha do teste global para cada métrica
│   │   ├── friedman.csv              # Tabela do teste de Friedman
│   │   ├── posthoc_pares.csv         # Comparações entre pares de algoritmos
│   │   ├── shapiro_wilk.csv          # Testes de normalidade de Shapiro–Wilk
│   │   ├── tabela_resumo.csv         # Estatísticas descritivas por algoritmo
│   │   └── testes_globais.csv        # Síntese dos testes globais por métrica
│   └── img/                          # Gráficos em formato PNG
│       ├── boxplots.png              # Distribuição das métricas por algoritmo
│       ├── ic_diferencas.png         # Intervalos de confiança das diferenças pareadas
│       ├── ic_medias.png             # Intervalos de confiança das médias
│       ├── pareado_por_bloco.png     # Comparação dos algoritmos dentro de cada bloco
│       └── residuos_hist_qq.png      # Histogramas e gráficos Q–Q dos resíduos
└── src/                              # Scripts Python
    ├── analise_exploratoria.py       # Análise descritiva e diagnóstico de normalidade
    ├── estudo_estatistico.py         # Testes de hipóteses e intervalos de confiança
    └── experimento.py                # Treinamento dos classificadores e coleta das métricas
```

## Onde encontrar cada etapa

| O que procurar | Onde está |
| --- | --- |
| Base de dados usada no experimento | [`dataset/Rice_Cammeo_Osmancik.arff`](dataset/Rice_Cammeo_Osmancik.arff) |
| Partições, busca de hiperparâmetros, treinamento e coleta das métricas | [`src/experimento.py`](src/experimento.py) |
| Estatísticas descritivas, diagnóstico de normalidade e gráficos exploratórios | [`src/analise_exploratoria.py`](src/analise_exploratoria.py) |
| Testes de hipóteses, comparações pareadas e intervalos de confiança | [`src/estudo_estatistico.py`](src/estudo_estatistico.py) |
| Registros por bloco e algoritmo, medições individuais de tempo, busca em grade e configuração do ambiente | [`resultados/experimento/`](resultados/experimento/) |
| Tabelas e gráficos organizados por formato | [`saida/csv/`](saida/csv/) e [`saida/img/`](saida/img/) |

## Como executar os scripts

Use o Python 3.13, registrado em [`ambiente.json`](resultados/experimento/ambiente.json). Na raiz do repositório, instale as dependências no seu ambiente Python e execute as duas análises sobre o CSV já disponível.

```sh
python -m pip install numpy pandas scipy scikit-learn matplotlib
python src/analise_exploratoria.py
python src/estudo_estatistico.py
```

As análises leem `resultados/experimento/resultados_brutos.csv` e gravam as tabelas CSV em `saida/csv/` e os gráficos PNG em `saida/img/`.

Para repetir a coleta, execute `python src/experimento.py`. Por padrão, o script grava os novos arquivos diretamente em `resultados/`. Para analisar a nova execução, ajuste `CAMINHO_DADOS` nos dois scripts de análise para apontar para `resultados/resultados_brutos.csv`.

## Licença

Este trabalho está sob a licença [GNU Lesser General Public License v2.1](LICENSE).
