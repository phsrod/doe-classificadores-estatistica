"""Análise exploratória: tabelas resumo, Shapiro-Wilk (resíduos e diferenças pareadas),
regra de decisão ANOVA x Friedman por resposta, e gráficos.
Entrada: resultados/experimento/resultados_brutos.csv (40 linhas: 10 blocos x 4 algoritmos)
Saídas: tabelas em saida/csv/ e gráficos em saida/img/.
"""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALPHA = 0.05
CAMINHO_DADOS = Path(__file__).resolve().parent.parent / "resultados" / "experimento" / "resultados_brutos.csv"
SAIDA = Path("saida")
SAIDA_CSV = SAIDA / "csv"
SAIDA_IMG = SAIDA / "img"
SAIDA_CSV.mkdir(parents=True, exist_ok=True)
SAIDA_IMG.mkdir(parents=True, exist_ok=True)

ORDEM = ["Arvore de Decisao", "Random Forest", "SVM", "k-NN"]
RESPOSTAS = {"f1_macro": "F1-score macro", "acuracia": "Acurácia", "tempo_ms": "Tempo de treinamento (ms)"}

df = pd.read_csv(CAMINHO_DADOS)
df["algoritmo"] = pd.Categorical(df["algoritmo"], categories=ORDEM, ordered=True)


def largo(resp):
    return df.pivot(index="bloco", columns="algoritmo", values=resp)[ORDEM]


def residuos(w):
    return w - w.mean(axis=0) - w.mean(axis=1).values[:, None] + w.values.mean()


# 1) Tabela resumo por algoritmo
linhas = []
for resp in RESPOSTAS:
    w = largo(resp)
    for alg in ORDEM:
        x = w[alg]
        linhas.append({
            "resposta": resp, "algoritmo": alg, "n": len(x), "media": x.mean(), "mediana": x.median(),
            "desvio": x.std(ddof=1), "minimo": x.min(), "q1": x.quantile(.25), "q3": x.quantile(.75),
            "maximo": x.max(), "assimetria": stats.skew(x, bias=False),
        })
resumo = pd.DataFrame(linhas)
resumo.to_csv(SAIDA_CSV / "tabela_resumo.csv", index=False)

# 2) Shapiro-Wilk + regra de decisão
res_sw, decisoes = [], []
for resp in RESPOSTAS:
    w = largo(resp)
    r = residuos(w)
    pv = {"residuos": stats.shapiro(r.values.ravel()).pvalue}
    for a, b in combinations(ORDEM, 2):
        pv[f"dif {a} - {b}"] = stats.shapiro(w[a] - w[b]).pvalue
    for k, v in pv.items():
        res_sw.append({"resposta": resp, "alvo": k, "p_shapiro": v, "rejeita": v < ALPHA})
    n_rej = sum(v < ALPHA for v in pv.values())
    decisoes.append({"resposta": resp, "n_testes": len(pv), "n_rejeicoes": n_rej,
                     "teste_global": "ANOVA" if n_rej == 0 else "Friedman"})
sw = pd.DataFrame(res_sw)
sw.to_csv(SAIDA_CSV / "shapiro_wilk.csv", index=False)
dec = pd.DataFrame(decisoes)
dec.to_csv(SAIDA_CSV / "decisao_teste_global.csv", index=False)

# 3) Gráficos
cores = ["#4C78A8", "#F58518", "#54A24B", "#B279A2"]
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
for a, (resp, nome) in zip(ax, RESPOSTAS.items()):
    w = largo(resp)
    bp = a.boxplot([w[c] for c in ORDEM], tick_labels=ORDEM, patch_artist=True)
    for p, c in zip(bp["boxes"], cores):
        p.set_facecolor(c); p.set_alpha(.6)
    a.set_title(nome); a.tick_params(axis="x", rotation=20)
    if resp == "tempo_ms":
        a.set_yscale("log")
plt.tight_layout(); plt.savefig(SAIDA_IMG / "boxplots.png", dpi=160); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
for a, (resp, nome) in zip(ax, RESPOSTAS.items()):
    w = largo(resp)
    for c, col in zip(ORDEM, cores):
        a.plot(w.index, w[c], marker="o", label=c, color=col)
    a.set_title(nome); a.set_xlabel("bloco")
    if resp == "tempo_ms":
        a.set_yscale("log")
ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(SAIDA_IMG / "pareado_por_bloco.png", dpi=160); plt.close()

fig, ax = plt.subplots(2, 3, figsize=(13, 7))
for j, resp in enumerate(RESPOSTAS):
    r = residuos(largo(resp)).values.ravel()
    t = RESPOSTAS[resp]
    ax[0, j].hist(r, bins=10, color="#4C78A8", alpha=.8); ax[0, j].set_title("Resíduos – " + t, fontsize=10)
    stats.probplot(r, dist="norm", plot=ax[1, j]); ax[1, j].set_title("Q-Q – " + t, fontsize=10)
plt.tight_layout(); plt.savefig(SAIDA_IMG / "residuos_hist_qq.png", dpi=160); plt.close()

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print("== RESUMO ==")
print(resumo.round(4).to_string(index=False))
print("\n== SHAPIRO (p) ==")
print(sw.round(4).to_string(index=False))
print("\n== DECISÃO ==")
print(dec.to_string(index=False))
