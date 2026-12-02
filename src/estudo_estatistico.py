"""Estudo estatístico (alpha = 5%).
Regra a priori (por resposta, decidida na exploratória):
  F1 e acurácia  -> ANOVA de medidas repetidas (GG) principal; Friedman como sensibilidade
  tempo          -> Friedman principal (ANOVA não aplicada); post-hoc Wilcoxon exato + Holm
Entrada: resultados/experimento/resultados_brutos.csv
Saídas: tabelas em saida/csv/ e gráficos em saida/img/.
"""
from itertools import combinations, product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALPHA = 0.05
SEED = 42
NPERM = 99_999
NBOOT = 10_000
CAMINHO_DADOS = Path(__file__).resolve().parent.parent / "resultados" / "experimento" / "resultados_brutos.csv"
SAIDA = Path("saida")
SAIDA_CSV = SAIDA / "csv"
SAIDA_IMG = SAIDA / "img"
SAIDA_CSV.mkdir(parents=True, exist_ok=True)
SAIDA_IMG.mkdir(parents=True, exist_ok=True)

ORDEM = ["Arvore de Decisao", "Random Forest", "SVM", "k-NN"]
RESP = {"f1_macro": "F1-score macro", "acuracia": "Acurácia", "tempo_ms": "Tempo de treinamento (ms)"}
PRINCIPAL = {"f1_macro": "ANOVA", "acuracia": "ANOVA", "tempo_ms": "Friedman"}

df = pd.read_csv(CAMINHO_DADOS)


def largo(resp):
    return df.pivot(index="bloco", columns="algoritmo", values=resp)[ORDEM]


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    ordem = np.argsort(p)
    aj = np.empty(m)
    mx = 0.0
    for i, idx in enumerate(ordem):
        mx = max(mx, (m - i) * p[idx])
        aj[idx] = min(1.0, mx)
    return aj


# ---------------- ANOVA de medidas repetidas (Mauchly + Greenhouse-Geisser) ----------------
def anova_rm(w):
    Y = w.values
    n, k = Y.shape
    gm = Y.mean()
    ss_alg = n * ((Y.mean(0) - gm) ** 2).sum()
    ss_blo = k * ((Y.mean(1) - gm) ** 2).sum()
    ss_tot = ((Y - gm) ** 2).sum()
    ss_err = ss_tot - ss_alg - ss_blo
    df1, df2 = k - 1, (k - 1) * (n - 1)
    F = (ss_alg / df1) / (ss_err / df2)
    p = stats.f.sf(F, df1, df2)
    # esfericidade
    H = np.linalg.qr(np.vstack([np.ones(k), np.eye(k)[:k - 1]]).T)[0][:, 1:].T  # (k-1) x k, contrastes ortonormais
    S = H @ np.cov(Y, rowvar=False) @ H.T
    W = np.linalg.det(S) / (np.trace(S) / (k - 1)) ** (k - 1)
    f = (2 * (k - 1) ** 2 + (k - 1) + 2) / (6 * (k - 1) * (n - 1))
    chi = -(n - 1) * (1 - f) * np.log(W)
    dfm = k * (k - 1) / 2 - 1
    p_mauchly = stats.chi2.sf(chi, dfm)
    eps = np.trace(S) ** 2 / ((k - 1) * np.trace(S @ S))
    p_gg = stats.f.sf(F, df1 * eps, df2 * eps)
    return dict(SQ_algoritmo=ss_alg, SQ_bloco=ss_blo, SQ_erro=ss_err, gl1=df1, gl2=df2, F=F, p=p,
                mauchly_W=W, p_mauchly=p_mauchly, eps_GG=eps, p_GG=p_gg,
                eta2_parcial=ss_alg / (ss_alg + ss_err))


# ---------------- Friedman com permutações dentro dos blocos ----------------
def friedman_perm(w, rng):
    R = np.apply_along_axis(stats.rankdata, 1, w.values)  # postos médios nos empates
    n, k = R.shape

    def estat(Rm):
        s = Rm.sum(axis=-2)  # soma por algoritmo
        return 12.0 / (n * k * (k + 1)) * (s ** 2).sum(axis=-1) - 3.0 * n * (k + 1)

    obs = estat(R)
    perm = np.argsort(rng.random((NPERM, n, k)), axis=2)
    Rp = np.take_along_axis(np.broadcast_to(R, (NPERM, n, k)), perm, axis=2)
    sp = estat(Rp)
    p = (1 + np.sum(sp >= obs - 1e-12)) / (NPERM + 1)
    kendall = obs / (n * (k - 1))
    return dict(chi2=obs, p_perm=p, p_chi2=stats.chi2.sf(obs, k - 1), W_Kendall=kendall,
                postos_medios=dict(zip(w.columns, R.mean(0).round(3))))


# ---------------- Pares ----------------
def wilcoxon_exato(d):
    d = np.asarray(d, float)
    d = d[d != 0]
    m = len(d)
    if m == 0:
        return 1.0
    r = stats.rankdata(np.abs(d))
    tobs = r[d > 0].sum()
    esp = r.sum() / 2
    sinais = np.array(list(product([0, 1], repeat=m)))
    t = (sinais * r).sum(axis=1)
    return float(np.mean(np.abs(t - esp) >= abs(tobs - esp) - 1e-12))


def pares(w, usar_t, rng):
    n = len(w)
    linhas = []
    idx_boot = rng.integers(0, n, size=(NBOOT, n))
    for a, b in combinations(ORDEM, 2):
        d = (w[a] - w[b]).values
        sd = d.std(ddof=1)
        dz = d.mean() / sd if sd > 0 else np.nan
        bm = d[idx_boot].mean(axis=1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        p_t = stats.ttest_rel(w[a], w[b]).pvalue
        p_w = wilcoxon_exato(d)
        linhas.append(dict(par=f"{a} - {b}", dif_media=d.mean(), dz=dz, ic95_inf=lo, ic95_sup=hi,
                           p_bruto=p_t if usar_t else p_w))
    out = pd.DataFrame(linhas)
    out["p_holm"] = holm(out["p_bruto"])
    out["sig_holm"] = out["p_holm"] < ALPHA
    out["teste"] = "t pareado" if usar_t else "Wilcoxon exato"
    return out


rng = np.random.default_rng(SEED)
tab_anova, tab_fried, tab_pares = [], [], []
for resp in RESP:
    w = largo(resp)  # escala original
    if PRINCIPAL[resp] == "ANOVA":
        r = anova_rm(w)
        r.update(resposta=resp)
        tab_anova.append(r)
        pa = pares(w, usar_t=True, rng=rng)
        pa["resposta"] = resp
        tab_pares.append(pa)
    f = friedman_perm(w, rng)
    f.update(resposta=resp, papel="principal" if PRINCIPAL[resp] == "Friedman" else "sensibilidade")
    tab_fried.append(f)
    if PRINCIPAL[resp] == "Friedman":
        pa = pares(w, usar_t=False, rng=rng)
        pa["resposta"] = resp
        tab_pares.append(pa)

anova = pd.DataFrame(tab_anova)
fried = pd.DataFrame(tab_fried)
pares_df = pd.concat(tab_pares, ignore_index=True)

# Holm entre respostas: acurácia (ANOVA, p_GG) e tempo (Friedman); F1 avaliado direto a 5%
glob = []
for resp in RESP:
    if PRINCIPAL[resp] == "ANOVA":
        p = float(anova.loc[anova.resposta == resp, "p_GG"].iloc[0])
    else:
        p = float(fried.loc[(fried.resposta == resp) & (fried.papel == "principal"), "p_perm"].iloc[0])
    glob.append(dict(resposta=resp, teste_principal=PRINCIPAL[resp], p_principal=p))
glob = pd.DataFrame(glob)
sec = glob["resposta"].isin(["acuracia", "tempo_ms"])
glob["p_ajustado_holm"] = np.where(sec, np.nan, np.nan)
glob.loc[sec, "p_ajustado_holm"] = holm(glob.loc[sec, "p_principal"])
glob["rejeita_H0_5pct"] = np.where(sec, glob["p_ajustado_holm"], glob["p_principal"]) < ALPHA

anova.to_csv(SAIDA_CSV / "anova_rm.csv", index=False)
fried.drop(columns="postos_medios").to_csv(SAIDA_CSV / "friedman.csv", index=False)
pares_df.to_csv(SAIDA_CSV / "posthoc_pares.csv", index=False)
glob.to_csv(SAIDA_CSV / "testes_globais.csv", index=False)

# ---------------- Gráficos ----------------
cores = ["#4C78A8", "#F58518", "#54A24B", "#B279A2"]
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
for a, resp in zip(ax, RESP):
    w = largo(resp)
    m = w.mean()
    ep = w.std(ddof=1) / np.sqrt(len(w))
    h = ep * stats.t.ppf(0.975, len(w) - 1)
    a.errorbar(range(4), m, yerr=h, fmt="o", capsize=4, color="#333")
    if resp == "tempo_ms":
        a.set_yscale("log")  # apenas a escala do eixo, para legibilidade
        a.set_title("Tempo (ms) – média e IC 95% (eixo log)")
    else:
        a.set_title(RESP[resp] + " – média e IC 95%")
    a.set_xticks(range(4)); a.set_xticklabels(ORDEM, rotation=20)
plt.tight_layout(); plt.savefig(SAIDA_IMG / "ic_medias.png", dpi=160); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for a, resp in zip(ax, RESP):
    s = pares_df[pares_df.resposta == resp].reset_index(drop=True)
    y = np.arange(len(s))[::-1]
    a.errorbar(s.dif_media, y, xerr=[s.dif_media - s.ic95_inf, s.ic95_sup - s.dif_media], fmt="o", capsize=3, color="#333")
    a.axvline(0, color="red", lw=1, ls="--")
    a.set_yticks(y); a.set_yticklabels(s.par, fontsize=7)
    a.set_title(RESP[resp] + "" + " – dif. média, IC bootstrap 95%", fontsize=9)
plt.tight_layout(); plt.savefig(SAIDA_IMG / "ic_diferencas.png", dpi=160); plt.close()

pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30)
print("== ANOVA RM =="); print(anova.round(5).to_string(index=False))
print("\n== FRIEDMAN =="); print(fried.to_string(index=False))
print("\n== GLOBAIS =="); print(glob.round(5).to_string(index=False))
print("\n== PARES =="); print(pares_df.round(5).to_string(index=False))
