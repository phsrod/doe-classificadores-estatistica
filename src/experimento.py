#!/usr/bin/env python3
"""
Experimento: comparação de algoritmos de classificação supervisionada
Base: UCI Rice (Cammeo and Osmancik), id 545 -- 3810 amostras, 7 atributos.

Desenho (conforme Parcial 01):
  * Fator: algoritmo (Árvore de Decisão, Random Forest, SVM-RBF, k-NN)
  * Blocos: validação cruzada externa estratificada de 10 dobras. Em cada
    bloco, uma dobra (381 registros) é o conjunto de teste e as outras 9
    (3429 registros) são o treino. Os testes dos blocos são disjuntos; os
    treinos se sobrepõem (8/9 em comum). Mesmas partições para os 4 algoritmos.
  * Hiperparâmetros: busca em grade (12 configurações por algoritmo),
    CV estratificada de 5 dobras, critério F1 macro, refit no treino do bloco.
  * Tempo de treino: 1 ajuste de aquecimento + 20 ajustes cronometrados com
    time.perf_counter_ns(); resposta = mediana (ms). Uma única thread.
    O primeiro ajuste cronometrado gera as predições de teste.
  * Aleatorização: ordem dos algoritmos sorteada dentro de cada bloco;
    sementes registradas (SEMENTE_BASE + índice do bloco).

Uso: ajuste as variáveis da seção "PARÂMETROS" abaixo e execute
    python experimento.py

Saídas (pasta PASTA_SAIDA):
    resultados_brutos.csv  : 1 linha por (bloco, algoritmo)
    tempos_brutos.csv      : as 20 medições de tempo de cada (bloco, algoritmo)
    resultados_grade.csv   : F1 da validação cruzada das 12 configurações de cada
                             (bloco, algoritmo), com a escolhida marcada
    ambiente.json          : versões, hardware, parâmetros
"""
import gc
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

# Uma única thread em bibliotecas numéricas (antes de importar numpy/sklearn)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ============================== PARÂMETROS ==============================
RAIZ_PROJETO = Path(__file__).resolve().parent.parent
CAMINHO_DADOS = RAIZ_PROJETO / "dataset" / "Rice_Cammeo_Osmancik.arff"  # .arff/.xlsx/.csv; None = baixa via ucimlrepo
PASTA_SAIDA = RAIZ_PROJETO / "resultados"
SEMENTE_BASE = 42
N_BLOCOS = 10           # dobras da validação cruzada externa (= número de blocos)
N_MEDICOES = 20         # medições de tempo por (bloco, algoritmo)
N_DOBRAS = 5            # dobras da validação cruzada na busca em grade
MODO_TESTE = False      # True = dados sintéticos e 3 medições (só para verificar o código)
# ========================================================================


# --------------------------------------------------------------------------
# Algoritmos e grades (12 configurações cada)
# As combinações são listadas da mais simples para a mais complexa: em caso
# de empate no F1 do CV, o GridSearchCV escolhe a primeira (a mais simples).
# --------------------------------------------------------------------------
def definir_algoritmos(semente):
    """Retorna {nome: (estimador, grade)}. Semente fixa p/ algoritmos aleatórios."""
    algoritmos = {
        "Arvore de Decisao": (
            DecisionTreeClassifier(random_state=semente),
            {"max_depth": [3, 5, 10],
             "min_samples_leaf": [5, 1],
             "criterion": ["gini", "entropy"]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=semente, n_jobs=1),
            {"n_estimators": [100, 300],
             "max_depth": [5, 10, None],
             "min_samples_leaf": [3, 1]},
        ),
        "SVM": (
            Pipeline([("padroniza", StandardScaler()),
                      ("clf", SVC(kernel="rbf"))]),   # probability=False (padrão)
            {"clf__C": [0.1, 1, 10, 100],
             "clf__gamma": [0.01, 0.1, 1]},
        ),
        "k-NN": (
            Pipeline([("padroniza", StandardScaler()),
                      ("clf", KNeighborsClassifier())]),
            {"clf__n_neighbors": [3, 5, 7, 9, 11, 15],
             "clf__weights": ["uniform", "distance"]},
        ),
    }
    for nome, (_, grade) in algoritmos.items():
        n = int(np.prod([len(v) for v in grade.values()]))
        assert n == 12, f"{nome}: grade com {n} configurações (esperado 12)"
    return algoritmos


# --------------------------------------------------------------------------
# Dados
# --------------------------------------------------------------------------
def carregar_dados(caminho=None, sintetico=False):
    """Retorna (X: DataFrame, y: np.array de 0/1)."""
    if sintetico:
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=3810, n_features=7, n_informative=5,
                                   n_redundant=2, weights=[0.572, 0.428],
                                   class_sep=1.0, flip_y=0.03, random_state=0)
        return pd.DataFrame(X, columns=[f"x{i}" for i in range(7)]), y

    if caminho is None:
        from ucimlrepo import fetch_ucirepo
        d = fetch_ucirepo(id=545)
        X, y = d.data.features, d.data.targets.iloc[:, 0]
    else:
        ext = Path(caminho).suffix.lower()
        if ext in (".xlsx", ".xls"):
            df = pd.read_excel(caminho)
        elif ext == ".csv":
            df = pd.read_csv(caminho)
        elif ext == ".arff":
            from scipy.io import arff
            df = pd.DataFrame(arff.loadarff(caminho)[0])
            for c in df.columns:
                if df[c].dtype == object:
                    df[c] = df[c].str.decode("utf-8")
        else:
            sys.exit(f"Formato não suportado: {ext}")
        X, y = df.iloc[:, :-1], df.iloc[:, -1]
    y = pd.Series(y).astype(str).str.strip()
    classes = sorted(y.unique())
    assert len(classes) == 2, f"Esperadas 2 classes, achei {classes}"
    return X.reset_index(drop=True).astype(float), (y == classes[1]).astype(int).to_numpy()


def criar_blocos(y, semente):
    """Dobras de teste de uma validação cruzada estratificada (testes disjuntos)."""
    skf = StratifiedKFold(n_splits=N_BLOCOS, shuffle=True, random_state=semente)
    return [idx for _, idx in skf.split(np.zeros(len(y)), y)]


# --------------------------------------------------------------------------
# Execução
# --------------------------------------------------------------------------
def cronometrar(modelo, Xtr, ytr, n_medicoes):
    """Aquecimento + n medições de fit. Retorna (tempos_ms, modelo do 1o ajuste)."""
    clone(modelo).fit(Xtr, ytr)                      # aquecimento (descartado)
    tempos, primeiro = [], None
    for i in range(n_medicoes):
        m = clone(modelo)
        gc.collect()
        gc.disable()
        t0 = time.perf_counter_ns()
        m.fit(Xtr, ytr)
        t1 = time.perf_counter_ns()
        gc.enable()
        tempos.append((t1 - t0) / 1e6)
        if i == 0:
            primeiro = m
    return tempos, primeiro


def rodar_bloco(b, idx_bloco, X, y, n_medicoes, log):
    semente = SEMENTE_BASE + b
    # teste = dobra do bloco; treino = todas as demais dobras
    idx_teste = np.asarray(idx_bloco)
    idx_treino = np.setdiff1d(np.arange(len(y)), idx_teste)
    assert len(np.intersect1d(idx_treino, idx_teste)) == 0
    assert len(idx_treino) + len(idx_teste) == len(y)
    Xtr, ytr = X.iloc[idx_treino].reset_index(drop=True), y[idx_treino]
    Xte, yte = X.iloc[idx_teste].reset_index(drop=True), y[idx_teste]

    algoritmos = definir_algoritmos(semente)
    ordem = list(algoritmos)
    random.Random(semente).shuffle(ordem)           # ordem aleatória por bloco
    log(f"  bloco {b + 1:02d}: treino={len(Xtr)} teste={len(Xte)} ordem = {ordem}")

    # mesma CV para os 4 algoritmos dentro do bloco
    cv = StratifiedKFold(n_splits=N_DOBRAS, shuffle=True, random_state=semente)
    linhas, tempos_brutos, linhas_grade = [], [], []
    for nome in ordem:
        est, grade = algoritmos[nome]
        gs = GridSearchCV(est, grade, scoring="f1_macro", cv=cv, n_jobs=1, refit=False)
        gs.fit(Xtr, ytr)
        melhor = gs.best_params_
        res = gs.cv_results_                         # resultado das 12 configurações
        for i, params in enumerate(res["params"]):
            reg = {"bloco": b + 1, "algoritmo": nome,
                   "config": json.dumps(params, default=str),
                   "f1_cv_medio": res["mean_test_score"][i],
                   "f1_cv_desvio": res["std_test_score"][i],
                   "posicao_ranking": int(res["rank_test_score"][i]),
                   "escolhida": bool(i == gs.best_index_)}
            for k in range(N_DOBRAS):                # F1 de cada dobra
                reg[f"f1_dobra_{k + 1}"] = res[f"split{k}_test_score"][i]
            linhas_grade.append(reg)
        modelo = clone(est).set_params(**melhor)

        tempos, m = cronometrar(modelo, Xtr, ytr, n_medicoes)
        pred = m.predict(Xte)
        linhas.append({
            "bloco": b + 1, "algoritmo": nome, "semente": semente,
            "n_treino": len(Xtr), "n_teste": len(Xte),
            "acuracia": accuracy_score(yte, pred),
            "f1_macro": f1_score(yte, pred, average="macro"),
            "tempo_ms": float(np.median(tempos)),
            "f1_cv_melhor": gs.best_score_,
            "melhor_config": json.dumps(melhor, default=str),
            "ordem_execucao": ordem.index(nome) + 1,
        })
        for k, t in enumerate(tempos, 1):
            tempos_brutos.append({"bloco": b + 1, "algoritmo": nome,
                                  "medicao": k, "tempo_ms": t})
    return linhas, tempos_brutos, linhas_grade


def main():
    saida = Path(PASTA_SAIDA)
    saida.mkdir(parents=True, exist_ok=True)
    n_med = 3 if MODO_TESTE else N_MEDICOES
    log = lambda s: print(s, flush=True)

    X, y = carregar_dados(CAMINHO_DADOS, sintetico=MODO_TESTE)
    log(f"Dados: {X.shape[0]} amostras, {X.shape[1]} atributos; "
        f"classes = {np.bincount(y).tolist()}")
    assert not X.isna().any().any(), "Há valores ausentes"

    blocos = criar_blocos(y, SEMENTE_BASE)
    log(f"Blocos (dobras de teste): {len(blocos)} x {sorted({len(b) for b in blocos})} registros; "
        f"treino por bloco = {len(y) - len(blocos[0])}")

    amb = {
        "data_execucao": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version, "plataforma": platform.platform(),
        "processador": platform.processor(), "nucleos_logicos": os.cpu_count(),
        "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "semente_base": SEMENTE_BASE, "n_blocos": N_BLOCOS,
        "tamanho_teste_bloco": len(blocos[0]), "tamanho_treino_bloco": len(y) - len(blocos[0]),
        "n_medicoes_tempo": n_med, "dobras_cv_busca_grade": N_DOBRAS,
        "grades": {n: g for n, (_, g) in definir_algoritmos(0).items()},
        "modo_teste_sintetico": MODO_TESTE,
    }
    (saida / "ambiente.json").write_text(json.dumps(amb, indent=2, default=str))

    todas, todos_tempos, todas_grades = [], [], []
    t_ini = time.time()
    for b, idx in enumerate(blocos):
        l, t, g = rodar_bloco(b, idx, X, y, n_med, log)
        todas += l
        todos_tempos += t
        todas_grades += g
        # salva incrementalmente (não perde nada se interromper)
        pd.DataFrame(todas).to_csv(saida / "resultados_brutos.csv", index=False)
        pd.DataFrame(todos_tempos).to_csv(saida / "tempos_brutos.csv", index=False)
        pd.DataFrame(todas_grades).to_csv(saida / "resultados_grade.csv", index=False)
        log(f"    ok ({time.time() - t_ini:.0f}s)")

    df = pd.DataFrame(todas)
    log("\nMédias por algoritmo:")
    log(df.groupby("algoritmo")[["f1_macro", "acuracia", "tempo_ms"]].mean().round(4).to_string())
    log(f"\nArquivos salvos em: {saida.resolve()}")


if __name__ == "__main__":
    main()