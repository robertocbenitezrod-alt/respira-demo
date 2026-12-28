"""Genera los archivos de modelos/ y datos/ que usa la app.

Se corre una sola vez, fuera de la nube, con las bases de simulación originales
(no se publican). La app solo necesita lo que este script escribe: metamodelos ya
entrenados y resultados agregados por escenario.

Uso:
    python scripts/exportar_modelo.py RUTA_BASE_MODELO1.csv RUTA_BASE_MODELO2.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from respira.modelo import COLS_M1, COLS_M2, variables_m1, variables_m2  # noqa: E402

SEED = 42
# Hiperparámetros que encontró el algoritmo genético para el Modelo 1 (se reusan en el Modelo 2)
XGB_AG = dict(n_estimators=829, learning_rate=0.0324, max_depth=2, min_child_weight=7,
              subsample=0.5618, colsample_bytree=0.8997)


def particion(df, objetivo, quitar=None, prefijo=None):
    """Prueba bloqueada: uno de cada cinco escenarios ordenados por su media."""
    base = df[df["Escenario"].str.startswith(prefijo)] if prefijo else df
    media = base.groupby("Escenario")[objetivo].mean()
    if quitar:
        media = media.drop(quitar)
    prueba = set(media.sort_values().index[2::5])
    es_prueba = df["Escenario"].isin(prueba)
    return df[~es_prueba].reset_index(drop=True), df[es_prueba].reset_index(drop=True)


def importancia(modelo, X):
    sv = shap.TreeExplainer(modelo).shap_values(X)
    imp = pd.Series(np.abs(sv).mean(0), index=X.columns)
    return (imp / imp.sum() * 100).sort_values(ascending=False).round(1)


def main(ruta_m1, ruta_m2):
    (RAIZ / "modelos").mkdir(exist_ok=True)
    (RAIZ / "datos").mkdir(exist_ok=True)

    # ---------- Modelo 1 · resiliencia (factor de demanda constante) ----------
    m1 = variables_m1(pd.read_csv(ruta_m1, encoding="utf-8-sig"))
    tr, te = particion(m1, "Resiliencia", quitar="Base")
    xgb1 = XGBRegressor(random_state=SEED, n_jobs=-1, **XGB_AG).fit(tr[COLS_M1], tr["Resiliencia"])
    r2_1 = r2_score(te["Resiliencia"], np.clip(xgb1.predict(te[COLS_M1]), 0, 1))
    # Se publica el modelo entrenado solo con los escenarios de entrenamiento, igual que en el artículo
    xgb1.save_model(RAIZ / "modelos" / "m1_resiliencia.json")
    importancia(xgb1, tr[COLS_M1]).rename("Importancia_%").to_csv(RAIZ / "datos" / "importancia_shap_m1.csv")

    # Promedio de las 10 réplicas por escenario (sin nombres originales)
    esc = (m1.groupby("Escenario")[["FactorDemanda", "NumCamasA", "NumVentiladoresA", "NumDoctoresUrgencias",
                                     "NumDoctoresTriage", "NumEnfermerasTriage", "Resiliencia"]].mean())
    conjunto = np.where(esc.index.isin(set(te["Escenario"])), "Prueba", "Entrenamiento")
    esc = esc.reset_index(drop=True)
    esc.insert(0, "Escenario", [f"E{i + 1:03d}" for i in range(len(esc))])
    esc["Resiliencia_predicha"] = np.clip(xgb1.predict(variables_m1(esc)[COLS_M1]), 0, 1)
    esc["Conjunto"] = conjunto
    esc.round(4).to_csv(RAIZ / "datos" / "escenarios_resumen.csv", index=False)

    sin_lim = m1[m1["NumVentiladoresA"] >= 20]
    pico_vent = float(np.quantile(sin_lim["VentMax"] / sin_lim["FactorDemanda"], 0.95))

    # ---------- Modelo 2 · recuperación ante una ola ----------
    m2 = variables_m2(pd.read_csv(ruta_m2, encoding="utf-8-sig"))
    tr2, te2 = particion(m2, "Funcionalidad", prefijo="O")
    xgb2 = XGBRegressor(random_state=SEED, n_jobs=-1, **XGB_AG).fit(tr2[COLS_M2], tr2["Funcionalidad"])
    r2_2 = r2_score(te2["Funcionalidad"], np.clip(xgb2.predict(te2[COLS_M2]), 0, 1))
    xgb2.save_model(RAIZ / "modelos" / "m2_funcionalidad.json")
    importancia(xgb2, tr2[COLS_M2]).rename("Importancia_%").to_csv(RAIZ / "datos" / "importancia_shap_m2.csv")

    log_rho = np.log(m2[["rho_camas"]].values)
    logit = {}
    for nombre, y in {"saturar": m2["Estado"] != "No satura",
                      "no_recuperarse": m2["Estado"] == "No se recupera"}.items():
        lr = LogisticRegression(max_iter=2000).fit(log_rho, y)
        logit[nombre] = [float(lr.intercept_[0]), float(lr.coef_[0, 0])]

    meta = {
        "xgboost_hiperparametros": XGB_AG,
        "m1": {"variables": COLS_M1, "r2_prueba_reentrenado": round(r2_1, 3),
               "rangos": {"FactorDemanda": [1.0, 5.0], "NumCamasA": [31, 126], "NumVentiladoresA": [3, 30],
                          "NumDoctoresUrgencias": [1, 3], "NumDoctoresTriage": [1, 3], "NumEnfermerasTriage": [2, 6]},
               "pico_ventiladores_por_factor": round(pico_vent, 2)},
        "m2": {"variables": COLS_M2, "r2_prueba_reentrenado": round(r2_2, 3),
               "rangos": {"FactorPico": [1.0, 5.0], "NumCamasA": [41, 126], "NumVentiladoresA": [3, 30],
                          "NumDoctoresUrgencias": [1, 3]},
               "logistica_log_rho": logit},
        "configuracion_base": {"NumCamasA": 126, "NumVentiladoresA": 30, "NumDoctoresUrgencias": 1,
                               "NumDoctoresTriage": 2, "NumEnfermerasTriage": 4},
    }
    (RAIZ / "modelos" / "metadatos.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
