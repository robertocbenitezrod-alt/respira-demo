"""Metamodelos de RESPIRA: variables de colas y predicción con XGBoost ya entrenado."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

RAIZ = Path(__file__).resolve().parents[1]

# Carga de trabajo por unidad de factor (de demanda o de pico) a demanda base
CARGA_CAMAS, CARGA_URG, CARGA_VENT, CARGA_TRIAGE = 32.60, 0.185, 1.56, 0.175

COLS_M1 = ["FactorDemanda", "NumCamasA", "NumVentiladoresA", "NumDoctoresUrgencias", "NumDoctoresTriage",
           "NumEnfermerasTriage", "rho_camas", "rho_urg", "rho_vent", "rho_triage", "exc_camas"]
COLS_M2 = ["FactorPico", "NumCamasA", "NumVentiladoresA", "NumDoctoresUrgencias",
           "rho_camas", "exc_camas", "rho_vent", "rho_urg"]

# Para explicar una predicción: qué columnas pertenecen a cada recurso
GRUPOS_M1 = {
    "Demanda": ["FactorDemanda"],
    "Camas": ["NumCamasA", "rho_camas", "exc_camas"],
    "Médicos generales": ["NumDoctoresUrgencias", "rho_urg"],
    "Ventiladores": ["NumVentiladoresA", "rho_vent"],
    "Triage": ["NumDoctoresTriage", "NumEnfermerasTriage", "rho_triage"],
}
NOMBRES = {
    "FactorDemanda": "Factor de demanda", "FactorPico": "Factor de ola", "NumCamasA": "Camas",
    "NumVentiladoresA": "Ventiladores", "NumDoctoresUrgencias": "Médicos generales",
    "NumDoctoresTriage": "Médicos de triage", "NumEnfermerasTriage": "Enfermeras de triage",
    "rho_camas": "Utilización de camas (ρ)", "rho_urg": "Utilización de médicos generales (ρ)",
    "rho_vent": "Utilización de ventiladores (ρ)", "rho_triage": "Utilización de triage (ρ)",
    "exc_camas": "Exceso de demanda de camas",
}


def variables_m1(d):
    """Variables de teoría de colas del Modelo 1 (factor de demanda constante)."""
    d = d.copy()
    fd = d["FactorDemanda"]
    cap_triage = np.minimum(np.minimum(d["NumDoctoresTriage"], d["NumEnfermerasTriage"] // 2), 2)
    d["rho_camas"] = CARGA_CAMAS * fd / d["NumCamasA"]
    d["rho_urg"] = CARGA_URG * fd / d["NumDoctoresUrgencias"]
    d["rho_vent"] = CARGA_VENT * fd / d["NumVentiladoresA"]
    d["rho_triage"] = CARGA_TRIAGE * fd / cap_triage
    d["exc_camas"] = np.maximum(0, d["rho_camas"] - 1)
    return d


def variables_m2(d):
    """Variables de colas del Modelo 2, medidas en el pico de la ola."""
    d = d.copy()
    fp = d["FactorPico"]
    d["rho_camas"] = CARGA_CAMAS * fp / d["NumCamasA"]
    d["exc_camas"] = np.maximum(0, d["rho_camas"] - 1)
    d["rho_vent"] = CARGA_VENT * fp / d["NumVentiladoresA"]
    d["rho_urg"] = CARGA_URG * fp / d["NumDoctoresUrgencias"]
    return d


def nivel(r):
    if r >= 0.95:
        return "Alta"
    if r >= 0.80:
        return "Media"
    return "Baja"


class Respira:
    def __init__(self, carpeta=RAIZ / "modelos"):
        self.meta = json.loads((Path(carpeta) / "metadatos.json").read_text(encoding="utf-8"))
        self.m1 = xgb.XGBRegressor()
        self.m1.load_model(Path(carpeta) / "m1_resiliencia.json")
        self.m2 = xgb.XGBRegressor()
        self.m2.load_model(Path(carpeta) / "m2_funcionalidad.json")

    # ----- Modelo 1 -----
    def resiliencia(self, tabla):
        """tabla: DataFrame con las 6 entradas del Modelo 1. Devuelve R entre 0 y 1."""
        X = variables_m1(pd.DataFrame(tabla))[COLS_M1]
        return np.clip(self.m1.predict(X), 0, 1)

    def explicar(self, fila):
        """Contribución de cada recurso a la R predicha (valores SHAP nativos de XGBoost)."""
        X = variables_m1(pd.DataFrame([fila]))[COLS_M1]
        contrib = self.m1.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0]
        por_col = dict(zip(COLS_M1 + ["Base"], contrib))
        return pd.Series({g: sum(por_col[c] for c in cols) for g, cols in GRUPOS_M1.items()}), por_col["Base"]

    # ----- Modelo 2 -----
    def funcionalidad(self, tabla):
        X = variables_m2(pd.DataFrame(tabla))[COLS_M2]
        return np.clip(self.m2.predict(X), 0, 1)

    def riesgos(self, factor_pico, camas):
        """Probabilidad de saturar y de no recuperarse en el horizonte, según ρ en el pico."""
        rho = CARGA_CAMAS * factor_pico / camas
        log = self.meta["m2"]["logistica_log_rho"]
        p = {k: float(1 / (1 + np.exp(-(a + b * np.log(rho))))) for k, (a, b) in log.items()}
        return rho, p

    def camas_para_riesgo(self, factor_pico, prob):
        """Camas necesarias para que la probabilidad de saturar sea `prob`."""
        a, b = self.meta["m2"]["logistica_log_rho"]["saturar"]
        rho = np.exp((np.log(prob / (1 - prob)) - a) / b)
        return int(np.ceil(CARGA_CAMAS * factor_pico / rho))
