"""Algoritmo genético: la configuración de recursos más barata que mantiene R ≥ 0.95."""
import numpy as np
import pandas as pd

# Costo relativo de cada recurso (una cama = 1)
COSTO = {"NumCamasA": 1, "NumVentiladoresA": 3, "NumDoctoresUrgencias": 8,
         "NumDoctoresTriage": 8, "NumEnfermerasTriage": 4}
DECISION = list(COSTO)
LO = np.array([30, 3, 1, 1, 2], dtype=float)
HI = np.array([126, 30, 3, 3, 6], dtype=float)
META = 0.95


def ventiladores_minimos(fd, pico_por_factor):
    """Piso de ventiladores: percentil 95 del pico observado en simulación, por unidad de factor."""
    return int(min(30, np.ceil(pico_por_factor * fd)))


def _reparar(pob, fd, vmin):
    c = np.round(pob)
    c[:, 1] = np.maximum(c[:, 1], vmin)
    return c


def costo_penalizado(modelo, pob, fd, vmin):
    """Costo de cada individuo + 10 000 por cada punto que la R predicha quede debajo de la meta."""
    c = _reparar(pob, fd, vmin)
    tabla = pd.DataFrame(c, columns=DECISION).assign(FactorDemanda=fd)
    r = modelo.resiliencia(tabla)
    costo = c @ np.array(list(COSTO.values()), dtype=float)
    return costo + 10000 * np.maximum(0, META - r), r, c


def optimizar(modelo, fd, n_pob=50, n_gen=60, p_mut=0.25, elite=2, semilla=None, al_avanzar=None):
    """Torneo, cruce aritmético, mutación gaussiana y elitismo, como en el cuaderno del proyecto."""
    rng = np.random.default_rng(int(fd * 10) if semilla is None else semilla)
    vmin = ventiladores_minimos(fd, modelo.meta["m1"]["pico_ventiladores_por_factor"])
    pob = LO + rng.random((n_pob, len(LO))) * (HI - LO)
    historia = []
    for gen in range(n_gen):
        apt, _, _ = costo_penalizado(modelo, pob, fd, vmin)
        orden = np.argsort(apt)
        historia.append((gen + 1, apt[orden[0]], apt.mean()))
        nueva = [pob[i].copy() for i in orden[:elite]]

        def torneo():
            i, j = rng.integers(0, n_pob, 2)
            return pob[i] if apt[i] < apt[j] else pob[j]

        while len(nueva) < n_pob:
            a, b = torneo(), torneo()
            w = rng.random(len(LO))
            hijo = w * a + (1 - w) * b
            mut = rng.random(len(LO)) < p_mut
            hijo[mut] += rng.normal(0, 0.15, mut.sum()) * (HI - LO)[mut]
            nueva.append(np.clip(hijo, LO, HI))
        pob = np.array(nueva)
        if al_avanzar:
            al_avanzar((gen + 1) / n_gen)

    apt, r, c = costo_penalizado(modelo, pob, fd, vmin)
    i = int(np.argmin(apt))
    mejor = dict(zip(DECISION, c[i].astype(int)))
    return {
        "FactorDemanda": fd, **mejor,
        "Costo": int(sum(COSTO[k] * v for k, v in mejor.items())),
        "Resiliencia": float(r[i]),
        "historia": pd.DataFrame(historia, columns=["Generación", "Mejor costo", "Costo promedio"]),
    }
