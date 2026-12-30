# RESPIRA · Resiliencia hospitalaria ante olas respiratorias

Sistema de apoyo a la decisión que combina **simulación de eventos discretos**, **metamodelos de inteligencia artificial** y un **algoritmo genético** para responder tres preguntas sobre un hospital frente a una ola de enfermedades respiratorias:

1. ¿Qué tan resiliente es con su demanda y sus recursos?
2. ¿Aguanta una ola y se recupera después?
3. ¿Cuál es la configuración de recursos más barata que lo mantiene resiliente?

Caso de estudio: olas de COVID-19 en una institución pública de salud.

**[Abrir la demo](https://respira-demo.streamlit.app)**

![Captura de la demo](assets/captura.png)

---

## El problema

En una ola de COVID-19, el hospital se satura por un solo recurso: las camas. Cuando no hay cama, el paciente espera en urgencias, la atención se retrasa y algunos se van sin ser atendidos. Las decisiones de capacidad (cuántas camas, ventiladores, médicos y enfermeras) se toman con poco tiempo y sin poder experimentar con el hospital real.

Un simulador de eventos discretos permite probar esas decisiones, pero cada escenario tarda minutos y necesita software especializado. RESPIRA convierte miles de corridas de simulación en modelos que responden en milisegundos y en una regla de decisión fácil de usar.

## Método

```
Simulación de eventos discretos  →  Metamodelos XGBoost  →  Algoritmo genético
   (1,550 corridas)                  (predicen en ms)         (configuración mínima)
```

**1. Simulación de eventos discretos.** Se modeló el flujo de pacientes: llegada, triage, urgencias, hospitalización y ventilación. Se corrieron dos experimentos:

| Experimento | Qué varía | Escenarios | Corridas |
|---|---|---|---|
| Demanda constante | Factor de demanda ×1 a ×5 y los cinco recursos | 101 | 1,010 |
| Ola | Factor de ola (tamaño del pico) ×1 a ×5, camas, ventiladores y médicos | 54 | 540 |

Se usan dos factores distintos:

- **Factor de demanda**: multiplica la demanda habitual de forma constante durante 60 días.
- **Factor de ola**: es el tamaño del pico de una ola que sube del día 10 al 44, se mantiene hasta el día 51 y baja hasta el día 100.

**2. Metamodelos.**

- **Variables de entrada.** Además de los recursos, se calculan utilizaciones de teoría de colas: ρ = carga de trabajo ÷ capacidad, para camas, médicos, ventiladores y triage.
- **Modelos comparados.** Se probaron regresión lineal, árbol de decisión, random forest, red neuronal y XGBoost.
- **Validación.**
  - Separación por escenario: las 10 réplicas de un escenario quedan siempre juntas.
  - Validación cruzada GroupKFold.
  - 20 % de los escenarios apartado desde el inicio como prueba bloqueada.
- **Hiperparámetros.** Los del XGBoost final los encontró un algoritmo genético.

| Metamodelo | Qué predice | Modelo |
|---|---|---|
| Resiliencia | Índice R = acceso × atención en urgencias × hospitalización | XGBoost |
| Funcionalidad | Q media durante la ola | XGBoost |
| Riesgo | Probabilidad de saturarse y de no recuperarse | Regresión logística sobre log ρ |

**3. Algoritmo genético.** Busca la combinación de recursos de menor costo relativo que mantiene la resiliencia predicha en 0.95 o más.

- **Costo por unidad:** cama 1, ventilador 3, médico 8, enfermera 4.
- **Restricción:** se penaliza cualquier solución que quede debajo de la meta.
- **Configuración:** población de 50 durante 60 generaciones, con torneo, cruce aritmético, mutación gaussiana y elitismo.

## Resultados

- **Precisión.** Los metamodelos explican entre el 95 % y el 97 % de la variación de la simulación en escenarios que nunca vieron:
  - Resiliencia: R² = 0.968.
  - Funcionalidad durante la ola: R² = 0.975.
- **La cama manda.** La utilización de camas explica el 74 % de la predicción de resiliencia (SHAP). Los ventiladores casi no pesan porque el paciente se atora antes, esperando cama.
- **Regla práctica.** Por cada unidad de factor de ola se necesitan entre **30 y 40 camas**. El rango corresponde a un riesgo de saturarse de 50 % y de 10 %.
- **Capacidad actual.** El hospital soporta **3.2 veces su demanda base** con resiliencia alta, según la validación en el simulador. Con un segundo médico general llega a 4.5 veces.
- **Recursos mínimos.** El algoritmo genético dio la configuración mínima para cada nivel de demanda. Se verificó en el simulador:
  - Factor de demanda ×2.0: R = 0.975.
  - Factor de demanda ×3.0: R = 0.971.

| Factor de demanda | Camas | Ventiladores | Médicos generales | Triage (médicos/enfermeras) | Costo relativo |
|---|---|---|---|---|---|
| ×1.0 | 34 | 7 | 1 | 1 / 4 | 87 |
| ×2.0 | 70 | 13 | 1 | 1 / 2 | 133 |
| ×3.0 | 94 | 19 | 1 | 1 / 2 | 175 |
| ×4.0 | 119 | 25 | 2 | 1 / 2 | 226 |

## La app

| Pestaña | Qué hace |
|---|---|
| **Simulador** | Mueves el factor de demanda y los recursos. Ves el índice de resiliencia (alta, media o baja), la utilización de cada recurso y cuál es el cuello de botella. |
| **Ola** | Mueves el factor de ola y los recursos. Ves la funcionalidad, la probabilidad de saturarse y de no recuperarse, y las camas necesarias para esa ola. |
| **Importancia de variables** | Importancia SHAP de cada variable y la comparación entre la resiliencia simulada y la predicha. |
| **Recomendación del AG** | La tabla de configuraciones mínimas y un botón para correr el algoritmo genético con el factor de demanda que elijas. |

**Datos.** La demo usa solo los metamodelos ya entrenados y resultados agregados por escenario. No corre el simulador, no incluye datos de pacientes ni registros clínicos, y no identifica a la institución.

## Cómo correrla

Requiere Python 3.10 o más reciente.

```bash
git clone https://github.com/robertocbenitezrod-alt/respira-demo.git
cd respira-demo
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Se abre en `http://localhost:8501`.

## Estructura

```
respira-demo/
├── app.py                      # La app de Streamlit
├── respira/
│   ├── modelo.py               # Variables de colas y predicción con los metamodelos
│   └── ag.py                   # Algoritmo genético de recursos
├── modelos/                    # Metamodelos XGBoost (JSON) y metadatos
├── datos/                      # Resultados agregados: importancia SHAP, tablas, 101 escenarios promedio
├── scripts/exportar_modelo.py  # Cómo se generaron modelos/ y datos/ (requiere las bases originales, no públicas)
├── assets/captura.png
├── requirements.txt
└── .streamlit/config.toml
```

Para regenerar los modelos con `scripts/exportar_modelo.py` se necesitan además `scikit-learn` y `shap`.

## Limitaciones

- **Rango.** Los modelos solo valen dentro del rango simulado: factor ×1 a ×5 y 31 a 126 camas. Los controles de la app están limitados a ese rango.
- **Cerca del umbral.** El metamodelo puede ser optimista. Con la configuración actual marca resiliencia alta hasta cerca de ×3.6, pero el simulador la confirmó hasta ×3.2. Toda recomendación debe verificarse en simulación antes de aplicarse.
- **Costos.** Son relativos, no precios reales.

## Autor

**Roberto Carlos Benítez Rodríguez** · Maestría en Ingeniería Industrial

linkedin.com/in/roberto-carlos-benitez-rodriguez-783b0127a
Licencia MIT.
