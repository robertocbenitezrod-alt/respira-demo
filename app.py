"""RESPIRA · demo pública del sistema de apoyo a la decisión.

Usa metamodelos ya entrenados con resultados agregados de simulación de eventos discretos.
No corre el simulador ni usa datos de pacientes.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from respira.ag import COSTO, optimizar, ventiladores_minimos
from respira.modelo import CARGA_CAMAS, CARGA_TRIAGE, CARGA_URG, CARGA_VENT, NOMBRES, Respira, nivel

VERDE, VERDE_2, VERDE_CLARO = "#0f4c3a", "#1e7a5f", "#e6f4ee"
CORAL, CORAL_CLARO, ROJO = "#e8735a", "#fde9e4", "#c4553d"
TINTA, TINTA_2, REJILLA = "#2b2b2b", "#5b6b65", "#e4e3df"
COLOR_NIVEL = {"Alta": (VERDE_2, VERDE_CLARO), "Media": ("#b7791f", "#fdf3dc"), "Baja": (ROJO, CORAL_CLARO)}

st.set_page_config(page_title="RESPIRA · resiliencia hospitalaria", page_icon="🫁", layout="wide")


@st.cache_resource
def cargar_modelo():
    return Respira()


@st.cache_data
def cargar(nombre, **kw):
    return pd.read_csv(f"datos/{nombre}", **kw)


modelo = cargar_modelo()
BASE = modelo.meta["configuracion_base"]

st.markdown(
    """
    <style>
    .tarjeta {border-radius: 14px; padding: 18px 22px; margin-bottom: 12px;}
    .tarjeta .rotulo {font-size: 0.85rem; color: #5b6b65; margin: 0;}
    .tarjeta .valor {font-size: 2.8rem; font-weight: 700; line-height: 1.1; margin: 2px 0;}
    .tarjeta .nivel {font-size: 1.05rem; font-weight: 600; margin: 0;}
    .pie {color: #5b6b65; font-size: 0.8rem; border-top: 1px solid #e4e3df; padding-top: 10px; margin-top: 30px;}
    </style>
    """,
    unsafe_allow_html=True,
)


def tarjeta(rotulo, valor, detalle, color, fondo):
    st.markdown(
        f"""<div class="tarjeta" style="background:{fondo}; border-left: 6px solid {color};">
        <p class="rotulo">{rotulo}</p><p class="valor" style="color:{color};">{valor}</p>
        <p class="nivel" style="color:{color};">{detalle}</p></div>""",
        unsafe_allow_html=True,
    )


def estilo(fig, alto=320):
    fig.update_layout(height=alto, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(color=TINTA, size=13), showlegend=False)
    fig.update_xaxes(gridcolor=REJILLA, zeroline=False, linecolor=REJILLA)
    fig.update_yaxes(gridcolor=REJILLA, zeroline=False, linecolor=REJILLA)
    return fig


def barras_rho(rhos, titulo):
    nombres, valores = list(rhos), list(rhos.values())
    colores = [ROJO if v >= 1 else CORAL if v >= 0.8 else VERDE_2 for v in valores]
    fig = go.Figure(go.Bar(x=valores, y=nombres, orientation="h", marker_color=colores, width=0.5,
                           text=[f"{v:.2f}" for v in valores], textposition="outside",
                           hovertemplate="%{y}: ρ = %{x:.2f}<extra></extra>"))
    fig.add_vline(x=1, line_dash="dash", line_color=TINTA_2)
    fig.update_xaxes(range=[0, max(1.3, max(valores) * 1.2)], title="Utilización (ρ)")
    fig.update_yaxes(autorange="reversed")
    return estilo(fig, 260).update_layout(title=dict(text=titulo, font=dict(size=14)))


# ---------------- Encabezado ----------------
st.title("RESPIRA")
st.markdown(
    "**Resiliencia, recuperación y vulnerabilidad hospitalaria ante olas de enfermedades respiratorias.** "
    "Sistema de apoyo a la decisión que combina simulación de eventos discretos, metamodelos de inteligencia "
    "artificial y un algoritmo genético. Caso de estudio: olas de COVID-19 en una institución pública de salud."
)
with st.expander("¿Cómo funciona esta demo?"):
    st.markdown(
        """
- El hospital se modeló con **simulación de eventos discretos**: 1,550 corridas con distintas demandas y recursos.
- Con esos resultados se entrenaron **metamodelos XGBoost** que predicen en milisegundos lo que la simulación tarda minutos en calcular.
- Un **algoritmo genético** usa el metamodelo para buscar la configuración más barata que mantiene la resiliencia alta.
- Hay dos factores distintos:
  - **Factor de demanda**: multiplica la demanda habitual de forma constante (pestañas *Simulador* y *Recomendación del AG*).
  - **Factor de ola**: es el tamaño del pico de una ola que sube, llega al máximo y baja (pestaña *Ola*).
- Los controles están limitados al rango que se simuló, para que el modelo no extrapole.
"""
    )

tab_sim, tab_ola, tab_imp, tab_ag = st.tabs(
    ["Simulador", "Ola", "Importancia de variables", "Recomendación del AG"])

# ---------------- 1. Simulador (Modelo 1) ----------------
with tab_sim:
    st.subheader("¿Qué tan resiliente es el hospital con esta demanda y estos recursos?")
    izq, der = st.columns([1, 1.15], gap="large")
    with izq:
        fd = st.slider("Factor de demanda (× demanda base)", 1.0, 5.0, 1.0, 0.1,
                       help="1.0 = demanda habitual. 3.0 = el triple de pacientes cada día, de forma sostenida.")
        camas = st.slider("Camas de hospitalización", 31, 126, BASE["NumCamasA"])
        vent = st.slider("Ventiladores", 3, 30, BASE["NumVentiladoresA"])
        c1, c2, c3 = st.columns(3)
        med = c1.slider("Médicos generales", 1, 3, BASE["NumDoctoresUrgencias"])
        med_t = c2.slider("Médicos de triage", 1, 3, BASE["NumDoctoresTriage"])
        enf_t = c3.slider("Enfermeras de triage", 2, 6, BASE["NumEnfermerasTriage"])
        st.caption("Valores iniciales: la configuración actual de la institución.")
        st.caption("Cerca del umbral el metamodelo puede ser optimista: con la configuración actual marca resiliencia "
                   "alta hasta cerca de ×3.6, y el simulador la confirmó hasta ×3.2. Por eso las recomendaciones se verifican en simulación.")

    fila = dict(FactorDemanda=fd, NumCamasA=camas, NumVentiladoresA=vent, NumDoctoresUrgencias=med,
                NumDoctoresTriage=med_t, NumEnfermerasTriage=enf_t)
    r = float(modelo.resiliencia([fila])[0])
    nv = nivel(r)
    with der:
        color, fondo = COLOR_NIVEL[nv]
        tarjeta("Índice de resiliencia predicho (0 a 1)", f"{r:.3f}", f"Resiliencia {nv.lower()}", color, fondo)
        st.caption("Alta ≥ 0.95 · Media 0.80–0.95 · Baja < 0.80. "
                   "R = acceso × atención en urgencias × hospitalización.")
        cap_triage = min(med_t, enf_t // 2, 2)
        rhos = {"Camas": CARGA_CAMAS * fd / camas, "Médicos generales": CARGA_URG * fd / med,
                "Ventiladores": CARGA_VENT * fd / vent, "Triage": CARGA_TRIAGE * fd / cap_triage}
        st.plotly_chart(barras_rho(rhos, "Utilización de cada recurso"), width="stretch",
                        config={"displayModeBar": False})
        st.caption("La línea punteada es ρ = 1: a partir de ahí llegan más pacientes de los que el recurso puede atender.")

        peor = max(rhos, key=rhos.get)
        if r >= 0.95:
            st.success("**¿Qué está limitando?** Nada por ahora: los recursos alcanzan para esta demanda.")
        else:
            st.warning(f"**¿Qué está limitando?** {peor}: es el recurso más cargado (ρ = {rhos[peor]:.2f}). "
                       "Es el primero que conviene reforzar.")

# ---------------- 2. Ola (Modelo 2) ----------------
with tab_ola:
    st.subheader("¿El hospital aguanta la ola y se recupera después?")
    st.markdown(
        "La ola sube del día 10 al 44, se mantiene en el pico hasta el día 51 y baja hasta el día 100. "
        "El **factor de ola** es el tamaño del pico: ×3 significa que en el pico llegan tres veces los pacientes habituales."
    )
    izq, der = st.columns([1, 1.15], gap="large")
    with izq:
        fp = st.slider("Factor de ola (× demanda base en el pico)", 1.0, 5.0, 3.0, 0.1)
        camas_o = st.slider("Camas de hospitalización ", 41, 126, BASE["NumCamasA"])
        vent_o = st.slider("Ventiladores ", 3, 30, BASE["NumVentiladoresA"])
        med_o = st.slider("Médicos generales ", 1, 3, BASE["NumDoctoresUrgencias"])

    q = float(modelo.funcionalidad([dict(FactorPico=fp, NumCamasA=camas_o, NumVentiladoresA=vent_o,
                                         NumDoctoresUrgencias=med_o)])[0])
    rho_o, p = modelo.riesgos(fp, camas_o)
    if p["no_recuperarse"] >= 0.5:
        estado, color, fondo = "Lo más probable: no se recupera antes del día 130", ROJO, CORAL_CLARO
    elif p["saturar"] >= 0.5:
        estado, color, fondo = "Lo más probable: se satura, pero se recupera", "#b7791f", "#fdf3dc"
    else:
        estado, color, fondo = "Lo más probable: no se satura", VERDE_2, VERDE_CLARO

    with der:
        tarjeta("Funcionalidad media durante la ola, Q (0 a 1)", f"{q:.3f}", estado, color, fondo)
        m1, m2, m3 = st.columns(3)
        m1.metric("Carga de camas en el pico, ρ", f"{rho_o:.2f}")
        m2.metric("Probabilidad de saturarse", f"{p['saturar']:.0%}")
        m3.metric("Probabilidad de no recuperarse", f"{p['no_recuperarse']:.0%}")

        rango = np.arange(41, 127)
        curvas = [modelo.riesgos(fp, c)[1] for c in rango]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rango, y=[c["saturar"] for c in curvas], name="Saturarse",
                                 line=dict(color=CORAL, width=2), hovertemplate="%{x} camas: %{y:.0%}<extra>Saturarse</extra>"))
        fig.add_trace(go.Scatter(x=rango, y=[c["no_recuperarse"] for c in curvas], name="No recuperarse",
                                 line=dict(color=ROJO, width=2, dash="dot"),
                                 hovertemplate="%{x} camas: %{y:.0%}<extra>No recuperarse</extra>"))
        fig.add_vline(x=camas_o, line_color=TINTA_2, line_dash="dash",
                      annotation_text=f"{camas_o} camas", annotation_font_color=TINTA_2)
        fig.update_yaxes(tickformat=".0%", range=[0, 1.02], title="Probabilidad")
        fig.update_xaxes(title="Camas")
        estilo(fig, 300).update_layout(showlegend=True, legend=dict(orientation="h", y=-0.28, x=0),
                                       title=dict(text=f"Riesgo según las camas, ola ×{fp:.1f}", font=dict(size=14)))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    st.markdown("#### Camas necesarias para esta ola")
    c50, c10 = modelo.camas_para_riesgo(fp, 0.5), modelo.camas_para_riesgo(fp, 0.1)
    qs = modelo.funcionalidad(pd.DataFrame({"FactorPico": fp, "NumCamasA": rango, "NumVentiladoresA": vent_o,
                                            "NumDoctoresUrgencias": med_o}))
    ok = rango[qs >= 0.95]
    k1, k2, k3 = st.columns(3)
    fuera = " (fuera del rango simulado)"
    k1.metric("Riesgo de saturar 50%", f"{c50} camas", help="Camas con las que la mitad de las olas de este tamaño saturan.")
    k2.metric("Riesgo de saturar 10%", f"{c10} camas", help="Una planeación conservadora.")
    k3.metric("Funcionalidad Q ≥ 0.95", f"{ok.min()} camas" if len(ok) else "más de 126",
              help="Con los ventiladores y médicos elegidos arriba.")
    if c10 > 126 or c50 > 126:
        st.caption("Más de 126 camas queda" + fuera + "; el valor se calcula con la curva logística.")
    st.info(f"**Regla práctica:** por cada punto de factor de ola se necesitan entre "
            f"{CARGA_CAMAS / 1.10:.0f} y {CARGA_CAMAS / 0.82:.0f} camas (riesgo de saturar de 50% y de 10%).")
    with st.expander("Tabla de camas por tamaño de ola (resultado del proyecto)"):
        tv = cargar("camas_por_ola.csv").rename(columns={
            "FactorOla": "Factor de ola", "CamasRiesgo50": "Riesgo 50%", "CamasRiesgo10": "Riesgo 10%",
            "CamasFuncionalidad95": "Q ≥ 0.95"})
        tv["Factor de ola"] = "×" + tv["Factor de ola"].map("{:.1f}".format)
        st.dataframe(tv, hide_index=True, width="stretch")
        st.caption("* Más de 126 camas: fuera del rango simulado. Q ≥ 0.95 con 30 ventiladores y 1 médico general.")

# ---------------- 3. Importancia de variables ----------------
with tab_imp:
    st.subheader("¿Qué variables pesan más en la predicción?")
    cual = st.radio("Metamodelo", ["Resiliencia (Simulador)", "Funcionalidad durante la ola (Ola)"], horizontal=True)
    archivo = "importancia_shap_m1.csv" if cual.startswith("Res") else "importancia_shap_m2.csv"
    imp = cargar(archivo, index_col=0)["Importancia_%"].sort_values()
    imp.index = [NOMBRES.get(i, i) for i in imp.index]
    izq, der = st.columns([1.2, 1], gap="large")
    with izq:
        fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=VERDE_2, width=0.55,
                               text=[f"{v:.1f}%" for v in imp.values], textposition="outside",
                               hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
        fig.update_xaxes(title="% de la importancia (media del |valor SHAP|)", range=[0, imp.max() * 1.18])
        st.plotly_chart(estilo(fig, 420), width="stretch", config={"displayModeBar": False})
    with der:
        st.markdown(
            """
**Cómo leerla.** SHAP reparte cada predicción entre las variables. La barra es el promedio de cuánto mueve cada una la predicción.

- **La utilización de camas (ρ) domina**: explica alrededor de tres cuartas partes de la predicción.
- En resiliencia, la **utilización de los médicos generales** es la segunda variable.
- **Los ventiladores casi no pesan** porque el ingreso al hospital se atora antes: si no hay cama, el paciente no llega a necesitar ventilador.

Las ρ vienen de teoría de colas: ρ = carga de trabajo ÷ capacidad. Cuando ρ pasa de 1, llegan más pacientes de los que se pueden atender.
"""
        )
    if cual.startswith("Res"):
        st.markdown("#### Qué tan bien predice el metamodelo")
        esc = cargar("escenarios_resumen.csv")
        fig = go.Figure()
        for conj, col in [("Entrenamiento", "#9cc9b6"), ("Prueba", CORAL)]:
            e = esc[esc["Conjunto"] == conj]
            fig.add_trace(go.Scatter(x=e["Resiliencia"], y=e["Resiliencia_predicha"], mode="markers", name=conj,
                                     marker=dict(color=col, size=9, line=dict(color="white", width=1.5)),
                                     hovertemplate="Simulada %{x:.3f}<br>Predicha %{y:.3f}<extra>" + conj + "</extra>"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=TINTA_2, dash="dash", width=1),
                                 hoverinfo="skip", showlegend=False))
        fig.update_xaxes(title="Resiliencia simulada (promedio de 10 réplicas)", range=[0, 1.03])
        fig.update_yaxes(title="Resiliencia predicha", range=[0, 1.03])
        estilo(fig, 380).update_layout(showlegend=True, legend=dict(orientation="h", y=1.08, x=0))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption("101 escenarios simulados. Los 20 de prueba se apartaron desde el inicio y el modelo nunca los vio. "
                   "R² por corrida en prueba: 0.968 (resiliencia) y 0.975 (funcionalidad).")

# ---------------- 4. Recomendación del AG ----------------
with tab_ag:
    st.subheader("Configuración mínima de recursos para mantener la resiliencia en 0.95")
    st.markdown(
        "El algoritmo genético busca la combinación **más barata** de camas, ventiladores, médicos y enfermeras "
        "que mantiene la resiliencia predicha en 0.95 o más. Se resolvió para cada **factor de demanda**."
    )
    tabla = cargar("configuraciones_minimas.csv")
    vista = tabla.rename(columns={
        "FactorDemanda": "Factor de demanda", "MedicosGenerales": "Médicos generales", "MedicosTriage": "Médicos de triage",
        "EnfermerasTriage": "Enfermeras de triage", "CostoRelativo": "Costo relativo", "ResilienciaPredicha": "R predicha",
        "Cumple": "Cumple ≥ 0.95"})
    vista["Factor de demanda"] = "×" + vista["Factor de demanda"].map("{:.1f}".format)
    vista["R predicha"] = vista["R predicha"].map("{:.3f}".format)
    st.dataframe(vista, hide_index=True, width="stretch")
    st.caption("Costo relativo por unidad: cama 1 · ventilador 3 · médico 8 · enfermera 4. "
               "Verificación en el simulador: ×2.0 → R = 0.975 y ×3.0 → R = 0.971.")

    st.markdown("#### Corre el algoritmo genético")
    a, b = st.columns([1, 1.6], gap="large")
    with a:
        fd_ag = st.slider("Factor de demanda a resolver", 1.0, 5.0, 2.7, 0.1)
        st.caption(f"Población 50 × 60 generaciones · ventiladores mínimos: "
                   f"{ventiladores_minimos(fd_ag, modelo.meta['m1']['pico_ventiladores_por_factor'])}")
        correr = st.button("Buscar configuración", type="primary")
    if correr:
        barra = st.progress(0.0, text="Evolucionando…")
        res = optimizar(modelo, fd_ag, al_avanzar=lambda f: barra.progress(f, text="Evolucionando…"))
        barra.empty()
        with b:
            cumple = res["Resiliencia"] >= 0.9495
            color, fondo = (VERDE_2, VERDE_CLARO) if cumple else (ROJO, CORAL_CLARO)
            tarjeta(f"Configuración mínima para ×{fd_ag:.1f}", f"Costo {res['Costo']}",
                    f"R predicha {res['Resiliencia']:.3f} · " + ("cumple la meta" if cumple else
                    "no llega a 0.95 dentro del rango de recursos simulado"), color, fondo)
            cols = st.columns(5)
            for col, (k, etiqueta) in zip(cols, [("NumCamasA", "Camas"), ("NumVentiladoresA", "Ventiladores"),
                                                  ("NumDoctoresUrgencias", "Médicos gen."),
                                                  ("NumDoctoresTriage", "Médicos triage"),
                                                  ("NumEnfermerasTriage", "Enfermeras")]):
                col.metric(etiqueta, int(res[k]))
            h = res["historia"]
            fig = go.Figure(go.Scatter(x=h["Generación"], y=h["Mejor costo"], mode="lines", line=dict(color=VERDE_2, width=2),
                                       hovertemplate="Generación %{x}: costo %{y:.0f}<extra></extra>"))
            fig.update_yaxes(title="Mejor costo")
            fig.update_xaxes(title="Generación")
            st.plotly_chart(estilo(fig, 240).update_layout(title=dict(text="Convergencia", font=dict(size=14))),
                            width="stretch", config={"displayModeBar": False})

st.markdown(
    '<div class="pie">Resultados de un metamodelo entrenado con simulación de eventos discretos de una institución '
    "pública de salud. No usa datos de pacientes. Proyecto de Roberto Carlos Benítez Rodríguez · "
    "Maestría en Ingeniería Industrial.</div>",
    unsafe_allow_html=True,
)
