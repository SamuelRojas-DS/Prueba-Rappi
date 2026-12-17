"""
app.py - Interfaz Streamlit: Dashboard + Chatbot de disponibilidad de tiendas.

Local:    .\\.venv\\Scripts\\python.exe -m streamlit run app.py
Railway:  ver Procfile (usa $PORT)
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import chatbot as C
import data as D

st.set_page_config(page_title="Disponibilidad de tiendas · Rappi", page_icon="🛵", layout="wide")

# Paleta: una sola serie -> un azul; rojo solo para lo anómalo; gris para huecos/lo esperado.
BLUE = "#2a78d6"
RED = "#d03b3b"
GRAY = "#8a8985"
GAP_FILL = "rgba(138,137,133,0.22)"
GAP_FILL_NIGHT = "rgba(138,137,133,0.12)"

MAX_PREGUNTAS = 20  # tope de preguntas al chatbot por sesión (controla el costo de la API)


@st.cache_data
def load():
    df = D.load_series()
    gaps = D.load_gaps()
    drops = D.detect_drops(df, gaps)
    return df, gaps, drops


@st.cache_resource
def client():
    return C.get_client()


def base_layout(fig, height=380, **kw):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      separators=",.", hoverlabel=dict(namelength=-1), **kw)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    return fig


df, gaps, drops = load()
dmin, dmax = df["timestamp"].min().date(), df["timestamp"].max().date()

# ---------------------------------------------------------------- barra lateral
st.sidebar.title("🛵 Disponibilidad de tiendas")
st.sidebar.caption(f"Métrica `{D.METRIC}` · registro cada 10 s · hora Colombia")
st.sidebar.caption("Índice agregado de visibilidad de tiendas "
                   "(unidad no confirmada; no es el número literal de tiendas)")
rango = st.sidebar.date_input("Rango de fechas", value=(dmin, dmax), min_value=dmin, max_value=dmax)
# Mientras el usuario elige, date_input puede devolver una sola fecha.
rango = tuple(rango) if isinstance(rango, (tuple, list)) else (rango,)
d0, d1 = rango[0], rango[-1]
h0, h1 = st.sidebar.slider("Rango de horas", 0, 23, (0, 23))
show_expected = st.sidebar.checkbox("Mostrar también caídas esperadas (patrón diario)", value=False)
st.sidebar.divider()
st.sidebar.caption("Los huecos de datos (> 1 min) se ven en blanco y sombreados. "
                   "El 'horario activo' excluye los 15 min alrededor de cada hueco.")

view = D.filter_range(df, d0, d1, h0, h1)
t_lo, t_hi = pd.Timestamp(d0), pd.Timestamp(d1) + pd.Timedelta(days=1)
view_gaps = D.gaps_in_range(gaps, t_lo, t_hi)

tab_dash, tab_chat = st.tabs(["📊 Dashboard", "🤖 Chatbot"])

# ================================================================ DASHBOARD
def render_dashboard():
    st.title("Disponibilidad histórica de tiendas")
    if view.empty:
        st.warning("No hay datos para ese filtro.")
        return

    # ---------- KPIs
    k = D.kpis(view, df, gaps, h0, h1)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Máximo", D.fmt_num(k["max"]))
    c1.caption(f"{k['max_ts']:%d %b %Y · %H:%M:%S}")
    c2.metric("Promedio", D.fmt_num(k["mean"]))
    c2.caption(f"{len(view):,} registros".replace(",", "."))
    # Caídas cuyo punto más bajo cae dentro del rango filtrado (fechas y horas)
    t_min = drops["minimo_en"]
    range_drops = drops[(t_min.dt.date >= d0) & (t_min.dt.date <= d1)
                        & (t_min.dt.hour >= h0) & (t_min.dt.hour <= h1)]
    anom = range_drops[range_drops["tipo"] == "anómala"]
    c3.metric("Caídas anómalas", len(anom),
              help="Caídas > 10 % en < 15 min, fuera del patrón diario y lejos de huecos de datos.")
    if anom.empty:
        c3.caption("Ninguna en el rango")
    else:
        worst = anom.loc[anom["caida_pct"].idxmin()]
        pct = f"{worst['caida_pct']:.1f} %".replace(".", ",")
        c3.caption(f"Peor: {worst['minimo_en']:%d %b %Y · %H:%M:%S} · {pct}")
    dod = k["dod"]
    if dod:
        c4.metric("Promedio último día vs anterior", D.fmt_num(dod["promedio_dia"]),
                  delta=f"{dod['cambio_pct']:+.1f} %".replace(".", ","))
        hrs = dod["horas_comparadas"]
        c4.caption(f"{dod['dia']} vs {dod['dia_anterior']} · horas {hrs[0]}–{hrs[-1]} comunes")
    else:
        c4.metric("Promedio último día vs anterior", "—")
        c4.caption("No hay día anterior comparable")

    # ---------- Serie de tiempo
    plot_df = D.series_with_breaks(view)
    fig = go.Figure()
    for _, g in view_gaps.iterrows():
        fig.add_vrect(x0=g["inicio"], x1=g["fin"], line_width=0, layer="below",
                      fillcolor=GAP_FILL_NIGHT if g["tipo"] == "nocturno" else GAP_FILL)
    fig.add_trace(go.Scattergl(
        x=plot_df["timestamp"], y=plot_df["value"], mode="lines", name="Tiendas visibles",
        line=dict(color=BLUE, width=2), connectgaps=False,
        hovertemplate="%{x|%d %b %H:%M:%S}<br><b>%{y:,.0f}</b> tiendas visibles<extra></extra>",
    ))
    # Leyenda para el sombreado de huecos
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Hueco de datos",
                             marker=dict(symbol="square", size=12, color="rgba(138,137,133,0.35)")))

    vd = range_drops
    if not show_expected:
        vd = vd[vd["tipo"] == "anómala"]
    for tipo, color, size in (("anómala", RED, 12), ("esperada", GRAY, 9)):
        sub = vd[vd["tipo"] == tipo]
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub["minimo_en"], y=sub["valor_min"], mode="markers", name=f"Caída {tipo}",
            marker=dict(symbol="triangle-down", size=size, color=color,
                        line=dict(width=2, color="white")),
            customdata=sub[["caida_pct", "tipico_pct"]],
            hovertemplate=("%{x|%d %b %H:%M:%S}<br>Caída <b>%{customdata[0]:.1f} %</b>"
                           "<br>Típico a esa hora: %{customdata[1]:.1f} %<extra></extra>"),
        ))
    base_layout(fig, height=440, title="Serie de tiempo (zoom: arrastra o usa los botones)",
                hovermode="closest",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    fig.update_xaxes(rangeselector=dict(buttons=[
        dict(count=1, label="1 h", step="hour", stepmode="backward"),
        dict(count=6, label="6 h", step="hour", stepmode="backward"),
        dict(count=1, label="1 d", step="day", stepmode="backward"),
        dict(step="all", label="Todo"),
    ]))
    fig.update_yaxes(title="Tiendas visibles", tickformat=",.0f")
    st.plotly_chart(fig, width="stretch")

    # ---------- Perfil por hora + día de la semana
    left, right = st.columns(2)
    with left:
        prof = D.hourly_profile(view, gaps)
        fig_h = go.Figure(go.Bar(
            x=prof["hora"], y=prof["mean"], marker_color=BLUE, name="Promedio",
            hovertemplate="%{x}:00 h<br><b>%{y:,.0f}</b> tiendas visibles<extra></extra>",
        ))
        empty = prof[prof["mean"].isna()]["hora"].tolist()
        if empty:
            fig_h.add_annotation(x=sum(empty) / len(empty), y=0, yref="paper", yanchor="bottom",
                                 text="sin datos<br>(apagón)", showarrow=False,
                                 font=dict(size=11, color=GRAY))
        base_layout(fig_h, title="Perfil promedio por hora del día (solo datos reales)", bargap=0.15)
        fig_h.update_layout(barcornerradius=4)
        fig_h.update_xaxes(dtick=1, range=[-0.6, 23.6], title="Hora")
        fig_h.update_yaxes(tickformat=",.0f")
        st.plotly_chart(fig_h, width="stretch")
    with right:
        wd = D.weekday_comparison(view, gaps).dropna(subset=["mean"])
        fig_w = go.Figure(go.Bar(
            x=wd["dia"], y=wd["mean"], marker_color=BLUE,
            text=[f"n={int(n)}" for n in wd["n_dias"]], textposition="outside",
            textfont=dict(color=GRAY),
            hovertemplate="%{x}<br><b>%{y:,.0f}</b> tiendas visibles (promedio)<extra></extra>",
        ))
        base_layout(fig_w, title="Promedio por día de la semana", bargap=0.3)
        fig_w.update_layout(barcornerradius=4)
        fig_w.update_yaxes(tickformat=",.0f")
        st.plotly_chart(fig_w, width="stretch")
        st.caption("n = número de días de ese tipo en el rango. Solo hay 11 días, así que cada barra "
                   "promedia 1 o 2 días; el 11 feb está incompleto (termina 15:00).")

    # ---------- Tablas
    st.subheader("Caídas anómalas")
    st.caption(f"Caídas > {D.DROP_PCT:.0%} en < 15 min frente al máximo de los 15 min previos, "
               "excluyendo las pegadas a un hueco de datos. **Anómala** = al menos "
               f"{D.EXCESS_PP:.0f} pp peor que lo típico a esa misma hora otros días y con referencia "
               f"≥ {D.fmt_num(D.MIN_REF)}. Activa la casilla de la barra lateral para ver también las esperadas.")
    if vd.empty:
        st.info("No hay caídas en el rango seleccionado.")
    else:
        st.dataframe(
            vd[["minimo_en", "valor_ref", "valor_min", "caida_pct", "tipico_pct", "exceso_pp", "tipo"]],
            hide_index=True, width="stretch",
            column_config={
                "minimo_en": st.column_config.DatetimeColumn("Punto más bajo", format="DD MMM YYYY HH:mm:ss"),
                "valor_ref": st.column_config.NumberColumn("Referencia (máx. 15 min)", format="localized"),
                "valor_min": st.column_config.NumberColumn("Valor mínimo", format="localized"),
                "caida_pct": st.column_config.NumberColumn("Caída %", format="%.1f %%"),
                "tipico_pct": st.column_config.NumberColumn("Típico a esa hora %", format="%.1f %%"),
                "exceso_pp": st.column_config.NumberColumn("Exceso (pp)", format="%.1f"),
                "tipo": "Tipo",
            },
        )

    st.subheader("Huecos de datos")
    st.caption("Periodos de más de 1 minuto sin registros (fuente: data/gaps.csv).")
    st.dataframe(
        view_gaps[["inicio", "fin", "duracion_min", "tipo"]],
        hide_index=True, width="stretch",
        column_config={
            "inicio": st.column_config.DatetimeColumn("Inicio", format="DD MMM YYYY HH:mm:ss"),
            "fin": st.column_config.DatetimeColumn("Fin", format="DD MMM YYYY HH:mm:ss"),
            "duracion_min": st.column_config.NumberColumn("Duración (min)", format="%.1f"),
            "tipo": "Tipo",
        },
    )

with tab_dash:
    render_dashboard()

# ================================================================ CHATBOT
with tab_chat:
    st.title("Pregúntale a los datos")
    st.caption(f"Modelo `{C.MODEL}` con tool use: cada número sale de una consulta en pandas, "
               "no de la memoria del modelo.")

    if "api_history" not in st.session_state:
        st.session_state.api_history = []   # mensajes para la API (incluye tool_use/tool_result)
        st.session_state.chat_log = []      # lo que se pinta en pantalla
        st.session_state.n_preguntas = 0    # no se reinicia con "Borrar chat"
    limit_reached = st.session_state.n_preguntas >= MAX_PREGUNTAS

    SUGERIDAS = [
        "¿Cuándo fue el máximo?",
        "¿Qué pasó el 9 de febrero entre 20:30 y 21:10?",
        "¿Cuántas tiendas había a las 3 a. m. del 4 de febrero?",
    ]
    pending = None
    cols = st.columns(len(SUGERIDAS) + 1)
    for col, q in zip(cols, SUGERIDAS):
        if col.button(q, width="stretch", disabled=limit_reached):
            pending = q
    if cols[-1].button("🗑️ Borrar chat", width="stretch"):
        st.session_state.api_history = []
        st.session_state.chat_log = []
        st.rerun()

    def render_calls(calls):
        if calls:
            with st.expander(f"🔧 {len(calls)} consulta(s) a los datos"):
                for c in calls:
                    st.code(f"{c['tool']}({c['args']})" + ("" if c["ok"] else "  ← error"), language="python")

    for msg in st.session_state.chat_log:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            render_calls(msg.get("calls"))

    if limit_reached:
        st.info(f"¡Gracias por probar el chatbot! Llegaste al máximo de {MAX_PREGUNTAS} preguntas "
                "de esta sesión. Puedes seguir explorando el Dashboard, o recargar la página "
                "para empezar una sesión nueva.")
    prompt = st.chat_input("Pregunta sobre la disponibilidad de tiendas…", disabled=limit_reached) or pending
    if prompt and not limit_reached:
        st.session_state.n_preguntas += 1
        st.session_state.chat_log.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            status = st.status("Consultando los datos…", expanded=True)
            try:
                answer, calls = C.chat_turn(
                    client(), st.session_state.api_history, prompt,
                    on_tool=lambda c: status.write(f"🔧 `{c['tool']}({c['args']})`"),
                )
                status.update(label=f"Listo · {len(calls)} consulta(s) a los datos",
                              state="complete", expanded=False)
                st.markdown(answer)
                st.session_state.chat_log.append({"role": "assistant", "content": answer, "calls": calls})
            except C.ChatError as e:
                status.update(label="Error", state="error", expanded=False)
                st.error(str(e))
                st.session_state.chat_log.append({"role": "assistant", "content": f"⚠️ {e}"})
            except Exception as e:  # cualquier otro fallo: no romper la app
                status.update(label="Error", state="error", expanded=False)
                st.error(f"Error inesperado: {e}")
                st.session_state.chat_log.append({"role": "assistant", "content": f"⚠️ Error inesperado: {e}"})
        if st.session_state.n_preguntas >= MAX_PREGUNTAS:
            st.rerun()  # muestra el aviso y deshabilita la entrada de inmediato
