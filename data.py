"""
data.py - Carga de datos y métricas (pandas puro, sin Streamlit).

Lo usan tanto el dashboard (app.py) como las herramientas del chatbot (tools.py),
así los números del gráfico y los del chatbot salen exactamente del mismo código.
"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
SERIES_PATH = DATA_DIR / "clean.parquet"
GAPS_PATH = DATA_DIR / "gaps.csv"

METRIC = "synthetic_monitoring_visible_stores"
UNIT = "tiendas visibles"

# --- Parámetros de la detección de caídas (elegidos a mano, ver README) ---
DROP_PCT = 0.10                        # caída mínima: 10 %
DROP_WINDOW = pd.Timedelta("15min")    # ... en menos de 15 minutos
GAP_MARGIN = pd.Timedelta("15min")     # margen alrededor de un hueco que se ignora
EXCESS_PP = 5.0                        # puntos porcentuales peor que lo típico a esa hora
MIN_REF = 100_000                      # por debajo de esto (madrugada) es ruido
BREAK_THRESHOLD = pd.Timedelta("1min") # separación que corta la línea del gráfico

DIAS_ES = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]


# ---------------------------------------------------------------- carga
def load_series() -> pd.DataFrame:
    """Serie limpia: columnas timestamp (hora local Colombia) y value."""
    df = pd.read_parquet(SERIES_PATH)
    return df.sort_values("timestamp").reset_index(drop=True)


def load_gaps() -> pd.DataFrame:
    """Huecos de datos > 1 min: inicio, fin, duracion (Timedelta), duracion_min, tipo."""
    gaps = pd.read_csv(GAPS_PATH, parse_dates=["inicio", "fin"])
    gaps["duracion"] = gaps["fin"] - gaps["inicio"]
    return gaps.sort_values("inicio").reset_index(drop=True)


# ---------------------------------------------------------------- utilidades
def fmt_num(v) -> str:
    """6198472 -> '6.198.472' (formato es-CO)."""
    return f"{v:,.0f}".replace(",", ".")


def fmt_ts(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def near_gap_mask(ts: pd.Series, gaps: pd.DataFrame, margin: pd.Timedelta) -> pd.Series:
    """True para los puntos que están a menos de `margin` de un hueco de datos."""
    mask = pd.Series(False, index=ts.index)
    for _, g in gaps.iterrows():
        mask |= (ts >= g["inicio"] - margin) & (ts <= g["fin"] + margin)
    return mask


def active_mask(df: pd.DataFrame, gaps: pd.DataFrame) -> pd.Series:
    """Horario activo = todo lo que NO está pegado a un hueco.
    Quita los ceros/valores mínimos de los reinicios nocturnos.
    El inicio del dataset (1 feb 06:11, justo después de un apagón que no vemos)
    se trata igual que el final de un hueco."""
    ts = df["timestamp"]
    start = load_series_start()
    return ~near_gap_mask(ts, gaps, GAP_MARGIN) & (ts > start + GAP_MARGIN)


def load_series_start() -> pd.Timestamp:
    """Primer timestamp de todo el dataset (no del rango filtrado)."""
    global _SERIES_START
    if _SERIES_START is None:
        _SERIES_START = pd.read_parquet(SERIES_PATH, columns=["timestamp"])["timestamp"].min()
    return _SERIES_START


_SERIES_START = None


def filter_range(df: pd.DataFrame, start_date, end_date, hour_min=0, hour_max=23) -> pd.DataFrame:
    """Filtra por rango de fechas (inclusive) y rango de horas del día (inclusive)."""
    d = df["timestamp"].dt.date
    h = df["timestamp"].dt.hour
    m = (d >= start_date) & (d <= end_date) & (h >= hour_min) & (h <= hour_max)
    return df[m]


def gaps_in_range(gaps: pd.DataFrame, start, end) -> pd.DataFrame:
    """Huecos que se solapan con [start, end]."""
    return gaps[(gaps["fin"] >= start) & (gaps["inicio"] <= end)]


def find_gap(ts, gaps: pd.DataFrame):
    """Devuelve el hueco (fila) que contiene ts, o None."""
    hit = gaps[(gaps["inicio"] < ts) & (gaps["fin"] > ts)]
    return None if hit.empty else hit.iloc[0]


# ---------------------------------------------------------------- KPIs
def day_over_day(full: pd.DataFrame, gaps: pd.DataFrame, day, hour_min=0, hour_max=23):
    """% de cambio del promedio de `day` vs el día anterior.
    Solo usa las horas que tienen datos activos en AMBOS días (comparación justa)."""
    day = pd.Timestamp(day).date()
    prev = (pd.Timestamp(day) - pd.Timedelta(days=1)).date()
    act = full[active_mask(full, gaps)]
    act = act[(act["timestamp"].dt.hour >= hour_min) & (act["timestamp"].dt.hour <= hour_max)]
    a = act[act["timestamp"].dt.date == day]
    b = act[act["timestamp"].dt.date == prev]
    if a.empty or b.empty:
        return None
    common = set(a["timestamp"].dt.hour) & set(b["timestamp"].dt.hour)
    if not common:
        return None
    a = a[a["timestamp"].dt.hour.isin(common)]["value"].mean()
    b = b[b["timestamp"].dt.hour.isin(common)]["value"].mean()
    return {
        "dia": str(day), "dia_anterior": str(prev),
        "promedio_dia": a, "promedio_anterior": b,
        "cambio_pct": (a - b) / b * 100, "horas_comparadas": sorted(common),
    }


def kpis(df: pd.DataFrame, full: pd.DataFrame, gaps: pd.DataFrame, hour_min=0, hour_max=23) -> dict:
    """KPIs del rango filtrado `df` (full se usa para el día anterior)."""
    if df.empty:
        return {}
    i_max = df["value"].idxmax()
    act = df[active_mask(df, gaps)]
    out = {
        "max": df.at[i_max, "value"], "max_ts": df.at[i_max, "timestamp"],
        "mean": df["value"].mean(),
        "min_active": None, "min_active_ts": None,
        "dod": day_over_day(full, gaps, df["timestamp"].max(), hour_min, hour_max),
    }
    if not act.empty:
        i_min = act["value"].idxmin()
        out["min_active"] = act.at[i_min, "value"]
        out["min_active_ts"] = act.at[i_min, "timestamp"]
    return out


# ---------------------------------------------------------------- gráficos
def series_with_breaks(df: pd.DataFrame) -> pd.DataFrame:
    """Inserta un NaN donde haya > 1 min entre puntos, para que plotly NO una
    con una línea los huecos de datos (ni los cortes que crea el filtro de horas)."""
    if df.empty:
        return df
    gap_after = df["timestamp"].diff().shift(-1) > BREAK_THRESHOLD
    breaks = df.loc[gap_after, ["timestamp"]].copy()
    breaks["timestamp"] = breaks["timestamp"] + pd.Timedelta("5s")
    breaks["value"] = float("nan")
    return pd.concat([df, breaks]).sort_values("timestamp").reset_index(drop=True)


def hourly_profile(df: pd.DataFrame, gaps: pd.DataFrame) -> pd.DataFrame:
    """Promedio por hora del día (0-23), solo con datos activos. Horas sin datos = NaN."""
    act = df[active_mask(df, gaps)]
    prof = act.groupby(act["timestamp"].dt.hour)["value"].agg(["mean", "count"])
    prof = prof.reindex(range(24))
    prof.index.name = "hora"
    return prof.reset_index()


def weekday_comparison(df: pd.DataFrame, gaps: pd.DataFrame) -> pd.DataFrame:
    """Promedio por día de la semana = promedio de los promedios diarios."""
    act = df[active_mask(df, gaps)]
    daily = act.groupby(act["timestamp"].dt.date)["value"].mean()
    daily.index = pd.to_datetime(daily.index)
    out = daily.groupby(daily.index.dayofweek).agg(["mean", "count"])
    out = out.reindex(range(7)).reset_index(names="dow")
    out["dia"] = out["dow"].map(lambda i: DIAS_ES[i])
    return out.rename(columns={"count": "n_dias"})


# ---------------------------------------------------------------- caídas
def detect_drops(df: pd.DataFrame, gaps: pd.DataFrame) -> pd.DataFrame:
    """Caídas > DROP_PCT en < DROP_WINDOW, excluyendo las pegadas a huecos.

    1. ref = máximo de los 15 min previos; pct = (valor - ref) / ref.
    2. Candidatos: pct < -10 % y lejos (> margen + ventana) de cualquier hueco.
    3. Candidatos a menos de 15 min entre sí = un mismo evento (se guarda el punto más bajo).
    4. Clasificación:
       'anómala'  si ref >= MIN_REF y la caída es >= EXCESS_PP puntos peor que la
                  mediana de lo que pasa a esa misma hora los otros días;
       'esperada' si no (patrón diario de cierre nocturno o ruido de madrugada).
    """
    s = df.set_index("timestamp")["value"].astype(float)
    ref = s.rolling(DROP_WINDOW).max()
    pct = (s - ref) / ref

    near = near_gap_mask(s.index.to_series(), gaps, GAP_MARGIN + DROP_WINDOW)
    cand = pct[(pct < -DROP_PCT) & ~near.values]
    cols = ["inicio", "fin", "minimo_en", "valor_ref", "valor_min",
            "caida_pct", "tipico_pct", "exceso_pp", "tipo"]
    if cand.empty:
        return pd.DataFrame(columns=cols)

    event_id = (cand.index.to_series().diff() > DROP_WINDOW).cumsum()
    days = pd.Series(s.index.normalize().unique())
    rows = []
    for _, grp in cand.groupby(event_id.values):
        t = grp.idxmin()
        # ¿Qué pasa normalmente a esta misma hora en los otros días?
        same_time = [d + (t - t.normalize()) for d in days if d != t.normalize()]
        typical = pct.reindex(same_time).dropna()
        typ = typical.median() * 100 if not typical.empty else 0.0
        drop = grp.min() * 100
        excess = drop - typ
        anomalous = ref[t] >= MIN_REF and excess <= -EXCESS_PP
        rows.append({
            "inicio": grp.index[0] - DROP_WINDOW,  # ventana donde estaba el máximo de referencia
            "fin": grp.index[-1],
            "minimo_en": t,
            "valor_ref": ref[t], "valor_min": s[t],
            "caida_pct": round(drop, 1), "tipico_pct": round(typ, 1),
            "exceso_pp": round(excess, 1),
            "tipo": "anómala" if anomalous else "esperada",
        })
    return pd.DataFrame(rows, columns=cols)
