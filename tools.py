"""
tools.py - Herramientas que el chatbot puede llamar (tool use / function calling).

Cada herramienta es una función de pandas que devuelve un dict JSON-serializable.
El modelo NUNCA calcula números: los pide aquí. Si una fecha cae en un hueco o
fuera del rango, la herramienta lo dice explícitamente en el campo "estado".
"""
from functools import lru_cache

import pandas as pd

import data as D


# ---------------------------------------------------------------- contexto (se carga una vez)
@lru_cache(maxsize=1)
def _ctx():
    df = D.load_series()
    gaps = D.load_gaps()
    drops = D.detect_drops(df, gaps)
    return df, gaps, drops


def _range():
    df, _, _ = _ctx()
    return df["timestamp"].min(), df["timestamp"].max()


def _parse_ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(str(text).replace("T", " "))


def _parse_day(text: str) -> pd.Timestamp:
    return _parse_ts(text).normalize()


def _out_of_range(ts):
    lo, hi = _range()
    return {
        "estado": "fuera_de_rango",
        "consultado": D.fmt_ts(ts),
        "rango_disponible": {"desde": D.fmt_ts(lo), "hasta": D.fmt_ts(hi)},
    }


def _gap_dict(g) -> dict:
    return {
        "inicio": D.fmt_ts(g["inicio"]), "fin": D.fmt_ts(g["fin"]),
        "duracion_min": round(float(g["duracion_min"]), 1), "tipo": g["tipo"],
    }


def _drop_dict(r) -> dict:
    return {
        "minimo_en": D.fmt_ts(r["minimo_en"]),
        "valor_referencia": int(r["valor_ref"]), "valor_minimo": int(r["valor_min"]),
        "caida_pct": float(r["caida_pct"]),
        "tipico_misma_hora_pct": float(r["tipico_pct"]),
        "tipo": r["tipo"],
    }


def _day_frame(day: pd.Timestamp):
    df, _, _ = _ctx()
    return df[df["timestamp"].dt.normalize() == day]


# ---------------------------------------------------------------- herramientas
def valor_en(fecha_hora: str) -> dict:
    """Valor de la métrica en un instante (el registro más cercano, máx. 1 min)."""
    df, gaps, _ = _ctx()
    ts = _parse_ts(fecha_hora)
    lo, hi = _range()
    if ts < lo or ts > hi:
        return _out_of_range(ts)
    g = D.find_gap(ts, gaps)
    if g is not None:
        return {"estado": "hueco", "consultado": D.fmt_ts(ts),
                "mensaje": "No hay datos en ese momento: cae dentro de un hueco de datos.",
                "hueco": _gap_dict(g)}
    i = (df["timestamp"] - ts).abs().idxmin()
    row = df.loc[i]
    if abs(row["timestamp"] - ts) > pd.Timedelta("1min"):
        return {"estado": "sin_registro_cercano", "consultado": D.fmt_ts(ts)}
    near = bool(D.near_gap_mask(pd.Series([row["timestamp"]]), gaps, D.GAP_MARGIN).iloc[0])
    return {
        "estado": "ok", "consultado": D.fmt_ts(ts),
        "registro": D.fmt_ts(row["timestamp"]), "valor": int(row["value"]),
        "unidad": D.UNIT,
        "advertencia": ("Este punto está pegado a un hueco de datos (reinicio): "
                        "el valor puede no ser representativo.") if near else None,
    }


def resumen_dia(fecha: str) -> dict:
    """Resumen de un día: promedio, máximo, mínimo activo, huecos y caídas."""
    _, gaps, drops = _ctx()
    day = _parse_day(fecha)
    d = _day_frame(day)
    if d.empty:
        return _out_of_range(day)
    k = D.kpis(d, _ctx()[0], gaps)
    day_gaps = D.gaps_in_range(gaps, day, day + pd.Timedelta(days=1))
    day_drops = drops[drops["minimo_en"].dt.normalize() == day]
    return {
        "estado": "ok", "fecha": str(day.date()), "dia_semana": D.DIAS_ES[day.dayofweek],
        "primer_registro": D.fmt_ts(d["timestamp"].min()),
        "ultimo_registro": D.fmt_ts(d["timestamp"].max()),
        "n_registros": int(len(d)),
        "promedio": int(round(k["mean"])),
        "maximo": int(k["max"]), "maximo_en": D.fmt_ts(k["max_ts"]),
        "minimo_activo": None if k["min_active"] is None else int(k["min_active"]),
        "minimo_activo_en": None if k["min_active_ts"] is None else D.fmt_ts(k["min_active_ts"]),
        "nota_minimo": "El mínimo activo excluye los 15 min alrededor de cada hueco (reinicios).",
        "huecos": [_gap_dict(g) for _, g in day_gaps.iterrows()],
        "caidas_anomalas": [_drop_dict(r) for _, r in day_drops[day_drops["tipo"] == "anómala"].iterrows()],
        "n_caidas_esperadas": int((day_drops["tipo"] == "esperada").sum()),
        "unidad": D.UNIT,
    }


def pico_dia(fecha: str | None) -> dict:
    """Máximo de un día, o de todo el período si fecha es null."""
    df, _, _ = _ctx()
    if fecha:
        day = _parse_day(fecha)
        d = _day_frame(day)
        if d.empty:
            return _out_of_range(day)
        alcance = str(day.date())
    else:
        d, alcance = df, "todo el período"
    i = d["value"].idxmax()
    return {"estado": "ok", "alcance": alcance,
            "maximo": int(d.at[i, "value"]), "maximo_en": D.fmt_ts(d.at[i, "timestamp"]),
            "unidad": D.UNIT}


def caidas(desde: str, hasta: str) -> dict:
    """Qué pasó entre dos instantes: cambio inicio->fin, mínimo, y caídas detectadas."""
    df, gaps, drops = _ctx()
    t0, t1 = _parse_ts(desde), _parse_ts(hasta)
    if t1 <= t0:
        return {"estado": "error", "mensaje": "'hasta' debe ser posterior a 'desde'."}
    lo, hi = _range()
    if t1 < lo or t0 > hi:
        return _out_of_range(t0)
    w = df[(df["timestamp"] >= t0) & (df["timestamp"] <= t1)]
    win_gaps = D.gaps_in_range(gaps, t0, t1)
    win_drops = drops[(drops["minimo_en"] >= t0) & (drops["minimo_en"] <= t1)]
    if w.empty:
        return {"estado": "hueco", "mensaje": "No hay datos en esa ventana.",
                "huecos": [_gap_dict(g) for _, g in win_gaps.iterrows()]}
    first, last = w.iloc[0], w.iloc[-1]
    i_min, i_max = w["value"].idxmin(), w["value"].idxmax()
    return {
        "estado": "ok",
        "desde": D.fmt_ts(first["timestamp"]), "valor_inicio": int(first["value"]),
        "hasta": D.fmt_ts(last["timestamp"]), "valor_fin": int(last["value"]),
        "cambio_inicio_fin_pct": round((last["value"] - first["value"]) / first["value"] * 100, 1),
        "minimo": int(w.at[i_min, "value"]), "minimo_en": D.fmt_ts(w.at[i_min, "timestamp"]),
        "caida_max_desde_inicio_pct": round((w.at[i_min, "value"] - first["value"]) / first["value"] * 100, 1),
        "maximo": int(w.at[i_max, "value"]), "maximo_en": D.fmt_ts(w.at[i_max, "timestamp"]),
        "caidas_detectadas": [_drop_dict(r) for _, r in win_drops.iterrows()],
        "regla_caidas": ("caída >10 % en <15 min frente al máximo de los 15 min previos; "
                         "'anómala' si es ≥5 pp peor que lo típico a esa hora, "
                         "'esperada' si sigue el patrón diario"),
        "huecos_en_ventana": [_gap_dict(g) for _, g in win_gaps.iterrows()],
        "unidad": D.UNIT,
    }


def comparar_dias(fecha_a: str, fecha_b: str) -> dict:
    """Compara dos días usando solo las horas que tienen datos en ambos."""
    df, gaps, _ = _ctx()
    a, b = _parse_day(fecha_a), _parse_day(fecha_b)
    ra, rb = resumen_dia(str(a.date())), resumen_dia(str(b.date()))
    if ra["estado"] != "ok" or rb["estado"] != "ok":
        return {"estado": "fuera_de_rango", "dia_a": ra, "dia_b": rb}
    act = df[D.active_mask(df, gaps)]
    da = act[act["timestamp"].dt.normalize() == a]
    db = act[act["timestamp"].dt.normalize() == b]
    common = sorted(set(da["timestamp"].dt.hour) & set(db["timestamp"].dt.hour))
    ma = da[da["timestamp"].dt.hour.isin(common)]["value"].mean()
    mb = db[db["timestamp"].dt.hour.isin(common)]["value"].mean()
    return {
        "estado": "ok",
        "dia_a": {k: ra[k] for k in ("fecha", "dia_semana", "promedio", "maximo", "maximo_en")},
        "dia_b": {k: rb[k] for k in ("fecha", "dia_semana", "promedio", "maximo", "maximo_en")},
        "horas_comparadas": common,
        "promedio_a_horas_comunes": int(round(ma)), "promedio_b_horas_comunes": int(round(mb)),
        "diferencia_b_vs_a_pct": round((mb - ma) / ma * 100, 1),
        "unidad": D.UNIT,
    }


def perfil_hora(hora: int) -> dict:
    """Promedio a una hora del día (0-23) a través de todos los días, solo datos activos."""
    df, gaps, _ = _ctx()
    if not 0 <= int(hora) <= 23:
        return {"estado": "error", "mensaje": "La hora debe estar entre 0 y 23."}
    act = df[D.active_mask(df, gaps)]
    h = act[act["timestamp"].dt.hour == int(hora)]
    if h.empty:
        return {"estado": "sin_datos", "hora": int(hora),
                "mensaje": ("No hay datos activos a esa hora: cae en el apagón nocturno "
                            "(~00:06-06:11) o pegada a un hueco.")}
    per_day = h.groupby(h["timestamp"].dt.date)["value"].mean()
    return {
        "estado": "ok", "hora": int(hora),
        "promedio": int(round(h["value"].mean())),
        "por_dia": {str(k): int(round(v)) for k, v in per_day.items()},
        "dia_mas_alto": str(per_day.idxmax()), "dia_mas_bajo": str(per_day.idxmin()),
        "unidad": D.UNIT,
    }


def huecos_datos() -> dict:
    """Lista de huecos de datos > 1 min."""
    _, gaps, _ = _ctx()
    return {
        "estado": "ok", "total": int(len(gaps)),
        "por_tipo": gaps["tipo"].value_counts().to_dict(),
        "huecos": [_gap_dict(g) for _, g in gaps.iterrows()],
        "nota": "Los 'nocturnos' son el apagón diario (~00:06-06:11); los 'operativos' ocurren en horario activo.",
    }


# ---------------------------------------------------------------- definiciones para la API
def _tool(name, description, props, required):
    return {
        "name": name, "description": description, "strict": True,
        "input_schema": {"type": "object", "properties": props,
                         "required": required, "additionalProperties": False},
    }


_TS = {"type": "string", "description": "Fecha y hora local (Colombia), formato 'YYYY-MM-DD HH:MM'."}
_DAY = {"type": "string", "description": "Fecha, formato 'YYYY-MM-DD'."}

TOOLS = [
    _tool("valor_en", "Valor de la métrica (tiendas visibles) en un instante. Indica si cae en un hueco o fuera de rango.",
          {"fecha_hora": _TS}, ["fecha_hora"]),
    _tool("resumen_dia", "Resumen de un día: promedio, máximo, mínimo activo, huecos y caídas anómalas.",
          {"fecha": _DAY}, ["fecha"]),
    _tool("pico_dia", "Máximo de un día y a qué hora ocurrió. Con fecha null devuelve el máximo de todo el período.",
          {"fecha": {"type": ["string", "null"], "description": "Fecha 'YYYY-MM-DD', o null para todo el período."}},
          ["fecha"]),
    _tool("caidas", "Analiza una ventana de tiempo: cambio inicio→fin, mínimo, caídas detectadas y huecos.",
          {"desde": _TS, "hasta": _TS}, ["desde", "hasta"]),
    _tool("comparar_dias", "Compara dos días (promedio en horas comunes, máximos).",
          {"fecha_a": _DAY, "fecha_b": _DAY}, ["fecha_a", "fecha_b"]),
    _tool("perfil_hora", "Promedio a una hora del día (0-23) en todos los días, y el valor por día.",
          {"hora": {"type": "integer", "description": "Hora del día, 0-23."}}, ["hora"]),
    _tool("huecos_datos", "Lista todos los huecos de datos (> 1 min) con su tipo (nocturno u operativo).",
          {}, []),
]

_FUNCS = {
    "valor_en": valor_en, "resumen_dia": resumen_dia, "pico_dia": pico_dia,
    "caidas": caidas, "comparar_dias": comparar_dias, "perfil_hora": perfil_hora,
    "huecos_datos": huecos_datos,
}


def _format_counts(obj):
    """Convierte enteros grandes a texto con punto de miles ('6.198.472') para que
    el modelo los copie tal cual, sin reformatearlos (y sin equivocarse)."""
    if isinstance(obj, dict):
        return {k: _format_counts(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_format_counts(v) for v in obj]
    if isinstance(obj, int) and not isinstance(obj, bool) and abs(obj) >= 1000:
        return D.fmt_num(obj)
    return obj


def run_tool(name: str, args: dict) -> dict:
    """Ejecuta una herramienta por nombre. Lanza excepción si algo falla
    (chatbot.py la convierte en un tool_result con is_error=True)."""
    if name not in _FUNCS:
        raise ValueError(f"Herramienta desconocida: {name}")
    return _format_counts(_FUNCS[name](**args))
