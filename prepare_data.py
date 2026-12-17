r"""
prepare_data.py
Une los 201 CSV exportados de SignalFx (formato ancho), los pasa a formato largo,
limpia timestamps, detecta huecos y guarda data/clean.parquet + data/gaps.csv.

Uso:  .\.venv\Scripts\python.exe prepare_data.py
"""
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
OUT_PARQUET = Path("data/clean.parquet")
OUT_GAPS = Path("data/gaps.csv")
GAP_THRESHOLD = pd.Timedelta(minutes=1)
ID_COLS = ["Plot name", "metric (sf_metric)", "Value Prefix", "Value Suffix"]


def read_csv_any_encoding(path: Path) -> pd.DataFrame:
    """Intenta utf-8 y, si falla, latin-1."""
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def load_all(raw_dir: Path) -> pd.DataFrame:
    # 1. Leer todos los CSV, ignorando cualquier carpeta __MACOSX
    files = sorted(p for p in raw_dir.rglob("*.csv") if "__MACOSX" not in p.parts)
    print(f"Archivos CSV encontrados: {len(files)}")

    frames = []
    for f in files:
        wide = read_csv_any_encoding(f)
        # 2. Melt: de ancho (una columna por timestamp) a largo (timestamp, value)
        long = wide.melt(
            id_vars=[c for c in ID_COLS if c in wide.columns],
            var_name="timestamp_raw",
            value_name="value",
        )
        long["source_file"] = f.name
        frames.append(long)
    return pd.concat(frames, ignore_index=True)


def parse_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    # 3. "Fri Feb 06 2026 11:59:40 GMT-0500 (hora ...)" -> cortar desde " GMT"
    #    Los datos ya están en hora de Colombia (GMT-5), así que guardamos hora local.
    # Antes de descartar el offset, verificamos que sea el mismo en todos los archivos.
    offsets = df["timestamp_raw"].str.extract(r"GMT([+-]\d{4})")[0].dropna().unique()
    if len(offsets) == 1:
        print(f"Zona horaria única en todos los archivos: GMT{offsets[0]}")
    else:
        print(f"AVISO: se encontraron varios offsets de zona horaria: {list(offsets)}")
    text = df["timestamp_raw"].str.split(" GMT", n=1).str[0]
    df["timestamp"] = pd.to_datetime(text, format="%a %b %d %Y %H:%M:%S", errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df


def find_gaps(ts: pd.Series, threshold: pd.Timedelta) -> pd.DataFrame:
    # 5. Huecos: diferencia entre registros consecutivos mayor al umbral
    diffs = ts.diff()
    mask = diffs > threshold
    gaps = pd.DataFrame({
        "inicio": ts.shift(1)[mask].values,   # último registro antes del hueco
        "fin": ts[mask].values,               # primer registro después del hueco
        "duracion": diffs[mask].values,
    })
    gaps["duracion_min"] = (gaps["duracion"].dt.total_seconds() / 60).round(2)
    # Clasificar: el apagón nocturno (empieza ~medianoche y dura > 5 h) es esperado;
    # el resto son huecos durante la operación.
    t = gaps["inicio"].dt.time
    starts_near_midnight = (t >= pd.Timestamp("23:30").time()) | (t <= pd.Timestamp("01:00").time())
    is_night = starts_near_midnight & (gaps["duracion"] > pd.Timedelta(hours=5))
    gaps["tipo"] = is_night.map({True: "nocturno", False: "operativo"})
    return gaps.sort_values("duracion", ascending=False).reset_index(drop=True)


def format_hms(td: pd.Timedelta) -> str:
    total = int(td.total_seconds())
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def main():
    raw = load_all(RAW_DIR)
    print(f"Filas tras melt (con solapes): {len(raw):,}")

    df = parse_timestamps(raw)
    bad_ts = df["timestamp"].isna().sum()
    if bad_ts:
        print(f"AVISO: {bad_ts} timestamps no se pudieron parsear y se descartan")
    df = df.dropna(subset=["timestamp"])

    # 4. Eliminar duplicados por timestamp (los archivos se solapan) y ordenar.
    #    Primero revisamos si hay timestamps repetidos con valores distintos.
    conflicts = (df.dropna(subset=["value"])
                   .groupby("timestamp")["value"].nunique())
    n_conflicts = int((conflicts > 1).sum())
    print(f"Timestamps repetidos con valores distintos entre archivos: {n_conflicts}")

    # Preferimos la fila con valor no nulo cuando hay duplicados.
    df = (df.sort_values(["timestamp", "value"], na_position="last")
            .drop_duplicates(subset="timestamp", keep="first")
            .sort_values("timestamp")
            .reset_index(drop=True))
    clean = df[["timestamp", "value"]]

    gaps = find_gaps(clean["timestamp"], GAP_THRESHOLD)

    # 6. Guardar resultados
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(OUT_PARQUET, index=False)
    gaps_out = gaps.copy()
    gaps_out["duracion"] = gaps_out["duracion"].map(format_hms)
    gaps_out.to_csv(OUT_GAPS, index=False)

    # ---- Resumen ----
    v = clean["value"]
    print("\n===== RESUMEN =====")
    print(f"Filas limpias: {len(clean):,}")
    print(f"Rango: {clean['timestamp'].min()}  ->  {clean['timestamp'].max()}")
    print(f"Mínimo: {v.min():,.0f}  en {clean.loc[v.idxmin(), 'timestamp']}")
    print(f"Máximo: {v.max():,.0f}  en {clean.loc[v.idxmax(), 'timestamp']}")
    print(f"Nulos en value: {v.isna().sum():,}")
    counts = gaps["tipo"].value_counts()
    print(f"Huecos > 1 min: {len(gaps)}  "
          f"(nocturnos: {counts.get('nocturno', 0)}, operativos: {counts.get('operativo', 0)})")
    print("\nTop 5 huecos más largos:")
    print(gaps_out.head(5)[["inicio", "fin", "duracion", "tipo"]].to_string(index=False))
    print(f"\nGuardado: {OUT_PARQUET}  y  {OUT_GAPS}")


if __name__ == "__main__":
    main()
