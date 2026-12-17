# Disponibilidad de tiendas · Dashboard + Chatbot

App de Streamlit para explorar la disponibilidad histórica de tiendas de Rappi
(métrica `synthetic_monitoring_visible_stores`, un registro cada 10 s, del 1 al 11 de febrero de 2026,
hora de Colombia) y preguntarle a un chatbot que responde **solo con números calculados por herramientas**.

- **Dashboard:** filtros de fecha y hora, KPIs, serie interactiva con los huecos de datos en blanco
  y sombreados, perfil por hora, comparación por día de la semana, tabla de caídas anómalas y tabla de huecos.
- **Chatbot:** Claude (`claude-sonnet-5-5` por defecto) con *tool use*: el modelo decide qué
  herramienta de pandas llamar (`valor_en`, `resumen_dia`, `pico_dia`, `caidas`, `comparar_dias`,
  `perfil_hora`, `huecos_datos`), recibe el resultado y redacta la respuesta.

## Estructura

| Archivo | Qué hace |
|---|---|
| `prepare_data.py` | Une los 201 CSV crudos (formato ancho de SignalFx) → `data/clean.parquet` + `data/gaps.csv`. |
| `data.py` | Carga y métricas en pandas (KPIs, perfiles, detección de caídas). Lo usan el dashboard y el chatbot. |
| `tools.py` | Las 7 herramientas del chatbot + sus definiciones JSON Schema. |
| `chatbot.py` | System prompt y loop de tool use con el SDK `anthropic`. Se puede probar con `python chatbot.py`. |
| `app.py` | Interfaz Streamlit (solo UI). |

## Correr en local (Windows, PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env        # pega tu ANTHROPIC_API_KEY
python chatbot.py             # prueba las 3 preguntas de control por consola
streamlit run app.py
```

Para regenerar los datos limpios, pon los CSV en `data/raw/` y corre `python prepare_data.py`.

## Desplegar en Railway

1. Sube el repo a GitHub (`.env` y `data/raw/` están en `.gitignore`; `data/clean.parquet` y `data/gaps.csv` sí se suben).
2. En Railway: *New Project → Deploy from GitHub repo*.
3. En *Variables* agrega `ANTHROPIC_API_KEY` (y opcionalmente `ANTHROPIC_MODEL`).
4. Railway usa el `Procfile`: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`.
5. En *Settings → Networking* genera un dominio público.

## Supuestos y decisiones sobre los datos

- **Huecos:** hay 17 periodos de más de 1 min sin datos. 10 son el apagón nocturno (~00:06–06:11) y 7 ocurren en horario activo.
- **Horario activo:** se excluyen los 15 min alrededor de cada hueco, porque justo antes y después la serie cae casi a 0 por el reinicio.
- **Caídas anómalas:** caída de más del 10 % en menos de 15 min frente al máximo de los 15 min previos, lejos de cualquier hueco. Se marca *anómala* si es al menos 5 pp peor que la mediana de los otros días a esa misma hora y la referencia es ≥ 100.000. Si no cumple eso, es *esperada* (patrón diario o ruido de madrugada). Los umbrales están al inicio de `data.py`.
- **Unidad:** el valor de la métrica se muestra como "tiendas visibles". Su magnitud (hasta ~6,2 M) sugiere que podría ser un conteo agregado; es un supuesto.

## Licencia

MIT. Ver `LICENSE`.
