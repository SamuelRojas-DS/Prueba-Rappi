"""
chatbot.py - Loop de tool use con el SDK oficial de Anthropic (sin Streamlit).

Flujo de una pregunta:
  1. Se manda el historial + las definiciones de herramientas al modelo.
  2. Si el modelo responde con stop_reason == "tool_use", ejecutamos CADA
     herramienta pedida (pandas, en tools.py) y devolvemos todos los resultados
     en un solo mensaje "user" con bloques tool_result.
  3. Repetimos hasta que el modelo responda con texto final (end_turn),
     con un máximo de MAX_STEPS vueltas.
El historial solo crece (append-only): nunca se editan turnos anteriores.
"""
import json
import os

import anthropic
from dotenv import load_dotenv

from tools import TOOLS, run_tool

load_dotenv()

MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
MAX_STEPS = 8

SYSTEM_PROMPT = """Eres el analista de datos de disponibilidad de tiendas de Rappi.
Respondes preguntas sobre UNA serie de tiempo: la métrica synthetic_monitoring_visible_stores
("tiendas visibles"), con un registro cada 10 segundos, del 2026-02-01 06:11 al 2026-02-11 15:00,
en hora local de Colombia (GMT-5).

Reglas:
- Todos los números SIEMPRE salen de las herramientas. Nunca inventes, estimes ni redondees
  a ojo un valor que no te haya devuelto una herramienta. Si no tienes el dato, llama a la herramienta.
- Si una herramienta responde estado "hueco", "fuera_de_rango" o "sin_datos", dilo
  explícitamente (por ejemplo: "no hay datos a esa hora porque cae en un hueco de 00:06 a 06:11")
  y no des un número para ese momento.
- Contexto útil: cada noche hay un apagón de datos (~00:06 a 06:11); justo antes y después la
  serie cae casi a 0 por el reinicio, eso no es una caída real. Las caídas se clasifican en
  "anómala" (fuera del patrón diario) y "esperada" (patrón diario de cierre nocturno o ruido).
- Responde en español, breve (2-4 frases o una lista corta), con unidades ("tiendas visibles",
  %, fecha y hora). Usa punto como separador de miles (6.198.472).
- Para preguntas sobre el máximo de todo el período usa pico_dia con fecha null.
- Si la pregunta no es sobre estos datos, dilo amablemente y ofrece qué sí puedes responder."""


class ChatError(Exception):
    """Error mostrable al usuario."""


def get_client() -> anthropic.Anthropic:
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise ChatError("Falta la variable ANTHROPIC_API_KEY (en .env local o en Variables de Railway).")
    return anthropic.Anthropic()


def _create(client, history):
    return client.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        tools=TOOLS,
        messages=history,
        output_config={"effort": "medium"},
        cache_control={"type": "ephemeral"},  # system + tools se cachean entre turnos
    )


def _text_of(response) -> str:
    return "\n".join(b.text for b in response.content if b.type == "text").strip()


def chat_turn(client, history: list, question: str, on_tool=None):
    """Procesa una pregunta. Modifica `history` (solo agrega) y devuelve
    (texto_respuesta, lista_de_llamadas). Si la API falla, deja `history` como
    estaba antes de la pregunta y lanza ChatError."""
    start_len = len(history)
    calls = []
    history.append({"role": "user", "content": question})
    try:
        for _ in range(MAX_STEPS):
            response = _create(client, history)
            # Se agrega el contenido completo (incluye bloques de thinking), sin modificarlo.
            history.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "tool_use":
                results = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue
                    try:
                        out = run_tool(block.name, block.input)
                        results.append({"type": "tool_result", "tool_use_id": block.id,
                                        "content": json.dumps(out, ensure_ascii=False)})
                        calls.append({"tool": block.name, "args": block.input, "ok": True})
                    except Exception as e:  # error de la herramienta -> el modelo lo ve
                        results.append({"type": "tool_result", "tool_use_id": block.id,
                                        "content": f"Error: {e}", "is_error": True})
                        calls.append({"tool": block.name, "args": block.input, "ok": False})
                    if on_tool:
                        on_tool(calls[-1])
                # TODOS los resultados en un solo mensaje user.
                history.append({"role": "user", "content": results})
                continue

            if response.stop_reason == "pause_turn":
                continue
            if response.stop_reason == "refusal":
                return "No puedo responder esa pregunta. Prueba a reformularla sobre los datos de disponibilidad.", calls
            if response.stop_reason == "max_tokens":
                return (_text_of(response) + "\n\n_(respuesta cortada por longitud)_").strip(), calls
            return _text_of(response) or "(sin respuesta)", calls

        return "Necesité demasiados pasos para responder; intenta una pregunta más concreta.", calls

    except anthropic.AuthenticationError:
        del history[start_len:]
        raise ChatError("La API key de Anthropic no es válida.")
    except anthropic.RateLimitError:
        del history[start_len:]
        raise ChatError("Límite de uso de la API alcanzado. Espera unos segundos y vuelve a intentar.")
    except anthropic.APIStatusError as e:
        del history[start_len:]
        if e.status_code >= 500:
            raise ChatError(f"La API de Anthropic tuvo un error temporal ({e.status_code}). Intenta de nuevo.")
        raise ChatError(f"Error de la API ({e.status_code}): {e.message}")
    except anthropic.APIConnectionError:
        del history[start_len:]
        raise ChatError("No se pudo conectar con la API de Anthropic. Revisa la conexión.")


if __name__ == "__main__":
    # Prueba rápida por consola: python chatbot.py
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    client = get_client()
    hist = []
    preguntas = sys.argv[1:] or [
        "¿Cuándo fue el máximo?",
        "¿Qué pasó el 9 de febrero entre 20:30 y 21:10?",
        "¿Cuántas tiendas había a las 3 a. m. del 4 de febrero?",
    ]
    for q in preguntas:
        txt, calls = chat_turn(client, hist, q)
        print(f"\n> {q}")
        for c in calls:
            print(f"   [tool] {c['tool']}({c['args']})")
        print(txt)
