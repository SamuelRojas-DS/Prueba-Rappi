"""Ejecuta:  python probar_api.py   -> confirma que tu API key funciona y tiene saldo."""
import os

from dotenv import load_dotenv

load_dotenv()

if os.getenv("ANTHROPIC_API_KEY"):
    import anthropic
    r = anthropic.Anthropic().messages.create(
        model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
        max_tokens=30,
        messages=[{"role": "user", "content": "Di 'API funcionando' y nada más."}],
    )
    print("✅ Claude:", r.content[0].text)
elif os.getenv("OPENAI_API_KEY"):
    from openai import OpenAI
    r = OpenAI().chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": "Di 'API funcionando' y nada más."}],
    )
    print("✅ OpenAI:", r.choices[0].message.content)
else:
    print("❌ No encontré ninguna key en .env")
