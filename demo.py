"""Mini-script asíncrono: demo offline, cuenta web manual o API real."""
import argparse
import asyncio
import json
import logging
import sys

from chain import process_text
from demo_models import ManualAccountModel, ScriptedModel, tool_message

EXAMPLE = (
    "La API FastAPI usa caché Redis y persistencia PostgreSQL. "
    "Se agotaron las conexiones concurrentes a PostgreSQL y el servicio "
    "crítico de pedidos quedó fuera de servicio."
)
EXPECTED = {
    "tecnologias": ["FastAPI", "Redis", "PostgreSQL"],
    "nivel_de_criticidad": "alta",
    "resumen_tecnico": "API con caché en Redis y persistencia en PostgreSQL; caída por agotamiento de conexiones concurrentes.",
}


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["offline", "manual", "api"], default="offline")
    parser.add_argument("--text", default=None, help="Texto propio (manual o api).")
    args = parser.parse_args()
    if args.mode == "offline" and args.text is not None:
        parser.error("El modo offline usa un ejemplo fijo; para texto propio elegí manual o api.")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    text = args.text if args.text is not None else EXAMPLE
    model = None
    if args.mode == "offline":
        print("MODO OFFLINE: simulación determinista, sin inferencia ni API.", flush=True)
        model = ScriptedModel(responses=[
            tool_message('{"tecnologias": ['),
            tool_message(json.dumps(EXPECTED, ensure_ascii=False)),
        ])
    elif args.mode == "manual":
        print("MODO MANUAL: tu cuenta web, sin API; copiar/pegar.", flush=True)
        model = ManualAccountModel()
    try:
        result = await process_text(text, model=model)
    except Exception as error:
        logging.error("Demo fallida (%s).", type(error).__name__)
        return 1
    print(result.model_dump_json(indent=2))
    if isinstance(model, ScriptedModel):
        print(f"Intentos del modelo simulado: {model.calls}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
