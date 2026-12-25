"""Pruebas de contrato y cadena LCEL real, sin claves ni red."""
import json
import os
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
from pydantic import ValidationError

from chain import (
    InvalidOutputError, ModelRefusalError, PROMPT, build_chain, process_text,
)
from config import ConfigurationError, create_model, get_config
from demo_models import ManualAccountModel, ScriptedModel, tool_message
from schemas import Criticidad, EntidadesTecnicas

VALID = {
    "tecnologias": ["FastAPI", "Redis", "PostgreSQL"],
    "nivel_de_criticidad": "alta",
    "resumen_tecnico": "Servicio crítico caído por agotamiento de conexiones.",
}


def reply(data=VALID, **kwargs):
    return tool_message(json.dumps(data), **kwargs)


class SchemaTests(unittest.TestCase):
    def test_valid(self):
        result = EntidadesTecnicas.model_validate(VALID)
        self.assertEqual(result.nivel_de_criticidad, Criticidad.alta)
        self.assertEqual(json.loads(result.model_dump_json()), VALID)

    def test_invalid_contracts(self):
        invalid = [
            {**VALID, "nivel_de_criticidad": "urgente"},
            {**VALID, "tecnologias": "Redis"},
            {**VALID, "tecnologias": [42]},
            {**VALID, "tecnologias": ["   "]},
            {**VALID, "tecnologias": ["Redis", "redis"]},
            {**VALID, "resumen_tecnico": "   "},
            {**VALID, "resumen_tecnico": "x" * 601},
            {**VALID, "otro": "campo"},
            {key: val for key, val in VALID.items() if key != "resumen_tecnico"},
        ]
        for data in invalid:
            with self.subTest(data=data), self.assertRaises(ValidationError):
                EntidadesTecnicas.model_validate(data)

    def test_empty_technologies_allowed(self):
        value = EntidadesTecnicas.model_validate({
            "tecnologias": [],
            "nivel_de_criticidad": "baja",
            "resumen_tecnico": "No hay tecnologías ni impacto identificables.",
        })
        self.assertEqual(value.tecnologias, [])

    def test_prompt_handles_braces_without_interpolation(self):
        value = 'log: {"error": "timeout"}'
        messages = PROMPT.invoke({"input_text": value}).to_messages()
        self.assertIn(value, messages[-1].content)
        self.assertIn("No inventes", messages[0].content)


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    async def run_chain(self, model, text="stock de pedidos: error"):
        return await build_chain(model, wait=False).ainvoke({"input_text": text})

    async def test_valid_first_attempt(self):
        model = ScriptedModel(responses=[reply()])
        result = await process_text("FastAPI Redis PostgreSQL: caída", model=model)
        self.assertIsInstance(result, EntidadesTecnicas)
        self.assertEqual(model.calls, 1)

    async def test_malformed_json_recovered(self):
        model = ScriptedModel(responses=[tool_message('{"tecnologias": ['), reply()])
        with self.assertLogs("chain", "WARNING") as logs:
            result = await self.run_chain(model)
        self.assertEqual(model.calls, 2)
        self.assertEqual(result.tecnologias, VALID["tecnologias"])
        self.assertTrue(any("JSON inválido" in msg for msg in logs.output))

    async def test_missing_field_recovered(self):
        model = ScriptedModel(responses=[reply({"tecnologias": ["Redis"]}), reply()])
        self.assertEqual((await self.run_chain(model)).nivel_de_criticidad, Criticidad.alta)
        self.assertEqual(model.calls, 2)

    async def test_bad_enum_recovered(self):
        model = ScriptedModel(responses=[reply({**VALID, "nivel_de_criticidad": "urgente"}), reply()])
        self.assertIsInstance(await self.run_chain(model), EntidadesTecnicas)
        self.assertEqual(model.calls, 2)

    async def test_truncated_even_when_json_is_valid(self):
        model = ScriptedModel(responses=[reply(finish_reason="length"), reply()])
        self.assertIsInstance(await self.run_chain(model), EntidadesTecnicas)
        self.assertEqual(model.calls, 2)

    async def test_anthropic_max_tokens_detected(self):
        message = reply()
        message.response_metadata = {"stop_reason": "max_tokens"}
        model = ScriptedModel(responses=[message, reply()])
        self.assertIsInstance(await self.run_chain(model), EntidadesTecnicas)
        self.assertEqual(model.calls, 2)

    async def test_exhausted_retries(self):
        model = ScriptedModel(responses=[tool_message("{"), reply({"tecnologias": []})])
        with self.assertRaises(InvalidOutputError):
            await self.run_chain(model)
        self.assertEqual(model.calls, 2)

    async def test_process_text_exposes_controlled_error(self):
        model = ScriptedModel(responses=[tool_message("{")])
        with self.assertRaisesRegex(InvalidOutputError, "intentos permitidos"):
            await process_text("Texto ambiguo", model=model)
        self.assertEqual(model.calls, 2)

    async def test_refusal_is_not_retried(self):
        model = ScriptedModel(responses=[reply(finish_reason="content_filter"), reply()])
        with self.assertRaises(ModelRefusalError):
            await self.run_chain(model)
        self.assertEqual(model.calls, 1)

    async def test_multiple_tool_calls_rejected(self):
        message = reply()
        message.tool_calls = message.tool_calls * 2
        model = ScriptedModel(responses=[message, reply()])
        await self.run_chain(model)
        self.assertEqual(model.calls, 2)

    async def test_no_tool_calls_recovered(self):
        model = ScriptedModel(responses=[AIMessage(content="Texto sin estructura"), reply()])
        await self.run_chain(model)
        self.assertEqual(model.calls, 2)

    async def test_ambiguous_without_invented_technology(self):
        # Escenario simulado, no mide capacidad semántica del LLM.
        model = ScriptedModel(responses=[reply({
            "tecnologias": [],
            "nivel_de_criticidad": "baja",
            "resumen_tecnico": "Se menciona una falla, pero no hay datos de impacto.",
        })])
        result = await self.run_chain(model, "Falló algo, no sabemos qué.")
        self.assertEqual(result.tecnologias, [])
        self.assertEqual(result.nivel_de_criticidad, Criticidad.baja)

    async def test_reject_invalid_input_before_model(self):
        model = ScriptedModel(responses=[reply()])
        for text in ("", "   ", "x" * 12_001, None):
            with self.subTest(text=str(text)[:16]), self.assertRaises(ValueError):
                await process_text(text, model=model)
        self.assertEqual(model.calls, 0)

    async def test_manual_json_recovery(self):
        with patch("builtins.input", side_effect=["{", json.dumps(VALID)]) as stdin:
            with patch("builtins.print"):
                result = await self.run_chain(ManualAccountModel())
        self.assertEqual(stdin.call_count, 2)
        self.assertEqual(result.tecnologias, VALID["tecnologias"])


class ConfigTests(unittest.TestCase):
    def test_real_integrations_construct_chain_without_network(self):
        for provider, name in [("openai", "gpt-4.1-mini"), ("anthropic", "claude-sonnet-4-6")]:
            with self.subTest(provider=provider), patch.dict(os.environ, {
                "LLM_PROVIDER": provider,
                provider.upper() + "_MODEL": name,
                provider.upper() + "_API_KEY": "dummy-key-not-real",
                "LLM_TEMPERATURE": "1.0",
                "LLM_MAX_TOKENS": "1024",
            }, clear=True):
                with patch("config.load_dotenv"):
                    model = create_model()
                    self.assertIsNotNone(build_chain(model))

    def test_missing_key(self):
        with patch.dict(os.environ, {"LLM_PROVIDER": "openai"}, clear=True):
            with patch("config.load_dotenv"), self.assertRaises(ConfigurationError):
                get_config()

    def test_unknown_provider(self):
        with patch.dict(os.environ, {"LLM_PROVIDER": "unknown"}, clear=True):
            with patch("config.load_dotenv"), self.assertRaises(ConfigurationError):
                get_config()


if __name__ == "__main__":
    unittest.main()
