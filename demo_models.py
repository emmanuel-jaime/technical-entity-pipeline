"""Modelos explícitamente no productivos para demostrar LCEL sin API."""
import asyncio
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from schemas import EntidadesTecnicas


def tool_message(arguments: str, *, finish_reason: str = "tool_calls") -> AIMessage:
    """Construye el mismo formato de tool call que procesa LangChain."""
    return AIMessage(
        content="",
        additional_kwargs={"tool_calls": [{
            "id": "demo_call",
            "type": "function",
            "function": {"name": EntidadesTecnicas.__name__, "arguments": arguments},
        }]},
        response_metadata={"finish_reason": finish_reason},
    )


class ScriptedModel(FakeMessagesListChatModel):
    """Respuestas fijas. Utiliza el parser estructurado real de BaseChatModel."""

    calls: int = 0

    def bind_tools(self, tools: Any, **kwargs: Any) -> BaseChatModel:
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        self.calls += 1
        return super()._generate(messages, stop, run_manager, **kwargs)


class ManualAccountModel(BaseChatModel):
    """Copia/pegado manual con una cuenta web. No automatiza ni llama APIs."""

    @property
    def _llm_type(self) -> str:
        return "manual-account"

    def bind_tools(self, tools: Any, **kwargs: Any) -> BaseChatModel:
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        print("\nCopiá este prompt a tu cuenta de ChatGPT o Claude:\n", flush=True)
        for message in messages:
            print(message.content, flush=True)
        print("\nPedile que devuelva exclusivamente JSON en una sola línea.", flush=True)
        arguments = input("Pegá el JSON (sin delimitadores Markdown): ")
        return ChatResult(generations=[ChatGeneration(message=tool_message(arguments))])

    async def _agenerate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        # input() es bloqueante, por eso se ejecuta fuera del event loop.
        return await asyncio.to_thread(self._generate, messages, stop, run_manager, **kwargs)
