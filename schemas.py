"""Contrato de salida independiente del proveedor."""
from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

Technology = Annotated[str, StringConstraints(
    strict=True, strip_whitespace=True, min_length=1, max_length=100
)]
Summary = Annotated[str, StringConstraints(
    strict=True, strip_whitespace=True, min_length=1, max_length=600
)]


class Criticidad(str, Enum):
    baja = "baja"
    media = "media"
    alta = "alta"


class EntidadesTecnicas(BaseModel):
    """Entidades explícitas, criticidad y resumen técnico fundamentado."""

    model_config = ConfigDict(extra="forbid")
    tecnologias: list[Technology] = Field(
        max_length=40,
        description="Tecnologías explícitas, sin duplicados; [] si no se mencionan.",
    )
    nivel_de_criticidad: Criticidad = Field(
        description="baja: informativo; media: degradación; alta: servicio crítico caído o riesgo grave.",
    )
    resumen_tecnico: Summary = Field(
        description="Resumen técnico en español, fiel al texto, sin inventar detalles.",
    )

    @field_validator("tecnologias")
    @classmethod
    def unique_technologies(cls, values: list[str]) -> list[str]:
        if len({value.casefold() for value in values}) != len(values):
            raise ValueError("Las tecnologías deben ser únicas.")
        return values
