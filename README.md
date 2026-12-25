# Technical Entity Pipeline

**Pre-entrega 02 · Coderhouse | Ingeniería de sistemas con LLM**  
Autor: Enrique Emmanuel Jaime

Pipeline asíncrono de extracción de entidades técnicas. Convierte descripciones de arquitectura y logs en un objeto Pydantic validado, con selección de proveedor, LCEL (LangChain Expression Language) y reintentos acotados.

## 01 / Arquitectura

```mermaid
flowchart LR
    A[Texto de entrada] --> B[ChatPromptTemplate]
    B --> C[ChatOpenAI o ChatAnthropic]
    C --> D[with_structured_output]
    D --> E{Integridad y Pydantic}
    E -->|Válido| F[EntidadesTecnicas]
    E -->|Salida inválida| G{Intento disponible}
    G -->|Sí: un reintento| B
    G -->|No| H[InvalidOutputError]
```

Conserva la estrategia de configuración de la pre-entrega 1: proveedor seleccionable por variable de entorno, modelos y parámetros validados y llamadas asíncronas. Se adapta el gestor a las integraciones de LangChain, en lugar de duplicar las llamadas de los SDK.

| Archivo | Responsabilidad |
|---|---|
| `schemas.py` | Contrato Pydantic y enum de criticidad. |
| `config.py` | Configuración de OpenAI/Anthropic sin credenciales en el código. |
| `chain.py` | Prompt modular, LCEL, validación de integridad, reintentos y `process_text()`. |
| `demo.py` | Ejemplo asíncrono: offline, manual o API. |
| `demo_models.py` | Modelo simulado y adaptador explícito de copia/pegado. |
| `tests/test_pipeline.py` | Pruebas de contrato, resiliencia y configuración, sin red. |
| `.github/workflows/tests.yml` | CI con Python 3.12 y demo sin credenciales. |

## 02 / Contrato de datos

| Campo | Tipo / restricciones |
|---|---|
| `tecnologias` | Lista obligatoria de hasta 40 strings no vacíos, sin duplicados (comparación sin distinguir mayúsculas). Se permite `[]` cuando el texto no menciona tecnologías, para evitar alucinaciones. |
| `nivel_de_criticidad` | Enum: `baja`, `media`, `alta`. |
| `resumen_tecnico` | String no vacío, hasta 600 caracteres. |

Pydantic rechaza campos ausentes, tipos inválidos, duplicados y propiedades adicionales. El prompt fija los criterios de criticidad: informativa o desconocida (baja), degradación parcial (media), caída de un servicio crítico o riesgo grave explícito (alta). La estructura validada no garantiza que la interpretación semántica del modelo sea correcta: requiere evaluación con datos reales.

## 03 / Instalación

Python **3.12**. Desde la raíz del repositorio:

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Si no podés activar el entorno, utilizá directamente `.\.venv\Scripts\python.exe`.

**Linux / macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 04 / Ejecutar el pipeline

### A. Demo offline (sin API ni cuenta)

```bash
python demo.py
```

Ejecuta el **prompt, LCEL, parser de herramientas y Pydantic reales**, con una respuesta simulada mal formada seguida de una respuesta válida. No hace inferencia ni consume créditos. La salida es fija y no admite texto arbitrario.

Entrada del ejemplo:

> La API FastAPI usa caché Redis y persistencia PostgreSQL. Se agotaron las conexiones concurrentes a PostgreSQL y el servicio crítico de pedidos quedó fuera de servicio.

Salida comprobable de la demo:

```json
{
  "tecnologias": ["FastAPI", "Redis", "PostgreSQL"],
  "nivel_de_criticidad": "alta",
  "resumen_tecnico": "API con caché en Redis y persistencia en PostgreSQL; caída por agotamiento de conexiones concurrentes."
}
```

El log registra primero el rechazo del JSON y después la validación exitosa. La demo informa dos intentos.

### B. Cuenta existente de ChatGPT o Claude (sin API)

```bash
python demo.py --mode manual
python demo.py --mode manual --text "Redis responde lento y aumenta la latencia de FastAPI."
```

1. Copiá el prompt completo que aparece en la terminal a tu sesión de ChatGPT o Claude.
2. Solicitá JSON exclusivamente, en una línea, y pegalo en la terminal.
3. Si el resultado no cumple el contrato, el pipeline permite una segunda respuesta.

El modo manual permite aprovechar una cuenta existente, conforme a la indicación del docente de que no es obligatorio cargar una API. El adaptador convierte el JSON pegado en una llamada estructurada de LangChain y usa el mismo parser y la lógica de reintento. No accede a sesiones, cookies ni tokens de suscripción, ni automatiza la interfaz web. No hay metadatos de finalización del proveedor en este modo; la detección de salida cortada se limita al JSON/contrato. No envíes logs con secretos, datos personales o credenciales a un modelo.

### C. Integración real OpenAI/Anthropic (requiere API key)

Copiá `.env.example` a `.env` y completá únicamente la clave del proveedor seleccionado. No subas `.env`: está excluido por `.gitignore`.

| Variable | Uso |
|---|---|
| `LLM_PROVIDER` | `openai` o `anthropic`. |
| `OPENAI_API_KEY`, `OPENAI_MODEL` | Clave y modelo de OpenAI. |
| `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` | Clave y modelo de Anthropic. |
| `LLM_TEMPERATURE` | Predeterminado 1.0; se omite para respetar el valor del proveedor. Anthropic requiere el valor por defecto. |
| `LLM_MAX_TOKENS` | Presupuesto de salida (1024 por defecto). |
| `LLM_TIMEOUT` | Tiempo de espera de transporte por solicitud (30 segundos). |

Los modelos de ejemplo son configurables; verificá que estén habilitados para tu cuenta API. Una suscripción de chat no equivale a una clave API ni necesariamente incluye créditos.

```bash
python demo.py --mode api
python demo.py --mode api --text "El servicio de pagos usa FastAPI. PostgreSQL no acepta conexiones y todas las compras fallan."
```

Las solicitudes reales pueden generar cargos.

## 05 / LCEL y resiliencia

```python
structured_model = model.with_structured_output(
    EntidadesTecnicas, method="function_calling", include_raw=True
)
chain = PROMPT | structured_model | RunnableLambda(_check_response)
chain = chain.with_alisteners(on_error=_log_attempt_error).with_retry(
    retry_if_exception_type=(
        InvalidOutputError, ValidationError, OutputParserException
    ),
    stop_after_attempt=2,
    wait_exponential_jitter=True,
)
```

El parser estructurado incorpora el contrato Pydantic al modelo. `include_raw=True` conserva la respuesta original y cualquier error devuelto como dato. El control adicional rechaza JSON mal formado, campos ausentes, llamadas múltiples, errores de parsing y respuestas con `finish_reason=length` o `stop_reason=max_tokens`, incluso si el contenido parece válido. El validador vive **dentro** del runnable reintentable, de modo que provoca una nueva llamada completa al modelo.

- Máximo de **dos intentos**: inicial + un reintento por salida recuperable.
- Espera exponencial con jitter. Si ambas respuestas fallan, `InvalidOutputError`; no se devuelve un resultado parcial.
- Los bloqueos/rechazos de seguridad, errores de configuración y errores de transporte no disparan este reintento de salida. Los reintentos internos del SDK están desactivados para limitar las solicitudes.
- Entrada máxima de 12.000 caracteres; se rechaza texto vacío antes de llamar al modelo.
- Logs de inicio, rechazo, intento fallido y validación final sin imprimir claves, datos de entrada ni respuestas crudas. Los logs de la aplicación no sustituyen una política de telemetría: si se activa tracing externo, revisar privacidad.

Uso como módulo:

```python
import asyncio
from chain import process_text

async def main():
    result = await process_text(
        "FastAPI pierde acceso a Redis y el servicio responde con latencia."
    )
    print(result.model_dump_json(indent=2))

asyncio.run(main())
```

`process_text()` ejecuta la cadena con `.ainvoke()` y devuelve `EntidadesTecnicas`.

## 06 / Pruebas

```bash
python -m unittest discover -s tests -v
python demo.py
```

Se comprueba con el parser real de LangChain:

- Contrato válido y rechazo de tipos/enum/duplicados/campos adicionales.
- Prompt parametrizado y preservación de llaves en logs JSON.
- Una respuesta correcta en el primer intento.
- Recuperación de JSON mal formado, campo faltante y enum inválido.
- Detección de truncamiento de OpenAI y Anthropic aunque el JSON parezca válido.
- Agotamiento del reintento, rechazo explícito, múltiples o ninguna llamada de herramienta.
- Texto ambiguo sin tecnologías; entradas vacías o demasiado largas.
- Adaptador manual y ambos constructores de proveedores.

**Verificación local:** 21 tests superados en Python 3.12, con respuestas simuladas y sin llamadas pagas. Se construyeron las cadenas reales de ambos proveedores; no se verificó una inferencia en vivo con sus servicios. El caso ambiguo es un escenario controlado, no un benchmark semántico.
