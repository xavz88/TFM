# Project Architecture & Agent Rules

## Visión General
Asistente virtual para atención al huésped de un hotel basado en un LLM ajustado (QLoRA) para tono, formato y uso de herramientas, combinado con RAG para datos dinámicos del establecimiento.

## Especificaciones Técnicas (`specs/`)
Antes de modificar cualquier módulo o generar código, consulta la especificación: `specs/spec.md`


## Reglas Globales de Código
- **Lenguaje:** Python 3.11+ con tipado estricto (`typing`) y validación de esquemas mediante **Pydantic v2**.
- **Configuración:** Prohibido hardcodear claves de API, rutas absolutas o URLs temporales de túneles; usa siempre variables de entorno cargadas desde `.env` mediante `pydantic-settings`.

# Project Architecture & Agent Rules

## Local Exposure & Networking (ngrok)
- **Public Tunnel:** The local API/inference server runs on `localhost:8000` and is exposed externally via **ngrok** (`ngrok http 8000`).
- **Host & CORS Configuration:** Always configure the backend (FastAPI/Flask/vLLM) to accept `0.0.0.0` binding, allow `ngrok-free.app` / `ngrok.io` origins in CORS middleware, and trust proxy headers (`ProxyHeadersMiddleware` or `--proxy-headers`).
- **Security:** Authenticate Twilio webhooks by validating their signatures. Other exposed inference and API endpoints must enforce API key/Bearer token authentication; never leave endpoints unauthenticated.
- **No Hardcoded Tunnel URLs:** Never hardcode temporary `.ngrok-free.app` URLs in source code; read the public base URL from the `PUBLIC_BASE_URL` environment variable in `.env`.