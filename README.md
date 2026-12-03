# Hotel Assistant

A local-first WhatsApp assistant for hotel questions and reservation requests. The approved requirements and architecture are in [`specs/spec.md`](specs/spec.md) and [`specs/plan.md`](specs/plan.md); the implementation checklist is [`specs/tasks.md`](specs/tasks.md).

## Requirements

- Python 3.11 or newer
- Local GGUF model files for the selected mode and, in RAG mode, a local embedding model
- Twilio and Cloudbeds credentials for live provider operations

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,local-llm]"
Copy-Item .env.example .env
```

Set the model paths, provider credentials, official hotel Markdown source, front-desk contact, and other values in `.env`. Cloudbeds authentication uses `CLOUDBEDS_API_KEY`; `CLOUDBEDS_PROPERTY_ID` is optional for a single-property key. Never commit `.env` or model files. The hotel document must contain verified hotel information; the application intentionally does not generate sample facts.

## Commands

```text
hotel-assistant serve
hotel-assistant index
hotel-assistant conversations list [--limit N]
hotel-assistant conversations show TURN_ID
hotel-assistant review TURN_ID --correct true|false
hotel-assistant dataset export --output PATH
hotel-assistant status
```

The service reads `USE_RAG` once at startup. Set it to `true` for the local base model with progressive local retrieval, or `false` for the local fine-tuned model without retrieval. Reservation tools remain enabled in either mode.
Set `TEST_MODE=true` to receive messages from the terminal instead of Twilio.
`TEST_PHONE` optionally overrides the default test identity.
In this mode, type a message and press Enter; responses are printed as JSON and no Twilio webhook or sender is started.

The assistant assumes guests communicate in English and is instructed to respond in English.
It does not check the language of incoming messages or responses.

The agent includes up to eight recent conversation messages in the model context, including
guest-provided reservation identifiers. Conversation context alone does not verify identity.
After a tool failure and unsuccessful retry, the assistant uses a fixed safe fallback instead
of generating an unverified answer from earlier observations.

### Local language model options

Configure `BASE_MODEL_PATH` (`USE_RAG=true`) or `FINETUNED_MODEL_PATH` (`USE_RAG=false`).
For the base model, you can instead set both `LLM_HF_REPO_ID` and `LLM_HF_FILENAME` to download a
public GGUF from Hugging Face into its local cache on startup; this source takes precedence over
`BASE_MODEL_PATH`. `LLM_HF_CACHE_DIR` optionally overrides the cache location. Fine-tuned mode
ignores these download settings and always loads `FINETUNED_MODEL_PATH`. Downloads do not send
an authentication token, and inference remains local. The embedding model is separate and must
already be available at `EMBEDDING_MODEL_PATH`.

The default example below downloads Qwen3.5-9B in Q4_K_M GGUF format:

```dotenv
USE_RAG=true
LLM_HF_REPO_ID=Canfield/Qwen3.5-9B-Q4_K_M-GGUF
LLM_HF_FILENAME=Qwen3.5-9B-Q4_K_M.gguf
```

The optional `LLM_DEVICE`, `LLM_CONTEXT_SIZE`, `LLM_GPU_LAYERS`, `LLM_BATCH_SIZE`,
`LLM_VERBOSE`, `LLM_F16_KV`, `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`, `LLM_REPEAT_PENALTY`,
and `LLM_TOP_P` settings control local inference. Their defaults preserve the existing
behavior: cpu, 4096, -1, 512, false, true, 0.1, 0 (limited only by context), 1.0, and 0.95
respectively. `LLM_F16_KV=false` uses F32 KV cache. Verbose runtime logging may reveal
operational details. Settings are loaded once at startup.

#### CPU vs. GPU inference

`LLM_DEVICE` selects the inference device:

- `cpu` (default): unchanged behavior, no GPU layers are offloaded regardless of `LLM_GPU_LAYERS`.
- `gpu`: offloads `LLM_GPU_LAYERS` layers to the GPU (`-1` offloads all layers). This requires
  a `llama-cpp-python` build with GPU support; the plain `pip install` from the `local-llm` extra
  is CPU-only.

On Windows with an AMD GPU (e.g. a Radeon RX 6800 XT), build `llama-cpp-python` with the Vulkan
backend, which both AMD and NVIDIA GPUs support:

1. Install the [Vulkan SDK](https://vulkan.lunarg.com/), CMake, and the Visual Studio C++ build
   tools (`winget install KhronosGroup.VulkanSDK`, `winget install Kitware.CMake`,
   `winget install Microsoft.VisualStudio.2022.BuildTools`).
2. Run `.\scripts\install_gpu_llama.bat` from the project root with the virtual environment
   already created. It sets `CMAKE_ARGS=-DGGML_VULKAN=on` and reinstalls `llama-cpp-python` from
   source against the Vulkan SDK.
3. Set `LLM_DEVICE=gpu` in `.env`.

For NVIDIA GPUs, install the CUDA Toolkit instead and reinstall with
`CMAKE_ARGS="-DGGML_CUDA=on" pip install --force-reinstall --no-cache-dir --no-deps llama-cpp-python`.

`serve` exposes a lightweight FastAPI webhook adapter on the configured host and port. The webhook authenticates requests using the Twilio signature and does not require a separate bearer key. Set `PUBLIC_BASE_URL` to the exact public HTTPS origin used by Twilio so signature validation succeeds, and keep `TWILIO_AUTH_TOKEN` secret. Do not hardcode a temporary tunnel URL.

### Run in VS Code on Windows

After completing setup, install the VS Code Python and Python Debugger extensions. Install and
authenticate ngrok, and set `PUBLIC_BASE_URL` in `.env` to the HTTPS origin of your reserved
ngrok endpoint (without a path). In **Run and Debug**, select **Hotel Assistant + ngrok** and
press the play button or F5. The launch uses `.venv`, starts ngrok on the configured `PORT`,
and then starts `serve`; RAG indexing is performed automatically at service startup.

The configured ngrok endpoint must belong to your ngrok account. The tunnel remains a separate
VS Code background task when debugging stops: use **Tasks: Terminate Task** and select
**Start ngrok** to stop it. The launch does not install dependencies or configure Twilio.
The webhook validates Twilio's signature directly, so no bearer-adding proxy is needed.

## Tests

Run the network-free suite with:

```powershell
python -m unittest discover -s tests -v
```

Tests use fake model/provider adapters and do not call Twilio, Cloudbeds, model APIs, or the public internet.

### Local LLM and Cloudbeds evaluation

The optional evaluation runs the configured local model and, in RAG mode, the local embedding
model and document retrieval. It uses isolated temporary databases and never sends WhatsApp
messages. The configured GGUF must already exist locally or in the Hugging Face cache.

```powershell
python tests\evaluate_llm.py
python tests\evaluate_llm.py --case breakfast --case pets
```

Each JSON line includes the question, expected answer, source excerpt, actual answer and
`pending_manual_review`: check meaning, completeness, language and unsupported claims yourself.
This is not an automatic correctness score. The cases are based on
`data/official_hotel_info.md`; if the configured source changes, update the cases and excerpts.
`tool_calls` shows the agent's tool invocations. Hotel evaluations disable Cloudbeds and make no
provider requests.

For actual reservation lookups, copy `tests/fixtures/cloudbeds_llm_template.json` to a private
location, fill in `variables.nombreCliente` with the guest's surname and `variables.idReserva`
with the reservation ID, then fill each selected case's `sender_phone` and `expected_answer`.
The variables are substituted in every question. Use a test reservation you are authorized
to access. Add conversation turns when identity verification
needs a reservation ID and surname or email. Each case uses a separate session; turns within
that case share history and verification. The expected answer for each turn should describe
the expected response at that stage.

```powershell
Copy-Item tests\fixtures\cloudbeds_llm_template.json data\private_cloudbeds_cases.json
# Edit data\private_cloudbeds_cases.json before running the evaluation.
python tests\evaluate_llm.py --suite cloudbeds --cases data\private_cloudbeds_cases.json --case reservation_details --live-cloudbeds
```

Omit `--case` only after filling all cases. The Cloudbeds evaluation permits only reservation
GET requests, never posts extras or changes reservations; `cloudbeds_calls` shows the attempted
endpoint paths, not whether the answer is correct. Empty calls mean Cloudbeds was not queried.
The output can contain guest data: keep the input and results private, do not commit them, and
do not use production reservations without authorization. These checks do not test writes.

## Console tracing

The service logs webhook receipt and validation, queueing, processing, each LLM evaluation and
tool invocation, retries, fallbacks, persistence, and delivery. Agent logs include an opaque
session ID for correlation. Lifecycle logs omit message text, prompts, tool inputs and outputs,
phone numbers, and credentials. Enabling `LLM_VERBOSE` can add separate runtime diagnostics.

