# Technical Plan — WhatsApp Hotel Conversational Assistant (MVP)

**Specification:** [`spec.md`](./spec.md), identifier `001-llm-hotel-chatbot-mvp`  
**Governing document:** [`docs/constitution.md`](../docs/constitution.md)  
**Status:** Technical plan; this document does not authorize implementation without an assigned task in `tasks.md`.

## 1. Design principles and scope

- Keep all agent, language, retrieval, reservation, and persistence logic independent of WhatsApp and Twilio. The channel adapter validates and parses requests, then delegates; outbound delivery stays in the adapter. (**FR-01, FR-03; Constitution 3–5**)
- Keep inference, embeddings, vector data, conversations, session state, and curated training data on hotel-controlled infrastructure. Only the required Twilio messaging and Cloudbeds reservation integrations use external services; no guest or hotel data is sent to an external AI API. (**FR-07–FR-10; NFR-01**)
- Read `USE_RAG` once at startup and construct one locked mode for the service lifetime. Keep one iterative agent loop in both modes. (**FR-03, FR-04**)
- Configure local LLM inference at startup; optionally download a public GGUF into the local cache without credentials before local inference. No hotel or guest data is sent to the model repository. (**FR-04, FR-06; NFR-04**)
- Log message processing, model evaluations, tool steps, and delivery locally without logging conversation content, tool data, phone numbers, or credentials. (**FR-01, FR-03; NFR-05**)
- Use English for source files, symbols, CLI command names, and technical comments. (**Constitution 9**)
- Persist all critical work and conversational state. Use versioned schemas and database migrations; do not rely on process memory as the sole copy of a queue item, session, verification, pending extra confirmation, or training record. (**FR-01, FR-07, FR-09, FR-10; Constitution 8**)

## 2. Module structure

All modules below are planned under `src/hotel_assistant/`. Each module is limited to the requirements listed beside it; no additional product behavior is implied.

| Module | Responsibility and boundary | Traceability |
|---|---|---|
| `config.py` | Validate settings with Pydantic v2 / `pydantic-settings`; load secrets and paths from environment/`.env`; parse `USE_RAG` once; reject invalid or missing required configuration at startup. | FR-04, FR-07–FR-09 |
| `app.py` | Compose adapters and core services, lock the selected inference mode, start the HTTP adapter and durable worker, and shut down cleanly. | FR-01, FR-04 |
| `channel/twilio_webhook.py` | Validate Twilio signatures, parse inbound webhook fields, acknowledge only after durable enqueue, and delegate. No agent reasoning or reservation logic. | FR-01; Constitution 4–5 |
| `channel/twilio_sender.py` | Send each completed reply as one outbound WhatsApp message to the original sender using the official Twilio SDK. | FR-01 |
| `messaging/buffer.py` | Persist incoming messages keyed by provider message ID; coalesce bursts per sender after the configured window and submit one consolidated input to the agent. | FR-01 |
| `messaging/worker.py` | Drain durable queued work asynchronously; invoke the core and hand final responses to the sender adapter. Keep queue state recoverable after restart. Apply `core/response_limit.py` to every final response (including fallbacks) before persisting and sending. | FR-01, FR-03 |
| `core/response_limit.py` | Pure helper enforcing the 1600-character maximum: pass shorter text through, otherwise cut after the last complete sentence (or at a word boundary with an ellipsis) so the result never exceeds the limit. | FR-01 |
| `core/graph.py` | Implement the single stateful LangGraph graph `split → resolve → agent ⇄ tool → fallback`: load the last eight messages, plan the message's requests with the LLM, resolve `hotel_information` requests with the mode's knowledge source, choose one tool at a time for the rest, check the final answer against the plan, enforce the invocation budget, and produce a grounded fallback when needed. | FR-03–FR-06 |
| `core/prompts.py` | Compose the English-only LangChain prompts: the split prompt (request types, rewriting rules, few-shot examples) and one agent prompt with the same structure in both modes (`agent_prompt(use_rag)`) that lists the planned requests; only the router text about the hotel document differs. RAG retrieves general hotel facts; fine-tuned mode answers them in the knowledge step (question alone, training format) and mentions `search_hotel_document` only to interpret the booked rate after `get_reservation_rate_details`. | FR-02, FR-03, FR-06, FR-08 |
| `core/tool_registry.py` | Wrap retrieval and reservation operations as LangChain tools; register retrieval and reservation tools in both modes. In fine-tuned mode the document tool is described only as the booked-rate policy interpreter. | FR-03–FR-05, FR-07–FR-09 |
| `core/mode.py` | Construct either the base local LangChain model or fine-tuned local model, with the shared retrieval and reservation tools registered in both modes (the graph offers the document tool in fine-tuned mode only after the rate-details tool). | FR-04–FR-06 |
| `models/runtime.py` | Adapt the local inference runtime to LangChain's model interface. Both modes use the same JSON-decision call path; fine-tuned prompts use the required grounding instruction and out-of-domain refusal behavior; no hosted model endpoint. | FR-04, FR-06; NFR-01, NFR-03 |
| `rag/indexer.py` | Watch the single official Markdown document, split at headings/sections, compute local embeddings, and atomically update the local index when the source changes. | FR-05; NFR-01 |
| `rag/retriever.py` | In either model mode rank locally persisted chunks by semantic similarity; return one highest-ranked unseen chunk per call, at most two per query. | FR-03–FR-05; NFR-01 |
| `reservations/identity.py` | Normalize WhatsApp numbers, match active/upcoming reservations, request alternate credentials when needed, handle multiple reservation choices, and persist verification for 24 hours. Never disclose or mutate reservation data before verification. | FR-07 |
| `reservations/cloudbeds.py` | Cloudbeds API boundary and tool implementations for reservation lookup, rate-details lookup (`getReservationsWithRateDetails`), catalog lookup (`getItems`), adding a confirmed extra (`POST /item/v1/items`), and adding a reservation note (`postReservationNote`). Translate provider failures into safe domain errors. | FR-03, FR-07–FR-09 |
| `reservations/extras.py` | Persist the selected reservation/item, quantity, optional quoted price, and confirmation state; require an explicit affirmative reply before posting an item. Declines/non-affirmative replies cancel without mutation. Provide the unlisted-extra action that saves the sanitized `[WhatsApp extra request - pending confirmation] {request}` note. Every write requires a session verified for that reservation. | FR-07, FR-09 |
| `persistence/database.py` | Embedded local database connection, transactions, migrations, and repositories for sessions, turns, queue/buffers, verification, pending actions, RAG chunks, and curation. | FR-01, FR-03, FR-05, FR-07, FR-09, FR-10; Constitution 8 |
| `audit/review.py` | Change a turn’s audit value from pending to correct/rejected; append correct pairs to the curated dataset exactly once and exclude rejected ones. | FR-10 |
| `cli.py` | Local operator commands for serving, indexing, inspecting/reviewing conversations, exporting curated data, and status. No public reviewer endpoint. | FR-05, FR-10 |

### Runtime and deployment boundaries

The HTTP/webhook adapter is the only channel-facing layer. Use a lightweight async HTTP framework only for the webhook lifecycle and immediate acknowledgment; justify this dependency by the required asynchronous dispatch, rather than introducing a general application framework. Separately, use LangChain only for prompts, local model adapters, and tool interfaces, and LangGraph only for the stateful reasoning graph; neither framework may introduce hosted services or move durable state out of the local database. Configure the listener for `0.0.0.0:8000` when exposed through ngrok, trust proxy headers, allow the documented ngrok origins in CORS, and read `PUBLIC_BASE_URL` from configuration rather than hardcoding it. The Twilio webhook requires a valid signature but no separate bearer key. Other exposed inference and API endpoints must retain API-key/Bearer protection. (**FR-01, FR-03, FR-04, FR-06; NFR-03; Constitution 4–5; project deployment rules**)

The LangGraph flow is a single graph with explicit sufficiency, one-tool invocation, observation, and final-response transitions. LangChain supplies prompt templates, local model adapters, and tool schemas; the LangChain adapter must route to the selected local base or fine-tuned runtime. Enforce FR-03's invocation/retry budget in graph state and application logic. Persist session and operational state in SQLite, not solely in a graph's in-memory state or hosted checkpoint. Cloudbeds access is isolated behind its adapter; use a Python HTTP client boundary and do not send hotel or guest data to model APIs. The official Twilio SDK is used only by the channel adapter. (**FR-03–FR-09; NFR-01, NFR-03; Constitution 1, 4, 8**)

## 3. Persistent data model

Use an embedded SQLite database as the source of truth for transactional records and durable state. Store records in normalized tables with foreign keys and UTC timestamps; persist a `schema_version` and migrate explicitly. Store vector embeddings locally alongside versioned chunk metadata and perform local semantic ranking. Keep database transactions around queue acknowledgment, review changes, and dataset insertion. (**FR-01, FR-05, FR-07, FR-09, FR-10; NFR-01; Constitution 8**)

Logical entities:

- **Session:** opaque `session_id`, sender phone in normalized international form, creation/update timestamps. A legacy language column remains for existing databases but is not used.
- **Turn:** `turn_id`, session reference, consolidated user input, final assistant response, `use_rag` mode used, UTC timestamp, nullable `isCorrectAnswer` (`null` pending, `true` approved, `false` rejected).
- **Inbound work:** provider message ID (idempotency key), sender, received text/time, batch deadline, processing status, and attempt/error metadata. Persist before returning webhook acknowledgment.
- **Verification:** session/sender and selected reservation reference, verified-at and expiry timestamps; valid for 24 hours. Avoid retaining alternate credentials after verification.
- **Pending extra:** reservation/item identifiers, quantity, optional quoted unit and total cost/currency (absent when the catalog has no price), and awaiting-confirmation state; persist until confirmed, declined, or otherwise resolved.
- **RAG chunk:** source revision, heading path, content, local embedding, and embedding/index schema version.
- **Curated pair:** source `turn_id` (unique), question, answer, and approval timestamp. Insert only when a reviewer approves; rejected turns are never exported.

Example serialized **turn** (illustrative values; database rows remain authoritative):

```json
{
  "schema_version": 1,
  "turn_id": "turn_01JHOTEL8M2W",
  "session_id": "session_01JHOTEL7Z9A",
  "sender_phone": "+34910000000",
  "input_message": "What time is breakfast?",
  "assistant_response": "Breakfast is served from 09:00 to 11:00.",
  "use_rag": true,
  "timestamp": "2026-11-23T09:15:00Z",
  "isCorrectAnswer": null
}
```

`isCorrectAnswer: null` means pending review; approval/rejection updates that field transactionally. An approval creates one curated-pair row keyed by `turn_id`, so retries cannot duplicate training examples. The JSON is a serialization contract, not a second file-based source of truth. (**FR-10; Constitution 8**)

## 4. Agent and retrieval algorithms

### Stateful tool-selection loop

For each consolidated message, assume English without classifying the input or response. Load session state and the last eight messages, then evaluate whether the available information suffices. Invoke one tool at a time and reassess after each observation. Count every actual invocation, including a retry, toward the four-invocation maximum. On a malformed result or runtime error, feed the error observation back for one retry only if the total budget permits; otherwise return the safe fallback. The maximum remains four actual invocations. (**FR-02–FR-04**)

**Plan, then execute (both modes).** The graph is `split → resolve → agent ⇄ tool → fallback/END`:

1. **`split`** (LLM): one short call, constrained by a JSON grammar (`plan_schema`), returns the message's requests as `{"request", "type"}` items, each rewritten as a self-contained question. The plan is kept in graph state as the turn's checklist. An invalid output leaves an empty plan and the agent loop works alone. No keyword/regex splitter or router.
2. **`resolve`** (graph, no decision by the model): for each `hotel_information` request, RAG mode calls `search_hotel_document` with the request as query (counted in the invocation budget, capped at four chunks per turn); fine-tuned mode runs the knowledge step, one plain call with the question alone as user message (the training format), and keeps the answer. If the plan only has `hotel_information` requests in fine-tuned mode, the joined answers end the turn.
3. **`agent` ⇄ `tool`** (LLM): the agent prompt lists the planned requests; the model handles the remaining ones one tool at a time with the structured decision (`{"tool": ..., "arguments": ...}` or `{"final": ...}`, validated by a Pydantic `AgentDecision`). A final answer is accepted only when every planned request has the observation its type needs; otherwise the missing tool is forced (at most two rejections). The rejected answer is kept in state: if the forced tool fails (for example a reservation lookup for a prospective guest whose question the split typed as `reservation_details`), the turn returns that answer instead of retrying and falling back, unless it claims an extra that was not added. A wrong plan type then costs one useless tool call, not the whole answer. In fine-tuned mode the final answer covers only the requests not already answered, and the code appends the knowledge answers it lacks.

Splitting first replaces the per-answer request list the model used to write in every final decision: coverage is checked against a plan fixed at the start of the turn, so a request the model forgets is still detected, and RAG mode no longer needs keyword matching between requests and document queries. Both modes must chain `get_reservation_rate_details` followed by `search_hotel_document` when reservation rate data needs policy interpretation. In fine-tuned mode `search_hotel_document` is removed from the offered tools (prompt list and decision grammar) until `get_reservation_rate_details` has succeeded in the turn; then the existing policy-lookup rule forces it as the next step (a search made by `resolve` before the rate tool does not count as the policy lookup). The document-coverage checks of the final answer apply in fine-tuned mode only once the document is offered. This keeps rates data-driven: a new rate only needs its name and inclusions/policies in the official document. (**FR-03–FR-06, FR-08**)

LangChain/LangGraph options evaluated for routing: (1) `StateGraph.add_conditional_edges` fed by an LLM decision (adopted; this is the LangGraph "router" pattern and keeps one graph); (2) `chat_model.with_structured_output(Schema)` for typed decisions (equivalent to the adopted Pydantic-validated JSON decision, but requires a chat model integration beyond the current minimal local runner); (3) `langchain.agents.create_agent` / `langgraph.prebuilt.ToolNode` + `tools_condition` (rejected for now: it relies on native `bind_tools` tool calling from the model's chat template, which GGUF models served by llama.cpp do not guarantee, and it would replace the explicit four-invocation/retry budget of FR-03); (4) llama.cpp grammar-constrained decoding via `response_format={"type": "json_object", "schema": ...}` (optional hardening: constrain `tool` to the names of the currently available tools).

```text
handle_turn(session, consolidated_input):
    history = load_last_8_messages(session)
    state = load_persisted_session_state(session)
    invocations = 0
    retry_used_for_current_tool = false

    while true:
        decision = evaluate_sufficiency_and_choose_one_tool(
            mode=session.locked_mode,
            input=consolidated_input,
            history=history,
            state=state
        )

        if decision.has_final_answer:
            response = decision.answer
            break
        if invocations == 4:
            response = fallback_with_retrieved_facts_and_front_desk_contact(state)
            break

        invocations = invocations + 1
        result = invoke_exactly_one_tool(decision.tool, decision.arguments)
        if result is error_or_malformed:
            feed_error_observation_to_loop(result)
            if not retry_used_for_current_tool and invocations < 4:
                retry_used_for_current_tool = true
                invocations = invocations + 1
                result = invoke_exactly_one_tool(decision.tool, decision.arguments)
                if result is error_or_malformed:
                    feed_error_observation_to_loop(result)
                    response = safe_fallback_with_front_desk_contact()
                    break
            else:
                response = safe_fallback_with_front_desk_contact()
                break

        if result is error_or_malformed:
            response = safe_fallback_with_front_desk_contact()
            break

        add_observation(state, result)
        persist_state(session, state)
        retry_used_for_current_tool = false

    persist_turn(session, consolidated_input, response, session.locked_mode)
    return response
```

**Extras flow (LLM-matched, tool-driven).** Three reservation tools, available in both modes: `get_available_extras` (returns the full catalog with `item_id`, `name`, and price/currency only when present), `manage_reservation_extra` (item identifier + quantity → quote item and quantity → explicit confirmation → `POST /item/v1/items`), and `request_unlisted_extra` (saves the `[WhatsApp extra request - pending confirmation] {request}` note through `postReservationNote`). The shared system prompt instructs the model to call `get_available_extras` first, choose the item with the same meaning, use `manage_reservation_extra` for a match and `request_unlisted_extra` otherwise, never add an item that is not the same thing the guest asked for, and include a few-shot example for each branch. Because a small catalog (the real one has a single "Room Upgrade" item) invites false matches, the explicit confirmation before posting an item is mandatory. Writes are gated by a shared verification helper (reservation ID and guest name checked against the Cloudbeds response) plus a service-layer check that the session is verified for the reservation. (**FR-07, FR-09**)

**Stalled-loop handling.** Small local models frequently re-request a tool whose result is already in the observations instead of answering (measured on the target runtime: the model repeated `get_reservation_details` on every reservation question, and prompt-level instructions placed in the system prompt or after the observations did not fix it and, when they did make the model answer by itself, caused ungrounded answers such as an invented bathtub). The graph therefore keeps the model as router but guards the loop: the executed tool names are kept in graph state; a repeated non-retrieval tool, or a retrieval request after the two-chunk cap, is not executed and routes to a dedicated grounded-answer step (separate plain-text prompt using only the JSON observations; zero is a real value; no assumed room features; "I do not have that information" plus the front desk contact when the facts do not contain the answer). The four-invocation cap and graceful fallback of FR-03 still apply to distinct tool requests. Do not hide already-used tools from the prompt (measured to make the model pick unrelated tools), and do not add an "answer now" trailer to the prompt. (**FR-03, FR-05**)

Document retrieval tracks unseen chunk IDs per query in both modes. A first call returns the highest-ranked chunk; a second call may return the next highest-ranked unseen chunk only if the loop still needs evidence. Stop after two chunks for that query. If neither suffices, state that the information is unavailable and provide front desk contact details without fabricating facts. Fine-tuned mode uses the same loop and prompt structure: it answers general questions directly in `final`, and retrieves policy interpretation only after `get_reservation_rate_details`. (**FR-03–FR-06**)

### Streak calculation

The specification defines no streak feature or streak-related RF. Do not add a streak algorithm to this hotel-assistant plan; doing so would violate strict traceability. (**Constitution 3**)

## 5. CLI contract

Executable form: `python -m hotel_assistant <command>`. Commands are local operator tooling, not guest-facing functionality. Successful one-shot commands write a JSON result to stdout; errors write a JSON object with a stable `error` code and safe message to stderr. Never print secrets, tokens, stack traces, or guest credentials. Long-running `serve` logs operational events without message content or secrets. (**FR-01, FR-04, FR-05, FR-10; Constitution 3, 8**)

| Command | Behavior and output | Requirements |
|---|---|---|
| `serve` | Validate configuration, load the selected local model/index, lock `USE_RAG`, start webhook and durable worker. Emit startup JSON with `status`, `mode`, and listener address; remain running until graceful shutdown. | FR-01, FR-04 |
| `index` | Index/re-index the configured official Markdown source. Emit `status`, `source_revision`, and `chunk_count`; errors identify the failed operation without source secrets. Automatic file-change indexing remains active during service operation. | FR-05 |
| `conversations list [--limit N]` | Emit a JSON array of turn IDs, timestamps, mode, and review status; avoid displaying phone numbers by default. | FR-10 |
| `conversations show TURN_ID` | Emit the selected turn’s conversation/audit fields as JSON for authorized local review. | FR-10 |
| `review TURN_ID --correct true|false` | Set `isCorrectAnswer`; `true` adds the question-answer pair to the curated dataset once, `false` excludes it. Emit updated review status. | FR-10 |
| `dataset export --output PATH` | Export only approved question-answer pairs in the curated dataset format; emit count and destination. Does not train or modify a model. | FR-10 |
| `status` | Emit service/index status and locked mode without secrets or guest content. | FR-04, FR-05 |

Exit codes: **0** command completed or service shut down gracefully; **2** invalid command, arguments, or configuration; **3** required local/runtime/provider dependency unavailable at startup or for the requested operation; **4** persistence, migration, or index read/write failure; **5** unrecoverable internal/runtime failure. A per-message Twilio/Cloudbeds failure is recorded and handled with the requirement’s safe guest-facing response; it does not change the exit status of an already running `serve` process. (**FR-01, FR-03, FR-08, FR-10**)

## 6. Technical decisions

| Decision | Rationale | Alternative rejected |
|---|---|---|
| Python 3.11+, strict typing, Pydantic v2 and `pydantic-settings` | Matches project rules; validates configuration and external payloads at boundaries. Secrets and paths come from environment/`.env`. | Untyped ad-hoc dictionaries and hardcoded configuration. |
| Lightweight async HTTP framework for the webhook adapter only | Supports prompt acknowledgment and asynchronous delegation while keeping channel code small; LangChain/LangGraph are separately scoped to agent orchestration. | A heavy full-stack framework, which adds unrelated layers; a synchronous-only handler, which complicates non-blocking webhook behavior. |
| LangChain for prompts, local model adapters, and tool interfaces; LangGraph for the single agent state graph | Directly supports the specified prompt composition, tool calling, and iterative state transitions. The fine-tuned local model is exposed through the same LangChain-compatible pipeline; `USE_RAG` changes the model/retrieval registry, not the graph. Use only these scoped components, locally, without hosted LangChain services or external tracing. | Hand-written prompt/tool dispatch and state transitions duplicate orchestration and make the required loop limits harder to centralize; hosted agent services violate local execution and data sovereignty. |
| SQLite as local transactional source of truth; persisted local embeddings with local similarity ranking | Embedded, durable, versionable, and sufficient for an MVP corpus without a remote database or vector service. | Hosted database/vector API, which violates local data sovereignty; process-only state, which violates explicit persistence. |
| Local lightweight model runtime and local embedding model | Keeps inference/embeddings on hotel-controlled infrastructure and permits the two startup modes. | External hosted AI API or heavyweight serving stack without an MVP need. |
| One graph with an LLM plan (`split`) shared by both modes | The model splits and types the requests in a short call, the graph resolves general hotel questions with the mode's knowledge source, and the agent loop handles the rest. Both modes differ only in the `resolve` step, which isolates the variable compared in the project (RAG versus fine-tuned knowledge). Measured before this change: the fine-tuned model answered 20/20 general questions alone but only 5–6/18 combined messages inside the agent, mostly by dropping the general part; RAG reached 18/18 only after several coverage patches. | A ReAct-only loop where the model lists the requests in its final answer (forgotten requests go undetected and need keyword checks); separate loops per mode; keyword/regex pre-routers. |
| Official Twilio SDK behind a narrow adapter; separate Cloudbeds adapter | Preserves Twilio signature validation and keeps both providers out of core logic. Cloudbeds failures can be translated without leaking internals. | Provider calls from the agent/core, or unmocked provider usage in tests. |
| Durable SQLite queue/buffer with provider message IDs for idempotency | Supports burst consolidation, asynchronous processing, retries/restarts, and prompt acknowledgment without losing critical work. | In-memory-only queue or per-webhook synchronous inference. |
| Persisted audit status and unique curated-pair source ID | Makes pending/approved/rejected states explicit and prevents duplicate training examples when review actions are retried. | Exporting all conversations or appending unreviewed answers. |

## 7. Test strategy

All tests run without external network access. Mock the Twilio SDK, Cloudbeds boundary, local model runtime, and clock where applicable. Use temporary local database files and deterministic fake embeddings/model responses. Do not make real Twilio calls or rely on external services. (**Constitution 7; NFR-01**)

1. **Unit tests:** English prompts and processing without language checks; phone normalization; verification expiry and multiple/no-match cases; burst-window consolidation and duplicate message IDs; single-loop selection, four-invocation cap, one retry, and safe fallback; RAG unseen-chunk ordering/two-chunk cap; fine-tuned prompt and out-of-domain refusal; extra quantity/price/affirmative/decline flow; audit transitions and idempotent curation; 1600-character response cap (short, exact-limit, long, unbroken text; worker saves and sends the same capped text). (**FR-01–FR-10**)
2. **Persistence tests:** migrations and schema version; turn fields and pending audit default; session history retrieval; durable queue and pending extra survive restart; 24-hour verification expiry; atomic review + curated-pair insert; rejected/pending turns excluded from export. (**FR-01, FR-03, FR-05, FR-07, FR-09, FR-10; Constitution 8**)
3. **Adapter contract tests:** valid/invalid Twilio signature, parse/ack behavior, no agent invocation on invalid requests, asynchronous enqueue before acknowledgment, one outbound message to the original sender; mocked Cloudbeds lookup/catalog/add calls and safe error mapping. (**FR-01, FR-07–FR-09**)
4. **Mode and RAG integration tests:** startup reads `USE_RAG` once; true loads the base local model and retrieval, false loads the fine-tuned local model through the LangChain adapter, keeps reservation tools, and offers retrieval only after the rate-details tool (general questions are answered in the knowledge step); the split call runs first in both modes, a failed split leaves an empty plan, `resolve` searches (RAG) or asks the model (fine-tuned) once per `hotel_information` request, and a final answer missing a planned request's tool is rejected; source edits trigger local reindex; retrieval is progressive and never fabricates when evidence is insufficient. Verify the LangGraph run stays within the invocation/retry budget. (**FR-03–FR-06; NFR-03**)
5. **End-to-end tests with fakes:** English hotel inquiry; verified reservation lookup; verified extra requiring quantity, quote, explicit confirmation, then posting; denial/cancel path; complete turn persistence and reviewer approval/rejection/export. (**FR-01–FR-10**)
6. **CLI contract tests:** command arguments, JSON stdout/stderr shape, secret redaction, review/export semantics, and documented exit codes. (**FR-04, FR-05, FR-10**)
7. **Framework boundary tests:** LangChain prompt templates preserve the exact FR-06 grounding instruction; fake local model adapters and fake tools exercise the LangGraph transitions without network access; assert no hosted model, checkpoint, or tracing integration is configured. (**FR-03, FR-04, FR-06; NFR-01, NFR-03**)

### Requirement traceability

| Requirement | Planned coverage |
|---|---|
| FR-01 | Twilio adapter, persisted burst buffer/worker, one-message sender; signature, acknowledgment, rejection, and async dispatch tests. |
| FR-02 | English prompts and tests for processing without language classification. |
| FR-03 | LangGraph state graph (`split → resolve → agent ⇄ tool`) with LangChain prompt/model/tool interfaces, history loading, LLM plan and plan-based coverage, one-tool-per-step, invocation/retry limits, and graceful-fallback tests; multi-intent evaluation (`tests/evaluate_multi_intent.py`) in both modes. |
| FR-04 | Startup configuration and mode registry; LangChain adapters for the selected local model, startup-lock and LangGraph tool-availability tests. |
| FR-05 | Local Markdown watcher/indexer, section chunks, progressive retrieval; reindex and no-fabrication tests. |
| FR-06 | Fine-tuned local model through the LangChain adapter, exact LangChain grounding prompt, out-of-domain refusal tests, knowledge-step tests (question alone, answers appended, no agent call when the plan is only general questions), and tests that the document tool is not offered before `get_reservation_rate_details` and is forced right after it. |
| FR-07 | Identity adapter/state, normalization, matching, 24-hour persistence, reservation selection/retry tests. |
| FR-08 | Verified reservation lookup and safe Cloudbeds failure response; mocked contract tests. |
| FR-09 | Catalog/quantity/quote/confirmation/post flow and cancellation; mocked contract and end-to-end tests. |
| FR-10 | Versioned local conversation store, review CLI, approval/rejection, curated export; persistence and CLI tests. |
| NFR-03 | LangChain and LangGraph remain narrowly scoped and local; no hosted model, checkpoint, or tracing service; database remains durable source of truth. |
