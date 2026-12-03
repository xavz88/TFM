# Implementation Tasks

Tasks are listed in dependency order. Each estimate is at most 25 minutes; split a task further if it exceeds that limit during implementation. Complete the stated check before marking a checkbox.

## 1. Project foundation and persistence

- [ ] **T01 — Create the Python package and test layout (20 min)**  
  **RF:** FR-01–FR-10. **Depends on:** None.  
  Hecho cuando: The planned `src/hotel_assistant/` package and test directories exist, and the package can be imported by the test runner.

- [ ] **T02 — Declare the scoped runtime and test dependencies (20 min)**  
  **RF:** FR-01, FR-03–FR-06, FR-10. **Depends on:** T01.  
  Hecho cuando: Project metadata declares Python 3.11+, Pydantic v2/settings, LangChain, LangGraph, the official Twilio SDK, the selected lightweight local model runtime, the lightweight HTTP adapter, and test tools; no hosted AI or tracing integration is added.

- [ ] **T03 — Define validated environment settings (25 min)**  
  **RF:** FR-01, FR-04, FR-05, FR-07–FR-09. **Depends on:** T02.  
  Hecho cuando: Pydantic settings load `USE_RAG`, paths, buffer window, provider credentials, and endpoint configuration from environment/`.env`, with invalid required settings reported explicitly.

- [ ] **T04 — Test configuration parsing and secret handling (20 min)**  
  **RF:** FR-01, FR-04, FR-07–FR-09. **Depends on:** T03.  
  Hecho cuando: Tests prove `USE_RAG` accepts only valid boolean values, secrets are not included in validation errors, and absent required settings fail startup validation.

- [ ] **T05 — Add versioned SQLite migrations (25 min)**  
  **RF:** FR-01, FR-05, FR-07, FR-09, FR-10. **Depends on:** T01.  
  Hecho cuando: A new local database records its schema version, applies migrations transactionally, and rejects an unsupported schema version with a clear error.

- [ ] **T06 — Persist sessions and conversation turns (25 min)**  
  **RF:** FR-02, FR-03, FR-10. **Depends on:** T05.  
  Hecho cuando: Session and turn records preserve the fields in the plan's versioned JSON example, initialize `isCorrectAnswer` to `NULL`, and can retrieve the last eight messages in order.

- [ ] **T07 — Persist inbound messages and burst batches (25 min)**  
  **RF:** FR-01. **Depends on:** T05.  
  Hecho cuando: Provider message IDs are unique, received messages and batch deadlines survive process restart, and duplicate IDs cannot create duplicate queued messages.

- [ ] **T08 — Persist verification and pending-extra state (25 min)**  
  **RF:** FR-07, FR-09. **Depends on:** T05.  
  Hecho cuando: Verification expiry and an awaiting-extra-confirmation record, including quoted item, quantity, and cost, survive reopening the database.

- [ ] **T09 — Persist RAG chunks and curated pairs (25 min)**  
  **RF:** FR-05, FR-10. **Depends on:** T05.  
  Hecho cuando: SQLite stores versioned source/chunk/embedding metadata and curated pairs with a unique source turn ID.

- [ ] **T10a — Add session, turn, and inbound-work repositories (25 min)**  
  **RF:** FR-01, FR-03, FR-10. **Depends on:** T06, T07.  
  Hecho cuando: Session/turn reads and inbound-work enqueue/update operations use the transaction helper and preserve provider-message idempotency.

- [ ] **T10b — Add verification, pending-action, RAG, and curation repositories (25 min)**  
  **RF:** FR-05, FR-07, FR-09, FR-10. **Depends on:** T08, T09.  
  Hecho cuando: Repository operations persist verification, pending extras, chunks, review updates, and curated pairs transactionally.

- [ ] **T11a — Test migrations and conversation persistence (20 min)**  
  **RF:** FR-03, FR-10. **Depends on:** T05, T06, T10a.  
  Hecho cuando: Temporary-database tests verify migration, turn fields, pending audit defaults, and ordered last-eight-message retrieval.

- [ ] **T11b — Test durable state and repository transactions (25 min)**  
  **RF:** FR-01, FR-05, FR-07, FR-09, FR-10. **Depends on:** T07–T10b.  
  Hecho cuando: Temporary-database tests verify queue and pending-action recovery after reopen, versioned chunks, atomic review updates, and unique curated-pair insertion.

## 2. Local models, prompts, tools, and agent graph

- [ ] **T12 — Define the local inference runtime boundary (20 min)**  
  **RF:** FR-04, FR-06. **Depends on:** T02.  
  Hecho cuando: A narrow runtime interface supports loading and invoking local base and fine-tuned models without requiring a hosted model endpoint.

- [ ] **T13 — Adapt local models to LangChain (25 min)**  
  **RF:** FR-03, FR-04, FR-06. **Depends on:** T12.  
  Hecho cuando: Both local model variants can be invoked through the LangChain interface, and a fake implementation can be injected in tests.

- [ ] **T14 — Compose specification-defined prompts (25 min)**  
  **RF:** FR-02, FR-06. **Depends on:** T13.  
  Hecho cuando: LangChain prompt templates support language guidance and include the exact FR-06 grounding instruction inside the shared agent prompt structure, without a separate fine-tuned generation template or call. Only the router text about the hotel document differs by mode: in fine-tuned mode the prompt, routing examples and tool descriptions mention `search_hotel_document` only to interpret the booked rate after `get_reservation_rate_details`.

- [ ] **T15 — Test prompt and out-of-domain behavior (20 min)**  
  **RF:** FR-02, FR-06. **Depends on:** T14.  
  Hecho cuando: Tests assert the exact grounding text, language instructions, and polite hotel-service redirection for an out-of-domain query.

- [ ] **T16 — Assume English without an input gate (25 min)**  
  **RF:** FR-02. **Depends on:** T06, T14.  
  Hecho cuando: Messages are processed without classifying the input or response language.

- [ ] **T17 — Test English-only interaction (20 min)**  
  **RF:** FR-02. **Depends on:** T16.  
  Hecho cuando: Tests cover English prompts and processing names and reservation IDs without language classification.

- [ ] **T18 — Define LangChain tool schemas and mode registry (25 min)**  
  **RF:** FR-03–FR-05, FR-07–FR-09. **Depends on:** T13.  
  Hecho cuando: Retrieval and reservation operations have validated LangChain tool schemas, with retrieval independently selectable for the RAG mode.

- [ ] **T19 — Define the persisted LangGraph state (25 min)**  
  **RF:** FR-03, FR-10. **Depends on:** T06, T18.  
  Hecho cuando: Graph state carries the session, last-eight-message context, current input, mode, observations, and invocation count without becoming the durable source of truth.

- [ ] **T20 — Build the LangGraph sufficiency and response path (25 min)**  
  **RF:** FR-02, FR-03. **Depends on:** T14, T16, T19.  
  Hecho cuando: A fake-model graph can decide to answer from available information or produce an English final response without calling a tool, and the graph entry point is the LLM split node (T65): no keyword/regex pre-router exists, and no tool runs before the model's plan.

- [ ] **T21 — Add one-tool invocation and observation transitions (25 min)**  
  **RF:** FR-03. **Depends on:** T18, T20.  
  Hecho cuando: Each agent step invokes at most one tool and returns its observation to the main graph for a new sufficiency evaluation; a final answer is checked against the plan of T65, not against a request list written by the model; a fake-model test chains a reservation tool and then, in RAG mode, `search_hotel_document` for a hybrid question, and the RAG system prompt carries the router instructions and few-shot routing examples from the plan.

- [ ] **T22 — Enforce the invocation cap, retry, and fallback (25 min)**  
  **RF:** FR-03. **Depends on:** T21.  
  Hecho cuando: Tests demonstrate at most four actual tool invocations per turn (using distinct tools), no more than one retry after a tool error/malformed result, a graceful fallback with retrieved facts and front-desk contact details, and that a repeated tool request or a retrieval request after the two-chunk cap is answered from the turn's observations without a new invocation.

- [ ] **T23 — Test LangGraph transitions and framework boundaries (25 min)**  
  **RF:** FR-03, FR-04, FR-06. **Depends on:** T15, T17, T22.  
  Hecho cuando: Fake models/tools verify graph transitions and invocation limits, and tests fail if hosted model, checkpoint, or tracing services are configured.

## 3. Mode selection and RAG

- [ ] **T24 — Lock the inference mode at startup (25 min)**  
  **RF:** FR-04. **Depends on:** T03, T13, T18, T23.  
  Hecho cuando: Startup reads `USE_RAG` once, selects the corresponding local model, and does not change modes during the service lifecycle.

- [ ] **T25 — Gate retrieval by the selected mode (20 min)**  
  **RF:** FR-04, FR-06, FR-08. **Depends on:** T24.  
  Hecho cuando: Both graphs register the retrieval and reservation tools. The RAG graph offers retrieval at any step; the fine-tuned graph does not offer it (prompt tool list and decision grammar) until `get_reservation_rate_details` has succeeded in the turn, and then forces it as the next step to interpret the rate's inclusions and policies.

- [ ] **T26 — Split the official Markdown document by headings (25 min)**  
  **RF:** FR-05. **Depends on:** T09.  
  Hecho cuando: Indexing produces heading-aware chunks from the single configured source and associates each chunk with a source revision.

- [ ] **T27 — Generate and persist local embeddings (25 min)**  
  **RF:** FR-05. **Depends on:** T26.  
  Hecho cuando: The local embedding model produces embeddings stored with versioned chunk metadata and no document content is sent to an external AI service.

- [ ] **T28 — Trigger indexing on source changes (25 min)**  
  **RF:** FR-05. **Depends on:** T26, T27.  
  Hecho cuando: Creating or modifying the configured Markdown source triggers an index update and a failed update leaves the last valid index usable.

- [ ] **T29 — Implement progressive unseen-chunk retrieval (25 min)**  
  **RF:** FR-03, FR-05. **Depends on:** T21, T27.  
  Hecho cuando: A query returns one highest-similarity unseen chunk per tool call, returns at most two chunks for that query, and never enables retrieval outside RAG mode.

- [ ] **T30 — Test indexing and retrieval behavior (25 min)**  
  **RF:** FR-03, FR-05. **Depends on:** T28, T29.  
  Hecho cuando: Tests cover source edits, section boundaries, ranking, progressive unseen results, the two-chunk cap, and an unavailable-information response without fabricated facts.

## 4. WhatsApp ingestion and dispatch

- [ ] **T31 — Validate and parse Twilio webhook requests (25 min)**  
  **RF:** FR-01. **Depends on:** T03, T07.  
  Hecho cuando: The adapter validates the Twilio signature before delegating a request.

- [ ] **T32 — Acknowledge only after durable enqueue (25 min)**  
  **RF:** FR-01. **Depends on:** T07, T10a, T31.  
  Hecho cuando: A valid request is durably enqueued before returning `200 OK`, while invalid signatures are rejected without enqueueing or invoking the agent.

- [ ] **T33 — Consolidate messages within the configured burst window (25 min)**  
  **RF:** FR-01. **Depends on:** T07, T10a.  
  Hecho cuando: Consecutive messages from one sender inside the configured window produce one consolidated input, and separate windows do not merge.

- [ ] **T34 — Process durable work asynchronously (25 min)**  
  **RF:** FR-01, FR-03. **Depends on:** T21, T32, T33.  
  Hecho cuando: A worker drains persisted batches without blocking webhook acknowledgment and can resume queued work after restart.

- [ ] **T35 — Send one outbound WhatsApp reply (20 min)**  
  **RF:** FR-01. **Depends on:** T34.  
  Hecho cuando: The Twilio adapter sends exactly one message to the original sender for a completed agent response.

- [ ] **T36 — Test webhook, buffering, and dispatch contracts (25 min)**  
  **RF:** FR-01. **Depends on:** T31–T35.  
  Hecho cuando: Mocked tests cover signature acceptance/rejection, no workflow on rejection, durable acknowledgment, burst consolidation, restart recovery, and a single outbound message without network access.

## 5. Cloudbeds reservations and extras

- [ ] **T37 — Create the Cloudbeds API boundary (25 min)**  
  **RF:** FR-07–FR-09. **Depends on:** T03, T18.  
  Hecho cuando: An adapter accepts validated requests, loads credentials from settings, and maps provider/network failures to safe domain errors without exposing credentials or stack traces.

- [ ] **T38 — Normalize sender phone numbers (20 min)**  
  **RF:** FR-07. **Depends on:** T37.  
  Hecho cuando: Tests verify channel-prefix removal and normalized international numbers with a leading `+`.

- [ ] **T39a — Handle one reservation match and credential verification (25 min)**  
  **RF:** FR-07. **Depends on:** T37, T38.  
  Hecho cuando: A phone-matched reservation can be selected; when no match exists, the guest is asked for reservation ID and primary guest last name or email, and invalid credentials deny access while permitting retry.

- [ ] **T39b — Handle multiple matching reservations (20 min)**  
  **RF:** FR-07. **Depends on:** T37, T38.  
  Hecho cuando: Multiple matches are presented using only reservation IDs and check-in dates, and the selected reservation is unambiguous.

- [ ] **T40 — Persist verification for 24 hours (20 min)**  
  **RF:** FR-07. **Depends on:** T08, T39a, T39b, T10b.  
  Hecho cuando: A successful verification survives restart for 24 hours and expired verification requires the identity flow again.

- [ ] **T41 — Gate reservation tools on verification (20 min)**  
  **RF:** FR-07, FR-08, FR-09. **Depends on:** T18, T40.  
  Hecho cuando: Tests prove reservation details and mutations cannot be requested through tools until the sender is verified and a reservation is selected.

- [ ] **T42 — Implement verified reservation lookup (25 min)**  
  **RF:** FR-08. **Depends on:** T37, T41.  
  Hecho cuando: The lookup tool returns dates, room type, status, guest count, and total/pending balance only for the verified reservation.

- [ ] **T43 — Handle lookup failures safely (20 min)**  
  **RF:** FR-08. **Depends on:** T42.  
  Hecho cuando: A mocked Cloudbeds failure produces the temporary-unavailability response and reveals no stack trace or credential.

- [ ] **T44 — Implement extra catalog and quote flow (25 min)**  
  **RF:** FR-09. **Depends on:** T08, T37, T41.  
  Hecho cuando: The tool loads the full catalog, the model-chosen item and a missing quantity are handled (asking for quantity when absent), and the item, quantity, and optional price/total (only if the catalog has prices) are persisted pending confirmation.

- [ ] **T44b — Leave a reservation note for unlisted extras (25 min)**  
  **RF:** FR-09. **Depends on:** T44.  
  Hecho cuando: A request with no matching catalog item posts `[WhatsApp extra request - pending confirmation] {request}` through `postReservationNote` (sanitized, at most 300 characters), adds no item, and returns a message telling the guest the hotel will confirm later.

- [ ] **T45 — Require explicit extra confirmation before posting (25 min)**  
  **RF:** FR-09. **Depends on:** T44.  
  Hecho cuando: Only an affirmative confirmation posts the selected extra; decline or non-affirmative input clears the pending action without a Cloudbeds mutation; any item or note write is rejected unless the session is verified for that reservation.

- [ ] **T46a — Test identity and reservation lookup contracts (25 min)**  
  **RF:** FR-07, FR-08. **Depends on:** T39a, T39b, T40–T43.  
  Hecho cuando: Mocked tests cover phone normalization, match/no-match/multiple-match flows, expiry, verification gates, required lookup fields, and safe provider failures.

- [ ] **T46b — Test extra catalog, confirmation, note, and cancellation (25 min)**  
  **RF:** FR-09. **Depends on:** T44, T44b, T45.  
  Hecho cuando: Mocked tests cover a catalog without prices, missing quantity, item-and-quantity quote, affirmative posting, decline/non-affirmative cancellation, the unlisted-extra note format and sanitization, and unverified-write rejection, without network access.

## 6. Conversation audit, curation, and CLI

- [ ] **T47 — Persist completed turns and session context (25 min)**  
  **RF:** FR-03, FR-10. **Depends on:** T06, T21, T34.  
  Hecho cuando: Each completed turn stores session, sender, input, response, mode, timestamp, and pending audit status, and later turns can load prior session messages.

- [ ] **T48 — Implement review state transitions (25 min)**  
  **RF:** FR-10. **Depends on:** T10b, T47.  
  Hecho cuando: A reviewer can mark a turn approved or rejected, and pending/approved/rejected states are distinguishable in persistence.

- [ ] **T49 — Curate approved pairs exactly once (20 min)**  
  **RF:** FR-10. **Depends on:** T48.  
  Hecho cuando: Approval appends one question-answer pair keyed by turn ID, repeated approval cannot duplicate it, and rejection never adds it.

- [ ] **T50 — Implement conversation inspection commands (25 min)**  
  **RF:** FR-10. **Depends on:** T47.  
  Hecho cuando: `conversations list` returns the documented review metadata without phone numbers by default, and `conversations show` retrieves one selected turn.

- [ ] **T51 — Implement review and dataset export commands (25 min)**  
  **RF:** FR-10. **Depends on:** T48, T49.  
  Hecho cuando: `review` updates approval status and `dataset export` includes only approved pairs without training or modifying a model.

- [ ] **T52 — Implement service, index, and status commands (25 min)**  
  **RF:** FR-01, FR-04, FR-05. **Depends on:** T24, T28, T34.  
  Hecho cuando: `serve`, `index`, and `status` perform the documented startup, indexing, and status behavior and `serve` locks its mode for the process lifetime.

- [ ] **T53 — Standardize CLI output and exit codes (20 min)**  
  **RF:** FR-01, FR-03, FR-04, FR-05, FR-08, FR-10. **Depends on:** T50–T52.  
  Hecho cuando: CLI contract tests verify JSON success/error output, secret redaction, and exit codes 0, 2, 3, 4, and 5.

## 7. Deployment and acceptance

- [ ] **T54 — Configure the webhook deployment boundary (25 min)**  
  **RF:** FR-01. **Depends on:** T03, T31, T52.  
  Hecho cuando: Deployment settings support the required listener, trusted proxy headers, ngrok CORS origins, `PUBLIC_BASE_URL` from environment, and protected webhook access without bypassing Twilio signature validation.

- [ ] **T55a — Test the guest inquiry and language end-to-end flow (20 min)**  
  **RF:** FR-01–FR-03. **Depends on:** T17, T36, T47.  
  Hecho cuando: A fake-backed WhatsApp inquiry is acknowledged, processed, answered in English, dispatched once, and persisted.

- [ ] **T55b — Test both local knowledge modes end to end (25 min)**  
  **RF:** FR-03–FR-06. **Depends on:** T23, T30, T55a.  
  Hecho cuando: Fake-backed RAG and fine-tuned inquiries use the startup-selected local model/tool registry and the same agent loop; the fine-tuned model answers a general question in one call without retrieval, chains a reservation tool for a guest-specific one, and chains `get_reservation_rate_details` then `search_hotel_document` for a rate-policy question, and both satisfy the grounding/fallback behavior.

- [ ] **T55c — Test verified reservation and extra flows end to end (25 min)**  
  **RF:** FR-07–FR-09. **Depends on:** T46a, T46b, T55a.  
  Hecho cuando: A fake-backed verified lookup returns the required fields, and an extra is posted only after explicit confirmation; a decline causes no mutation.

- [ ] **T55d — Test conversation review and dataset export end to end (20 min)**  
  **RF:** FR-10. **Depends on:** T49, T50, T52, T53.  
  Hecho cuando: A completed turn is pending review, approval exports it once, and rejection excludes it from export.

- [ ] **T56 — Verify local-only execution and no-network tests (20 min)**  
  **RF:** FR-01–FR-10. **Depends on:** T55a–T55d.  
  Hecho cuando: The test suite passes with provider/model calls mocked and no external network; configuration and tests show no hosted model, checkpoint, or tracing dependency.

## 8. Local model runtime configuration

- [x] **T57 — Validate model source and inference settings (25 min)**  
  **RF:** FR-04, FR-06; NFR-04. **Depends on:** T03, T23.  
  Hecho cuando: Environment settings accept valid inference options and a complete optional public model repository and filename, rejecting invalid values.

- [x] **T58 — Configure local inference and optional model download (25 min)**  
  **RF:** FR-04, FR-06; NFR-04. **Depends on:** T57.  
  Hecho cuando: Startup loads the selected local model or downloads it to the cache without credentials, and passes configured options to local inference.

- [x] **T59 — Test and document local model options (25 min)**  
  **RF:** FR-04, FR-06; NFR-04. **Depends on:** T58.  
  Hecho cuando: Mocked tests verify parameter forwarding, validation, and download selection without network access, and setup instructions describe the options.

- [x] **T60 — Add a VS Code service and tunnel launch (25 min)**  
  **RF:** FR-01, FR-04, FR-05. **Depends on:** T52, T54.  
  Hecho cuando: VS Code starts ngrok with the configured HTTPS endpoint and port before launching the service, and instructions cover prerequisites, security, and stopping the tunnel.

- [x] **T61 — Authenticate the WhatsApp webhook with Twilio signatures (20 min)**  
  **RF:** FR-01. **Depends on:** T31, T54.  
  Hecho cuando: Valid signed webhooks are accepted without a bearer header and unsigned or invalidly signed requests are rejected without enqueueing.

- [x] **T62 — Log message and agent lifecycle events (25 min)**  
  **RF:** FR-01, FR-03; NFR-05. **Depends on:** T21, T34, T61.  
  Hecho cuando: Console logs show ingestion, model evaluations, tool steps, and delivery without message contents, tool data, phone numbers, or credentials.

- [x] **T63 — Limit every guest-facing response to 1600 characters (20 min)**  
  **RF:** FR-01. **Depends on:** T34, T35.  
  Hecho cuando: The worker truncates any response longer than 1600 characters at a sentence or word boundary (ellipsis for word cuts) before persisting and sending it, so the stored and sent texts match and the provider never rejects the body; unit and worker tests cover short, exact-limit, long, and unbroken text.

- [x] **T64 — Add verified reservation rate details (25 min)**  
  **RF:** FR-07, FR-08. **Depends on:** T41, T42.  
  Hecho cuando: A verified reservation rate-details tool calls `getReservationsWithRateDetails`, returns only rate, meal-plan, payment-source, daily-rate, and balance facts needed for guest answers, routes booked-rate/payment/breakfast-inclusion questions to that tool, and mocked client/tool tests cover successful and malformed or missing responses.

## 9. Request planning (split node) shared by both modes

- [x] **T65 — Plan the message's requests with the LLM (25 min)**  
  **RF:** FR-03, FR-04. **Depends on:** T20, T21.  
  Hecho cuando: The graph entry point is a `split` node that makes one short grammar-constrained call (`plan_schema`, at most 6 items) returning the message's requests rewritten as self-contained questions with their type; the plan is kept in graph state; an invalid output or runtime error leaves an empty plan and the turn continues; no message content is logged (only the request types); fake-model tests cover a valid plan, an invalid plan, and the split call running first in both modes.

- [x] **T66 — Resolve general hotel questions with the mode's knowledge source (25 min)**  
  **RF:** FR-03, FR-05, FR-06. **Depends on:** T65.  
  Hecho cuando: A `resolve` node runs one `search_hotel_document` per `hotel_information` request in RAG mode (request as query, counted in the invocation budget, four chunks per turn) and one knowledge call per request in fine-tuned mode (the question alone as user message); fine-tuned knowledge answers are appended to the final response when missing, and a plan with only general questions ends the turn with the joined answers; the policy lookup after `get_reservation_rate_details` ignores searches made before the rate tool; tests cover both modes.

- [x] **T67 — Check the final answer against the plan (20 min)**  
  **RF:** FR-03, FR-08. **Depends on:** T65, T66.  
  Hecho cuando: The final-answer schema no longer carries a request list; coverage uses the plan (each type's required tools, `rate_policy` requiring a search after the rate tool), keyword matching between requests and document queries is removed, and the agent prompt lists the planned requests and, in fine-tuned mode, which ones are already answered. When a tool forced by a rejection fails, the rejected answer is returned (never one claiming an extra that was not added); the split prompt reserves reservation types for guests with an existing booking; tests cover a prospective guest whose room question was typed as `reservation_details`.

- [x] **T68 — Evaluate combined messages fairly in both modes (20 min)**  
  **RF:** FR-03, FR-06. **Depends on:** T66.  
  Hecho cuando: `tests/evaluate_multi_intent.py` builds the tools for the configured mode, records the searches made by `resolve`, and in fine-tuned mode does not require `search_hotel_document` for general questions (only after the rate tool), so both modes are judged by the content of the answer; the 52 evaluation cases run in both modes and the results are recorded.

## 10. Fine-tuned knowledge that generalizes to new phrasings

- [x] **T69 — Measure and reduce overfitting of the fine-tuned model (30 min)**  
  **RF:** FR-06, FR-10. **Depends on:** T66, T68.  
  Hecho cuando: `QA_validation.jsonl` holds 80 paraphrased questions about the same hotel facts (informal, with typos, reordered) that are not in `QA.jsonl`, each with a reference answer and content checks; `QA.jsonl` adds paraphrases for facts with few phrasings, names the real Google Maps pins, and words its "unknown fact" refusals differently (the pool ones confirm the pool first); the notebook trains on all of `QA.jsonl`, evaluates validation loss and factual accuracy on the paraphrases after each epoch, keeps the best checkpoint with early stopping, and applies LoRA to attention and MLP (`gate_proj`, `up_proj`, `down_proj`) with r=16 (overridable by environment variables); `tests/fixtures/general_cases.json` gives the evaluator content checks for single general questions (`--cases`); unit tests cover the dataset, the validation set and the general cases.

- [x] **T70 — Balance the fine-tuning dataset by fact (30 min)**  
  **RF:** FR-06, FR-10. **Depends on:** T69.  
  Hecho cuando: every hotel fact in `QA.jsonl` is backed by about 12 or more differently worded examples (including direct questions about each room); 50 new varied refusals cover topics the official document does not state, so the model refers the guest to the front desk instead of inventing; the near-identical parking examples are reduced to the 25 most different questions; `QA_validation.jsonl` grows to 160 questions, with `unknown` (paraphrased trained refusal topics) and `unknown_unseen` (refusal topics absent from training) to measure invented answers; unit tests check the refusal count, the parking cap and that unseen refusal topics are not in training.
