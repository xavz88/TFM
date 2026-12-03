# Functional Specification: WhatsApp Hotel Conversational Assistant (MVP)

**Identifier:** `001-llm-hotel-chatbot-mvp`  
**Status:** Approved for technical planning (`plan.md`)  
**Governing Document:** `docs/constitution.md`

---

## 1. Context and Objective

Guest support in a hotel requires continuous (24/7) availability to answer frequent questions about facilities, schedules, and policies, as well as to handle inquiries and requests regarding active reservations. Performing these tasks manually overloads front desk staff and creates response delays outside staffed reception hours.

The objective of this system is to deploy a conversational assistant on WhatsApp that operates through a single, unified stateful reasoning loop and enables:
1. **Answering general hotel questions** running on local infrastructure through two mutually exclusive strategies selected at startup via a boolean flag (`use_rag`): progressive semantic retrieval over a section-chunked Markdown Official Source-of-Truth Document (RAG) using a base local LLM, or direct inference using a fine-tuned local LLM trained on synthetic question-answer pairs.
2. **Managing reservation requests** by integrating with the hotel Property Management System (**Cloudbeds**) through dedicated tools inside the agentic loop to retrieve stay details and add extra services (*extras*).
3. **Capturing and auditing knowledge via Human-in-the-Loop (HITL)** by storing all conversations in the hotel's local database with a validation field (`isCorrectAnswer`), ensuring that staff-approved responses are automatically appended to the future training dataset.

---

## 2. Users and Actors

* **Guest or Prospective Customer (End User):** Person contacting the hotel via WhatsApp to request general hotel information, check their reservation, or book extras.
* **Hotel Reviewer (Human-in-the-Loop):** Authorized staff member who audits stored conversations, marks each response as correct or incorrect (`isCorrectAnswer`), and oversees training dataset quality.
* **System Operator:** Person responsible for configuring the startup response mode (`use_rag`), maintaining the Markdown Official Source-of-Truth Document, and managing integration credentials.

---

## 3. User Stories

* **US-01 — General hotel inquiries:**  
  *As a* guest or prospective customer, *I want* to ask general questions about the hotel in English on WhatsApp, *so that* I receive immediate, reliable answers without waiting for human assistance.
* **US-02 — Reservation details lookup:**  
  *As a* guest with a reservation, *I want* to check my stay details (dates, room type, status, guests, or balance) via WhatsApp, *so that* I can verify my booking directly from my phone.
* **US-03 — Adding extras to a reservation:**  
  *As a* guest with an active reservation, *I want* to add extra services (e.g., breakfast, parking, late check-out) to my booking through WhatsApp, *so that* I can customize my stay without phone calls or in-person paperwork.
* **US-04 — Knowledge mode switching:**  
  *As a* system operator, *I want* to configure at startup via a boolean parameter whether the assistant uses the chunked Markdown official document (RAG) with a base model or the fine-tuned model, *so that* I can control the general Q&A engine based on training maturity.
* **US-05 — Human-in-the-Loop auditing and dataset curation:**  
  *As a* hotel reviewer, *I want* to audit saved conversations and mark each response as valid or invalid, *so that* the training dataset is enriched exclusively with verified answers.
* **US-06 — Room availability:**  
  *As a* guest or prospective customer, *I want* to ask on WhatsApp whether there are rooms free for my dates and how much they cost, *so that* I can decide to book without waiting for the front desk.

---

## 4. Functional Requirements

### FR-01: WhatsApp Message Ingestion, Validation, and Asynchronous Dispatch
The system must operate as a bidirectional conversational channel on WhatsApp via Twilio, validating incoming requests, buffering rapid message bursts, and dispatching replies asynchronously.

* **Acceptance Criteria (EARS):**
  * **When** an incoming webhook request is received from Twilio, the system shall validate its cryptographic signature, return an immediate acknowledgment (`200 OK`), and process the message asynchronously so local LLM inference latency never triggers webhook timeouts.
  * **If** signature validation fails, **then** the system shall reject the request immediately without executing the agent workflow or emitting a response.
  * **When** a user sends multiple consecutive messages within a short configurable time window, the system shall buffer and consolidate them into a single combined input before invoking the agent loop.
  * **When** the agent generates a valid response, the system shall dispatch it asynchronously as a single outbound message via the messaging provider API to the original sender's WhatsApp number without splitting it into multiple messages.
    * **The** system shall limit every guest-facing response (LLM answers, deterministic confirmations, and fallbacks) to at most 1600 characters, the provider's message-body maximum (Twilio error 21617). **If** a response is longer, **then** the system shall truncate it after the last complete sentence (or at the last word boundary with an ellipsis) and persist and send the same truncated text as a single message.
### FR-02: English-Only Interaction
The assistant assumes guests communicate in English and is instructed to respond in English.

* **Acceptance Criteria (EARS):**
  * **When** a message is received, the system shall process it without classifying its language.
  * The agent's prompts shall instruct it to respond in English, without classifying the generated response.

### FR-03: Request Planning and Iterative Tool-Selection Loop
The agent must first split the guest's message into its separate requests (plan), resolve the general hotel questions of that plan through the mode's knowledge source, and then handle the remaining requests in a single stateful iterative reasoning loop that invokes tools one step at a time until every planned request is covered or step limits are reached. The graph, its nodes, and the plan are the same in both modes; only the knowledge source for general hotel questions differs (FR-04).

* **Acceptance Criteria (EARS):**
  * The agentic loop shall be represented as a LangGraph state graph. LangChain shall be used to compose prompts, adapt the local model, and define the retrieval and action tools used by the graph.
  * **When** a consolidated user input is received, the system shall inject up to the last 8 messages of the session history as conversational context—deduplicating repeated assistant responses so identical prior replies are not repeated into the prompt—and evaluate whether the currently available information is sufficient to answer or fulfill the request.
  * **When** a turn starts, the main LLM shall split the message (with the recent history, to resolve references) into its separate requests in a dedicated short call whose output is constrained by a JSON grammar to a list of `{"request", "type"}` items (at most 6). Each request shall be rewritten as a short self-contained English question or instruction keeping every detail the guest gave (dates, people, quantities, names, reservation ID), one item per question, including implicit requests (e.g., "3 adults with a dog" also asks about pets). Reservation types (`reservation_details`, `rate_policy`, `add_extra`) apply only when the guest already has a booking; a guest planning a stay asking which room suits them, what a room is like, or about rates in general asks `hotel_information`, and prices for their dates are `availability`. Types: `hotel_information` (general hotel facts that do not depend on the guest's booking), `availability`, `reservation_details` (the guest's own existing booking, including features of the room already assigned to them), `rate_policy`, `add_extra`, `extras_catalog`, `other` (greetings, thanks, out-of-domain). The split shall be made by the LLM; the system shall not use a keyword, regex, or other rule-based splitter or router.
  * **If** the split call fails or returns invalid output, **then** the turn shall continue with an empty plan and the agent loop alone.
  * **When** the plan contains `hotel_information` requests, the system shall resolve each of them before the agent's first decision through the mode's knowledge source: in RAG mode one `search_hotel_document` call per request with the request as query (FR-05); in fine-tuned mode one knowledge step per request (FR-06). All other requests are handled by the agent loop, where the LLM selects one tool at a time.
  * **When** the agent returns a final answer, the system shall accept it only if every planned request has the observation its type needs (`availability`: `check_room_availability`; `reservation_details`: `get_reservation_details`; `rate_policy`: `get_reservation_rate_details` followed by `search_hotel_document`; `add_extra`: `manage_reservation_extra`; `extras_catalog`: `get_available_extras`; `hotel_information` in RAG mode: a document search). Otherwise it shall reject the answer and force one of the missing tools, at most twice per turn, then accept the answer as it is. **If** a tool forced by such a rejection fails (for example a reservation lookup for a guest who has no booking), **then** the system shall return the rejected answer instead of retrying the tool or falling back, unless that answer claims an extra that `manage_reservation_extra` did not add.
  * **When** `manage_reservation_extra` reports `added: true`, the system shall form a natural English confirmation from the verified item and quantity in the tool result and end the turn without another LLM tool-selection call.
  * **When** a question depends on both reservation data and hotel facilities (e.g., "Does my room have a bathtub?"), it shall be planned as `reservation_details` and the LLM shall be able to chain tools across iterations: first the reservation tool to identify the guest's room, then, in RAG mode, `search_hotel_document` with that context, within the seven-invocation budget (in fine-tuned mode the second step is the model's own hotel knowledge, see FR-06).
  * **If** the available information is insufficient, **then** the system shall select and invoke a single retrieval or action tool to gather the next piece of missing data or perform the requested operation.
  * **When** a tool returns its output, the system shall re-evaluate in the main loop whether the accumulated information is now sufficient to produce a complete response, repeating the tool-selection cycle (including requesting a subsequent document chunk if the first chunk was insufficient) up to a maximum of 7 tool-invocation steps per user turn.
  * **If** a tool raises a runtime error or returns malformed data during a step, **then** the system shall feed the error observation back to the agent to allow 1 retry attempt before aborting to a fallback response.
  * **If** the model requests a tool that already succeeded in the current turn (other than the progressive retrieval tool), or requests retrieval after the retrieval cap (two chunks per query, four per turn), **then** the system shall not execute it again or consume invocation budget, and shall generate the guest-facing answer in a dedicated grounded step using only the turn's observations (plain English, no salutation/signature/placeholders; zero values treated as real values; no assumed room features). If the observations do not contain the answer, that step shall state the information is unavailable and give the front desk contact. This step is distinct from the seven-invocation fallback.
  * The guest/reservation context (reservation ID and name known for the sender) shall be supplied only through the dedicated guest-context prompt section and shall not be duplicated as a tool observation.
  * **If** the agent reaches the maximum limit of 7 tool-invocation steps without fully resolving the request, **then** the system shall exit the loop gracefully, communicate what was retrieved so far, and provide direct front desk contact details.

### FR-04: Startup Boolean Toggle Between RAG Mode and Fine-Tuned Model
The active model and availability of document retrieval within the agent's stateful tool-calling loop must be governed exclusively by a boolean flag (`use_rag`) read at application startup.

* **Acceptance Criteria (EARS):**
  * **When** the application starts up, the system shall read the `use_rag` boolean configuration flag once and lock the active inference mode for the runtime lifecycle of the service.
  * **While** `use_rag` is set to true (`True`), the system shall load a base local LLM model through the LangChain model adapter and enable the Official Source-of-Truth Document retrieval tool in the LangGraph state graph so the agent can fetch document chunks progressively and invoke reservation tools until sufficient information is gathered.
  * **While** `use_rag` is set to false (`False`), the system shall load the locally fine-tuned model configured in `FINETUNED_MODEL_PATH` (never the base model download) through the LangChain model adapter and run the **same** LangGraph state graph, node structure (split, resolve, agent, tool, fallback), plan, decision format, tool-selection loop, invocation/retry budget, and routing-by-LLM behavior as RAG mode. The only difference between modes is how `hotel_information` requests are resolved: document retrieval in RAG mode, the fine-tuned model's own knowledge in fine-tuned mode (FR-06). The document retrieval tool remains registered, but in fine-tuned mode it is offered to the model only after `get_reservation_rate_details` has succeeded in the current turn, to interpret the booked rate's inclusions and policies (FR-08). This lets the hotel add or change a rate by publishing its name and its inclusions/policies in the official document, without retraining the model.

### FR-05: Automatic Indexing, Section Chunking, and Progressive Single-Chunk Retrieval (RAG Mode)
The system must manage a single official Markdown document containing verified hotel information, automatically indexing it by section and delivering up to two highest-similarity chunks progressively (one chunk per retrieval call) to the main reasoning loop.

* **Acceptance Criteria (EARS):**
  * **When** the Official Source-of-Truth Markdown document is created or modified on disk, the system shall automatically trigger vector indexing, splitting the Markdown file structurally by its sections and headings and storing the resulting vector embeddings locally.
  * **When** the document retrieval tool is invoked for a query—by the graph for each `hotel_information` request of the LLM's plan in RAG mode (FR-03), or because the agent selected it—the tool shall rank chunks by semantic similarity plus a keyword-overlap bonus (so a short query such as "pool" still finds the section that mentions it) and return **only the single highest-similarity unseen chunk** (chunk #1 on the first call, chunk #2 on a second call if the main loop determines chunk #1 was insufficient), capped at a maximum of 2 chunks per query and 4 chunks per turn, so a message with several hotel questions can search each topic.
  * **When** a chunk is returned to the main reasoning loop (`FR-03`), the agent shall evaluate whether that chunk is sufficient to answer the question before deciding whether to invoke the retrieval tool a second time for the next chunk or compose the final response.
  * **If** after evaluating up to 2 retrieved chunks the information is still insufficient to answer the question, **then** the system shall refrain from fabricating facts, state that the information is unavailable, and provide direct front desk contact details.

### FR-06: Direct Answers and Tool Use via Fine-Tuned Model (Fine-Tuned Mode)
When RAG mode is disabled, the fine-tuned local model, trained on hundreds of hotel question-answer pairs, must answer general hotel questions from its training and call reservation tools for guest-specific requests, within the same graph used in RAG mode (FR-03, FR-04).

* **Acceptance Criteria (EARS):**
  * **When** the plan of a turn contains a `hotel_information` request in fine-tuned mode (`use_rag = False`), the system shall answer it in a knowledge step: one model call per request whose only content is the rewritten question as the user message, the same format the model was trained with, without tools, grammar, or vector retrieval. Empty answers or answers that leak tool names shall be discarded.
  * **When** knowledge answers exist, the agent prompt shall state that those requests are already answered, the agent's final answer shall cover only the remaining requests, and the system shall append each knowledge answer the response does not already contain. **If** the plan contains only `hotel_information` requests, **then** the joined knowledge answers shall be the response, without an agent call.
  * The document retrieval tool shall not be offered for general hotel questions (facilities, schedules, rooms, directions, hotel services) in this mode.
  * **When** `get_reservation_rate_details` has succeeded in the current turn in fine-tuned mode, the system shall offer `search_hotel_document` so the model can interpret the booked rate name with the official document's inclusion and policy rules (breakfast, payment, cancellation), as required by FR-08. Before the rate-details tool has run, `search_hotel_document` shall not be offered in the prompt's tool list nor accepted by the decision grammar.
  * **When** the guest asks about their own reservation or extras in fine-tuned mode, the fine-tuned model shall select the corresponding reservation tool in the same loop, observe its result, and then answer, chaining reservation-then-training-knowledge answers for hybrid questions (e.g., "Does my room have a bathtub?").
  * **When** constructing the agent prompt for the fine-tuned model (the knowledge step keeps the training format above), the system shall use the same shared LangChain agent prompt structure as RAG mode (system prompt with router instructions and routing examples, guest context, history, current question, tool observations) and shall wrap the user's question inside the grounding instruction: `"Answer the following question concisely and politely, based solely on factual information about the hotel."` Only the router text about the hotel document differs between modes: in fine-tuned mode the system prompt, routing examples, request-type rules, and tool descriptions shall mention `search_hotel_document` only for interpreting the booked rate after `get_reservation_rate_details`; room differences, room features (e.g., bathtub), and other hotel facts are answered from the model's training.
  * **If** the fine-tuned model receives an out-of-domain query unrelated to the hotel or reservation services, **then** it shall politely decline to answer and redirect the conversation toward hotel services or inquiries.

### FR-07: Guest Identity Verification
Before disclosing personal reservation details or modifying a booking in Cloudbeds, the system must verify that the sender is the legitimate reservation holder and retain that verification for 24 hours.

* **Acceptance Criteria (EARS):**
  * **When** a user initiates a reservation action, the system shall normalize the incoming WhatsApp phone number to international format with a leading `+` (stripping any channel prefix) and attempt to match it against active or upcoming reservations in Cloudbeds.
  * **When** a guest's identity is successfully verified, the system shall persist the verified status for 24 hours before requiring re-verification.
  * **If** the normalized phone number matches multiple active or upcoming reservations, **then** the system shall display non-sensitive identifiers (reservation IDs and check-in dates) so the guest can select which reservation to manage.
  * **If** the normalized phone number does not match any reservation, **then** the system shall explicitly request the reservation ID and the primary guest's last name or email address before invoking reservation data tools.
  * **If** the provided credentials do not match any record in Cloudbeds, **then** the system shall deny access to reservation data and allow the user to retry.

### FR-08: Reservation Information Retrieval in Cloudbeds
The assistant must query the Cloudbeds API via reservation tools to retrieve and clearly present
the status, details, and booked rate information of a verified reservation.

* **Acceptance Criteria (EARS):**
  * **When** a verified guest requests details about their reservation, the system shall query Cloudbeds for check-in and check-out dates, assigned room type, reservation status, guest count, and total/pending balance.
  * **When** a verified guest asks about the booked rate, when or how the reservation will be charged, or whether breakfast is included in that reservation, the system shall query `getReservationsWithRateDetails` with the reservation ID and use its rate, meal-plan, payment-source, and balance details.
  * **When** interpreting a booked rate, payment timing, cancellation policy, or meal inclusion, **then** the assistant shall use the rate-details response for reservation facts and the official hotel document for the applicable policy.
  * **When** the rate-details tool has succeeded in the current turn and the official hotel document has not been retrieved after it (a search made earlier for another planned request does not count), the system shall constrain the next LLM step to requesting `search_hotel_document` (the LLM still writes the query) and shall not accept a final answer until the applicable policy has been retrieved. This applies in both modes: in fine-tuned mode this is the only case in which `search_hotel_document` is offered (FR-04, FR-06), so new rates can be supported by documenting their name and inclusions/policies in the official document.
  * **If** the rate-details response or official hotel document does not contain enough information to interpret the rate, **then** the assistant shall state that the information is not available and shall not guess.
  * **If** communication with Cloudbeds fails or returns a technical error, **then** the system shall inform the guest of temporary service unavailability without exposing internal stack traces or credentials.

### FR-09: Adding Extras to a Reservation in Cloudbeds
The assistant must let a verified guest request extra services: the LLM matches the request against the full Cloudbeds item catalog; a matching item is added directly when requested, and a request with no matching item is recorded as a note on the reservation for the hotel to confirm later.

* **Acceptance Criteria (EARS):**
  * **When** a guest asks to add an extra (e.g., "I want to add a bottle of wine to my reservation"), the agent shall first retrieve the full catalog of items from Cloudbeds (`getItems` / `GET /item/v1/custom-items`) and the LLM shall choose the catalog item whose meaning is closest to the request; the system shall not use keyword or fuzzy pre-matching.
  * The catalog matcher shall request and validate a JSON object containing a `name` field whose value is either a catalog item name or null. Malformed responses and names outside the catalog shall be treated as tool errors, not as evidence that no matching item exists.
  * **If** the LLM finds an item with the same meaning, **then** the system shall use that item's catalog identifier and the requested quantity; **if** the guest has not specified the quantity, **then** the system shall ask for it first.
  * **When** the item and quantity are established, the system shall post the item (`POST /item/v1/items` with the item identifier and quantity) to the corresponding reservation without asking for confirmation, then tell the guest it was added. The system shall mention unit price and total only when the catalog exposes a price (the real catalog may expose none), and shall never invent one.
  * **If** no catalog item has the same meaning as the request, **then** the system shall not add any item and shall instead post a note to the reservation with `postReservationNote` (`POST /api/v1.3/postReservationNote` with `reservationID` and `reservationNote`), using exactly the format `[WhatsApp extra request - pending confirmation] {guest request including quantity}`, and shall tell the guest that the hotel will confirm the request later. The request text shall be sanitized (control characters removed, whitespace collapsed, at most 300 characters) and no confirmation is required for the note because it has no charge.
  * **Before** any extra item or note is written, the system shall require that the session is verified for that reservation (FR-07, verified against the Cloudbeds response); a reservation identifier supplied by the model without verification shall be rejected.

### FR-10: Conversation Persistence, Human-in-the-Loop, and Training Dataset
The system must persist the complete conversation history in the hotel's local database to enable human auditing and controlled expansion of the training dataset.

* **Acceptance Criteria (EARS):**
  * **When** a conversational turn completes (user message and final assistant response), the system shall record in the local database the session ID, sender phone number, input message, generated response, knowledge mode used (`use_rag`), timestamp, and the audit field `isCorrectAnswer` initialized as pending (`NULL`).
  * **While** a conversation session remains active, the system shall retrieve prior turns from that session (deduplicating repeated assistant responses in the injected context) to maintain contextual continuity.
  * **When** a human reviewer updates the `isCorrectAnswer` field of a logged interaction to true (`True`), the system shall automatically append the question-answer pair to the curated model training dataset.
  * **When** a human reviewer updates the `isCorrectAnswer` field of a logged interaction to false (`False`), the system shall mark the interaction as rejected and exclude it from the training dataset.

### FR-11: Room Availability and Stay Options in Cloudbeds
The assistant must let a guest or prospective customer ask whether rooms are available and at what price, using the Cloudbeds availability endpoint through the `check_room_availability` tool, and must offer priced stay options for the whole party, including an extra bed for a third guest in a room.

* **Acceptance Criteria (EARS):**
  * **When** a guest asks about availability, free rooms, or prices, the LLM shall select `check_room_availability` with the arrival date and departure date if the guest gave them, and the number of adults and children; the system shall query `GET /api/v1.3/getAvailableRoomTypes` (scope `read:room`) for one room at standard occupancy (at most 2 guests; a room costs the same for 1 or 2 guests) with `startDate`, `endDate`, `adults`, `children`, `rooms=1`, `detailedRates=true`, and the configured property ID.
  * **If** the guest gave no dates, **then** the tool shall assume a one-night stay starting today; **if** no departure date was given, the stay shall be one night. Relative dates are resolved from the current date included in the prompt.
  * **If** the number of adults was not provided, **then** the tool shall assume 2 adults; assumed values (tonight, one night, 2 adults) shall be marked in the result so the agent tells the guest what was assumed.
  * **If** the arrival date is in the past, the departure date is not after the arrival date, or the stay exceeds 30 nights, **then** the tool shall reject the request as a tool error without calling Cloudbeds.
  * Every room holds its Cloudbeds capacity (`maxGuests`, 2 when absent) plus at most one extra bed for a third guest. The extra-bed supplement per night is configured with `EXTRA_BED_ADULT_PRICE_PER_NIGHT` (default 50) and `EXTRA_BED_CHILD_PRICE_PER_NIGHT` (default 25); an extra bed is assigned to a child before an adult. The same policy is stated in the official hotel document for general questions.
  * **When** Cloudbeds responds, the system shall compute in code the stay options that fit the whole party: one room, or separate rooms without extra beds, and, when it saves rooms, fewer rooms with extra beds. Options use one room type when it has enough rooms free, otherwise the cheapest combination of free rooms. Each option shall list room types and counts, extra beds and their supplement, and its rates; a rate's total is the sum of each room's stay price (sum of nightly rates when every night is priced, otherwise `roomRate`) plus the extra-bed supplement. Photos, descriptions, and internal rate-plan identifiers shall not be passed to the model.
  * Cloudbeds may return several rate plans per room type. For each rate plan the system shall derive, in code, `breakfast_included` and `cancellation` (`flexible` or `non-refundable`) from `ratePlanNamePublic` using the same tags as the official hotel document ("room only" or "without breakfast" means no breakfast; "non-refundable" means non-refundable; otherwise breakfast included and flexible). The base rate (`rateBasis` `base_rate`, named "default") is the flexible rate with breakfast included, as the official hotel document states. Each option shall list its rates with these two attributes and the total price, offering a rate only when every room of the option has it; rate-plan names shall not be passed to the model or shown to the guest. The assistant shall always state whether breakfast is included for each rate it presents.
  * **When** the arrival is less than 14 days away (the flexible rate's free-cancellation window in the official hotel document), the tool shall offer only non-refundable rates and add a `rates_note` so the assistant tells the guest; room types with only flexible rates are then not offered.
  * **When** an option includes extra beds, each rate shall show the room price (`room_price`) and the total including the extra-bed supplement (`total_price`), and the assistant shall say the total includes the supplement.
  * **When**, after seeing the options, the guest asks how room types differ or what a room is like, the agent shall, in RAG mode, call `search_hotel_document` about room categories and features, and in fine-tuned mode answer from its training; the availability result does not describe rooms.
  * **When** more than one kind of option exists (for example, a party of 3: two rooms if available, or one room with an extra bed), the assistant shall present each option with its total price and ask the guest which one they prefer; it shall not choose for the guest.
  * **If** no option fits a stay shorter than 7 nights, **then** the tool shall probe once for 7 nights from the same arrival (Cloudbeds returns no minimum-stay data); if that probe has options, it shall find the shortest bookable stay (shortest first) and return it as `minimum_stay` with its nights, departure date, and options, and the assistant shall tell the guest that the requested stay is below the minimum stay and present those options. A sold-out period costs only the one extra probe.
  * **If** no option fits, **then** the assistant shall say that there is no availability for those dates; it shall not suggest alternative dates unless the guest asks.
  * The lookup is read-only and does not require identity verification (FR-07), because it exposes no guest data. It does not create reservations.
  * The assistant cannot create reservations. The booking engine URL is configured with `BOOKING_ENGINE_URL`, returned in every availability result as `booking_url`, and stated in the official hotel document; **when** the assistant presents availability or the guest wants to book, it shall direct the guest to that booking engine.

---

## 5. Non-Functional Requirements

* **NFR-01 — Local Execution and Data Sovereignty:** Both the LLM inference engine (base and fine-tuned models), embedding generation, and vector database must run locally on hotel-controlled infrastructure without transmitting internal documentation or guest personal data to external AI model APIs.
* **NFR-02 — Strict Decoupling (Core vs. Channel):** Conversational logic, stateful agentic loops, model prompting, retrieval, and memory must remain channel-agnostic; Twilio acts strictly as an I/O adapter.
* **NFR-03 — Local LangChain/LangGraph Orchestration:** Use LangChain only for prompt composition, local model adapters, and tool interfaces, and LangGraph only to orchestrate the single stateful agent loop. Both frameworks must run locally; hosted model providers, hosted checkpoints, external tracing, and external AI services are prohibited for agent execution. Framework state must not replace the local database as the durable source of truth. This narrowly scoped use is justified by the prompt/tool composition and bounded iterative graph required by FR-03, FR-04, and FR-06, while preserving the minimalist local stack and NFR-01.
* **NFR-04 — Local Model Configuration:** Allow operators to configure local inference parameters at startup and optionally download a public GGUF model from Hugging Face into the local cache. Downloads must not upload hotel documents, guest data, or credentials; inference remains local. The selected model source and parameters are fixed for the service lifecycle.
* **NFR-05 — Operational Tracing:** Log message ingestion, asynchronous processing, model evaluations, tool invocations, and response delivery locally. Operational traces must not include message contents, prompts, tool arguments or results, phone numbers, or credentials.