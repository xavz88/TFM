# Project Constitution

1. **Minimalist Stack:** Use exclusively Python, a lightweight local LLM runtime, an embedded/local database, and the official Twilio SDK; heavy frameworks are prohibited without justification.
2. **Spec-First:** No line of code shall be written without an approved specification in `spec.md` and an assigned task in `tasks.md`.
3. **Strict Traceability:** Every module and function must map directly to a requirement in `spec.md`; implementing unspecified features is strictly prohibited.
4. **Total Decoupling:** Core agent logic (LLM, RAG, memory) must remain completely channel-agnostic; Twilio acts strictly as an I/O adapter.
5. **Clean Interface:** Twilio webhook endpoints are limited to validating signatures, parsing payloads, and delegating to the core agent.
7. **Mocked Tests:** Tests must never make real calls to the Twilio API or rely on external network access.
8. **Local & Explicit Persistence:** Conversation history, state, and RAG vectors must be persisted locally using versioned schemas; zero critical state in RAM only.
9. **English Codebase:** File names, classes, functions, variables, commits, and technical comments must be written strictly in English.
