---
agent: agent
description: Configures FastAPI/server proxy headers, CORS, and a startup script to expose the local port via ngrok
---
Configure the backend server and local startup workflow to expose the application safely using **ngrok**:

1. **Server Middleware:** Update the API entry point to support `X-Forwarded-Proto` and `X-Forwarded-For` headers from ngrok, and ensure CORS allows requests from the ngrok tunnel domain.
2. **Authentication Check:** Verify that all routes require an `Authorization: Bearer <API_KEY>` header validated against `.env`.
3. **Startup Script:** Create or update `scripts/start_ngrok.sh` (and `.ps1` if on Windows) that:
   - Checks that `NGROK_AUTHTOKEN` is configured.
   - Starts `ngrok http 8000` (using `--domain` if `NGROK_DOMAIN` is set in `.env`).
   - Logs the active public HTTPS forwarding URL.