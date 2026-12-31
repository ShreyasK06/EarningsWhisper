# API and frontend (`api/`, `frontend/`)

## API (`api/main.py`)
- FastAPI app with a warm-up `lifespan`; CORS allows `http://localhost:5173` and `https://shreyask06.github.io`.
- `POST /chat` takes `session_id`, `ticker`, `message`, `mode` (`single` or `multi`). Routing and flow: see [../architecture.md](../architecture.md).
- `GET /tickers` returns `config.TICKERS`.
- Sessions are in memory, capped at `MAX_SESSIONS`.

## Guards (`api/guards.py`)
`RateLimiter`, `BoundedCache`, `client_ip`. All state is in process, so a restart resets it. Env knobs: `RATE_LIMIT_PER_IP` (20), `RATE_LIMIT_WINDOW_SECONDS` (3600), `RATE_LIMIT_DAILY_CAP` (300), `RATE_LIMIT_PANEL_PER_IP` (5), `RATE_LIMIT_PANEL_DAILY_CAP` (60). Messages are capped at 500 characters (README).

## Frontend (`frontend/`)
- React 19 + Vite 8. `src/api.js` talks to `VITE_API_BASE` (default `http://localhost:8000`) with long timeouts for cold starts (`CHAT_TIMEOUT_MS = 240000`).
- `src/components/`: chat shell, transcript, composer, `SignalCard`, `ConfidenceMeter`, `EvidencePanel`, `DebateLog` (the panel's "Explain more" view), `LandingPanel`, `BootSequence`.
- `src/lib/firebase.js`, `useAuth.js`, `chatHistory.js`: optional Google sign-in and per-ticker chat history in Firestore at `users/{uid}/chats/{ticker}/messages/{id}`. Without a Firebase config the app works signed out.
- `firestore.rules`: owner-only read/write; not auto-deployed (paste in the console or `firebase deploy --only firestore:rules`).
- `vite.config.js`: `base` is `/EarningsWhisper/` for builds only.

## Gotchas
- `frontend/README.md` still describes only a local backend; production uses the Cloud Run URL in `frontend/.env.production`.
- `frontend/.env.production` is committed and holds the Firebase web config, which the README calls non-secret.
- Tests: `tests/api/`.
