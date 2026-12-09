# TESSERACT

A chat UI whose frontend is a static HTML/CSS/JS page and whose brain is the backend you run. You can host it two ways:

- **Your own Colab GPU.** Paste [`backend/colab_server.py`](./backend/colab_server.py) into one Colab cell; it installs what is missing, loads the models, starts FastAPI and opens a Cloudflare quick tunnel for the static page in `frontend/`.
- **A cloud backend on Render.** Run `colab_server.py` as a stateless FastAPI relay on [Render](https://render.com) with the environment variable `GROQ_API_KEY` set. The container talks directly to Groq for inference, so no Colab, no GPU and no model downloads are needed. Point your frontend (for example the static page at [tesseract-seven-gamma.vercel.app](https://tesseract-seven-gamma.vercel.app)) at the Render URL.

On the Render path, text and vision both go to Groq: `qwen/qwen3.8-27b` handles images as well as text. On the Colab path, photos go to `HuggingFaceTB/SmolVLM2-2.2B-Instruct` and plain text to `Qwen/Qwen2.5-3B-Instruct`.

```
 frontend/ (static files)  ──HTTPS──►  Render (FastAPI + GROQ_API_KEY)  ──►  Groq API
   index.html / app.js                                            backend/colab_server.py
```

## Quick start

Two backends are supported; pick one before you open the frontend.

### Option A — your own Colab GPU

1. Open [Colab](https://colab.research.google.com), pick **Runtime → Change runtime type → T4 GPU**, paste the whole of [`backend/colab_server.py`](./backend/colab_server.py) into one cell and run it. The first run downloads several GB of weights.
2. Wait for the banner line `TESSERACT TUNNEL URL:` and copy the `https://….trycloudflare.com` address under it.
3. Serve the frontend folder — `python -m http.server 8080 --directory frontend` — open <http://localhost:8080>, paste the URL into **Tunnel URL** in the sidebar and press **Connect**. The status dot turns green and `/health` is shown.

Re-running the cell is safe: an existing server on the port is reused instead of loading a second copy of the model. The tunnel URL changes every time Colab starts a fresh runtime, so re-paste it when it does (or use `TESSERACT_NO_TUNNEL=1` behind your own tunnel).

### Option B — a cloud backend on Render (no Colab, no GPU)

1. Push `backend/colab_server.py` (and `backend/requirements.txt` if you have one) to the main branch of your repo on https://github.com; Render rebuilds and deploys the container automatically.
2. On Render, set environment variables: `GROQ_API_KEY` (required) and, optionally, `TESSERACT_API_TEXT_MODEL`, `TESSERACT_API_VISION_MODEL`, `TESSERACT_API_BASE_URL`, `TESSERACT_DATABASE_URL`, `DATABASE_URL`, `TESSERACT_TOKEN`, and any other variables in the table below. Because `GROQ_API_KEY` is set, the server skips downloading PyTorch/Transformers weights and boots straight into API mode.
3. Point your frontend at the Render URL. The static page (served as-is, with no build step) sends prompts, optional base64 images and conversation history over HTTPS to the relay, which forwards them to Groq and streams the answer back. The repository ships a [`vercel.json`](./vercel.json) that points Vercel at `frontend/`, so the static page can be hosted on Vercel as `https://tesseract-seven-gamma.vercel.app` while the backend runs on Render as `https://tesseract-jt4y.onrender.com` — the two sites live on different hosts, which is why the relay's CORS is wide open by default.

On the free Render tier, the container pauses after 15 minutes with no traffic. The first request after a pause is a cold start and can take 50–60 seconds while Render provisions and boots the container. The free tier allows about 750 instance-hours per month. Groq's free tier has rolling per-minute token and request limits — for example roughly 1,000 output tokens per minute on `qwen/qwen3.8-27b` — and returns HTTP 429 when back-to-back long answers exceed that window. The Render container also has a small, wiped-on-stop filesystem, so only environment variables, the code from GitHub and an external database survive restarts.

## `backend/`

`colab_server.py` is one file. On Colab it is written to be a single cell: it installs what is missing, loads the models, starts FastAPI on port `8000` and opens the quick tunnel. On Render (or any host) it runs as a stateless FastAPI relay: when `GROQ_API_KEY` or `TESSERACT_API_KEY` is set it skips the model weights and talks to the cloud API instead, so no local GPU or model download is needed.

The relay keeps a short prompt budget: the conversation history is trimmed to about `7000` characters before it reaches the model, and each message is capped near `4000` characters. Behind the scenes the server also exposes a search cache (`/search` results are held for 600 seconds so two identical questions in a row do not hit DuckDuckGo twice) and a relevance gate that drops search results that share nothing with the question before it falls back to the unfiltered best result. CORS is wide open by default — `CORSMiddleware` with `allow_origins=["*"]`, `allow_credentials=False`, `allow_methods=["*"]`, `allow_headers=["*"]` — because the static frontend lives on Vercel and the backend lives on Render.

| Variable | Default | Effect |
| --- | --- | --- |
| `GROQ_API_KEY` / `TESSERACT_API_KEY` | *(empty)* | When set, the server runs in **cloud API mode**: it does not load model weights and sends every turn to an OpenAI-compatible endpoint (`TESSERACT_API_BASE_URL`, default `https://api.groq.com/openai/v1`). `GROQ_API_KEY` is the one Render uses. The web app never sends this key — it identifies itself with an account bearer token instead — so leave these empty unless you call the API yourself, as `backend/clients/` does. |
| `TESSERACT_API_BASE_URL` | `https://api.groq.com/openai/v1` | The OpenAI-compatible endpoint the relay calls in cloud API mode. |
| `TESSERACT_API_TEXT_MODEL` | `openai/gpt-oss-120b` | Text model used for turns without an image in cloud API mode. |
| `TESSERACT_API_VISION_MODEL` | `qwen/qwen3.8-27b` | Vision model used for turns with an image in cloud API mode. |
| `TESSERACT_TEXT_MODEL` | `Qwen/Qwen2.5-3B-Instruct` | Text model for turns without an image in **local/Colab mode**. Set to `""` to answer everything with the vision model. Ignored when `GROQ_API_KEY` is set. |
| `TESSERACT_EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embeds document chunks and questions so attached files are searched by meaning. Set to `""` to rank them by keywords only. |
| `TESSERACT_DATABASE_URL` | *(empty)* | Postgres connection string (`DATABASE_URL` also works). When set, chat threads are also stored in that database, so they survive a cleared browser and follow you to another device. |
| `TESSERACT_TOKEN` | *(empty)* | When set, requires `X-TESSERACT-Token` on `/chat`, `/search` and `/stop`. Leave empty for the web app. |
| `TESSERACT_FAKE_MODEL` | *(off)* | `1` skips the GPU and returns canned text, for UI work. |
| `TESSERACT_SKIP_LOAD` | *(off)* | `1` starts the API without loading weights; used by the unit tests. |
| `TESSERACT_NO_TUNNEL` | *(off)* | `1` skips the quick tunnel when you already expose the port yourself. |
| `TESSERACT_SYSTEM_PROMPT` | *(built-in)* | Override the built-in TESSERACT creator prompt. The built-in prompt identifies the assistant as TESSERACT created by DIWA and asks for tight prose; set this variable to replace it. |
| `PORT` | `8000` | Server port. |

| Route | Purpose |
| --- | --- |
| `GET /health` | Status, mode (`api` / `local` / `fake`), model ids (vision + text), CUDA availability, search providers, embeddings, database and account readiness, whether a token is required, and whether the server is streaming. |
| `POST /chat` | Answer. JSON in (`messages`, optional `image_base64`, `image_name`, `max_new_tokens`, `stream`, `search`, `model`, `app_name`) and either a single JSON object or an SSE stream out. The server assembles the prompt from the built-in (or overridden) system prompt, the conversation history, any web-search snippets and any image data. |
| `GET /search?q=` | The web search the app would run, with ranked results. |
| `POST /embed` | Unit vectors for up to 64 texts. The app uses it to index attached documents, and to embed each question. |
| `POST /stop` | Cancels the answer currently generating. |
| `POST /auth/signup` | Create an account from a user ID and password, and sign it in. Needs `TESSERACT_DATABASE_URL`. |
| `POST /auth/login` | Sign in; the reply carries a bearer token the app sends with every later call. |
| `GET /auth/me` | Which account a bearer token belongs to. |
| `POST /auth/logout` | Revoke the bearer token that was sent. |
| `GET /history` | Every stored chat thread, newest first. Signed in, only that account's. Needs `TESSERACT_DATABASE_URL`, otherwise `503`. |
| `PUT /history` | Replaces the stored threads with the posted list — the app saves its whole state in one write. |
| `GET /services` | What optional services are configured (Postgres, accounts, object storage, Neon Functions, AI Gateway, Neon Auth, Realtime) as URLs and booleans only. |
| `POST /storage/upload`, `GET /storage/files`, `GET /storage/file` | Object storage (S3 API) for file uploads and reads, when `AWS_ENDPOINT_URL_S3` etc. are set. |
| `POST /functions/{slug}` | Call a Neon Function when `NEON_BRANCH_ID` and `NEON_FUNCTION_HOST_SUFFIX` are set. |
| `POST /ai/generate` | Send a prompt through the Neon AI Gateway when `NEON_AI_GATEWAY_BASE_URL` and `NEON_AI_GATEWAY_TOKEN` are set. Needs a plan that includes AI Gateway. |

`backend/clients/` holds a dependency-free client for the same API and a terminal chat built on it — see [Clients](#clients).

## `frontend/`

No build step, no framework, no bundler: the folder is served as-is, and every reference inside it is a `./`-relative path.

| Path | What it is |
| --- | --- |
| `index.html` / `styles.css` / `app.js` | The chat app. `app.js` is the whole client: rendering, streaming, attachments, themes, dictation. |
| `retrieval.js` | Chunking, keyword scoring, embeddings and the ranking that decides which passages reach the model. Pure functions, tested directly. |
| `cloud.js` | Optional Firebase accounts and chat sync. |
| `help.html` / `help.css` | The in-app guide, linked from the sidebar. |
| `terms.html` / `privacy.html` / `legal.css` | The legal pages, also linked from the sidebar. |
| `fonts/` | Self-hosted Figtree, Instrument Serif and JetBrains Mono — no font CDN. |
| `vendor/` | pdf.js and mammoth, used **in the browser** to read PDF and DOCX attachments. Committed, so the site serves them itself; the CDN is only a fallback for a checkout missing the folder. |
| `logo.png` | The brand mark, used as the icon, the sidebar brand and a CSS mask. |

What stays on the machine: chats (localStorage plus IndexedDB for attachments and their vectors), the tunnel or backend URL, the account token, the theme and the accent colour. Chat text and image attachments reach the backend; document chunks are sent once, to be embedded. With `TESSERACT_DATABASE_URL` set and the backend Online, the same threads are also written to your own Postgres database — see [Chat history in Postgres](#chat-history-in-postgres-optional).

| Key | Holds |
| --- | --- |
| `tesseract_ui_v3_tunnel` / `tesseract_ui_v3_sessions` | Tunnel URL, guest chat list. |
| `tesseract_ui_v3_account` / `tesseract_ui_v3_sessions:<account id>` | The signed-in account and its session token, and that account's own chat list. |
| `tesseract_theme` / `tesseract_accent` | Dark or light, and one of six accents: ice, violet, ember, mint, rose, sand. |
| `tesseract_firebase_config_v1` / `tesseract_cloud_migrated_v1` | Pasted Firebase config, and whether this browser has already uploaded its chats. |
| IndexedDB `tesseract_docs` | Attachment copies, so a photo or document survives a reload. |

## Cloud sync (optional)

Chats stay in the browser unless you connect a Firebase project. The Spark plan needs no payment method and its free Firestore quota is far more than one person's history.

1. Create a project in the [Firebase console](https://console.firebase.google.com/) on the **Spark** plan.
2. Add a **Web app** (`</>`) and copy the `firebaseConfig` object.
3. **Build → Authentication → Sign-in method → Email/Password → Enable.**
4. **Build → Firestore Database → Create database**, Native mode.
5. **Firestore → Rules**: paste [`firestore.rules`](./firestore.rules) and press **Publish**. The default rules deny every read and write, which the app reports as "Firestore is blocking this account".
6. Reload the page, press **Sign in** in the sidebar, choose **Cloud sync with Firebase instead**, paste the config and press **Connect Firebase**. No source edit is needed.
7. Create an account in the same dialog. The first sign-in on a browser uploads the chats that only exist there, then keeps both sides in step.
8. **Second device:** press **Save firebase-config.js** and put the downloaded file in `frontend/`, next to `index.html`. Every device that loads the page then finds the project by itself.

## Chat history in Postgres (optional)

Firebase needs an account and a Google project. If you would rather keep the threads in a database you own, give the backend a Postgres connection string. The same table holds both the guest history and each signed-in account's history.

1. Create a free database at [Neon](https://neon.tech) (Supabase, Aiven or any Postgres works the same way) and copy its connection string: `postgresql://user:password@host/dbname?sslmode=require`.
2. **On Colab**, set it before the cell runs the server:

   ```python
   import os
   os.environ["TESSERACT_DATABASE_URL"] = "postgresql://…"
   ```

   Then paste the whole of `colab_server.py` into the next cell as usual. It installs `psycopg[binary]` because a database is configured.

   **On Render**, set `TESSERACT_DATABASE_URL` (or `DATABASE_URL`) as an environment variable on the service.
3. Reload the app. `GET /health` reports `"database": true`; if it says `false`, the variable was not set in the kernel that started the server, or Postgres refused the connection.
4. The app pulls `/history` once per page load, merges it with the browser copy (the newest version of each thread wins) and writes back a second after each change. Deleting a chat deletes it from the database, because a save replaces the whole list.

Guest threads belong to the database, not to a person: anyone who can reach the tunnel reads the same guest history, so keep `TESSERACT_TOKEN` set when the tunnel is public. Signed-in accounts use their own rows instead — see [Accounts](#accounts-user-id-and-password).

## Accounts (user ID and password)

Signing in is optional. **Sign in** in the sidebar opens the **Your account** dialog: pick a user ID (3-32 letters, numbers, `.`, `-` or `_`) and a password of 8+ characters, then **Sign in** or **Create an account**. Every thread saved from then on belongs to that account, and each account keeps its own history. The dialog's **Cloud sync with Firebase instead** link switches to the Google-backed route described below. Accounts live on your own backend, so they need `TESSERACT_DATABASE_URL`; without one the dialog answers that account storage isn't set up yet and chats stay in this browser. Without an account the app keeps chats in this browser and, when a database is set, in the shared guest list. **Log out** returns to guest mode.

- Passwords are hashed with PBKDF2-HMAC-SHA256 and a per-account salt (`240000` rounds); the plain password is never written, logged or returned.
- Signing in returns a random bearer token. Only its SHA-256 hash is stored, it expires after 30 days, and **Log out** revokes it.
- Eight wrong passwords within five minutes for the same user ID answer HTTP 429 until the window passes.
- The app sends `Authorization: Bearer <token>` with its backend calls. A token that is present but invalid is a `401`, never a fallback to the shared guest history.
- Chat lists are kept per account in the browser too, so two accounts on one device never see each other's threads. Guest chats stay guest chats; they are not copied into an account.

The tables are `accounts (id, username, username_lower, password_hash, created_at)`, `account_tokens (token_hash, account_id, created_at, expires_at)` and `account_sessions (account_id, id, title, updated_at, payload)` with `PRIMARY KEY (account_id, id)`. They are created on first use, like `chat_sessions`.

## Other Neon services (optional)

`.env.local`, git-ignored, is read at startup when it exists, so the Colab cell and a local run share the same credentials. `GET /services` reports what is configured, as URLs and booleans only — every token stays server-side and never reaches the browser.

| Route | Service | Reads |
| --- | --- | --- |
| `GET` / `PUT /history` | Postgres | `DATABASE_URL` |
| `POST /auth/signup`, `/auth/login`, `/auth/logout`, `GET /auth/me` | Postgres | `DATABASE_URL` |
| `POST /storage/upload`, `GET /storage/files`, `GET /storage/file?key=` | Object storage (S3 API) | `AWS_ENDPOINT_URL_S3`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, optional `TESSERACT_BUCKET` (default `uploads`) |
| `POST /functions/{slug}` | Neon Functions | `NEON_BRANCH_ID`, `NEON_FUNCTION_HOST_SUFFIX` |
| `POST /ai/generate` | AI Gateway | `NEON_AI_GATEWAY_BASE_URL`, `NEON_AI_GATEWAY_TOKEN`; calls `/v1/chat/completions` and picks a model from `/v1/models` when none is given. Needs a plan that includes AI Gateway — the Free plan answers `403 paid_plan_required` |
| — | Neon Auth | `NEON_AUTH_BASE_URL`, `NEON_AUTH_JWKS_URL`, surfaced by `/services`; there is no sign-in UI yet |
| — | Realtime | `NEON_REALTIME_URL`, `NEON_REALTIME_SECRET`; sealing a query needs the Node SDK, and this app has no Node server |

Each route is switched on by the environment variables in that table — set them in Colab or in `.env.local`; nothing in the repository configures them.

The table is `chat_sessions (id, title, updated_at, payload jsonb)`. `payload` is the thread exactly as the browser stores it, so the schema does not change when the UI does. Guest threads belong to the database, not to a person: anyone who can reach the tunnel reads the same guest history, so keep `TESSERACT_TOKEN` set when the tunnel is public. Signed-in accounts use their own `account_sessions` rows instead — see [Accounts](#accounts-user-id-and-password).

The config is resolved in this order: pasted in this browser, `firebase-config.js`, then the `FIREBASE_CONFIG` constant in `app.js`.

| Path | Contents |
| --- | --- |
| `users/{uid}` | `uid`, email, verification flag, first seen, last seen. |
| `users/{uid}/threads/{threadId}` | One chat per document: title, timestamps, messages. |

Passwords are never written to the database — Firebase Authentication hashes them, and the rules refuse any account document containing a password field. If the page is served from anywhere other than `localhost`, add that domain under **Authentication → Settings → Authorized domains** or sign-in is rejected.

## Behaviour

- **Web search is automatic.** Questions that look factual or time-sensitive get a search before the answer; sources appear as chips under the reply. No command to type.
- **Answers stream** as prose paragraphs, with lists only where the model actually used them. **Stop** halts generation on the server, not just in the UI.
- **Code arrives as code.** Fenced blocks render as copyable, syntax-highlighted snippets.
- **Attachments stay** on the composer, so follow-ups keep the photo or document in context until you remove it with ×.
- **Photos are downscaled** to 1024px in the browser before upload; PDF, DOCX and text files are read in the browser and only relevant excerpts are sent.
- **Attached documents are searched by meaning.** Each file is embedded once on your backend, the question is embedded the same way, and the passages that match are the ones put in the prompt — so a question that shares no words with the text still finds it. With no embedding model available, ranking falls back to shared words.
- **Typing `@`** offers Photo and Documents, `/` offers quick commands such as `/summarize`.
- **Dictation** uses the browser's speech recognition. Chrome and Edge support it; Firefox does not.
- **Appearance**: dark or light plus six accents, all remembered locally.
- **Legal pages** are real pages, not modals, and they follow the theme you picked.

## Deploying the frontend

`frontend/` is plain static files, so it can be hosted as-is. The repository ships a [`vercel.json`](./vercel.json) that points Vercel at it:

```json
{ "outputDirectory": "frontend" }
```

On Vercel, also set **Project → Settings → Build & Development Settings → Root Directory** to the repository root, and confirm **Output Directory** shows `frontend`; a stale value there overrides the file. Netlify and GitHub Pages need the same idea: publish directory `frontend`, no build command.

## Project layout

```
TESSERACT/
├─ frontend/                            served to the browser
│  ├─ index.html  app.js  styles.css    the chat app
│  ├─ retrieval.js                      chunking, embeddings, ranking
│  ├─ cloud.js                          optional Firebase sync
│  ├─ help.html  help.css               guide page
│  ├─ terms.html  privacy.html  legal.css
│  ├─ fonts/  vendor/  logo.png
│  └─ firebase-config.js                created on demand (see Cloud sync)
├─ backend/                             not served
│  ├─ colab_server.py                   the Colab cell: models, API, tunnel
│  └─ clients/
│     ├─ tesseract_client.py            tiny stdlib client for the API
│     └─ cli_chat.py                    terminal chat using that client
├─ tests/
│  ├─ test_server_units.py              backend helpers
│  ├─ test_cloud_units.mjs              cloud-sync helpers
│  └─ test_retrieval_units.mjs          document retrieval helpers
├─ firestore.rules                      paste into the Firebase console
├─ vercel.json                          serves frontend/ on Vercel
└─ README.md
```

## Clients

`backend/clients/tesseract_client.py` is a dependency-free wrapper around `/health` and `/chat`:

```python
from tesseract_client import TesseractClient

client = TesseractClient(base_url="https://….trycloudflare.com")
print(client.health())
print(client.chat([{"role": "user", "content": "hi"}])["reply"])
```

`backend/clients/cli_chat.py` is the same client as a terminal chat. Point it at a tunnel with the `TESSERACT_URL` environment variable:

```bash
TESSERACT_URL=https://….trycloudflare.com python backend/clients/cli_chat.py
```

## Tests

```bash
python -m unittest discover -s tests -p "test_*.py" -v   # backend
bun tests/test_cloud_units.mjs                            # cloud sync helpers
bun tests/test_retrieval_units.mjs                        # document retrieval
```

Neither suite needs a GPU, a model, a browser or a Firebase project. The Python tests import the server with `TESSERACT_SKIP_LOAD` and `TESSERACT_FAKE_MODEL` set, so `fastapi`, `uvicorn` and `pydantic` must be installed; they cover search parsing, the relevance gate, the search heuristic, prompt budgeting, image placement, the vision prompt wiring and the grounding block. The JavaScript tests cover Firebase config parsing, auth error messages, the first-sign-in upload rules, the account document, and document retrieval (chunking, keyword scoring and vector ranking).

## Troubleshooting

| Symptom | Cause |
| --- | --- |
| Status dot stays red | The tunnel URL is stale (Colab restarted) or the cell is still downloading weights. Check `GET /health` in a browser tab. |
| `401` on every request | `TESSERACT_TOKEN` is set in Colab, so the API wants `X-TESSERACT-Token`. The browser app does not send it: leave the variable empty for the web app, or send the header yourself when calling the API directly. |
| Answers take minutes | The runtime is on CPU, not GPU. Check `"cuda": true` in `/health`. |
| "Firestore is blocking this account" | The rules in step 5 were not published. |
| `/history` returns `503` | Neither `DATABASE_URL` nor `TESSERACT_DATABASE_URL` is set, or Postgres refused the connection (`sslmode=require` is usually needed). |
| `/ai/generate` returns `403 paid_plan_required` | The Neon plan does not include AI Gateway. |
| Sign-in rejected on a hosted copy | The domain is missing from **Authentication → Authorized domains**. |
| Photos ignored | The model answered a text-only turn; send the photo with the question in the same message. |

## History

- Added a cloud-API backend mode: with `GROQ_API_KEY` set, `colab_server.py` skips the model weights and runs as a stateless FastAPI relay to Groq, with `qwen/qwen3.8-27b` for text and vision.
- Defaulted to the hosted backend and removed the sidebar's access-token field; the app now identifies itself with an account bearer token.
- Replaced `moondream2` with SmolVLM2-2.2B-Instruct and added a separate text model for non-image turns.
- Added streaming answers, automatic source chips, an optional access token and prompt budgeting.
- Moved to a softer neutral design with a floating sidebar, suggestion cards and self-hosted fonts; added six accents and live dictation.
- Added Firebase accounts and cloud chats, a help page and the legal pages.
- Added embedding-based retrieval for attachments: each document is indexed once on the backend, and ranking mixes the question's similarity to each passage with the keyword score.
- Split the repository into `frontend/` and `backend/`.
- Documented the Render path in README and the help guide: stateless FastAPI relay, Groq (`qwen/qwen3.8-27b` for text and vision), cold start / 15-minute idle pause / 50–60s wake, 750 free instance-hours, Groq per-minute token limits and HTTP 429, ephemeral container filesystem, automatic rebuild on push to the repo's main branch (on https://github.com), CORS and the account bearer token that the web app sends.
