# AI Learning Companion — Socratic Binary Search Tutor

## Overview
A Flask + Google Gemini learning companion that guides a learner through one fixed Binary Search trace using a Socratic tutoring flow. The learner has at most **3 turns**, **2 hints**, and **1 clarification**. The learner can request **Show Solution** or start a fresh run with **Start New Run**.

The fixed practice array is `[3, 8, 12, 17, 23, 31, 38, 42, 56]`; the target is `31`.

## Features
- Turn-aware Socratic feedback and progressive hints.
- One optional neutral clarification.
- Explicit solution reveal and end-of-run understanding label.
- Live array and search-range visualization.
- Clearly labelled provider fallback.
- English Concept Card and English tutor guidance.
- Keyboard-friendly chat, screen-reader labels, reduced-motion support, and responsive layout.

## Technology
- Python 3, Flask
- Google Gemini REST API via `requests`
- HTML, CSS, vanilla JavaScript
- Pytest and Ruff
- Gunicorn for production WSGI serving

## Architecture

```text
Browser (static/index.html, style.css, app.js)
                 |
                 | JSON requests
                 v
             Flask app.py
       routes, sessions, validation
                 |
                 v
        tutor_engine.py
   state machine, limits, prompt,
   input checks, visual range rules
                 |
                 v
         gemini_client.py
   timeout, one retry, JSON parsing
                 |
                 v
             Gemini API

Tests: test_tutor_engine.py -> mocked Gemini client / Flask test client
```

## Main modules
- **`app.py`** — application factory, HTTP routes, in-memory sessions, request validation, and static cache headers.
- **`tutor_engine.py`** — authoritative tutoring state, turn/hint/clarification rules, prompt construction, input sanitation, response guardrails, and range visualization state.
- **`gemini_client.py`** — server-side Gemini REST requests, timeout/retry policy, and structured JSON parsing.
- **`static/`** — accessible browser interface and client-side interaction.
- **`test_tutor_engine.py`** — deterministic tests using a fake Gemini client and mocked HTTP calls.

## Prompt structure and response contract
The system instruction is assembled from:
1. The English Binary Search Concept Card.
2. The fixed practice array and target.
3. The current turn, hint count, and clarification status.
4. Grading criteria, misconception targeting, and allowed outcomes.
5. A requirement to return JSON using the existing response fields.

The expected JSON fields remain:
`message`, `is_correct`, `action_type`, `understanding_label`, and `next_step`.

## Application-enforced limits
The application state machine enforces these limits; the model prompt is not the only guard:
- `MAX_TURNS = 3`
- `MAX_HINTS = 2`
- `MAX_CLARIFICATIONS = 1`
- Learner messages are limited to 2,000 characters.
- Prompt-injection patterns are intercepted before the message is sent to Gemini.
- Hint/clarification responses are checked for answer leakage.
- A provider failure returns a labelled fallback without consuming a turn.

## Setup and local run

Use Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a local `.env` file using your own private Gemini configuration. Do not paste credentials into source files, frontend assets, issues, or commits. The server reads the key from its environment; it is never needed by the browser.

Run locally:

```bash
python app.py
```

Open `http://127.0.0.1:5000`.

## How to run tests

The tests use fakes/mocks and do not need a real Gemini API key.

```bash
python -m pytest -q
ruff check .
```

## Production start command

```bash
gunicorn app:app
```

Set the hosting provider's port/bind configuration as required by that platform.

## Security notes
- Keep the Gemini API key server-side in environment configuration.
- Never commit `.env`, credentials, or API keys.
- Browser code must not call Gemini directly.
- Learner input is length-limited and control characters are removed.
- Tutor output is inserted as text in the browser, not interpreted as HTML.
- Automated tests mock Gemini network calls.

## Known limitations
- Sessions are stored in process memory and are lost when the server restarts; multiple production workers do not share session state.
- The application supports one fixed Binary Search exercise, not arbitrary learner-provided arrays.
- Gemini free-tier quotas and network availability can trigger the fallback response.
- A source-level test run and a fresh external AI evaluation are still required after deployment; evaluation scores cannot be guaranteed by code changes alone.
