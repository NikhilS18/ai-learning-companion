# AI Learning Companion — Binary Search (Socratic Tutor)

## 1. Application Purpose
**AI Learning Companion** is a full-stack interactive tutoring web application that teaches **Binary Search** strictly through the **Socratic method**. Instead of giving away direct answers, it guides learners step by step across a fixed practice trace (`[3, 8, 12, 17, 23, 31, 38, 42, 56]`, target `31`) using progressive hints, a single optional neutral clarification, a live visual search-range diagram, and an end-of-run Understanding Summary.

## 2. Technology Stack
- **Frontend:** Plain HTML5, CSS3 (glassmorphism, CSS Grid, keyframe animations), and Vanilla JavaScript (`static/index.html`, `static/style.css`, `static/app.js`)
- **Backend:** Python 3 + Flask (`app.py`, `tutor_engine.py`, `gemini_client.py`)
- **AI Provider:** Google Gemini API (free-tier REST endpoint, `gemini-3.5-flash-lite` default via `GEMINI_API_KEY` environment variable)
- **Testing:** Pytest (`test_tutor_engine.py`)

## 3. Setup Instructions (Step by Step)
1. **Navigate to the project directory:**
   ```bash
   cd /Users/nikhil/.gemini/antigravity/scratch/ai-learning-companion
   ```
2. **Create and activate a virtual environment (if not already present):**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and set your Google Gemini API key:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key
   GEMINI_MODEL=gemini-3.5-flash-lite
   PORT=5000
   ```
   *(The API key stays strictly server-side and is never exposed in frontend files.)*
4. **Run the application:**
   ```bash
   .venv/bin/python app.py
   ```
5. **Open in browser:** Visit `http://127.0.0.1:5000`.
6. **Run automated tests:**
   ```bash
   .venv/bin/pytest -v
   ```

## 4. AI Integration Explanation
- **Model Used:** `gemini-3.5-flash-lite` (configurable via `GEMINI_MODEL`), chosen because it is available on Google Gemini's free tier, responds quickly for interactive multi-turn chat, and reliably supports structured JSON output (`responseMimeType: "application/json"` with `responseSchema`).
- **Server-Side Security & Fallback:** All Gemini calls happen exclusively inside `gemini_client.py` using the `x-goog-api-key` header. If the API fails, times out, lacks credentials, or exceeds quota (HTTP `429`), the backend returns a clearly labelled `"Fallback"` response (`"Fallback: AI temporarily unavailable, try again."`) without consuming the learner's turn or replacing the AI experience.

## 5. Prompt Structure & Architecture
- **Exact Concept Card Grounding:** `tutor_engine.py` embeds the exact 8-bullet Binary Search Concept Card verbatim into the system instruction so the tutor stays strictly within scope.
- **Turn-Aware System Prompt:** Before calling Gemini, `_build_system_instruction()` injects the learner's upcoming turn (`1`, `2`, or `3`), `hint_count`, `clarification_used`, grading criteria, and misconception-targeting rules (acknowledging partial correctness and targeting the exact missing step).
- **Structured JSON Contract:** Gemini returns `{message, is_correct, action_type, understanding_label, next_step}`, which Python parses and validates.
- **Code-Enforced Guardrails:** Application state (`TutorSession`)—not the LLM prompt alone—enforces turn limits, hint caps, clarification eligibility, prompt-injection immunity, answer-leak prevention (`_guard_no_answer_leak`), and summary labels.

## 6. Interaction Flow Explanation
- **Turn 1:**
  - Complete correct trace (`mid` sequence `4, 6, 5`, `low`/`high` updates, index `5`, `3` inspections) → immediate **Summary** (`"Demonstrated Understanding"`).
  - Essential info missing → **1 neutral Clarifying Question** (no hint counted).
  - Incorrect or partial attempt → **Hint 1** (targets misconception or guides first `mid` calculation).
- **Turn 2:**
  - Correct trace → **Summary** (`"Demonstrated Understanding"` if `0` hints used, `"Developing"` if `>= 1` hint used).
  - Incorrect/partial → **Hint 1** (if Turn 1 used clarification/redirect) or **Hint 2** (guides narrowing the range after the second comparison).
- **Turn 3 (Final Turn):**
  - Correct trace → **Summary**.
  - Incorrect/partial/off-topic → **Reference Solution Reveal** + **Summary** (`"Getting Started"`) + animated 3-iteration visual diagram.
- **Special Rules:**
  - Maximum 3 turns, 2 hints, 1 clarifying question.
  - Empty/off-topic/prompt-injection inputs consume 1 turn and redirect without counting as a hint or revealing the solution.
  - Clicking **Show Solution** or asking `"Show me the answer"` reveals the solution immediately, ends the run, and counts as the current turn.
  - **Start New Run** resets all counters, flags, diagram state, and conversation history.

## 7. Known Limitations
- **In-Memory Sessions:** `TutorSession` objects are stored in server memory (`sessions` dictionary in `app.py`); restarting the Flask server clears active sessions.
- **Single Fixed Practice Problem:** Currently focused on the canonical 9-element array (`[3, 8, 12, 17, 23, 31, 38, 42, 56]`, target `31`) rather than user-uploaded custom arrays.
- **Free-Tier Rate Limits:** Heavy rapid requests may hit Gemini free-tier rate/quota limits, triggering the clearly labelled fallback banner until quota resets.
