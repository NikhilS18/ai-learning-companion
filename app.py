"""Flask backend for the Socratic Binary Search AI Learning Companion."""

from __future__ import annotations

import os
from pathlib import Path
from threading import Lock
from typing import Any

from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory

from gemini_client import GeminiClient
from tutor_engine import (
    CONCEPT_CARD,
    PRACTICE_PROBLEM,
    RunAlreadyEndedError,
    TutorSession,
    handle_show_solution,
    MAX_MESSAGE_LENGTH,
    process_learner_message,
    sanitize_user_message,
)

load_dotenv(Path(__file__).resolve().with_name(".env"))


def create_app(ai_client: GeminiClient | None = None) -> Flask:
    """Application factory for the Flask backend."""
    app = Flask(__name__, static_folder="static", static_url_path="/static")
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 3600
    client = ai_client or GeminiClient()
    sessions: dict[str, TutorSession] = {}
    sessions_lock = Lock()

    def _get_or_create_session(session_id: str | None) -> TutorSession:
        """Return an existing session or create and register a new one."""
        with sessions_lock:
            if session_id and session_id in sessions:
                return sessions[session_id]
            new_session = TutorSession()
            sessions[new_session.session_id] = new_session
            return new_session

    def _public_problem_payload() -> dict[str, Any]:
        """Return the immutable practice-problem fields exposed to the browser."""
        return {
            "array": PRACTICE_PROBLEM["array"],
            "target": PRACTICE_PROBLEM["target"],
        }

    @app.after_request
    def set_static_cache_headers(response: Any) -> Any:
        """Cache version-stable static assets for one hour."""
        if request.path.startswith("/static/"):
            response.headers["Cache-Control"] = "public, max-age=3600"
        return response

    @app.get("/")
    def index() -> Any:
        return send_from_directory(app.static_folder, "index.html")

    @app.get("/api/health")
    def health() -> Any:
        return jsonify({"status": "ok"})

    @app.post("/api/session")
    def create_session() -> Any:
        session = _get_or_create_session(None)
        return jsonify(
            {
                "concept_card": CONCEPT_CARD,
                "practice_problem": _public_problem_payload(),
                "state": session.to_public_state(),
            }
        )

    @app.post("/api/chat")
    def chat() -> Any:
        payload = request.get_json(silent=True) or {}
        session_id = payload.get("session_id")
        if not session_id:
            return jsonify({"error": "session_id is required."}), 400

        with sessions_lock:
            session = sessions.get(session_id)
        if session is None:
            return jsonify({"error": "Invalid or expired session_id."}), 404

        try:
            user_message = sanitize_user_message(payload.get("message", ""))
        except ValueError as exc:
            return jsonify({"error": str(exc), "max_length": MAX_MESSAGE_LENGTH}), 400

        try:
            with sessions_lock:
                result = process_learner_message(session, user_message, client)
        except RunAlreadyEndedError as exc:
            return jsonify({"error": str(exc), "state": session.to_public_state()}), 400

        return jsonify(result)

    @app.post("/api/show-solution")
    def show_solution() -> Any:
        payload = request.get_json(silent=True) or {}
        session_id = payload.get("session_id")
        if not session_id:
            return jsonify({"error": "session_id is required."}), 400

        with sessions_lock:
            session = sessions.get(session_id)
        if session is None:
            return jsonify({"error": "Invalid or expired session_id."}), 404

        try:
            with sessions_lock:
                result = handle_show_solution(session, client)
        except RunAlreadyEndedError as exc:
            return jsonify({"error": str(exc), "state": session.to_public_state()}), 400

        return jsonify(result)

    @app.post("/api/reset")
    def reset_run() -> Any:
        payload = request.get_json(silent=True) or {}
        old_session_id = payload.get("session_id")
        with sessions_lock:
            if old_session_id and old_session_id in sessions:
                del sessions[old_session_id]
            new_session = TutorSession()
            sessions[new_session.session_id] = new_session

        return jsonify(
            {
                "concept_card": CONCEPT_CARD,
                "practice_problem": _public_problem_payload(),
                "state": new_session.to_public_state(),
            }
        )

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
