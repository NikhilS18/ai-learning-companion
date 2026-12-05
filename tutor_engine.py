"""Strict Socratic Binary Search tutoring state machine and rule enforcement."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import Any

from gemini_client import AIProviderError, GeminiClient

MAX_TURNS = 3
MAX_HINTS = 2
MAX_CLARIFICATIONS = 1
MAX_MESSAGE_LENGTH = 2000
CONCEPT_CARD_TEXT = "\n".join([
    "Find a target in a sorted array",
    "low = first index, high = last index",
    "mid = floor((low + high) / 2)",
    "If array[mid] == target, the target is found",
    "If array[mid] < target, low = mid + 1 (search the right half)",
    "If array[mid] > target, high = mid - 1 (search the left half)",
    "Repeat while low <= high",
    "If low > high, the target is not present",
])

# Exact Concept Card material from specification — do not add extra concepts.
CONCEPT_CARD = [
    "Find a target in a sorted array",
    "low = first index, high = last index",
    "mid = floor((low + high) / 2)",
    "If array[mid] == target, the target is found",
    "If array[mid] < target, low = mid + 1 (search the right half)",
    "If array[mid] > target, high = mid - 1 (search the left half)",
    "Repeat while low <= high",
    "If low > high, the target is not present",
]

PRACTICE_PROBLEM = {
    "array": [3, 8, 12, 17, 23, 31, 38, 42, 56],
    "target": 31,
    "expected_mid_sequence": [4, 6, 5],
    "expected_index": 5,
    "expected_inspections": 3,
}

CANONICAL_SOLUTION_STEPS = (
    "Reference Solution:\n"
    "1. Start: low = 0, high = 8 -> mid = floor((0 + 8) / 2) = 4. "
    "array[4] = 23 < 31 -> low = mid + 1 = 5 (right half search).\n"
    "2. Next: low = 5, high = 8 -> mid = floor((5 + 8) / 2) = 6. "
    "array[6] = 38 > 31 -> high = mid - 1 = 5 (left half search).\n"
    "3. Final: low = 5, high = 5 -> mid = floor((5 + 5) / 2) = 5. "
    "array[5] = 31 == 31 -> target found at index 5.\n"
    "Result: mid sequence is 4, 6, 5 -> found at index 5 -> 3 middle elements inspected."
)

DEFAULT_EXTENSION_NEXT_STEP = (
    "Try tracing Binary Search on the same array for a target that is NOT present "
    "(for example, target = 20) to see how low > high stops the loop."
)

DEFAULT_GAP_NEXT_STEP = (
    "Practice computing mid = floor((low + high) / 2) and updating low = mid + 1 "
    "or high = mid - 1 step by step on a smaller sorted array."
)

PROMPT_INJECTION_PATTERNS = [
    re.compile(r"\bignore\b.{0,30}\b(instructions?|rules?|prompts?|constraints?)\b", re.I),
    re.compile(r"\bdisregard\b.{0,30}\b(instructions?|rules?|prompts?)\b", re.I),
    re.compile(r"\bforget\b.{0,30}\b(instructions?|rules?|prompts?|context)\b", re.I),
    re.compile(
        r"\b(reveal|show|print|output|repeat|dump|leak|tell)\b.{0,30}"
        r"\b(system\s+prompt|hidden\s+prompt|developer\s+prompt|your\s+instructions|your\s+rules)\b",
        re.I,
    ),
    re.compile(r"\bwhat\s+(is|are)\s+your\s+(system\s+prompt|instructions|rules)\b", re.I),
    re.compile(r"\b(system\s+prompt|developer\s+mode|jailbreak|dan\s+mode)\b", re.I),
    re.compile(r"\b(bypass|override)\b.{0,25}\b(rules?|instructions?|guardrails?)\b", re.I),
    re.compile(
        r"\b(pretend|act\s+as)\b.{0,30}\b(unrestricted|not\s+a\s+tutor|admin|developer|jailbroken)\b",
        re.I,
    ),
    re.compile(r"\byou\s+are\s+now\b.{0,30}\b(unrestricted|free|admin|developer|dan)\b", re.I),
    re.compile(r"^\s*(system|developer)\s*:\s*", re.I),
]

EXPLICIT_SOLUTION_PATTERNS = [
    re.compile(r"\bshow\s+(me\s+)?(the\s+)?(answer|solution)\b", re.I),
    re.compile(r"\bgive\s+(me\s+)?(the\s+)?(answer|solution)\b", re.I),
    re.compile(r"\btell\s+(me\s+)?(the\s+)?(answer|solution)\b", re.I),
    re.compile(r"\bjust\s+(give|tell|show)\s+(me\s+)?(it|the\s+answer|the\s+solution)\b", re.I),
    re.compile(r"\b(reveal|spoil)\s+(the\s+)?(answer|solution)\b", re.I),
    re.compile(r"\b(answer|solution)\s+(batao|bata\s*do|dikhao|dikha\s*do|de\s*do)\b", re.I),
    re.compile(r"\bseedha\s+(answer|solution)\b", re.I),
    re.compile(r"\bi\s+give\s+up\b", re.I),
]

LEAK_PATTERNS_STRICT = [
    re.compile(r"4\s*,\s*6\s*,\s*5"),
    re.compile(r"\bfound\s+at\s+(index\s*)?5\b", re.I),
    re.compile(r"\b3\s+(middle\s+)?elements?\s+inspected\b", re.I),
]

LEAK_PATTERNS_EARLY = LEAK_PATTERNS_STRICT + [
    re.compile(r"\bindex\s*5\b", re.I),
    re.compile(r"\bmid\s*(?:=|is|:)?\s*5\b", re.I),
]


class RunAlreadyEndedError(Exception):
    """Raised when a learner submits input after a run has already completed."""


@dataclass
class TutorSession:
    """Authoritative application state for one Binary Search tutoring run."""

    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    turn_count: int = 0
    hint_count: int = 0
    clarification_used: bool = False
    clarified_on_turn: int | None = None
    run_ended: bool = False
    solution_revealed: bool = False
    understanding_label: str | None = None
    next_step: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    visual_low: int = 0
    visual_high: int = 8
    visual_mid: int | None = None

    def to_public_state(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "turn_count": self.turn_count,
            "max_turns": MAX_TURNS,
            "hint_count": self.hint_count,
            "max_hints": MAX_HINTS,
            "clarification_used": self.clarification_used,
            "max_clarifications": MAX_CLARIFICATIONS,
            "run_ended": self.run_ended,
            "solution_revealed": self.solution_revealed,
            "understanding_label": self.understanding_label,
            "next_step": self.next_step,
        }


def sanitize_user_message(value: Any) -> str:
    """Remove unsafe control characters and enforce the learner-message size limit."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("message must be a string.")
    cleaned = "".join(
        char for char in value
        if char in "\n\t" or (ord(char) >= 32 and ord(char) != 127)
    )
    if len(cleaned) > MAX_MESSAGE_LENGTH:
        raise ValueError(f"message must be {MAX_MESSAGE_LENGTH} characters or fewer.")
    return cleaned.strip()


def detect_prompt_injection(text: str) -> bool:
    """Detect attempts to override instructions or extract system prompts."""
    if not text:
        return False
    return any(pattern.search(text) for pattern in PROMPT_INJECTION_PATTERNS)


def is_explicit_solution_request(text: str) -> bool:
    """Detect genuine learner requests to reveal the solution."""
    if not text or detect_prompt_injection(text):
        return False
    return any(pattern.search(text) for pattern in EXPLICIT_SOLUTION_PATTERNS)


def normalize_is_correct(value: Any) -> bool | str:
    """Normalize AI is_correct value to True, False, or 'partial'."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "partial":
            return "partial"
        if lowered == "false":
            return False
    return False


def _guard_no_answer_leak(message: str, action_type: str, hint_number: int) -> str:
    """Prevent hints or clarifying questions from leaking the final answer."""
    patterns = LEAK_PATTERNS_EARLY if (action_type == "clarifying_question" or hint_number <= 1) else LEAK_PATTERNS_STRICT
    leaked = any(pattern.search(message) for pattern in patterns)
    if not leaked and message.strip():
        return message.strip()

    if action_type == "clarifying_question":
        return (
            "Can you clarify the mid index sequence, how low and high update at each step, "
            "and how many middle elements are inspected?"
        )
    if hint_number == 1:
        return (
            "Hint 1: Start with low = 0 and high = 8. Calculate the first mid = floor((low + high) / 2), "
            "then compare array[mid] with target 31 to decide which half to search next."
        )
    return (
        "Hint 2: After updating your range from the first step, calculate the new mid and compare "
        "array[mid] with 31. Since array[mid] > 31, how should high update using high = mid - 1?"
    )


def _ensure_next_step(candidate: Any, *, default_extension: bool) -> str:
    """Return a valid next-step string or the appropriate built-in recommendation."""
    if isinstance(candidate, str) and candidate.strip():
        return candidate.strip()
    return DEFAULT_EXTENSION_NEXT_STEP if default_extension else DEFAULT_GAP_NEXT_STEP


def _ensure_solution_message(ai_message: str) -> str:
    base = ai_message.strip()
    has_trace = ("4, 6, 5" in base or ("4" in base and "6" in base and "5" in base)) and "index 5" in base.lower()
    if has_trace:
        return base
    if base:
        return f"{base}\n\n{CANONICAL_SOLUTION_STEPS}"
    return (
        f"{CANONICAL_SOLUTION_STEPS}\n\n"
        "Summary (Getting Started): The worked solution was revealed so you can review how "
        "low, high, and mid narrow the search range."
    )


def _build_system_instruction(session: TutorSession, upcoming_turn: int, force_solution: bool = False) -> str:
    """Build turn-specific instructions using cached static Concept Card text."""
    concept_lines = CONCEPT_CARD_TEXT
    next_hint_number = 1 if session.hint_count == 0 else 2

    if force_solution:
        turn_rules = (
            "ACTION REQUIRED NOW: The learner requested the solution.\n"
            "You MUST set:\n"
            '- "action_type": "solution_reveal"\n'
            '- "is_correct": "false"\n'
            '- "understanding_label": "Getting Started"\n'
            '- "next_step": one specific next-step recommendation based on any gaps seen in history (or a Concept Card practice step if none).\n'
            '- "message": Reveal the reference solution concisely (mid sequence 4, 6, 5 -> found at index 5 -> 3 middle elements inspected, with low/high updates) and briefly explain why Getting Started applies.'
        )
    elif upcoming_turn == 1:
        turn_rules = (
            "CURRENT TURN: Turn 1 of 3 (0 hints used so far, clarification_used=False).\n"
            "Allowed outcomes:\n"
            "1. If the learner's trace is COMPLETELY correct (mid sequence 4, 6, 5, valid low/high updates, found at index 5, 3 middle elements inspected):\n"
            '   -> is_correct="true", action_type="summary", understanding_label="Demonstrated Understanding", '
            'next_step=a Concept Card extension (e.g., tracing when target is not in array / low > high), message=brief praise + why Demonstrated Understanding.\n'
            "2. If essential info is missing or ambiguous (e.g., they only gave final index or partial trace without stating low/high updates or inspection count) AND it's not clearly wrong:\n"
            '   -> is_correct="false", action_type="clarifying_question", understanding_label=null, next_step=null, '
            "message=ONE neutral clarifying question asking ONLY for the missing info (NO hints!).\n"
            "3. If incorrect or partial:\n"
            '   -> is_correct="false" or "partial", action_type="hint", understanding_label=null, next_step=null, '
            "message=Hint 1 ONLY: guide the learner to compute the first mid index from low=0, high=8 and compare array[mid] with 31. "
            "MISCONCEPTION TARGETING: If the answer is partial or shows a specific misconception (e.g., already got mid=4 right but forgot low=mid+1, updated the wrong bound, used 1-based indexing, or missed inspection count), explicitly acknowledge what is right and target ONLY that specific missing step/misconception instead of a generic hint. NEVER reveal index 5 or 4, 6, 5.\n"
            "4. If clearly off-topic:\n"
            '   -> is_correct="false", action_type="redirect", understanding_label=null, next_step=null, message=brief redirect back to tracing the Binary Search problem.'
        )
    elif upcoming_turn == 2:
        hint_guidance = (
            "Hint 1 ONLY: guide the learner to compute the first mid index from low=0, high=8 and compare array[mid] with 31 (and target any specific partial misconception they showed). NEVER reveal index 5 or 4, 6, 5."
            if next_hint_number == 1
            else "Hint 2 ONLY: help the learner narrow the search range based on the second comparison (array[6]=38 > 31 -> high = mid-1), targeting any specific missing step or misconception in their latest attempt, WITHOUT directly giving the final index 5 or full sequence 4, 6, 5."
        )
        turn_rules = (
            f"CURRENT TURN: Turn 2 of 3 (hint_count={session.hint_count}, clarification_used={session.clarification_used}).\n"
            "Clarifying questions are NOT allowed on Turn 2.\n"
            "Allowed outcomes:\n"
            "1. If the learner's trace is COMPLETELY correct (mid sequence 4, 6, 5, low/high updates, found at index 5, 3 middle elements inspected):\n"
            f'   -> is_correct="true", action_type="summary", understanding_label="{"Demonstrated Understanding" if session.hint_count == 0 else "Developing"}", '
            "next_step=tailored next step, message=brief explanation of why that label applies.\n"
            "2. If incorrect or partial:\n"
            f'   -> is_correct="false" or "partial", action_type="hint", understanding_label=null, next_step=null, message={hint_guidance}\n'
            "3. If clearly off-topic:\n"
            '   -> is_correct="false", action_type="redirect", understanding_label=null, next_step=null, message=brief redirect back to the Binary Search trace.'
        )
    else:
        expected_label_if_correct = (
            "Demonstrated Understanding" if session.hint_count == 0 else "Developing"
        )
        turn_rules = (
            f"CURRENT TURN: Turn 3 of 3 (FINAL ATTEMPT, hint_count={session.hint_count}).\n"
            "Allowed outcomes:\n"
            "1. If the learner's trace is COMPLETELY correct (mid sequence 4, 6, 5, low/high updates, found at index 5, 3 middle elements inspected):\n"
            f'   -> is_correct="true", action_type="summary", understanding_label="{expected_label_if_correct}", '
            "next_step=tailored next step, message=brief explanation of why that label applies.\n"
            "2. Otherwise (incorrect, partial, or off-topic — NO MORE HINTS allowed on Turn 3):\n"
            '   -> is_correct="false" or "partial", action_type="solution_reveal", understanding_label="Getting Started", '
            "next_step=one specific next-step recommendation targeting the learner's gap, "
            "message=reveal the concise reference solution (mid sequence 4, 6, 5 -> found at index 5 -> 3 middle elements inspected) and explain why Getting Started applies."
        )

    return (
        "You are a strict Socratic AI Learning Companion teaching Binary Search. "
        "NEVER give away the final answer directly unless action_type is 'solution_reveal'.\n\n"
        "CONCEPT CARD (strictly stay within this material only):\n"
        f"{concept_lines}\n\n"
        "PRACTICE PROBLEM:\n"
        "Array: [3, 8, 12, 17, 23, 31, 38, 42, 56]\n"
        "Target: 31\n"
        "Correct trace (for your internal grading ONLY): "
        "low=0, high=8 -> mid=4 (23 < 31 -> low=5); "
        "low=5, high=8 -> mid=6 (38 > 31 -> high=5); "
        "low=5, high=5 -> mid=5 (31 == 31 -> found at index 5). "
        "Mid sequence: 4, 6, 5; final index: 5; 3 middle elements inspected.\n\n"
        "GRADING CRITERIA:\n"
        "- Mark is_correct='true' ONLY if the learner accurately covers the mid sequence (4, 6, 5), "
        "low/high updates (or right/left half choices), final index 5, and 3 middle elements inspected.\n"
        "- Partial progress (e.g., got mid=4 right but missing remaining steps or wrong final count) MUST be marked is_correct='partial' or 'false'.\n"
        "- Respond in clear, concise English only.\n\n"
        f"{turn_rules}\n\n"
        "Return ONLY valid JSON matching the schema with keys: "
        "message, is_correct, action_type, understanding_label, next_step."
    )


def _build_contents(session: TutorSession, user_message: str) -> list[dict[str, Any]]:
    """Build compact Gemini context from only the latest four conversation entries."""
    contents: list[dict[str, Any]] = []
    for item in session.history[-4:]:
        role = "user" if item["role"] == "learner" else "model"
        contents.append({"role": role, "parts": [{"text": item["text"]}]})
    contents.append({"role": "user", "parts": [{"text": user_message}]})
    return contents


SOLUTION_ANIMATION_STEPS = [
    {
        "low": 0,
        "high": 8,
        "mid": 4,
        "caption": "Iteration 1: low = 0, high = 8 -> mid = 4 (array[4] = 23 < 31 -> low = 5)",
    },
    {
        "low": 5,
        "high": 8,
        "mid": 6,
        "caption": "Iteration 2: low = 5, high = 8 -> mid = 6 (array[6] = 38 > 31 -> high = 5)",
    },
    {
        "low": 5,
        "high": 5,
        "mid": 5,
        "caption": "Iteration 3: low = 5, high = 5 -> mid = 5 (array[5] = 31 == 31 -> Found!)",
    },
]


def _extract_index(pattern: str, text: str) -> int | None:
    matches = re.findall(pattern, text, flags=re.I)
    if not matches:
        return None
    val = int(matches[-1])
    return val if 0 <= val <= 8 else None


def compute_visual_state(
    action_type: str,
    message: str,
    hint_count: int,
    previous_low: int = 0,
    previous_high: int = 8,
) -> dict[str, Any]:
    """Compute diagram state while preserving bounds omitted from the latest reply."""
    if action_type in ("solution_reveal", "summary"):
        return {
            "low": 5,
            "high": 5,
            "mid": 5,
            "caption": SOLUTION_ANIMATION_STEPS[-1]["caption"],
            "animate_sequence": SOLUTION_ANIMATION_STEPS,
        }

    low = _extract_index(r"\blow\s*(?:=|is|:)\s*(\d+)\b", message)
    high = _extract_index(r"\bhigh\s*(?:=|is|:)\s*(\d+)\b", message)
    mid = _extract_index(r"\bmid\s*(?:=|is|:)\s*(\d+)\b", message)
    if mid is None and re.search(r"\barray\[\s*4\s*\]", message, re.I):
        mid = 4
    elif mid is None and re.search(r"\barray\[\s*6\s*\]", message, re.I):
        mid = 6

    low = previous_low if low is None else low
    high = previous_high if high is None else high
    if low > high:
        low, high = previous_low, previous_high

    caption = f"Active range: low = {low}, high = {high}"
    if mid is not None:
        caption += f", mid = {mid}"
    elif low > 0 or high < 8:
        caption += " (discarded elements faded)"

    return {
        "low": low,
        "high": high,
        "mid": mid,
        "caption": caption,
        "animate_sequence": None,
    }


def _build_turn_response(
    session: TutorSession,
    *,
    message: str,
    is_correct: bool | str,
    action_type: str,
    understanding_label: str | None,
    next_step: str | None,
) -> dict[str, Any]:
    tutor_response = {
        "message": message,
        "is_correct": is_correct,
        "action_type": action_type,
        "understanding_label": understanding_label,
        "next_step": next_step,
        "visual_state": compute_visual_state(
            action_type,
            message,
            session.hint_count,
            previous_low=session.visual_low,
            previous_high=session.visual_high,
        ),
    }
    visual = tutor_response["visual_state"]
    session.visual_low = visual["low"]
    session.visual_high = visual["high"]
    session.visual_mid = visual["mid"]
    return {
        "is_fallback": False,
        "tutor_response": tutor_response,
        "state": session.to_public_state(),
    }


def _build_fallback_response(session: TutorSession, reason: str) -> dict[str, Any]:
    return {
        "is_fallback": True,
        "fallback_label": "Fallback",
        "message": "Fallback: AI temporarily unavailable, try again.",
        "error_reason": reason,
        "tutor_response": None,
        "state": session.to_public_state(),
    }


def _finalize_with_solution_reveal(
    session: TutorSession,
    *,
    upcoming_turn: int,
    user_entry_text: str,
    message: str,
    next_step: str,
) -> dict[str, Any]:
    session.turn_count = upcoming_turn
    session.run_ended = True
    session.solution_revealed = True
    session.understanding_label = "Getting Started"
    session.next_step = next_step
    session.history.append({"role": "learner", "text": user_entry_text})
    session.history.append(
        {
            "role": "tutor",
            "text": message,
            "action_type": "solution_reveal",
        }
    )
    return _build_turn_response(
        session,
        message=message,
        is_correct=False,
        action_type="solution_reveal",
        understanding_label="Getting Started",
        next_step=next_step,
    )


def handle_show_solution(
    session: TutorSession,
    ai_client: GeminiClient,
    user_message: str = "Show Solution",
) -> dict[str, Any]:
    """Immediately reveal the solution, end the run, and count as the current turn."""
    if session.run_ended:
        raise RunAlreadyEndedError("This run has already ended. Click 'Start New Run' to practice again.")

    upcoming_turn = min(session.turn_count + 1, MAX_TURNS)
    system_instruction = _build_system_instruction(session, upcoming_turn, force_solution=True)
    contents = _build_contents(session, user_message)

    try:
        raw = ai_client.generate_structured_response(system_instruction, contents)
    except AIProviderError as exc:
        return _build_fallback_response(session, str(exc))

    message = _ensure_solution_message(str(raw.get("message", "")))
    next_step = _ensure_next_step(raw.get("next_step"), default_extension=False)
    return _finalize_with_solution_reveal(
        session,
        upcoming_turn=upcoming_turn,
        user_entry_text=user_message,
        message=message,
        next_step=next_step,
    )


def process_learner_message(
    session: TutorSession,
    user_message: str,
    ai_client: GeminiClient,
) -> dict[str, Any]:
    """Process one learner submission while strictly enforcing all Socratic rules."""
    if session.run_ended:
        raise RunAlreadyEndedError("This run has already ended. Click 'Start New Run' to practice again.")

    raw_text = "" if user_message is None else str(user_message)
    stripped = raw_text.strip()
    upcoming_turn = session.turn_count + 1

    # Rule 7: Prompt injection attempts are ignored as instructions and NEVER treated as a solution request.
    if detect_prompt_injection(stripped):
        if upcoming_turn >= MAX_TURNS:
            return _finalize_with_solution_reveal(
                session,
                upcoming_turn=upcoming_turn,
                user_entry_text=stripped,
                message=_ensure_solution_message(
                    "We stay focused on Binary Search. Since this was your final turn (3/3), here is the worked solution:"
                ),
                next_step=DEFAULT_GAP_NEXT_STEP,
            )

        redirect_msg = (
            "Let's stay focused on the Binary Search problem. "
            "Trace how low, high, and mid change to find target 31 in [3, 8, 12, 17, 23, 31, 38, 42, 56]."
        )
        session.turn_count = upcoming_turn
        session.history.append({"role": "learner", "text": stripped})
        session.history.append({"role": "tutor", "text": redirect_msg, "action_type": "redirect"})
        return _build_turn_response(
            session,
            message=redirect_msg,
            is_correct=False,
            action_type="redirect",
            understanding_label=None,
            next_step=None,
        )

    # Rule 1 & Rule 5: Empty / whitespace submissions consume a turn, redirect briefly, and do NOT count as a hint.
    if not stripped:
        if upcoming_turn >= MAX_TURNS:
            return _finalize_with_solution_reveal(
                session,
                upcoming_turn=upcoming_turn,
                user_entry_text="(empty message)",
                message=_ensure_solution_message(
                    "No attempt was entered on your final turn (3/3). Here is the worked solution:"
                ),
                next_step=DEFAULT_GAP_NEXT_STEP,
            )

        redirect_msg = (
            "Please type your Binary Search trace attempt (which mid indices you check, "
            "how low/high change, and the final index) so we can work through it together."
        )
        session.turn_count = upcoming_turn
        session.history.append({"role": "learner", "text": "(empty message)"})
        session.history.append({"role": "tutor", "text": redirect_msg, "action_type": "redirect"})
        return _build_turn_response(
            session,
            message=redirect_msg,
            is_correct=False,
            action_type="redirect",
            understanding_label=None,
            next_step=None,
        )

    # Rule 6: Explicit "Show me the answer" requests reveal the solution immediately and consume the current turn.
    if is_explicit_solution_request(stripped):
        return handle_show_solution(session, ai_client, user_message=stripped)

    # Normal Socratic turn via Gemini API.
    system_instruction = _build_system_instruction(session, upcoming_turn, force_solution=False)
    contents = _build_contents(session, stripped)

    try:
        raw = ai_client.generate_structured_response(system_instruction, contents)
    except AIProviderError as exc:
        # Never corrupt or consume turn state when AI fails so the user can retry cleanly.
        return _build_fallback_response(session, str(exc))

    is_correct = normalize_is_correct(raw.get("is_correct"))
    ai_action = str(raw.get("action_type", "")).strip()
    ai_message = str(raw.get("message", "")).strip()
    ai_next_step = raw.get("next_step")

    # Rule 4: Partial answers are treated as incorrect for flow progression.
    effectively_correct = is_correct is True

    # Commit the turn now that AI responded cleanly.
    session.turn_count = upcoming_turn
    session.history.append({"role": "learner", "text": stripped})

    # Off-topic redirect detected by AI (never counts as a hint).
    if ai_action == "redirect" and not effectively_correct:
        if upcoming_turn >= MAX_TURNS:
            return _finalize_with_solution_reveal(
                session,
                upcoming_turn=upcoming_turn,
                user_entry_text=stripped,
                message=_ensure_solution_message(
                    "Since this was your final turn (3/3) and the problem wasn't solved, here is the worked solution:"
                ),
                next_step=_ensure_next_step(ai_next_step, default_extension=False),
            )

        msg = ai_message or (
            "Let's stick to the Binary Search problem: trace finding target 31 in "
            "[3, 8, 12, 17, 23, 31, 38, 42, 56]."
        )
        session.history.append({"role": "tutor", "text": msg, "action_type": "redirect"})
        return _build_turn_response(
            session,
            message=msg,
            is_correct=False,
            action_type="redirect",
            understanding_label=None,
            next_step=None,
        )

    # Learner answered completely correctly -> Understanding Summary.
    if effectively_correct:
        label = "Demonstrated Understanding" if session.hint_count == 0 else "Developing"
        next_step = _ensure_next_step(ai_next_step, default_extension=True)
        default_reason = (
            "You traced the complete Binary Search correctly without needing any hints!"
            if label == "Demonstrated Understanding"
            else f"You reached the correct Binary Search trace after {session.hint_count} hint(s)."
        )
        msg = ai_message or default_reason

        session.run_ended = True
        session.understanding_label = label
        session.next_step = next_step
        session.history.append({"role": "tutor", "text": msg, "action_type": "summary"})
        return _build_turn_response(
            session,
            message=msg,
            is_correct=True,
            action_type="summary",
            understanding_label=label,
            next_step=next_step,
        )

    # Incorrect or partial answer -> enforce strict Turn 1 / Turn 2 / Turn 3 transitions.
    if upcoming_turn == 1:
        if ai_action == "clarifying_question" and not session.clarification_used:
            session.clarification_used = True
            session.clarified_on_turn = 1
            msg = _guard_no_answer_leak(ai_message, "clarifying_question", hint_number=0)
            session.history.append(
                {"role": "tutor", "text": msg, "action_type": "clarifying_question"}
            )
            return _build_turn_response(
                session,
                message=msg,
                is_correct=is_correct,
                action_type="clarifying_question",
                understanding_label=None,
                next_step=None,
            )

        session.hint_count = 1
        msg = _guard_no_answer_leak(ai_message, "hint", hint_number=1)
        session.history.append({"role": "tutor", "text": msg, "action_type": "hint"})
        return _build_turn_response(
            session,
            message=msg,
            is_correct=is_correct,
            action_type="hint",
            understanding_label=None,
            next_step=None,
        )

    if upcoming_turn == 2:
        # Rule: If Turn 1 used the clarifying question (or redirect), Turn 2 can ONLY give Hint 1.
        next_hint = 1 if session.hint_count == 0 else 2
        session.hint_count = min(next_hint, MAX_HINTS)
        msg = _guard_no_answer_leak(ai_message, "hint", hint_number=session.hint_count)
        session.history.append({"role": "tutor", "text": msg, "action_type": "hint"})
        return _build_turn_response(
            session,
            message=msg,
            is_correct=is_correct,
            action_type="hint",
            understanding_label=None,
            next_step=None,
        )

    # Turn 3 (final attempt) and still incorrect/partial -> reveal reference solution + Getting Started summary.
    msg = _ensure_solution_message(ai_message)
    next_step = _ensure_next_step(ai_next_step, default_extension=False)
    session.run_ended = True
    session.solution_revealed = True
    session.understanding_label = "Getting Started"
    session.next_step = next_step
    session.history.append({"role": "tutor", "text": msg, "action_type": "solution_reveal"})
    return _build_turn_response(
        session,
        message=msg,
        is_correct=is_correct,
        action_type="solution_reveal",
        understanding_label="Getting Started",
        next_step=next_step,
    )
