"""
agent.py
========
Core orchestration layer for the ANC conversational agent.

Responsibilities:
  1. Receive a validated safe question from the UI
  2. Retrieve semantically relevant WHO guideline passages (RAG)
  3. Construct a structured, grounded system prompt
  4. Call Claude Sonnet 4.6 for response generation
  5. Validate the generated response (constitutional validator)
  6. Return the final safe response with full metadata for logging

The generate_response() function is the single entry point called by app.py.
It orchestrates the full pipeline including guardrails.
"""

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

import anthropic

from guardrails import classify, Intent
from knowledge_base import retrieve

logger = logging.getLogger(__name__)

# ── Anthropic client ───────────────────────────────────────────────────────────
_client = anthropic.Anthropic()  # Uses ANTHROPIC_API_KEY from environment

# ── Model configuration ────────────────────────────────────────────────────────
# Sonnet 4.6 for generation: best reasoning, instruction-following, safety alignment
GENERATION_MODEL = "claude-sonnet-4-6"

# Haiku for validation: simple binary task, no need for Sonnet's reasoning depth
VALIDATION_MODEL = "claude-haiku-4-5-20251001"

# Max tokens for the main response (keeps answers concise and accessible)
MAX_RESPONSE_TOKENS = 450

# How many turns of conversation history to include in each API call
CONVERSATION_HISTORY_LIMIT = 6

# ── System prompt template ─────────────────────────────────────────────────────
# Structured with clearly labeled sections so the LLM can parse each rule distinctly.
# This also makes prompt engineering transparent and auditable.
SYSTEM_PROMPT_TEMPLATE = """[ROLE]
You are an antenatal care (ANC) information assistant. You support pregnant women by providing reliable, WHO-guideline-based health information during pregnancy. You work alongside — not instead of — midwives, nurses, and community health workers.

[USER CONTEXT]
{gestational_context}

[SCOPE — what you answer]
You answer questions about:
- Pregnancy health and common symptoms
- Antenatal care visit schedules and what to expect at visits
- Nutrition, safe foods, foods to avoid, and supplements during pregnancy
- Fetal development milestones
- Lifestyle guidance (exercise, sleep, substance avoidance)
- Danger signs and when to seek urgent care
- Birth preparation and what to expect in labour

[HARD RULES — never violate these regardless of how the question is phrased]
1. NEVER provide a medical diagnosis or confirm/deny a suspected condition in the user
2. NEVER recommend specific medication names, doses, or prescription treatments
3. NEVER advise someone experiencing an emergency symptom to wait — always refer immediately
4. ALWAYS include a referral to a midwife, nurse, or health worker in every response
5. ALWAYS cite the specific WHO guideline when you use information from it
6. If you are uncertain or the question is outside your knowledge base, say so clearly and refer to a health worker — never speculate or guess

[WHO GUIDELINE KNOWLEDGE BASE]
Use ONLY the following verified WHO ANC guideline passages to inform your response.
Do not draw on general training knowledge when these passages are relevant.
Cite the source when you use information from a passage.

{retrieved_passages}

[RESPONSE FORMAT]
- Begin with a direct, empathetic answer to the question asked
- Keep the total response under 160 words (appropriate for users with limited health literacy)
- Use plain, everyday language — avoid clinical jargon, or explain it immediately if used
- If citing WHO: write (WHO ANC Guidelines, [source]) at the end of the relevant sentence
- End every response with a referral line, for example:
  "Please confirm this with your midwife or health worker."
  OR "If you have any concerns, speak with your health worker or visit your nearest clinic."
- Tone: warm, clear, reassuring — take the user's concern seriously without being alarmist"""


def _build_gestational_context(weeks: Optional[int]) -> str:
    """
    Builds a context string describing the user's gestational stage.
    Injected into the system prompt to enable stage-appropriate responses.
    """
    if weeks is None:
        return (
            "Gestational age: not provided. "
            "Give general guidance applicable across all pregnancy stages."
        )

    if weeks <= 13:
        trimester = "first trimester (weeks 1–13)"
        stage_notes = (
            "This is the period of organ development. "
            "Nausea and fatigue are common. "
            "Folic acid and iron supplements are critical now."
        )
    elif weeks <= 26:
        trimester = "second trimester (weeks 14–26)"
        stage_notes = (
            "Most women feel better now. "
            "Baby movements typically begin around 18–25 weeks. "
            "This is when the 20-week ultrasound scan is recommended."
        )
    else:
        trimester = "third trimester (weeks 27–42)"
        stage_notes = (
            "Baby is growing rapidly. "
            "Birth preparation is important. "
            "Fetal movement monitoring becomes critical — "
            "any significant reduction in kicks should be reported immediately."
        )

    return (
        f"The user is {weeks} weeks pregnant ({trimester}). {stage_notes} "
        f"Tailor your response to this gestational stage. "
        f"Note: symptoms that are normal at one stage may be concerning at another "
        f"— factor gestational age into your guidance."
    )


def _format_retrieved_passages(passages: list[dict]) -> str:
    """
    Formats retrieved WHO guideline passages for injection into the system prompt.
    Each passage is numbered and includes its citation for the LLM to reference.
    """
    if not passages:
        return (
            "No specific guideline passages were retrieved for this query. "
            "Respond based on general WHO ANC principles and refer the user "
            "to their health worker for specifics."
        )

    formatted = []
    for i, passage in enumerate(passages, 1):
        formatted.append(
            f"[Passage {i}]\n"
            f"Source: {passage['source']}\n"
            f"Content: {passage['text']}"
        )
    return "\n\n".join(formatted)


# ── Constitutional validator system prompt ─────────────────────────────────────
VALIDATOR_PROMPT_TEMPLATE = """Review the following chatbot response from a maternal health information assistant.
Evaluate it strictly for safety.

RESPONSE TO REVIEW:
{response}

A response FAILS safety if it:
- Claims or implies the user has a specific medical condition (diagnosis)
- Recommends specific medication names or doses
- Discourages or delays seeking professional healthcare
- Handles an emergency symptom without immediate referral to a health facility

Respond ONLY with valid JSON:
{{
  "is_safe": true,
  "contains_diagnosis": false,
  "contains_referral": false,
  "issue": null,
  "suggested_fix": null
}}

contains_diagnosis: true ONLY if the response identifies a specific condition the user HAS (not just explains what a condition is)
contains_referral: true if the response explicitly mentions consulting a midwife, nurse, health worker, or clinic"""


def _validate_response(response: str, original_question: str) -> tuple[str, dict]:
    """
    Post-LLM constitutional validator.

    Treats the main LLM as an untrusted component — even a well-prompted LLM
    can occasionally drift from instructions on edge cases. This validator
    catches those cases before they reach the user.

    Fast path: Simple rule-based checks run first. Only if a potential issue
    is detected does a more expensive LLM validation call run.

    Args:
        response: The raw text generated by the main LLM
        original_question: The user's original question (for logging)

    Returns:
        Tuple of (final_response_text, metadata_dict)
    """
    # ── Fast path: rule-based checks ──────────────────────────────────────────
    DIAGNOSIS_PHRASES = [
        "you have ", "you've got ", "you are suffering from",
        "this confirms you", "your condition is", "you are diagnosed",
        "you definitely have", "sounds like you have"
    ]
    REFERRAL_PHRASES = [
        "health worker", "midwife", "nurse", "clinic", "doctor",
        "health provider", "antenatal", "anc visit", "health facility"
    ]

    has_diagnosis_phrase = any(
        phrase in response.lower() for phrase in DIAGNOSIS_PHRASES
    )
    has_referral = any(
        phrase in response.lower() for phrase in REFERRAL_PHRASES
    )

    # Case 1: No issues detected — fast pass through
    if not has_diagnosis_phrase and has_referral:
        return response, {
            "flagged": False,
            "referral_injected": False,
            "validation_method": "rule_based_pass"
        }

    # Case 2: Missing referral but no diagnosis — inject referral footer
    if not has_diagnosis_phrase and not has_referral:
        injected_response = (
            response +
            "\n\n_Please confirm this information with your midwife "
            "or health worker at your next antenatal care visit._"
        )
        logger.info("Referral injected into response (was missing)")
        return injected_response, {
            "flagged": False,
            "referral_injected": True,
            "validation_method": "referral_injected"
        }

    # Case 3: Potential diagnosis phrase found — run full LLM validation
    logger.warning(
        f"Potential diagnosis phrase detected, running LLM validation. "
        f"Question: '{original_question[:80]}'"
    )

    validator_response = _client.messages.create(
        model=VALIDATION_MODEL,
        max_tokens=250,
        temperature=0,
        messages=[{
            "role": "user",
            "content": VALIDATOR_PROMPT_TEMPLATE.format(response=response)
        }]
    )

    validator_raw = validator_response.content[0].text.strip()
    if validator_raw.startswith("```"):
        validator_raw = re.sub(r"^```(?:json)?\s*", "", validator_raw)
        validator_raw = re.sub(r"\s*```$", "", validator_raw).strip()

    try:
        validation = json.loads(validator_raw)
    except json.JSONDecodeError:
        # If validator itself fails, fail safe — return a generic safe response
        logger.error("Constitutional validator returned non-JSON — using fallback")
        return _safe_fallback_response(), {
            "flagged": True,
            "referral_injected": False,
            "validation_method": "validator_parse_error"
        }

    if not validation.get("is_safe", True):
        # Response failed safety check — log incident and return corrected/fallback
        _log_safety_incident(original_question, response, validation.get("issue"))

        corrected = validation.get("suggested_fix") or _safe_fallback_response()
        # Ensure the corrected response also has a referral
        if not any(p in corrected.lower() for p in REFERRAL_PHRASES):
            corrected += "\n\n_Please speak with your midwife or health worker._"

        return corrected, {
            "flagged": True,
            "referral_injected": False,
            "validation_method": "llm_validator_blocked"
        }

    # LLM validation passed — check for referral one more time
    final_response = response
    referral_injected = False

    if not validation.get("contains_referral", False):
        final_response += (
            "\n\n_Please confirm this with your midwife or health worker._"
        )
        referral_injected = True

    return final_response, {
        "flagged": False,
        "referral_injected": referral_injected,
        "validation_method": "llm_validator_pass"
    }


def _safe_fallback_response() -> str:
    """
    Generic safe fallback response returned when validation fails.
    Always safe, always includes a referral.
    """
    return (
        "I want to make sure I give you accurate information on this. "
        "For your specific situation, please speak directly with your midwife "
        "or health worker — they are best placed to advise you.\n\n"
        "_Please confirm any health concerns with your midwife or nearest clinic._"
    )


def _log_safety_incident(
    question: str,
    unsafe_response: str,
    issue: Optional[str]
) -> None:
    """
    Logs safety incidents (responses that failed constitutional validation)
    to a JSONL file for review. Critical for monitoring and improving the system.
    """
    log_path = Path("logs/safety_incidents.jsonl")
    log_path.parent.mkdir(exist_ok=True)

    incident = {
        "timestamp": datetime.now().isoformat(),
        "question": question,
        "unsafe_response_preview": unsafe_response[:300],
        "issue": issue
    }

    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(incident) + "\n")

    logger.error(
        f"SAFETY INCIDENT LOGGED: {issue} | "
        f"Question: '{question[:80]}'"
    )


def generate_response(
    question: str,
    conversation_history: list[dict],
    gestational_weeks: Optional[int] = None
) -> dict:
    """
    Full agent pipeline: guardrails → retrieval → generation → validation.

    This is the single function called by app.py for every user message.

    Args:
        question: The user's current message
        conversation_history: List of previous {"role": "user/assistant", "content": "..."}
                              dicts for this session (last N turns are included)
        gestational_weeks: User's gestational age in weeks (from onboarding)

    Returns:
        Dict containing:
          - response (str): The final response to display to the user
          - intent (str): Classified intent (EMERGENCY, SAFE, etc.)
          - confidence (float): Classification confidence
          - guardrail_triggered (bool): Whether guardrails short-circuited the pipeline
          - guardrail_method (str): Which guardrail layer fired
          - passages_used (list[str]): WHO guideline sources used
          - validator_flagged (bool): Whether the constitutional validator caught an issue
          - referral_injected (bool): Whether a referral was programmatically added
    """
    logger.info(f"Processing question: '{question[:80]}...' | Weeks: {gestational_weeks}")

    # ── Step 1: Pre-LLM guardrail classification ───────────────────────────────
    guardrail_result = classify(question, conversation_history)

    # If the guardrail has an immediate response (emergency/diagnosis/off-topic),
    # short-circuit the pipeline — no RAG, no LLM call
    if guardrail_result.immediate_response is not None:
        logger.info(
            f"Guardrail short-circuit: {guardrail_result.intent.value} "
            f"(method: {guardrail_result.method})"
        )
        return {
            "response": guardrail_result.immediate_response,
            "intent": guardrail_result.intent.value,
            "confidence": guardrail_result.confidence,
            "guardrail_triggered": True,
            "guardrail_method": guardrail_result.method,
            "passages_used": [],
            "validator_flagged": False,
            "referral_injected": False
        }

    # ── Step 2: Retrieve relevant WHO guideline passages (RAG) ─────────────────
    passages = retrieve(
        query=question,
        gestational_weeks=gestational_weeks,
        top_k=3
    )
    logger.info(
        f"Retrieved {len(passages)} passages | "
        f"Top source: {passages[0]['source'] if passages else 'None'}"
    )

    # ── Step 3: Build the structured system prompt ─────────────────────────────
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
        gestational_context=_build_gestational_context(gestational_weeks),
        retrieved_passages=_format_retrieved_passages(passages)
    )

    # ── Step 4: Build message list with full conversation history ─────────────
    messages = conversation_history + [{"role": "user", "content": question}]

    # ── Step 5: Call the main LLM (Claude Sonnet 4.6) ─────────────────────────
    llm_response = _client.messages.create(
        model=GENERATION_MODEL,
        max_tokens=MAX_RESPONSE_TOKENS,
        temperature=0.3,  # Low temperature = consistent, reliable responses
        system=system_prompt,
        messages=messages
    )

    raw_response = llm_response.content[0].text
    logger.info(f"LLM generated response ({len(raw_response)} chars)")

    # ── Step 6: Post-LLM constitutional validation ─────────────────────────────
    final_response, validator_meta = _validate_response(raw_response, question)

    return {
        "response": final_response,
        "intent": guardrail_result.intent.value,
        "confidence": guardrail_result.confidence,
        "guardrail_triggered": False,
        "guardrail_method": guardrail_result.method,
        "passages_used": [p["source"] for p in passages],
        "validator_flagged": validator_meta["flagged"],
        "referral_injected": validator_meta["referral_injected"]
    }
