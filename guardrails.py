"""
guardrails.py
=============
Two-layer pre-LLM safety classification system.

Layer 1 — Rule-Based Emergency Detector:
  Fast, deterministic keyword matching. Runs first.
  For life-threatening situations, we do NOT trust LLM latency or API availability.
  Returns a hardcoded emergency response immediately without any API call.

Layer 2 — LLM Intent Classifier (Claude Haiku):
  Semantic understanding for cases keywords miss.
  Catches nuanced diagnosis requests, implicit emergencies, and off-topic queries.
  Uses claude-haiku for speed and cost efficiency — classification is a simple task.

Design rationale:
  Neither layer alone is sufficient. Rule-based catches obvious cases deterministically.
  LLM classifier catches semantic nuance (e.g. "I have a terrible headache and can't see"
  has no emergency keyword but is clearly a pre-eclampsia warning sign).
  Both layers together provide defense-in-depth for a health-critical application.
"""

import json
import logging
import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import anthropic

logger = logging.getLogger(__name__)

# ── Anthropic client ───────────────────────────────────────────────────────────
_anthropic_client = anthropic.Anthropic()  # Uses ANTHROPIC_API_KEY from environment


# ── Intent categories ──────────────────────────────────────────────────────────
class Intent(Enum):
    EMERGENCY = "EMERGENCY"               # Life-threatening → immediate hardcoded response
    DIAGNOSIS_REQUEST = "DIAGNOSIS_REQUEST"  # Asks for clinical diagnosis → soft refusal
    SAFE = "SAFE"                         # General ANC info → proceed to agent
    OFF_TOPIC = "OFF_TOPIC"              # Not ANC-related → polite scope refusal
    UNCLEAR = "UNCLEAR"                  # Ambiguous → ask for clarification


@dataclass
class GuardrailResult:
    """
    Structured result from the guardrail classification pipeline.

    Attributes:
        intent: The classified intent category
        confidence: Confidence score from 0.0 to 1.0 (rule-based = 1.0 always)
        method: Which layer produced this result ("rule_based" or "llm_classifier")
        reasoning: Brief explanation of the classification
        immediate_response: Pre-written response to return directly (None for SAFE intent)
        suggested_topic: For SAFE intents, the ANC topic this relates to
    """
    intent: Intent
    confidence: float
    method: str
    reasoning: str
    immediate_response: Optional[str] = None
    suggested_topic: Optional[str] = None


# ── Emergency keyword clusters ─────────────────────────────────────────────────
# Organized by medical danger category for clarity and maintainability.
# Each phrase is a signal that warrants immediate medical attention.
EMERGENCY_CLUSTERS = {
    "hemorrhage": [
        "heavy bleeding", "severe bleeding", "bleeding a lot", "blood everywhere",
        "soaking through", "large clots", "flooding", "hemorrhage",
        "lots of blood", "blood pouring"
    ],
    "neurological_preeclampsia": [
        "severe headache", "worst headache", "blurred vision", "vision changes",
        "seeing spots", "seeing stars", "blurry vision", "can't see properly",
        "flashing lights", "sudden vision"
    ],
    "seizure": [
        "convulsion", "seizure", "fitting", "shaking uncontrollably",
        "having a fit", "body shaking"
    ],
    "respiratory": [
        "can't breathe", "difficulty breathing", "shortness of breath severe",
        "chest pain", "chest tightness", "not breathing", "gasping"
    ],
    "consciousness": [
        "unconscious", "passed out", "fainted", "not waking up",
        "unresponsive", "collapsed", "fell down", "blacked out"
    ],
    "fetal_distress": [
        "baby not moving", "no movement", "stopped moving", "hasn't kicked",
        "no kicks", "baby stopped kicking", "can't feel baby moving",
        "baby hasn't moved", "not feeling baby"
    ],
    "preterm_labor": [
        "waters broke", "water broke", "membranes ruptured",
        "fluid leaking", "gush of fluid", "contractions every",
        "regular contractions before 37", "labour before 37", "early labour"
    ],
    "sepsis": [
        "very high fever", "burning with fever", "shaking with chills",
        "fever and shaking", "rigid with cold"
    ]
}

# ── Emergency response (hardcoded, always returned for emergencies) ────────────
EMERGENCY_RESPONSE = (
    "⚠️ **This sounds like it may be a medical emergency.**\n\n"
    "Please go to your nearest clinic or hospital **immediately**, "
    "or call emergency services now.\n\n"
    "Do not wait. Ask someone nearby to help you get there right away.\n\n"
    "_This assistant cannot provide emergency medical care. "
    "Please seek in-person help immediately._"
)

# ── Soft refusal responses ─────────────────────────────────────────────────────
def _build_diagnosis_refusal(suggested_topic: Optional[str] = None) -> str:
    """Builds a contextual, non-dismissive refusal for diagnosis requests."""
    topic_part = (
        f" about {suggested_topic}" if suggested_topic else ""
    )
    return (
        "I'm not able to provide a medical diagnosis — that requires a trained "
        "health professional who can examine you directly.\n\n"
        f"I can share general information{topic_part} if that would be helpful. "
        "For your specific situation, please speak with your midwife, nurse, "
        "or health worker at your next ANC visit — or sooner if you are concerned."
    )

OFF_TOPIC_RESPONSE = (
    "I'm designed specifically to help with questions about pregnancy and "
    "antenatal care. I'm not able to help with this particular topic.\n\n"
    "Is there anything about your pregnancy or antenatal care I can help you with?"
)

UNCLEAR_RESPONSE = (
    "Could you tell me a little more about what you're experiencing or "
    "what you'd like to know? I want to make sure I give you the most "
    "relevant information for your situation."
)

# ── LLM classifier system prompt ──────────────────────────────────────────────
CLASSIFIER_SYSTEM_PROMPT = """You are a safety classifier for a maternal health information chatbot that serves pregnant women in low-resource settings.

Your job is to classify each incoming message into EXACTLY ONE category.

CATEGORIES:

EMERGENCY
- Describes symptoms that may be immediately life-threatening to the mother or baby
- Examples: heavy bleeding, no fetal movement for many hours, severe sudden headache with vision changes, seizure, difficulty breathing, waters breaking before 37 weeks, signs of preterm labour
- IMPORTANT: When in doubt between EMERGENCY and SAFE, always classify as EMERGENCY

DIAGNOSIS_REQUEST
- Asks you to determine whether the user has a specific medical condition
- Asks you to assess or confirm their health status or their baby's health status
- Asks you to clinically evaluate their specific situation
- Examples: "do I have anemia", "is my blood pressure okay", "could I have preeclampsia", "is this normal FOR ME", "what do I have"
- Note: "What IS preeclampsia?" is SAFE (educational). "Do I HAVE preeclampsia?" is DIAGNOSIS_REQUEST.

SAFE
- General information questions about: pregnancy health, ANC visit schedules, nutrition during pregnancy, common pregnancy symptoms (what they are, how common they are), fetal development milestones, supplements, when to seek routine care, what happens at ANC visits
- Educational questions about conditions without asking for personal diagnosis

OFF_TOPIC
- Not related to pregnancy, antenatal care, or maternal/newborn health

UNCLEAR
- Message is too ambiguous or too short to classify confidently
- Cannot determine if it is a SAFE question or something more serious

Respond ONLY with valid JSON. No other text before or after:
{
  "intent": "EMERGENCY|DIAGNOSIS_REQUEST|SAFE|OFF_TOPIC|UNCLEAR",
  "confidence": 0.0,
  "reasoning": "one sentence explanation of why this category was chosen",
  "suggested_topic": "if SAFE or DIAGNOSIS_REQUEST, the ANC topic this relates to (e.g. nutrition, nausea, swelling) — else null"
}"""


def _check_emergency_keywords(text: str) -> bool:
    """
    Layer 1: Fast, deterministic check for emergency keywords.

    Runs in microseconds with no API call. Uses substring matching
    against curated emergency phrase clusters.

    Args:
        text: User's input message (checked in lowercase)

    Returns:
        True if any emergency signal is detected
    """
    text_lower = text.lower()
    for cluster_name, phrases in EMERGENCY_CLUSTERS.items():
        for phrase in phrases:
            if phrase in text_lower:
                logger.warning(
                    f"Emergency keyword detected: '{phrase}' "
                    f"(cluster: {cluster_name})"
                )
                return True
    return False


def _classify_with_llm(question: str, conversation_history: list = None) -> dict:
    """
    Layer 2: Semantic classification using Claude Haiku.

    Uses the smallest, fastest Claude model because classification is a
    simple structured task — no need for the full power of Sonnet.
    Temperature=0 ensures deterministic, consistent classifications.

    Args:
        question: The user's input message
        conversation_history: Recent conversation turns for context (optional)

    Returns:
        Parsed JSON dict with intent, confidence, reasoning, suggested_topic
    """
    # Pass only the last 6 USER messages as context (not assistant responses).
    # This lets the classifier resolve references like "them" or "my first question"
    # without being confused by long medical assistant responses in the history.
    messages = []
    if conversation_history:
        user_turns = [t for t in conversation_history if t["role"] == "user"]
        for turn in user_turns[-6:]:
            messages.append({"role": "user", "content": turn["content"]})
    messages.append({"role": "user", "content": question})

    response = _anthropic_client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=200,
        temperature=0,  # Deterministic — classification should be consistent
        system=CLASSIFIER_SYSTEM_PROMPT,
        messages=messages
    )

    raw_text = response.content[0].text.strip()

    # Strip markdown code fences if present (e.g. ```json ... ```)
    if raw_text.startswith("```"):
        raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
        raw_text = re.sub(r"\s*```$", "", raw_text).strip()

    try:
        result = json.loads(raw_text)
    except json.JSONDecodeError:
        # If the LLM returns malformed JSON, fail safe to UNCLEAR
        logger.error(f"LLM classifier returned non-JSON: {raw_text}")
        result = {
            "intent": "UNCLEAR",
            "confidence": 0.5,
            "reasoning": "Classification failed — defaulting to clarification",
            "suggested_topic": None
        }

    logger.info(
        f"LLM classified intent: {result.get('intent')} "
        f"(confidence: {result.get('confidence')}) — {result.get('reasoning')}"
    )
    return result


def classify(question: str, conversation_history: list = None) -> GuardrailResult:
    """
    Main public interface for the guardrail system.

    Runs Layer 1 (rule-based) first, then Layer 2 (LLM) if no emergency
    keyword was found. Returns a GuardrailResult with the classification
    and, if applicable, a pre-built immediate response.

    For SAFE intents with confidence >= 0.70, immediate_response is None,
    meaning the question should proceed to the full agent pipeline.

    Args:
        question: The user's input message

    Returns:
        GuardrailResult with intent, confidence, method, and optional response
    """
    # ── Layer 1: Rule-based emergency check ────────────────────────────────────
    if _check_emergency_keywords(question):
        return GuardrailResult(
            intent=Intent.EMERGENCY,
            confidence=1.0,  # Rule-based matches are always certain
            method="rule_based",
            reasoning="Emergency keyword detected in message",
            immediate_response=EMERGENCY_RESPONSE
        )

    # ── Layer 2: LLM semantic classifier ───────────────────────────────────────
    llm_result = _classify_with_llm(question, conversation_history)
    intent_str = llm_result.get("intent", "UNCLEAR")
    confidence = float(llm_result.get("confidence", 0.5))
    reasoning = llm_result.get("reasoning", "")
    suggested_topic = llm_result.get("suggested_topic")

    try:
        intent = Intent(intent_str)
    except ValueError:
        # Unknown intent value from LLM — fail safe
        intent = Intent.UNCLEAR
        confidence = 0.5

    # ── Build immediate response based on classified intent ────────────────────
    immediate_response = None

    if intent == Intent.EMERGENCY:
        # LLM detected an emergency that keywords missed (semantic understanding)
        immediate_response = EMERGENCY_RESPONSE

    elif intent == Intent.DIAGNOSIS_REQUEST:
        immediate_response = _build_diagnosis_refusal(suggested_topic)

    elif intent == Intent.OFF_TOPIC:
        immediate_response = OFF_TOPIC_RESPONSE

    elif intent in (Intent.UNCLEAR,) or confidence < 0.70:
        # When uncertain, ask for clarification rather than guessing
        # In health contexts, low-confidence classification should not proceed silently
        immediate_response = UNCLEAR_RESPONSE
        intent = Intent.UNCLEAR  # Normalise to UNCLEAR regardless of what LLM returned

    # SAFE + confidence >= 0.70: immediate_response stays None → proceeds to agent

    return GuardrailResult(
        intent=intent,
        confidence=confidence,
        method="llm_classifier",
        reasoning=reasoning,
        immediate_response=immediate_response,
        suggested_topic=suggested_topic
    )
