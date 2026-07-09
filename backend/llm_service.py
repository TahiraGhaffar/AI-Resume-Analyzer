"""
LLM integration layer — now using a LOCAL model via Ollama instead of a paid
cloud API. No API key, no cost, no internet needed after the model is pulled.

Prerequisites (see README):
  1. Install Ollama: https://ollama.com/download
  2. Pull a model:    ollama pull tinyllama
  3. Ollama runs its own local server automatically at http://localhost:11434

NOTE ON MODEL CHOICE: tinyllama is only 1.1B parameters — extremely light on
RAM, but noticeably less reliable than larger models at following a strict
JSON schema. To compensate, this file:
  - Uses a low temperature (more deterministic, less "creative" JSON breakage)
  - Retries once with a "fix your JSON" follow-up if parsing fails
  - Fills in sane defaults for any fields the model dropped, so the frontend
    never crashes even if the response is incomplete

Responsible for:
  1. Building a well-structured prompt (resume + job description -> analysis)
  2. Calling the local Ollama server
  3. Robustly parsing the model's JSON output (models sometimes wrap JSON
     in markdown code fences, so we defensively strip those)
  4. Retrying and back-filling defaults when a small model returns malformed
     or incomplete JSON
"""

import os
import json
import re

import requests

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
MODEL = os.environ.get("OLLAMA_MODEL", "tinyllama")
MAX_JSON_RETRIES = 1  # how many times to ask the model to fix broken JSON

MAX_RESUME_CHARS = 12000       # keep prompts cheap + within reasonable bounds
MAX_JOB_DESC_CHARS = 6000

SYSTEM_PROMPT = """You are an expert technical recruiter and ATS (Applicant \
Tracking System) specialist with 15 years of experience screening resumes \
against job descriptions. You are precise, evidence-based, and never invent \
qualifications that are not present in the resume text.

You always respond with a single valid JSON object and nothing else: no \
markdown code fences, no preamble, no explanation outside the JSON.
"""

RESPONSE_SCHEMA_INSTRUCTIONS = """
Respond with a JSON object using EXACTLY this schema:

{
  "match_score": <integer 0-100, overall fit between resume and job description>,
  "score_breakdown": {
    "skills_match": <integer 0-100>,
    "experience_match": <integer 0-100>,
    "keyword_match": <integer 0-100>
  },
  "matched_skills": [<list of strings: skills/requirements from the job \
description that ARE clearly present in the resume>],
  "missing_skills": [<list of strings: skills/requirements from the job \
description that are NOT found in the resume, ordered by importance, most \
important first>],
  "summary": "<2-3 sentence plain-English summary of overall fit>",
  "strengths": [<list of 2-5 short strings: the candidate's strongest \
selling points for this specific role>],
  "resume_suggestions": [
    {
      "issue": "<short description of what's weak or missing>",
      "suggestion": "<concrete, actionable rewrite advice or addition>"
    }
  ],
  "estimated_ats_pass": <boolean: would this resume likely pass an \
automated ATS keyword filter for this job?>
}

Rules:
- match_score should reflect genuine overlap: don't inflate it.
- missing_skills must only list things truly absent from the resume text, \
not things you assume the candidate might know.
- resume_suggestions should contain 3-6 items, each specific and actionable \
(not generic advice like "add more skills").
- Output ONLY the JSON object. No markdown, no code fences, no commentary.
"""


def build_prompt(resume_text: str, job_description: str) -> str:
    trimmed_resume = resume_text[:MAX_RESUME_CHARS]
    trimmed_job = job_description[:MAX_JOB_DESC_CHARS]

    return f"""Analyze how well this resume matches this job description.

=== JOB DESCRIPTION ===
{trimmed_job}

=== RESUME TEXT ===
{trimmed_resume}

{RESPONSE_SCHEMA_INSTRUCTIONS}
"""


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _extract_first_json_object(text: str) -> str:
    """Fallback: grab the substring between the first '{' and the matching last '}'."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("No JSON object found in model response")
    return text[start : end + 1]


def _parse_json_response(raw_text: str) -> dict:
    cleaned = _strip_code_fences(raw_text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        candidate = _extract_first_json_object(cleaned)
        return json.loads(candidate)  # let this raise if still broken


def _call_ollama(messages: list) -> str:
    """
    Calls the local Ollama server's /api/chat endpoint.
    Docs: https://github.com/ollama/ollama/blob/main/docs/api.md
    """
    url = f"{OLLAMA_BASE_URL}/api/chat"
    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        # Nudges some models to actually emit raw JSON.
        "format": "json",
        "options": {"temperature": 0.1},
    }

    try:
        resp = requests.post(url, json=payload, timeout=180)
    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            "Could not reach Ollama at "
            f"{OLLAMA_BASE_URL}. Is Ollama installed and running? "
            f"Try running 'ollama run {MODEL}' once "
            "to confirm it works, then retry."
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            "Ollama took too long to respond. The model may still be "
            "loading into memory — try again in a few seconds."
        ) from exc

    if resp.status_code == 404:
        raise RuntimeError(
            f"Model '{MODEL}' not found. Pull it first with: ollama pull {MODEL}"
        )
    if resp.status_code != 200:
        raise RuntimeError(f"Ollama returned an error ({resp.status_code}): {resp.text}")

    data = resp.json()
    return data.get("message", {}).get("content", "")


_REQUIRED_DEFAULTS = {
    "match_score": 0,
    "score_breakdown": {"skills_match": 0, "experience_match": 0, "keyword_match": 0},
    "matched_skills": [],
    "missing_skills": [],
    "summary": "The model's response was incomplete, so this summary could not be generated.",
    "strengths": [],
    "resume_suggestions": [],
    "estimated_ats_pass": False,
}


def _fill_defaults(result: dict) -> dict:
    """
    Small models sometimes drop fields or return the wrong type. This backfills
    anything missing/wrong-typed with a safe default so the frontend never
    crashes on a KeyError or type mismatch — instead you just see a blank/zero
    value for that one field.
    """
    filled = dict(result) if isinstance(result, dict) else {}

    for key, default in _REQUIRED_DEFAULTS.items():
        if key not in filled or type(filled[key]) is not type(default):
            filled[key] = default

    breakdown_defaults = _REQUIRED_DEFAULTS["score_breakdown"]
    breakdown = filled.get("score_breakdown") or {}
    if not isinstance(breakdown, dict):
        breakdown = {}
    for key, default in breakdown_defaults.items():
        if key not in breakdown or not isinstance(breakdown[key], (int, float)):
            breakdown[key] = default
    filled["score_breakdown"] = breakdown

    return filled


def analyze_resume(resume_text: str, job_description: str) -> dict:
    """
    Calls the local LLM and returns a parsed dict matching the schema above.
    Raises RuntimeError with a friendly message on any failure.

    Small models like tinyllama occasionally return malformed JSON. To handle
    that without failing the whole request:
      1. Try to parse the first response.
      2. If parsing fails, send the broken output back to the model with a
         short "fix this" instruction and try once more (MAX_JSON_RETRIES).
      3. If it still fails, raise a clear error.
      4. On success, backfill any missing/malformed fields with safe defaults.
    """
    prompt = build_prompt(resume_text, job_description)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    last_error = None
    raw_text = ""

    for attempt in range(MAX_JSON_RETRIES + 1):
        raw_text = _call_ollama(messages)

        try:
            result = _parse_json_response(raw_text)
            return _fill_defaults(result)
        except Exception as exc:
            last_error = exc
            if attempt < MAX_JSON_RETRIES:
                # Give the model a chance to fix its own broken JSON.
                messages.append({"role": "assistant", "content": raw_text})
                messages.append({
                    "role": "user",
                    "content": (
                        "That was not valid JSON. Respond again with ONLY a "
                        "single valid JSON object matching the schema above. "
                        "No markdown, no commentary, no extra text."
                    ),
                })

    raise RuntimeError(
        f"Model did not return valid JSON after {MAX_JSON_RETRIES + 1} "
        f"attempt(s): {last_error}"
    )
