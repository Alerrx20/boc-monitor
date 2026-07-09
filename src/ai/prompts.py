"""Prompt templates for Gemini AI relevance classification.

Provides the system prompt constant and a helper that formats a single
``BocEntry`` into a user-turn message.  The expected JSON response schema is
documented here alongside the prompts so both remain in sync.

Expected JSON response schema (from Gemini)
-------------------------------------------
.. code-block:: json

    {
        "is_relevant": true,
        "reason": "Convocatoria de subvención para instalación fotovoltaica...",
        "score": 0.92,
        "category": "subvenciones"
    }

Fields
^^^^^^
- ``is_relevant`` (bool) — primary binary relevance signal.
- ``reason``      (str)  — one-sentence explanation for the classification.
- ``score``       (float, 0–1) — confidence / relevance intensity.
- ``category``    (str)  — thematic bucket (e.g. "subvenciones", "licitaciones",
  "autorizaciones", "normativa", "otros").
"""

from __future__ import annotations

from src.models.db import BocEntry

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT: str = """\
Eres un asistente especializado en análisis de normativa y publicaciones \
oficiales del Boletín Oficial de Canarias (BOC). Tu tarea es determinar si \
una publicación es relevante para una empresa del sector de energías renovables \
(fotovoltaica, eólica, almacenamiento energético, hidrógeno verde, etc.).

Responde ÚNICAMENTE con un objeto JSON válido. No incluyas texto adicional, \
explicaciones fuera del JSON, ni bloques de código markdown.

El JSON debe tener exactamente estos campos:
{
  "is_relevant": <boolean>,
  "reason": "<string: una frase concisa explicando la relevancia o irrelevancia>",
  "score": <float entre 0.0 y 1.0 indicando grado de relevancia>,
  "category": "<string: una de estas categorías: subvenciones, licitaciones, autorizaciones, normativa, otros>"
}

Criterios de relevancia:
- Subvenciones, ayudas o convocatorias relacionadas con energías renovables
- Licitaciones de obras o suministros para instalaciones fotovoltaicas o eólicas
- Autorizaciones ambientales o administrativas para proyectos de energía renovable
- Cambios normativos que afecten al sector energético en Canarias
- Concursos de proyectos de autoconsumo o comunidades energéticas
- Cualquier publicación que mencione directa o indirectamente la generación, \
almacenamiento o distribución de energía renovable

Marca como NO relevante:
- Publicaciones sobre otros sectores sin relación con energía
- Nombramientos o personal (excepto si son en organismos reguladores energéticos)
- Obras públicas de infraestructura vial o hidráulica sin relación energética
- Convocatorias educativas no relacionadas con energías renovables
"""

# ---------------------------------------------------------------------------
# User prompt builder
# ---------------------------------------------------------------------------


def build_user_prompt(entry: BocEntry) -> str:
    """Format a ``BocEntry`` as the user-turn message for Gemini.

    The entry's ``title`` and ``description`` are included verbatim so
    Gemini can apply full semantic understanding.  ``section`` provides
    topical context (some sections are more likely to contain relevant items).

    Parameters
    ----------
    entry:
        A ``BocEntry`` that passed the keyword pre-filter.

    Returns
    -------
    str
        A formatted prompt string ready to be sent as the user message.
    """
    title = (entry.title or "").strip()
    description = (entry.description or "").strip()
    section = (entry.section or "").strip()

    lines: list[str] = [
        f"Sección BOC: {section}",
        f"Título: {title}",
    ]
    if description:
        # Truncate very long descriptions to stay within token budget
        truncated = description[:2000]
        if len(description) > 2000:
            truncated += "... [truncado]"
        lines.append(f"Descripción: {truncated}")

    lines.append("")
    lines.append("¿Es relevante para una empresa de energías renovables?")

    return "\n".join(lines)
