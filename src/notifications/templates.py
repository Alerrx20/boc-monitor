"""HTML digest email template for the BOC Monitor daily notification.

Renders a clean, readable HTML email that:
- Lists relevant BOC entries grouped by category
- Shows AI classification reasons for ``method="ai"`` entries
- Flags keyword-only entries with a Spanish-language notice
- Displays a quota-exhaustion banner when any keyword-only entries exist
- Renders ``pub_date=None`` as "Fecha desconocida"
- Truncates at 50 entries with a "... and N more" footer

Usage::

    from src.notifications.templates import render_digest_html

    html = render_digest_html(
        entries=relevant_entries,
        checks=relevance_checks,
        date=date.today(),
        has_quota_warning=True,
    )
"""

from __future__ import annotations

import datetime as dt
import html as html_module
from collections import defaultdict

from src.ai.classifier import ClassificationResult
from src.models.db import BocEntry

# Maximum number of entries to render before adding a "… and N more" footer
MAX_ENTRIES = 50

# Spanish month names for human-friendly date formatting
_MONTHS_ES = (
    "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
)


def _format_date(d: dt.date | dt.datetime | None) -> str:
    """Return a Spanish-language date string, or "Fecha desconocida" for None.

    Parameters
    ----------
    d:
        A ``date``, ``datetime``, or ``None``.

    Returns
    -------
    str
        e.g. "9 de julio de 2026" or "Fecha desconocida".
    """
    if d is None:
        return "Fecha desconocida"
    try:
        day = d.day
        month = _MONTHS_ES[d.month - 1]
        year = d.year
        return f"{day} de {month} de {year}"
    except (AttributeError, IndexError):
        return "Fecha desconocida"


def _e(text: str | None) -> str:
    """HTML-escape a string (returns empty string for None).

    Parameters
    ----------
    text:
        Raw string to escape.

    Returns
    -------
    str
        HTML-safe string.
    """
    return html_module.escape(str(text or ""), quote=True)


def render_digest_html(
    entries: list[BocEntry],
    checks: list[ClassificationResult],
    date: dt.date,
    has_quota_warning: bool = False,
) -> str:
    """Render the daily digest as a self-contained HTML email.

    Parameters
    ----------
    entries:
        Relevant ``BocEntry`` objects to include in the digest.
        Only entries whose corresponding check has ``is_relevant=True`` should
        be passed — this function does not re-filter.
    checks:
        Classification results parallel to *entries* (same order expected).
        Internally indexed by ``entry_id`` for O(1) lookup.
    date:
        The run date (used in the email subject line and header).
    has_quota_warning:
        When ``True``, a banner notice is rendered explaining that some
        entries could not be AI-classified due to quota exhaustion.

    Returns
    -------
    str
        Complete HTML document suitable for use as a Resend email body.
    """
    # Index checks by entry_id for O(1) lookup during rendering
    checks_by_id: dict[int, ClassificationResult] = {
        c.entry_id: c for c in checks if c.entry_id is not None
    }

    date_str = _format_date(date)
    total = len(entries)

    # Apply truncation cap
    truncated_count = max(0, total - MAX_ENTRIES)
    visible_entries = entries[:MAX_ENTRIES]

    # Group visible entries by category for organised rendering
    by_category: dict[str, list[tuple[BocEntry, ClassificationResult | None]]] = defaultdict(list)
    for entry in visible_entries:
        check = checks_by_id.get(entry.id)  # type: ignore[arg-type]
        cat = (check.category if check and check.category else "otros").lower()
        by_category[cat].append((entry, check))

    # Sort categories: named ones first (alphabetical), then "otros"
    sorted_categories = sorted(
        by_category.keys(),
        key=lambda c: (c == "otros", c),
    )

    # ── Compose HTML ──────────────────────────────────────────────────────────
    parts: list[str] = []

    parts.append(_render_header(date_str, total))

    if has_quota_warning:
        kw_only_count = sum(
            1 for c in checks if c.method == "keyword-only"
        )
        parts.append(_render_quota_banner(kw_only_count))

    # Entry sections
    for category in sorted_categories:
        cat_entries = by_category[category]
        parts.append(_render_category_section(category, cat_entries))

    # Truncation footer
    if truncated_count > 0:
        parts.append(_render_truncation_footer(truncated_count))

    parts.append(_render_footer(date_str))

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Private rendering helpers
# ---------------------------------------------------------------------------


def _render_header(date_str: str, total: int) -> str:
    """Render the email DOCTYPE, <head>, and top-of-body header block."""
    return f"""\
<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>BOC Monitor — {_e(date_str)}</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: #f5f5f5;
      margin: 0;
      padding: 20px;
      color: #333;
    }}
    .container {{
      max-width: 680px;
      margin: 0 auto;
      background: #ffffff;
      border-radius: 8px;
      overflow: hidden;
      box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }}
    .header {{
      background: #1a7340;
      color: #ffffff;
      padding: 24px 32px;
    }}
    .header h1 {{
      margin: 0 0 4px 0;
      font-size: 20px;
      font-weight: 700;
    }}
    .header p {{
      margin: 0;
      font-size: 13px;
      opacity: 0.85;
    }}
    .content {{
      padding: 24px 32px;
    }}
    .category-title {{
      font-size: 14px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: #1a7340;
      border-bottom: 2px solid #e8f5ee;
      padding-bottom: 6px;
      margin: 24px 0 12px 0;
    }}
    .entry {{
      padding: 12px 0;
      border-bottom: 1px solid #f0f0f0;
    }}
    .entry:last-child {{
      border-bottom: none;
    }}
    .entry-title a {{
      font-size: 15px;
      font-weight: 600;
      color: #1a5276;
      text-decoration: none;
    }}
    .entry-title a:hover {{
      text-decoration: underline;
    }}
    .entry-meta {{
      font-size: 12px;
      color: #888;
      margin-top: 4px;
    }}
    .entry-reason {{
      font-size: 13px;
      color: #555;
      margin-top: 6px;
      font-style: italic;
    }}
    .entry-keyword-only {{
      font-size: 12px;
      color: #b7770d;
      margin-top: 6px;
      background: #fef9e7;
      padding: 4px 8px;
      border-radius: 4px;
      display: inline-block;
    }}
    .score-badge {{
      display: inline-block;
      background: #e8f5ee;
      color: #1a7340;
      font-size: 11px;
      font-weight: 700;
      padding: 2px 6px;
      border-radius: 3px;
      margin-left: 6px;
    }}
    .banner-warning {{
      background: #fef9e7;
      border: 1px solid #f0c040;
      border-radius: 6px;
      padding: 12px 16px;
      margin: 16px 0;
      font-size: 13px;
      color: #7d5a00;
    }}
    .banner-warning strong {{
      display: block;
      margin-bottom: 4px;
    }}
    .truncation-note {{
      text-align: center;
      color: #888;
      font-size: 13px;
      padding: 16px 0;
      border-top: 1px solid #f0f0f0;
      margin-top: 16px;
    }}
    .footer {{
      background: #f8f8f8;
      border-top: 1px solid #eee;
      padding: 16px 32px;
      font-size: 12px;
      color: #999;
      text-align: center;
    }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <h1>📋 BOC Monitor — Resumen del día</h1>
      <p>{_e(date_str)} · {total} entrada{'s' if total != 1 else ''} relevante{'s' if total != 1 else ''}</p>
    </div>
    <div class="content">"""


def _render_quota_banner(kw_only_count: int) -> str:
    """Render the AI quota exhaustion warning banner."""
    return f"""\
      <div class="banner-warning">
        <strong>⚠️ Aviso: cuota de IA agotada</strong>
        {_e(str(kw_only_count))} entrada{'s' if kw_only_count != 1 else ''} incluida{'s' if kw_only_count != 1 else ''} mediante coincidencia de palabras clave únicamente (sin clasificación IA).
      </div>"""


def _render_category_section(
    category: str,
    cat_entries: list[tuple[BocEntry, ClassificationResult | None]],
) -> str:
    """Render a single category block with all its entries."""
    category_display = category.replace("_", " ").capitalize()
    lines: list[str] = [
        f'      <div class="category-title">{_e(category_display)}</div>',
    ]
    for entry, check in cat_entries:
        lines.append(_render_entry(entry, check))
    return "\n".join(lines)


def _render_entry(entry: BocEntry, check: ClassificationResult | None) -> str:
    """Render a single BOC entry as an HTML block."""
    title = entry.title or "(sin título)"
    link = entry.link or "#"
    pub_date_str = _format_date(entry.pub_date)
    section_display = (entry.section or "").replace("_", " ").capitalize()

    # Build score badge if AI scored the entry
    score_html = ""
    if check and check.method == "ai" and check.score is not None:
        pct = int(round(check.score * 100))
        score_html = f'<span class="score-badge">{pct}%</span>'

    # Reason / keyword-only flag
    reason_html = ""
    if check and check.method == "ai" and check.reason:
        reason_html = f'<div class="entry-reason">💡 {_e(check.reason)}</div>'
    elif check and check.method == "keyword-only":
        reason_html = (
            '<div class="entry-keyword-only">'
            "(incluido por coincidencia de palabras clave — sin clasificación IA)"
            "</div>"
        )

    return f"""\
      <div class="entry">
        <div class="entry-title">
          <a href="{_e(link)}" target="_blank">{_e(title)}</a>{score_html}
        </div>
        <div class="entry-meta">{_e(section_display)} · {_e(pub_date_str)}</div>
        {reason_html}
      </div>"""


def _render_truncation_footer(truncated_count: int) -> str:
    """Render the truncation notice when more than MAX_ENTRIES entries exist."""
    return f"""\
      <div class="truncation-note">
        … y {truncated_count} entrada{'s' if truncated_count != 1 else ''} más no mostrada{'s' if truncated_count != 1 else ''}.
        Consulta la base de datos para el listado completo.
      </div>"""


def _render_footer(date_str: str) -> str:
    """Render the closing footer, </div> tags and </body>."""
    return f"""\
    </div><!-- /content -->
    <div class="footer">
      Generado automáticamente por BOC Monitor · {_e(date_str)}<br>
      Para dejar de recibir este correo, desactiva el workflow en GitHub Actions.
    </div>
  </div><!-- /container -->
</body>
</html>"""
