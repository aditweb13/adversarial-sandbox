"""Generate bounded PDF summaries from the append-only episode log."""

from __future__ import annotations

import io
import json
import statistics
from collections import Counter, deque
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


OUTCOMES = ("neutralized", "corrupted", "timeout")
AGENTS = ("hunter_1", "hunter_2", "malware")
OUTCOME_COLORS = {
    "neutralized": "#2ecc71",
    "corrupted": "#e74c3c",
    "timeout": "#f39c12",
}
AGENT_COLORS = {
    "hunter_1": "#4ecdc4",
    "hunter_2": "#45b7d1",
    "malware": "#ff6b6b",
}


def _read_recent_episodes(log_path: Path, limit: int) -> list[dict[str, Any]]:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("Episode limit must be a positive integer.")
    if not log_path.is_file():
        raise FileNotFoundError("Episode log not found: %s" % log_path)

    recent: deque[dict[str, Any]] = deque(maxlen=limit)
    with log_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("record must be a JSON object")
                if not isinstance(row.get("episode"), int) or isinstance(row.get("episode"), bool):
                    raise ValueError("episode must be an integer")
                if row.get("outcome") not in OUTCOMES:
                    raise ValueError("outcome is missing or unsupported")
                if not isinstance(row.get("duration_steps"), int) or row["duration_steps"] < 0:
                    raise ValueError("duration_steps must be a non-negative integer")
                for agent in AGENTS:
                    if agent not in row.get("total_rewards", {}) or agent not in row.get("epsilon_values", {}):
                        raise ValueError("reward or epsilon value is missing for %s" % agent)
                    float(row["total_rewards"][agent])
                    float(row["epsilon_values"][agent])
            except (json.JSONDecodeError, TypeError, KeyError, ValueError) as exc:
                raise ValueError("Invalid episode record at line %d: %s" % (line_number, exc)) from exc
            recent.append(row)

    if not recent:
        raise ValueError("Episode log contains no records to analyze.")
    return list(recent)


def _paragraph(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(text), style)


def _table(
    headers: list[str],
    rows: list[list[str]],
    widths: list[float],
    header_style: ParagraphStyle,
    cell_style: ParagraphStyle,
) -> Table:
    data = [[_paragraph(value, header_style) for value in headers]]
    data.extend([[_paragraph(str(value), cell_style) for value in row] for row in rows])
    result = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT", splitByRow=1)
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17324D")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5DF")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF3F7")]),
    ]))
    return result


def _rolling_mean(values: list[float], window: int) -> list[float]:
    result: list[float] = []
    running = 0.0
    for index, value in enumerate(values):
        running += value
        if index >= window:
            running -= values[index - window]
        result.append(running / min(index + 1, window))
    return result


def _chart(rows: list[dict[str, Any]], chart_type: str) -> io.BytesIO:
    figure = Figure(figsize=(7.1, 2.45), dpi=145)
    axis = figure.subplots()
    record_order = list(range(1, len(rows) + 1))
    window = min(50, len(rows))

    if chart_type == "outcomes":
        outcomes = [row["outcome"] for row in rows]
        for outcome in OUTCOMES:
            share = _rolling_mean(
                [1.0 if value == outcome else 0.0 for value in outcomes],
                window,
            )
            axis.plot(
                record_order,
                [value * 100 for value in share],
                label=outcome.title(),
                color=OUTCOME_COLORS[outcome],
                linewidth=1.5,
            )
        axis.set_title("Rolling outcome share (last %d episodes)" % window)
        axis.set_ylabel("Share (%)")
        axis.set_ylim(0, 100)
    else:
        for agent in AGENTS:
            rewards = [float(row["total_rewards"][agent]) for row in rows]
            axis.plot(
                record_order,
                _rolling_mean(rewards, window),
                label=agent.replace("_", " ").title(),
                color=AGENT_COLORS[agent],
                linewidth=1.5,
            )
        axis.axhline(0, color="#566575", linewidth=0.7)
        axis.set_title("Rolling mean total reward (last %d episodes)" % window)
        axis.set_ylabel("Mean reward")

    axis.set_xlabel("Selected log record order")
    axis.grid(alpha=0.25)
    axis.legend(ncol=3, fontsize=7, loc="best")
    figure.tight_layout()
    stream = io.BytesIO()
    FigureCanvasAgg(figure).print_png(stream)
    stream.seek(0)
    return stream


def generate_episode_report(
    log_path: Path,
    output_dir: Path,
    episode_limit: int,
) -> Path:
    """Write a PDF for the most recent ``episode_limit`` log records."""
    rows = _read_recent_episodes(log_path, episode_limit)
    outcomes = Counter(row["outcome"] for row in rows)
    durations = [row["duration_steps"] for row in rows]
    duplicate_ids = len(rows) - len({row["episode"] for row in rows})
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir.resolve() / ("episode_outcome_report_%s.pdf" % timestamp)

    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=20, leading=24, textColor=colors.HexColor("#17324D"),
        alignment=0, spaceAfter=8,
    )
    section = ParagraphStyle(
        "ReportSection", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=11, leading=14, textColor=colors.HexColor("#245B83"),
        spaceBefore=8, spaceAfter=5, keepWithNext=True,
    )
    body = ParagraphStyle(
        "ReportBody", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=8.5, leading=11.5, textColor=colors.HexColor("#202A34"),
        spaceAfter=5,
    )
    small = ParagraphStyle(
        "ReportSmall", parent=body, fontSize=7.3, leading=9.5,
        textColor=colors.HexColor("#566575"),
    )
    head_cell = ParagraphStyle(
        "ReportHeadCell", parent=body, fontName="Helvetica-Bold",
        fontSize=7.5, leading=9, textColor=colors.white,
    )
    cell = ParagraphStyle(
        "ReportCell", parent=body, fontSize=7.5, leading=9.5,
    )

    start_id = rows[0]["episode"]
    end_id = rows[-1]["episode"]
    reward_rows = []
    for agent in AGENTS:
        rewards = [float(row["total_rewards"][agent]) for row in rows]
        epsilons = [float(row["epsilon_values"][agent]) for row in rows]
        reward_rows.append([
            agent.replace("_", " ").title(),
            "%.3f" % statistics.mean(rewards),
            "%.3f" % statistics.median(rewards),
            "%.3f to %.3f" % (epsilons[0], epsilons[-1]),
        ])

    outcome_rows = []
    for outcome in OUTCOMES:
        matching_durations = [
            row["duration_steps"] for row in rows if row["outcome"] == outcome
        ]
        count = outcomes.get(outcome, 0)
        outcome_rows.append([
            outcome.title(),
            str(count),
            "%.1f%%" % (count * 100 / len(rows)),
            ("%.1f" % statistics.mean(matching_durations)) if matching_durations else "n/a",
        ])
    outcome_rows.append(["All logged records", str(len(rows)), "100.0%", "%.1f" % statistics.mean(durations)])

    story = [
        _paragraph("Episode Outcome Analysis", title),
        _paragraph(
            "Generated %s for the requested latest %d records; %d were available."
            % (datetime.now().strftime("%Y-%m-%d %H:%M"), episode_limit, len(rows)),
            body,
        ),
        _paragraph(
            "Episode IDs in selected records: %d to %d. This report analyzes log "
            "records in append order; repeated episode IDs are counted as separate "
            "records because different runs may restart numbering."
            % (start_id, end_id),
            body,
        ),
        _paragraph("Outcome summary", section),
        _table(
            ["Outcome", "Count", "Share", "Mean duration (steps)"],
            outcome_rows,
            [45 * mm, 28 * mm, 30 * mm, 62 * mm],
            head_cell,
            cell,
        ),
        Spacer(1, 5 * mm),
        _paragraph(
            "Episode duration: mean %.1f steps, median %d, minimum %d, maximum %d."
            % (
                statistics.mean(durations),
                statistics.median(durations),
                min(durations),
                max(durations),
            ),
            body,
        ),
        _paragraph("Agent rewards and exploration", section),
        _table(
            ["Agent", "Mean total reward", "Median total reward", "Epsilon first to last"],
            reward_rows,
            [38 * mm, 43 * mm, 43 * mm, 41 * mm],
            head_cell,
            cell,
        ),
        Spacer(1, 5 * mm),
        _paragraph("Rolling outcome rates", section),
        Image(_chart(rows, "outcomes"), width=174 * mm, height=60 * mm),
        _paragraph(
            "Each point uses up to the latest 50 selected records. A rising "
            "outcome line means that label occurred more often in the recent "
            "window; it is descriptive, not proof of policy improvement.",
            small,
        ),
        _paragraph("Rolling reward", section),
        Image(_chart(rows, "rewards"), width=174 * mm, height=60 * mm),
        _paragraph(
            "Reward values are per-episode totals. Compare an agent with its own "
            "history; hunter and malware rewards have opposing objectives.",
            small,
        ),
        _paragraph("Interpretation and limitations", section),
        _paragraph(
            "These figures summarize only the selected episode records. The log "
            "does not store a run identifier or mode, so a selection can combine "
            "training, frozen, and learning runs. The environment currently labels "
            "an episode neutralized when a hunter and malware share a node, whether "
            "or not the explicit neutralize action was selected. Treat that label "
            "as a simulation outcome, not a validated detection success rate.",
            body,
        ),
        _paragraph(
            "Generated from %s. Repeated episode IDs in the selected records: %d. "
            "Review the run context and implementation semantics before drawing "
            "causal or real-world conclusions."
            % (log_path.as_posix(), duplicate_ids),
            small,
        ),
    ]

    document = SimpleDocTemplate(
        str(report_path),
        pagesize=A4,
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title="Episode Outcome Analysis",
        author="MARL Sandbox Dashboard",
    )
    document.build(story)
    return report_path
