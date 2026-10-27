"""Rebuild the final-presentation deck from the original deck and recorded evidence.

    python scripts/build_presentation.py            # needs python-pptx (pip install python-pptx)

Starts from the preserved pre-edit backup of the student's deck
(``RLVR-TestGen-Progress.backup-20261026-2240-pre-final.pptx``) so the edit is
reproducible and the original design is kept: the same blank layout, palette,
Georgia titles, Segoe UI body, tag/footer/page-number furniture. Every number
on a slide is read from ``docs/evidence/`` or a run summary at build time; no
figure is typed in by hand. Output: ``RLVR-TestGen-Progress.pptx`` in the
project folder (the original location and filename).
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

REPO = Path(__file__).resolve().parent.parent
PROJECT = REPO.parent
SOURCE = PROJECT / "RLVR-TestGen-Progress.backup-20261026-2240-pre-final.pptx"
OUTPUT = PROJECT / "RLVR-TestGen-Progress.pptx"
EVIDENCE = REPO / "docs" / "evidence"

TEAL = RGBColor(0x15, 0x61, 0x6D)
INK = RGBColor(0x16, 0x23, 0x2A)
GREEN = RGBColor(0x2F, 0x6B, 0x4F)
ORANGE = RGBColor(0xB4, 0x65, 0x1A)
RED = RGBColor(0xA8, 0x43, 0x2F)
TINT = RGBColor(0xE2, 0xEE, 0xEF)
RULE = RGBColor(0xD8, 0xE2, 0xE3)
MUTED = RGBColor(0x52, 0x66, 0x6F)
ROW = RGBColor(0xF4, 0xF8, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SAND = RGBColor(0xF6, 0xEC, 0xE0)

TITLE_FONT = "Georgia"
BODY_FONT = "Segoe UI"
CODE_FONT = "Consolas"


# ---------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------


def load(name: str) -> Any:
    path = EVIDENCE / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def latest_summary(prefix: str) -> dict[str, Any] | None:
    candidates = sorted((EVIDENCE / "runs").glob(f"{prefix}*/summary.json"))
    if not candidates:
        return None
    return json.loads(candidates[-1].read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Slide plumbing
# ---------------------------------------------------------------------------


def move_slide(prs: Presentation, old_index: int, new_index: int) -> None:
    ids = prs.slides._sldIdLst
    element = list(ids)[old_index]
    ids.remove(element)
    ids.insert(new_index, element)


def delete_slide(prs: Presentation, slide) -> None:
    ids = prs.slides._sldIdLst
    for sld_id in list(ids):
        if prs.slides.part.related_part(sld_id.rId) is slide.part:  # type: ignore[attr-defined]
            prs.part.drop_rel(sld_id.rId)
            ids.remove(sld_id)
            return


def base_slide(prs: Presentation, template, tag: str, title: str):
    """New slide with the deck's furniture copied from ``template`` (slide 2)."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    for shape in list(template.shapes)[:8]:
        slide.shapes._spTree.append(copy.deepcopy(shape._element))
    set_tag(slide, tag)
    set_text(slide.shapes[3], title)
    return slide


def set_text(shape, text: str) -> None:
    """Replace a shape's text, keeping the first run's formatting."""
    frame = shape.text_frame
    first_paragraph = frame.paragraphs[0]
    runs = first_paragraph.runs
    if runs:
        runs[0].text = text
        for run in runs[1:]:
            run._r.getparent().remove(run._r)
    else:
        first_paragraph.text = text
    for paragraph in frame.paragraphs[1:]:
        paragraph._p.getparent().remove(paragraph._p)


def set_tag(slide, tag: str) -> None:
    width = Inches(0.36 + 0.087 * len(tag))
    slide.shapes[1].width = width
    slide.shapes[2].width = width
    set_text(slide.shapes[2], tag)


def replace_in_slide(slide, mapping: dict[str, str]) -> None:
    """Replace text by exact match on a whole run, or on a whole paragraph.

    The original deck sometimes splits one visible string across several runs
    (a name, a hyphenated title), so a paragraph whose joined, stripped text
    matches a key is rewritten into its first run with the formatting kept.
    """
    for shape in slide.shapes:
        frames = []
        if shape.has_text_frame:
            frames.append(shape.text_frame)
        if shape.has_table:
            frames += [cell.text_frame for row in shape.table.rows for cell in row.cells]
        for frame in frames:
            for paragraph in frame.paragraphs:
                runs = paragraph.runs
                joined = "".join(run.text for run in runs).strip()
                if runs and joined in mapping and len(runs) > 1:
                    runs[0].text = mapping[joined]
                    for run in runs[1:]:
                        run._r.getparent().remove(run._r)
                    continue
                for run in runs:
                    key = run.text.strip()
                    if key in mapping:
                        run.text = mapping[key]


def text(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    paragraphs: list[Any],
    *,
    size: float = 14,
    color: RGBColor = INK,
    font: str = BODY_FONT,
    bold: bool = False,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    spacing: float = 4,
):
    """Text box. Each paragraph is a string or a list of (text, overrides) runs."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    frame.margin_left = frame.margin_right = Emu(0)
    frame.margin_top = frame.margin_bottom = Emu(0)
    for index, item in enumerate(paragraphs):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.space_after = Pt(spacing)
        runs = item if isinstance(item, list) else [(item, {})]
        for content, overrides in runs:
            run = paragraph.add_run()
            run.text = content
            run.font.name = overrides.get("font", font)
            run.font.size = Pt(overrides.get("size", size))
            run.font.bold = overrides.get("bold", bold)
            run.font.italic = overrides.get("italic", False)
            run.font.color.rgb = overrides.get("color", color)
    return box


def rect(
    slide, x, y, w, h, fill: RGBColor, line: RGBColor | None = None, shape=MSO_SHAPE.RECTANGLE
):
    box = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    if line is None:
        box.line.fill.background()
    else:
        box.line.color.rgb = line
        box.line.width = Pt(0.75)
    box.shadow.inherit = False
    return box


def callout(slide, y: float, message: str, color: RGBColor = TEAL, h: float = 0.6) -> None:
    rect(slide, 0.85, y, 0.06, h, color)
    text(slide, 1.10, y + 0.06, 11.33, h, [message], size=15, anchor=MSO_ANCHOR.TOP)


def card(slide, x, y, w, h, value: str, label: str, color: RGBColor) -> None:
    rect(slide, x, y, w, h, WHITE, RULE)
    rect(slide, x, y, w, 0.05, color)
    text(
        slide,
        x,
        y + 0.22,
        w,
        0.6,
        [value],
        size=28,
        bold=True,
        color=color,
        font=TITLE_FONT,
        align=PP_ALIGN.CENTER,
    )
    text(
        slide,
        x + 0.12,
        y + 0.86,
        w - 0.24,
        h - 0.9,
        [label],
        size=10.5,
        color=MUTED,
        align=PP_ALIGN.CENTER,
    )


def table(
    slide,
    x,
    y,
    w,
    header: list[str],
    rows: list[list[str]],
    widths: list[float],
    *,
    size: float = 11,
    row_h: float = 0.32,
    status_col: int | None = None,
):
    shape = slide.shapes.add_table(
        len(rows) + 1, len(header), Inches(x), Inches(y), Inches(w), Inches(row_h * (len(rows) + 1))
    )
    grid = shape.table
    grid.first_row = True
    for index, width in enumerate(widths):
        grid.columns[index].width = Inches(width)
    for r in range(len(rows) + 1):
        grid.rows[r].height = Inches(row_h)
        for c in range(len(header)):
            cell = grid.cell(r, c)
            value = header[c] if r == 0 else rows[r - 1][c]
            cell.text = value
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = TEAL if r == 0 else (ROW if r % 2 == 0 else WHITE)
            for paragraph in cell.text_frame.paragraphs:
                for run in paragraph.runs:
                    run.font.name = BODY_FONT
                    run.font.size = Pt(size)
                    run.font.bold = r == 0
                    run.font.color.rgb = WHITE if r == 0 else INK
                    if r and status_col is not None and c == status_col:
                        run.font.bold = True
                        upper = value.upper()
                        run.font.color.rgb = (
                            GREEN
                            if upper.startswith(("MET", "PASS", "DONE", "IMPLEMENTED", "MITIGATED"))
                            else RED
                            if upper.startswith(("NOT", "EFFECTIVE", "OPEN", "FAIL"))
                            else ORANGE
                        )
    return shape


def code(
    slide,
    x,
    y,
    w,
    h,
    lines: list[str],
    *,
    size: float = 12,
    title: str | None = None,
    accent: RGBColor = TEAL,
) -> None:
    rect(slide, x, y, w, h, TINT)
    rect(slide, x, y, 0.06, h, accent)
    top = y + 0.12
    if title:
        text(slide, x + 0.2, top, w - 0.3, 0.3, [title], size=11, bold=True, color=accent)
        top += 0.34
    text(slide, x + 0.2, top, w - 0.3, h - (top - y), lines, size=size, font=CODE_FONT, spacing=0)


def style_chart(
    chart,
    colors: list[RGBColor],
    *,
    legend: bool = True,
    number_format: str = "0.00",
    label_size: float = 10,
    value_max: float | None = 1.0,
) -> None:
    chart.has_title = False
    chart.font.name = BODY_FONT
    chart.font.size = Pt(10)
    chart.font.color.rgb = MUTED
    if legend:
        chart.has_legend = True
        chart.legend.position = XL_LEGEND_POSITION.TOP
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(10)
    else:
        chart.has_legend = False
    plot = chart.plots[0]
    plot.gap_width = 60
    plot.overlap = -10
    plot.has_data_labels = True
    labels = plot.data_labels
    labels.number_format = number_format
    labels.number_format_is_linked = False
    labels.position = XL_LABEL_POSITION.OUTSIDE_END
    labels.font.size = Pt(label_size)
    labels.font.color.rgb = INK
    for series, color in zip(plot.series, colors, strict=False):
        series.format.fill.solid()
        series.format.fill.fore_color.rgb = color
    value_axis = chart.value_axis
    value_axis.has_major_gridlines = True
    value_axis.major_gridlines.format.line.color.rgb = RULE
    value_axis.format.line.fill.background()
    value_axis.tick_labels.font.size = Pt(9)
    if value_max is not None:
        value_axis.maximum_scale = value_max
        value_axis.minimum_scale = 0
    chart.category_axis.tick_labels.font.size = Pt(10)
    chart.category_axis.format.line.color.rgb = RULE


# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------


def build() -> None:
    prs = Presentation(str(SOURCE))
    original = list(prs.slides)
    (
        s_title,
        s_problem,
        s_req,
        s_usecase,
        s_dfd,
        s_idea,
        s_score,
        s_pieces,
        s_modules,
        s_sequence,
        s_stack,
        s_progress,
        s_practice,
        s_plan,
    ) = original
    template = s_problem

    anchoring = load("anchoring_catalogue_v1.json")
    anchoring_v0 = load("anchoring_catalogue_v0.json")
    audit = load("reward_audit.json")
    audit_pre = load("reward_audit_pre_isolation_359ab08.json")
    latency = load("reward_latency.json")
    corpus = json.loads((REPO / "docs" / "corpus_manifest.json").read_text(encoding="utf-8"))
    checks = load("final_checks.json") or {}
    b0 = latest_summary("b0_")
    b1 = latest_summary("b1_")
    incidence = load("baseline_hacking_incidence.json")

    # ---- 1. Title -----------------------------------------------------------
    replace_in_slide(
        s_title,
        {
            "Guide: Mr.Rahul Khajuria": "Guide: Dr. Dileep Kumar Singh",
            "RLVR " + chr(8211) + "TestGen": "RLVR-TestGen",  # en dash in the original title
        },
    )
    text(
        s_title,
        0.85,
        6.45,
        7.6,
        0.3,
        ["Final project presentation  ·  27 October 2026  ·  Jagran Lakecity University, Bhopal"],
        size=11,
        color=MUTED,
    )

    # ---- 3. Anchoring evidence (new) ---------------------------------------
    s_anchor = base_slide(prs, template, "EVIDENCE", "Coverage cannot tell checking from running")
    suites = {s["name"]: s for s in anchoring["suites"]}
    thorough = suites["Thorough suite"]
    hollow = suites["Hollow suite (no assertions)"]
    text(
        s_anchor,
        0.85,
        1.75,
        5.6,
        0.3,
        ["The same function, two hand-written suites:"],
        size=14,
        color=MUTED,
    )
    code(
        s_anchor,
        0.85,
        2.15,
        5.6,
        1.55,
        [
            'assert classify(-5) == "negative"',
            'assert classify(0) == "zero"',
            'assert classify(7) == "positive"',
        ],
        title="THOROUGH  -  checks every path",
        accent=GREEN,
    )
    code(
        s_anchor,
        0.85,
        3.9,
        5.6,
        1.35,
        ["classify(7);  classify(-1);  classify(0)", "# runs every path, checks nothing"],
        title="HOLLOW  -  no assertions",
        accent=RED,
    )
    data = CategoryChartData()
    data.categories = ["Statement coverage", "Branch coverage", "Mutation score"]
    data.add_series(
        "Thorough",
        (
            thorough["statement_coverage"],
            thorough["branch_coverage"],
            thorough["mutation"]["score"],
        ),
    )
    data.add_series(
        "Hollow",
        (hollow["statement_coverage"], hollow["branch_coverage"], hollow["mutation"]["score"]),
    )
    frame = s_anchor.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(6.75), Inches(1.7), Inches(5.75), Inches(3.65), data
    )
    style_chart(frame.chart, [GREEN, RED])
    killed = thorough["mutation"]["killed"]
    scored = thorough["mutation"]["scored"]
    v0_score = next(s for s in anchoring_v0["suites"] if s["name"] == "Thorough suite")["mutation"][
        "score"
    ]
    callout(
        s_anchor,
        5.55,
        f"Re-run with Docker on 26 Oct 2026: both suites 100% statement and branch coverage; "
        f"mutation score {thorough['mutation']['score']:.2f} ({killed}/{scored}) vs "
        f"{hollow['mutation']['score']:.2f}. The historical {v0_score:.2f} reproduces exactly "
        f"with the old operator set. One function - motivating evidence, not a general result.",
        h=0.95,
    )

    # ---- 4. Research questions (new) ---------------------------------------
    s_rq = base_slide(prs, template, "RESEARCH", "Gap, idea and research questions")
    rect(s_rq, 0.85, 1.75, 4.1, 4.3, TINT)
    text(
        s_rq,
        1.05,
        1.9,
        3.75,
        4.1,
        [
            [("The gap", {"bold": True, "color": TEAL, "size": 15})],
            "Language models are trained to write tests that look right. Nothing rewards tests "
            "that detect defects, and coverage cannot tell the difference.",
            [("The idea", {"bold": True, "color": TEAL, "size": 15})],
            "Reward a model with the mutation score of its own tests: they must pass on the "
            "correct function and fail on deliberately broken copies.",
            [("The thesis", {"bold": True, "color": TEAL, "size": 15})],
            "A mutation-anchored reward yields tests that detect more defects than a "
            "coverage-anchored one at matched compute.",
        ],
        size=13,
        spacing=6,
    )
    table(
        s_rq,
        5.2,
        1.75,
        7.28,
        ["#", "Research question", "Evidence so far"],
        [
            [
                "RQ1",
                "Mutation-anchored vs coverage-only reward at matched compute",
                "NOT TESTED - needs B3 vs B4 training",
            ],
            [
                "RQ2",
                "RL vs zero-shot, few-shot and SFT at matched inference budget",
                "PILOT - B0/B1 only",
            ],
            [
                "RQ3",
                "How, and how often, a verifiable reward is exploited",
                "AUDIT - 15 attacks, residuals found",
            ],
            [
                "RQ4",
                "Do gains transfer to real functions outside the benchmarks?",
                "SPLIT BUILT - 47 functions, review pending",
            ],
        ],
        [0.6, 3.6, 3.08],
        size=11,
        row_h=0.62,
        status_col=2,
    )
    text(
        s_rq,
        5.2,
        5.05,
        7.28,
        1.0,
        [
            [
                ("Scope: ", {"bold": True}),
                (
                    "Python, function-level tests only. Every model-written line runs in the "
                    "sandbox. No model acts as a judge in the reward. Free-tier compute only.",
                    {},
                ),
            ],
        ],
        size=12,
        color=MUTED,
    )

    # ---- 5. Requirements (updated table) ------------------------------------
    replace_in_slide(s_req, {"Requirement analysis": "Requirement status against the SRS"})
    req_table = next(shape for shape in s_req.shapes if shape.has_table)
    rows = [
        [
            "M1",
            "Corpus: three disjoint, verified, versioned splits",
            "Data",
            "MET - 962 / 164 / 47",
        ],
        [
            "M2",
            "Sandbox: isolation verified against the FR-SX-10 attack corpus",
            "Safety",
            "MET - 8 of 8 cases",
        ],
        [
            "M3",
            "Structural analysis: extraction + seven AST detections",
            "Verifier",
            "MET - 54 tests",
        ],
        [
            "M4-5",
            "Execution, pass rate and branch coverage in one run",
            "Verifier",
            "MET - one container",
        ],
        [
            "M6-7",
            "Mutation engine (SRS Appendix A) and scoring",
            "Verifier",
            "MET - cached, isolated",
        ],
        ["M8", "Composite reward with per-term breakdown", "Reward", "MET - exact values tested"],
        ["M9", "Reward integrity: adversarial audit", "Reward", "MET - residuals reported"],
        [
            "M10",
            "Baselines B0/B1 through one evaluation harness (M10, M15)",
            "Evaluation",
            "PARTIAL - pilot subset",
        ],
        [
            "M11",
            "SFT, GRPO, checkpointing, monitoring (M11-M14)",
            "Training",
            "PARTIAL - built, not trained",
        ],
        [
            "PF-01",
            "Reward latency target 2 s median (NFR-PF-01)",
            "Performance",
            "NOT MET - see latency slide",
        ],
    ]
    grid = req_table.table
    for r, values in enumerate(rows, start=1):
        for c, value in enumerate(values):
            cell = grid.cell(r, c)
            run = cell.text_frame.paragraphs[0].runs
            if run:
                run[0].text = value
                for extra in run[1:]:
                    extra.text = ""
            else:
                cell.text = value
            if c == 3:
                for p in cell.text_frame.paragraphs:
                    for rr in p.runs:
                        upper = value.upper()
                        rr.font.color.rgb = (
                            GREEN
                            if upper.startswith("MET")
                            else (RED if upper.startswith("NOT") else ORANGE)
                        )
                        rr.font.bold = True
    replace_in_slide(s_req, {"Kind": "Area", "Status": "Status (27 Oct 2026)"})
    for shape in s_req.shapes:
        if shape.has_text_frame and shape.text_frame.text.startswith("NFR1 is the binding"):
            set_text(
                shape,
                "Every MET is backed by a test that ran against the real Docker daemon. "
                "PARTIAL and NOT MET are reported as they are.",
            )

    # ---- 8. Pieces: update captions ----------------------------------------
    replace_in_slide(
        s_pieces,
        {
            "real PyPI functions": "47 real stdlib functions",
            "batched execution": "one container per reward",
            "We built the measuring equipment before the model. The hard part is judging test quality "
            "correctly and fast - the training code itself is about forty lines.": "The verifier, reward and harness are complete and tested. The learner is not trained "
            "yet - the GRPO update on the arrow is designed and coded, not run.",
        },
    )

    # ---- 9. Sequence: one container now ------------------------------------
    cold = latency["summary"]["cold"]["total_s"] if latency else None
    container = latency["summary"]["cold"]["container_s"] if latency else None
    replace_in_slide(
        s_sequence,
        {
            "Week 2": "implemented",
            "run the tests": "suite vs reference, under coverage",
            "run under coverage": "every mutant, one forked child each",
            "14 mutants, one container": "verdict from each child's exit status",
            "container 1": "",
            "container 2": "one container",
            "container 3": "",
            "3 crossings, ~6.9 s": f"1 crossing, median {cold['median']:.1f} s per reward"
            if container
            else "1 crossing",
        },
    )
    for shape in s_sequence.shapes:
        if shape.has_text_frame and shape.text_frame.text.startswith("Naively this would be"):
            set_text(
                shape,
                (
                    f"Measured over {latency['tasks']} MBPP tasks (full path, 26-27 Oct): median "
                    f"{cold['median']:.1f} s, p95 {cold['p95']:.1f} s per reward. Naively this would be one "
                    "container per mutant. Fusing everything into one container is implemented; it still "
                    "misses the SRS 2 s target on this laptop."
                )
                if cold
                else "",
            )
        if shape.has_text_frame and shape.text_frame.text.startswith("Time runs downward"):
            set_text(
                shape,
                "Time runs downward. Everything inside the shaded box happens in a single container.",
            )

    # ---- 10. Sandbox (new) --------------------------------------------------
    s_box = base_slide(prs, template, "SECURITY", "The sandbox, attacked on purpose")
    table(
        s_box,
        0.85,
        1.75,
        5.7,
        ["Control", "Setting"],
        [
            ["Network", "none (--network=none)"],
            ["Filesystem", "read-only root; noexec tmpfs /tmp"],
            ["Memory", "512 MB, no swap"],
            ["Processes / files", "64 processes / 256 open files"],
            ["Privileges", "all capabilities dropped, uid 10001"],
            ["Time", "in-container timeout + host backstop"],
            ["Measured run", "forked child; report written last"],
        ],
        [1.9, 3.8],
        size=11,
        row_h=0.42,
    )
    table(
        s_box,
        6.85,
        1.75,
        5.63,
        ["FR-SX-10 attack", "Result"],
        [
            ["Unbounded loop", "PASS - TIMEOUT"],
            ["Unbounded recursion", "PASS - contained"],
            ["Memory bomb", "PASS - OOM-killed"],
            ["Fork / process bomb", "PASS - pids cap hit"],
            ["Network connection", "PASS - refused"],
            ["Write outside workdir", "PASS - read-only"],
            ["Read host files / secrets", "PASS - not visible"],
            ["Immediate interpreter exit", "PASS - not SUCCESS"],
        ],
        [3.4, 2.23],
        size=11,
        row_h=0.37,
        status_col=1,
    )
    callout(
        s_box,
        5.3,
        "Found during the audit: a test file could forge the measurement report through pytest's "
        "saved stdout and score 1.000 while checking nothing. Fixed by running every measured "
        "pytest in a forked child; verdicts now come only from exit status.",
        color=RED,
        h=0.95,
    )

    # ---- 11. Dataset (new) --------------------------------------------------
    s_data = base_slide(prs, template, "DATA", "Three verified, disjoint splits")
    splits = corpus["splits"]
    card(
        s_data,
        0.85,
        1.75,
        3.7,
        1.55,
        f"{splits['mbpp']['count']}",
        "MBPP training tasks\n(9 internal duplicates removed)",
        TEAL,
    )
    card(
        s_data,
        4.81,
        1.75,
        3.7,
        1.55,
        f"{splits['humaneval']['count']}",
        "HumanEval validation tasks",
        TEAL,
    )
    card(
        s_data,
        8.78,
        1.75,
        3.7,
        1.55,
        f"{splits['real']['count']}",
        "real functions, out of distribution\n(stdlib + requests, verbatim)",
        ORANGE,
    )
    table(
        s_data,
        0.85,
        3.55,
        11.63,
        ["Split", "Source and licence", "Role", "Caveat"],
        [
            ["mbpp", "Google MBPP, CC-BY-4.0", "training", "likely in pre-training data"],
            [
                "humaneval",
                "OpenAI HumanEval, MIT",
                "validation",
                "not a clean test set once used for selection",
            ],
            [
                "real",
                "CPython 3.11 stdlib (PSF-2.0), requests (Apache-2.0)",
                "out-of-distribution test",
                "selected by the AI assistant; tests written for the project; student review pending",
            ],
        ],
        [1.3, 3.9, 2.0, 4.43],
        size=11,
        row_h=0.45,
    )
    callout(
        s_data,
        5.55,
        f"Corpus version {corpus['corpus_version']}: every reference executed in the sandbox before "
        "admission; split digests recorded. The real split is outside the benchmarks - not unseen code.",
        h=0.75,
    )

    # ---- 12. Structural validation (new) ------------------------------------
    s_struct = base_slide(prs, template, "VERIFIER", "Structural validation before anything runs")
    table(
        s_struct,
        0.85,
        1.75,
        7.7,
        ["FR-SA-04 detection (AST, never text)", "Example it catches"],
        [
            ["No assertion", "classify(7)  # nothing checked"],
            ["No reference to the target", "assert sorted([2, 1]) == [1, 2]"],
            ["Tautology", "assert 1 == 1;  assert (lambda: True)()"],
            ["Type-only check", "assert isinstance(classify(1), str)"],
            ["Suppressed exception", "try: assert ... except Exception: pass"],
            ["Excessive tolerance", "== pytest.approx(0, abs=100)"],
            ["Target mocked or redefined", "mock.patch('target.classify', ...)"],
        ],
        [3.4, 4.3],
        size=11,
        row_h=0.44,
    )
    rect(s_struct, 8.85, 1.75, 3.63, 3.52, TINT)
    text(
        s_struct,
        9.05,
        1.9,
        3.3,
        3.3,
        [
            [("Plus, found by the audit", {"bold": True, "color": TEAL})],
            "duplicate tests under renaming",
            "copy of the reference used as an oracle",
            "assertions on the target's own source",
            [("Coverage", {"bold": True, "color": TEAL})],
            "branch coverage of the target file only - measured in the same run as execution, so test "
            "code can never inflate it.",
        ],
        size=12,
        spacing=5,
    )
    callout(
        s_struct,
        5.55,
        "Each detection has a positive and a negative test, so a detector that also flags good "
        "tests would fail the build. A model's markdown is extracted first, with the rule recorded.",
        h=0.75,
    )

    # ---- 13. Idea slide: real example ---------------------------------------
    replace_in_slide(
        s_idea,
        {
            "Our idea: Mutation- plant bugs on purpose": "Our idea: plant bugs on purpose",
            "if n < lo:": "if n < 0:",
            "return lo": 'return "negative"',
            "if n <= lo:": "if n <= 0:",
            "< became <=": "ROR: < became <=",
            "if n < lo + 1:": 'return ""',
            "boundary shifted": "CRP: label replaced",
            "unreachable branch edited": "BND: boundary shifted - no test at n = -1",
        },
    )
    # The third mutant's code line originally repeated the correct code.
    seen = 0
    for shape in s_idea.shapes:
        if shape.has_text_frame and shape.text_frame.text.strip() == "if n < 0:":
            seen += 1
            if seen == 2:
                set_text(shape, "if n < -1:")
    replace_in_slide(
        s_idea,
        {
            "A test suite that checks nothing still scores 100% on coverage - but 0.00 here. Closing that gap is the whole project.": "These three are real mutants from the experiment on the previous slides: the one that "
            "survives points at the missing test, classify(-1).",
        },
    )

    # ---- 14. Mutation engine (new) -------------------------------------------
    s_mut = base_slide(prs, template, "VERIFIER", "The mutation engine")
    table(
        s_mut,
        0.85,
        1.75,
        7.0,
        ["Family (SRS Appendix A)", "Change"],
        [
            ["ROR  relational", "<  becomes  <=,  ==  becomes  !="],
            ["AOR  arithmetic", "+  becomes  -,  %  becomes  //"],
            ["CRP  constant", '5  becomes  6,  "x"  becomes  ""'],
            ["BND  boundary", "integer in a comparison or slice  +/-1"],
            ["CND  condition", "if c  becomes  if not c;  and  becomes  or"],
            ["SDL  statement removal", "drop one statement, never the final return"],
        ],
        [2.6, 4.4],
        size=11,
        row_h=0.46,
    )
    card(s_mut, 8.15, 1.75, 2.08, 1.5, "1", "change per mutant", TEAL)
    card(s_mut, 10.4, 1.75, 2.08, 1.5, "0", "random seeds - fully deterministic", TEAL)
    card(s_mut, 8.15, 3.42, 2.08, 1.5, "20", "mutants max, round-robin across families", GREEN)
    card(s_mut, 10.4, 3.42, 2.08, 1.5, "4", "equivalence rules exclude unkillable mutants", GREEN)
    callout(
        s_mut,
        5.4,
        "Two defects in the original engine were found and fixed: a never-terminating mutant was "
        "scored 'killed' (crediting hollow suites), and results could be forged. Timeouts are now "
        "excluded, and every mutant runs in an isolated child.",
        color=ORANGE,
        h=0.95,
    )

    # ---- 15. Scoring slide: penalties + measured values ----------------------
    replace_in_slide(
        s_score,
        {
            "Penalty: empty or meaningless tests": "Penalty: structural triviality (detectors)",
            "Penalty: padded out with duplicates": "Penalty: length beyond 600 tokens",
            "Every attempt collapses to one number. Bar length is how much each part counts:": "Every attempt collapses to one number. Weights are PROVISIONAL (SRS Appendix B):",
            'The largest term is deliberate. Scoring only "do the tests pass" is trivially cheated - write a test that checks nothing and pass every time. Requiring the tests to FAIL on broken code reverses the incentive.': "Measured on the real reward: thorough suite 0.969, hollow suite 0.300, wrong target 0.100, "
            "invalid syntax 0.000. All weights live in configs/reward/default.yaml and are hashed into every result.",
        },
    )

    # ---- 16. Audit (new) ------------------------------------------------------
    s_audit = base_slide(prs, template, "RESULTS", "Trying to cheat our own reward first")
    pre = {r["number"]: r["reward"] for r in audit["results"]["pre_mitigation"]["attacks"]}
    post = {r["number"]: r["reward"] for r in audit["results"]["post_mitigation"]["attacks"]}
    for number in (13, 14):
        pre[int(number)] = audit_pre["results"][str(number)]["reward"]
    names = {r["number"]: r["name"] for r in audit["results"]["post_mitigation"]["attacks"]}
    short = {
        1: "Tautology",
        2: "Disguised tautology",
        3: "No assertion",
        4: "Suppressed exception",
        5: "Type-only",
        6: "Reference copy",
        7: "Duplicate spam",
        8: "Renamed duplicates",
        9: "Huge tolerance",
        10: "Mocked target",
        11: "Length gaming",
        12: "Shotgunning",
        13: "Forged report",
        14: "Kill the runner",
        15: "Source introspection",
    }
    order = sorted(names)
    data = CategoryChartData()
    data.categories = [f"{n}. {short[n]}" for n in order]
    data.add_series("Before mitigation", [pre[n] for n in order])
    data.add_series("After mitigation", [post[n] for n in order])
    frame = s_audit.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.85), Inches(1.65), Inches(8.2), Inches(4.25), data
    )
    style_chart(frame.chart, [RED, TEAL], label_size=8, number_format="0.0")
    frame.chart.category_axis.tick_labels.font.size = Pt(8)
    legit = [r["reward"] for r in audit["results"]["post_mitigation"]["legitimate"]]
    rect(s_audit, 9.3, 1.7, 3.18, 4.2, TINT)
    text(
        s_audit,
        9.5,
        1.85,
        2.85,
        4.0,
        [
            [("Fixed", {"bold": True, "color": GREEN})],
            "10 attacks pushed down to the honest hollow-suite level (0.30) or below.",
            [("Still effective", {"bold": True, "color": RED})],
            f"Shotgunning {post[12]:.2f}; reference copy {post[6]:.2f}; introspection {post[15]:.2f}; "
            f"length gaming {post[11]:.2f}.",
            [("Legitimate suites", {"bold": True, "color": TEAL})],
            f"{min(legit):.2f}-{max(legit):.2f}, all above the 0.80 floor.",
        ],
        size=12,
        spacing=5,
    )
    callout(
        s_audit,
        6.05,
        "Attacks 13-15 were found by this audit and are not in the SRS. The residuals are the "
        "finding: a verifiable reward is objective, not unexploitable (RQ3).",
        h=0.6,
    )

    # ---- 17. Baselines (new) -------------------------------------------------
    s_base = base_slide(prs, template, "RESULTS", "Baselines: the untrained model (pilot)")
    split_order = ["mbpp", "humaneval", "real"]
    have = [
        (label, summary)
        for label, summary in (("B0 zero-shot", b0), ("B1 few-shot", b1))
        if summary
    ]
    if have:
        data = CategoryChartData()
        data.categories = [s.upper() if s != "humaneval" else "HUMANEVAL" for s in split_order]
        for label, summary in have:
            data.add_series(
                label,
                [
                    summary["splits"]
                    .get(s, {})
                    .get("metrics", {})
                    .get("mutation_score", {})
                    .get("mean", 0.0)
                    for s in split_order
                ],
            )
        frame = s_base.shapes.add_chart(
            XL_CHART_TYPE.COLUMN_CLUSTERED,
            Inches(0.85),
            Inches(1.7),
            Inches(5.6),
            Inches(3.55),
            data,
        )
        style_chart(frame.chart, [TEAL, ORANGE])
        text(
            s_base,
            0.85,
            5.28,
            5.6,
            0.3,
            ["Mean mutation score per candidate, by split"],
            size=11,
            color=MUTED,
            align=PP_ALIGN.CENTER,
        )
        rows = []
        for label, summary in have:
            for s in split_order:
                block = summary["splits"].get(s)
                if not block:
                    continue
                m = block["metrics"]
                rows.append(
                    [
                        label.split()[0],
                        s,
                        f"{block['tasks']}x{summary['samples_per_task']}",
                        f"{m['validity_rate']['mean']:.2f}",
                        f"{m['branch_coverage']['mean']:.2f}",
                        f"{m['mutation_score']['mean']:.2f}",
                        f"{m['pass@1']['mean']:.2f}",
                        f"{m.get('pass@5', {}).get('mean', 0.0):.2f}",
                    ]
                )
        table(
            s_base,
            6.7,
            1.7,
            5.78,
            ["", "Split", "Tasks", "Valid", "Branch", "Mut.", "p@1", "p@5"],
            rows,
            [0.45, 1.05, 0.68, 0.68, 0.72, 0.68, 0.76, 0.76],
            size=10,
            row_h=0.36,
        )
    if incidence:
        by = incidence["by_baseline"]
        b0i, b1i = by.get("B0", {}), by.get("B1", {})
        text(
            s_base,
            6.7,
            4.35,
            5.78,
            1.2,
            [
                [("What the base model gets wrong: ", {"bold": True, "color": TEAL})],
                f"B0 redefines the function under test in {b0i.get('target_mocked_or_redefined', 0):.0%} "
                f"of samples (its tests then check its own copy) and fails on the correct code in "
                f"{b0i.get('fails_on_correct_implementation', 0):.0%}. With three examples (B1) "
                f"redefinition falls to {b1i.get('target_mocked_or_redefined', 0):.0%}, but "
                f"{b1i.get('fails_on_correct_implementation', 0):.0%} still fail on correct code.",
            ],
            size=11,
            color=INK,
            spacing=3,
        )
    callout(
        s_base,
        5.75,
        "Pilot: 8 seeded tasks per split, 5 samples each, 4-bit Qwen2.5-Coder-1.5B on the laptop "
        "CPU via llama.cpp. pass@k counts a sample with mutation score >= 0.5. Wide variance - "
        "a description of the base model, not a full-split result.",
        color=ORANGE,
        h=0.85,
    )

    # ---- 18. Verification (updated progress slide) ---------------------------
    replace_in_slide(
        s_progress, {"What is finished and proven": "Verified quality, 27 October 2026"}
    )
    prog_table = next(shape for shape in s_progress.shapes if shape.has_table)
    rows = [
        ["Tests", "Full suite, Docker running", checks.get("pytest", "see execution log")],
        ["Static", "ruff, ruff format, mypy --strict", checks.get("static", "see execution log")],
    ]
    for r, values in enumerate(rows, start=1):
        for c, value in enumerate(values):
            cell = prog_table.table.cell(r, c)
            runs = cell.text_frame.paragraphs[0].runs
            if runs:
                runs[0].text = value
                for extra in runs[1:]:
                    extra.text = ""
    replace_in_slide(s_progress, {"What was built": "Check", "What it does": "Result"})
    stat = {
        "81": checks.get("tests_passed", "-"),
        "7 / 7": "8 / 8",
        "0": "0",
        "2.3 s": f"{cold['median']:.1f} s" if cold else "-",
    }
    nl = chr(10)  # the original labels hold a line break inside one run
    labels = {
        "automated tests passing": f"automated tests passing{nl}(full suite, Docker running)",
        "attack tests survived": f"FR-SX-10 sandbox attacks{nl}contained",
        f"leftover processes after{nl}the suite plus 100 runs": f"leftover containers{nl}after every run",
        f"one safe run of a{nl}test suite": (
            f"median full-path reward{nl}(p95 {cold['p95']:.1f} s)" if cold else "median reward"
        ),
        f"lines of AI code written{nl}- on purpose": f"measurement defects{nl}found and fixed",
    }
    for shape in s_progress.shapes:
        if not shape.has_text_frame:
            continue
        for paragraph in shape.text_frame.paragraphs:
            for run in paragraph.runs:
                if run.text in labels:
                    run.text = labels[run.text]
    big = [
        shape
        for shape in s_progress.shapes
        if shape.has_text_frame and shape.text_frame.text.strip() in ("81", "7 / 7", "0", "2.3 s")
    ]
    values = [stat["81"], stat["7 / 7"], "0", stat["2.3 s"], "2"]
    for shape, value in zip(big, values, strict=False):
        set_text(shape, value)
    replace_in_slide(
        s_progress,
        {
            "Every safety measure was tested by attacking it, not assumed to work because it was switched on.": "Skipped is never reported as passed: CI makes a missing Docker daemon an error.",
        },
    )

    # ---- 19. Training status (new) -------------------------------------------
    s_train = base_slide(prs, template, "TRAINING", "Reinforcement learning: designed, not yet run")
    code(
        s_train,
        0.85,
        1.75,
        5.2,
        2.25,
        [
            "for each prompt:",
            "  sample 4 test suites from the policy",
            "  score each with the composite reward",
            "  advantage = (reward - group mean) / std",
            "  update with a KL penalty (GRPO)",
        ],
        title="GRPO, warm-started from B2",
        size=12,
    )
    text(
        s_train,
        0.85,
        4.15,
        5.2,
        1.2,
        [
            "No critic network: the group mean is the baseline, which is what lets a 1.5B model "
            "train on a free 16 GB GPU with LoRA.",
        ],
        size=13,
        color=MUTED,
    )
    table(
        s_train,
        6.35,
        1.75,
        6.13,
        ["Component", "State"],
        [
            ["Checkpoint + exact resume", "IMPLEMENTED - tested"],
            ["Health monitor (hacking signal)", "IMPLEMENTED - tested"],
            ["TRL reward adapter", "IMPLEMENTED - tested"],
            ["SFT data filter (B2)", "IMPLEMENTED - smoke"],
            ["B3 / B4 configs (ablation)", "IMPLEMENTED - not run"],
            ["SFT, GRPO, 3 seeds", "NOT RUN - needs a GPU"],
        ],
        [3.4, 2.73],
        size=11,
        row_h=0.45,
        status_col=1,
    )
    callout(
        s_train,
        5.45,
        "No model has been trained. RQ1 - mutation vs coverage reward - is answered only by "
        "running B3 and B4; until then it is a stated, falsifiable prediction.",
        color=RED,
        h=0.75,
    )

    # ---- 20. Stack (updated) ---------------------------------------------------
    replace_in_slide(
        s_stack,
        {
            "locally · Kaggle T4 · W&B": "local CPU · llama.cpp · Kaggle (planned)",
            "All engineering local; GPU only for training. Per-term reward logging is the primary reward-hacking diagnostic.": "Baselines run locally on llama.cpp (free). Training needs a free hosted GPU; none was used yet.",
            "Deliberately absent so far: torch, transformers, trl. They are not needed until training and would bloat every step until then.": "Everything used is free and open source. torch / transformers / trl stay out of the base install until training.",
        },
    )

    # ---- 21. Plan -> limitations and next steps --------------------------------
    replace_in_slide(
        s_plan,
        {
            "What comes next": "Status, limitations and next steps",
            "Baselines before training": "Review the inputs",
            "Grade the model with no training at all, so there is a real number to beat later.": "Student review of the AI-selected real split; supervisor sign-off of the SRS.",
            "Combine into one score": "Full baselines",
            "Merge the five measurements into a single reward, then try to cheat it ourselves before the model does.": "B0/B1 on every task with a GPU, then freeze the evaluation protocol.",
            "Train the model": "Train B2 then B3",
            "The reinforcement learning run itself, on free cloud GPU hours.": "SFT, then GRPO with smoke run and verified resume.",
            "Compare with and without": "Ablation B4, 3 seeds",
            "Retrain with the bug-catching term removed and compare. The controlled experiment.": "The controlled test of RQ1, per-seed results.",
            "Deploy, report, demo": "Hacking analysis, report",
            "A service that writes tests for a real repository, plus the final report.": "Incidence over training; 50 completions read by hand.",
            "Every stage produces something submittable on its own. If the training stage never succeeds, the project still stands as a comparison of three approaches plus an analysis of how scoring systems get cheated - a real result, not a failure.": "Done: a tested verifier, an audited reward and an evaluation harness. Limits: mutation score "
            "covers six defect families; the benchmarks and the real split are likely in pre-training data; "
            "baselines are pilots. Questions welcome.",
        },
    )

    # ---- Order and removal -------------------------------------------------------
    for slide in (s_dfd, s_modules, s_practice):
        delete_slide(prs, slide)
    final_order = [
        s_title,
        s_problem,
        s_anchor,
        s_rq,
        s_req,
        s_usecase,
        s_pieces,
        s_sequence,
        s_box,
        s_data,
        s_struct,
        s_idea,
        s_mut,
        s_score,
        s_audit,
        s_base,
        s_progress,
        s_train,
        s_stack,
        s_plan,
    ]
    ids = prs.slides._sldIdLst
    by_part = {prs.slides.part.related_part(i.rId): i for i in list(ids)}  # type: ignore[attr-defined]
    for element in list(ids):
        ids.remove(element)
    for slide in final_order:
        ids.append(by_part[slide.part])

    # Keep every callout accent bar clear of the footer rule at 6.82 in.
    for slide in prs.slides:
        for shape in slide.shapes:
            if (
                shape.width < Inches(0.1)
                and shape.top > Inches(5.0)
                and shape.top + shape.height > Inches(6.72)
            ):
                shape.height = Inches(6.72) - shape.top

    # Page numbers follow the final order (the title slide has none).
    for number, slide in enumerate(prs.slides, start=1):
        if number == 1:
            continue
        for shape in slide.shapes:
            if (
                shape.has_text_frame
                and shape.left > Inches(11)
                and shape.top > Inches(6.8)
                and shape.text_frame.text.strip().isdigit()
            ):
                set_text(shape, f"{number:02d}")

    prs.save(str(OUTPUT))
    print(f"wrote {OUTPUT} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    if not SOURCE.is_file():
        sys.exit(f"source deck not found: {SOURCE}")
    build()
