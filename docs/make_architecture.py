"""Draw docs/architecture.svg (and .png with rsvg-convert): the portfolio architecture diagram.

python docs/make_architecture.py && rsvg-convert -w 3560 docs/architecture.svg -o docs/architecture.png
"""

from __future__ import annotations

import os
from xml.sax.saxutils import escape

W, H = 1780, 960
BOX_W, BOX_H = 190, 100
COLS = [400, 618, 836, 1054, 1272, 1490]  # left edge of each column inside the bands
EXT_X = 60  # external column
BANDS = {"A": 155, "B": 375, "C": 615}  # band tops
BAND_H = 170

CATEGORY = {
    "storage": ("#E8F5E9", "#2E7D32"),
    "ml": ("#E0F2F1", "#00695C"),
    "compute": ("#FFF3E0", "#D84315"),
    "integration": ("#FCE4EC", "#AD1457"),
    "cicd": ("#ECEFF1", "#37474F"),
    "external": ("#FFFFFF", "#78909C"),
}
INK, MUTED, EDGE, LOOP = "#1F2937", "#4B5563", "#6B7280", "#D81B60"
FONT = "Inter, 'DejaVu Sans', Arial, sans-serif"

parts: list[str] = []


def text(x, y, s, size=14, weight=400, fill=INK, anchor="start", spacing=None):
    ls = f' letter-spacing="{spacing}"' if spacing else ""
    parts.append(
        f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
        f'fill="{fill}" text-anchor="{anchor}"{ls}>{escape(s)}</text>'
    )


def box(x, y, cat, tag, name, line1, line2, strong=False, dashed=False):
    fill, stroke = CATEGORY[cat]
    dash = ' stroke-dasharray="6 4"' if dashed else ""
    width = 3 if strong else 1.5
    parts.append(
        f'<rect x="{x}" y="{y}" width="{BOX_W}" height="{BOX_H}" rx="10" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{width}"{dash}/>'
    )
    cx = x + BOX_W / 2
    text(cx, y + 22, tag.upper(), size=11, weight=700, fill=stroke, anchor="middle", spacing="0.6")
    text(cx, y + 47, name, size=17, weight=700, anchor="middle")
    text(cx, y + 69, line1, size=13.5, fill=MUTED, anchor="middle")
    text(cx, y + 87, line2, size=13.5, fill=MUTED, anchor="middle")


def path(d, color=EDGE, width=1.8, marker="arrow", dash=None):
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    parts.append(
        f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
        f'stroke-linejoin="round" marker-end="url(#{marker})"{extra}/>'
    )


def by(band):  # top of the boxes in a band
    return BANDS[band] + 50


def mid(band):
    return by(band) + BOX_H / 2


# ---------------------------------------------------------------- canvas
def marker(name: str, size: int, color: str) -> str:
    return (
        f'<marker id="{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="{size}" markerHeight="{size}" '
        f'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{color}"/></marker>'
    )


parts.append(
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
    f"<defs>{marker('arrow', 7, EDGE)}{marker('loop', 6, LOOP)}</defs>"
    f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>'
)
text(60, 58, "Credit card fraud detection: end-to-end MLOps on AWS", size=32, weight=800)
text(
    60,
    92,
    "Kaggle ULB dataset (284,807 transactions, 0.17% fraud) · XGBoost scored in real time · drift-triggered retraining",
    size=17,
    fill=MUTED,
)

# ---------------------------------------------------------------- bands
labels = {
    "A": ("Training pipeline · SageMaker Pipelines", 400, "start"),
    "B": ("Delivery · GitHub Actions + SageMaker endpoints", 1460, "end"),
    "C": ("Serving and monitoring · Lambda, S3, CloudWatch, EventBridge", 1680, "end"),
}
for band, top in BANDS.items():
    parts.append(f'<rect x="380" y="{top}" width="1320" height="{BAND_H}" rx="14" fill="#F5F7FA" stroke="#E5E7EB"/>')
    label, x, anchor = labels[band]
    text(x, top + 30, label, size=16, weight=700, fill="#374151", anchor=anchor)

# ---------------------------------------------------------------- boxes
box(EXT_X, by("A"), "external", "Kaggle · ULB", "Card transactions", "284,807 rows,", "0.17% fraud", dashed=True)
box(EXT_X, by("B"), "external", "Developer", "git push / PR", "trunk-based", "development", dashed=True)
box(EXT_X, by("C"), "external", "Clients", "Payment apps", "score each", "transaction", dashed=True)

a = by("A")
box(COLS[0], a, "storage", "Amazon S3", "Data versions", "immutable snapshots", "+ sha256 manifest")
box(COLS[1], a, "ml", "SageMaker Processing", "Validate, prepare", "8 data checks, time-", "ordered 70/15/15 split")
box(COLS[2], a, "ml", "SageMaker Training", "Train or tune", "built-in XGBoost,", "early stop on PR-AUC")
box(COLS[3], a, "ml", "SageMaker Processing", "Evaluate", "PR-AUC on test; F1", "threshold on validation")
box(COLS[4], a, "ml", "SageMaker Pipelines", "Quality gate", "PR-AUC at least 0.60", "or the run fails")
box(COLS[5], a, "ml", "SageMaker AI", "Model registry", "versions, lineage,", "human approval", strong=True)

b = by("B")
box(COLS[0], b, "cicd", "GitHub", "Repo + CI", "Tests on every PR;", "train workflow", dashed=True)
box(COLS[1], b, "ml", "SageMaker real-time", "Production", "blue/green deploy,", "auto-rollback on 5XX", strong=True)
box(COLS[2], b, "cicd", "GitHub environment", "Manual approval", "a reviewer releases", "to production", dashed=True)
box(COLS[3], b, "ml", "SageMaker serverless", "Staging", "endpoint +", "6 integration tests")
box(COLS[4], b, "cicd", "GitHub Actions", "Deploy workflow", "staging, tests,", "approval, production", dashed=True)
box(COLS[5], b, "integration", "Amazon EventBridge", "Approval event", "model approved:", "repository_dispatch")

c = by("C")
box(COLS[0], c, "compute", "AWS Lambda", "Scoring API", "encode, score, flag", "at model's threshold")
box(COLS[1], c, "storage", "Amazon S3", "Inference logs", "every scored", "transaction, by hour")
box(COLS[2], c, "compute", "AWS Lambda", "Drift monitor", "hourly PSI on", "all 31 features")
box(COLS[3], c, "integration", "Amazon CloudWatch", "Drift alarm", "7 or more of 31", "features drifted")
box(COLS[4], c, "integration", "Amazon EventBridge", "Retrain rule", "alarm starts", "the pipeline")

# ---------------------------------------------------------------- connectors
right = lambda j: COLS[j] + BOX_W  # noqa: E731
center = lambda j: COLS[j] + BOX_W / 2  # noqa: E731

for band in ("A", "B", "C"):
    path(f"M{EXT_X + BOX_W} {mid(band)}H{COLS[0] - 3}")
for j in range(5):  # training lane, left to right
    path(f"M{right(j)} {mid('A')}H{COLS[j + 1] - 3}")
path(f"M{center(5)} {a + BOX_H}V{b - 3}")  # registry -> approval event
text(center(5) + 10, a + BOX_H + 40, "approved", size=13, fill=MUTED)
for j in (5, 4, 3, 2):  # delivery lane, right to left
    path(f"M{COLS[j]} {mid('B')}H{right(j - 1) + 3}")
for j in range(4):  # serving lane, left to right
    path(f"M{right(j)} {mid('C')}H{COLS[j + 1] - 3}")

# CI repo -> pipeline (train workflow starts a run)
path(f"M{COLS[0] + 100} {b}V{a + BOX_H + 45}H{center(1) - 20}V{a + BOX_H + 3}")
text(COLS[0] + 112, a + BOX_H + 38, "starts a run", size=13, fill=MUTED)
# Scoring API -> production endpoint
path(f"M{COLS[0] + 100} {c}V{b + BOX_H + 45}H{center(1)}V{b + BOX_H + 3}")
text(COLS[0] + 112, b + BOX_H + 38, "invokes endpoint", size=13, fill=MUTED)

# Feedback loop: retrain rule -> pipeline
loop_y = 128
path(
    f"M{right(4)} {mid('C')}H1722V{loop_y}H{center(1) + 55}V{a - 3}",
    color=LOOP,
    width=3,
    marker="loop",
)
loop_label = "feedback loop: drift alarm starts retraining on the latest data"
text(1150, loop_y - 10, loop_label, size=14, weight=700, fill=LOOP, anchor="middle")

# ---------------------------------------------------------------- foundation + legend
fy = 815
parts.append(f'<rect x="60" y="{fy}" width="1640" height="52" rx="12" fill="#F9FAFB" stroke="#D1D5DB"/>')
text(80, fy + 32, "FOUNDATION", size=12, weight=700, fill="#6B7280", spacing="0.8")
text(
    190,
    fy + 32,
    "AWS CloudFormation (core + serving stacks) · IAM roles + GitHub OIDC, no stored keys · "
    "Amazon SNS email alerts · CloudWatch Logs · S3 versioning",
    size=15,
    fill="#374151",
)

ly = 912
items = [
    ("storage", "Storage"),
    ("ml", "Amazon SageMaker AI"),
    ("compute", "Serverless compute"),
    ("integration", "Events and monitoring"),
    ("cicd", "GitHub (outside AWS)"),
]
x = 60
for cat, label in items:
    fill, stroke = CATEGORY[cat]
    dash = ' stroke-dasharray="4 3"' if cat == "cicd" else ""
    parts.append(
        f'<rect x="{x}" y="{ly - 14}" width="22" height="18" rx="4" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="1.5"{dash}/>'
    )
    text(x + 32, ly, label, size=14, fill="#374151")
    x += 50 + len(label) * 8.2
parts.append(f'<path d="M{x} {ly - 5}H{x + 40}" stroke="{LOOP}" stroke-width="3" marker-end="url(#loop)"/>')
text(x + 52, ly, "Feedback loop", size=14, fill="#374151")
text(1700, ly, "Thick border = the two artefacts a human approves", size=13, fill=MUTED, anchor="end")

parts.append("</svg>")
out = os.path.join(os.path.dirname(__file__), "architecture.svg")
with open(out, "w") as fh:
    fh.write("\n".join(parts))
print(f"wrote {out}")
