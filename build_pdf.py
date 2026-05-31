import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                Table, TableStyle)

styles = getSampleStyleSheet()
body = ParagraphStyle('body', parent=styles['Normal'], fontSize=10.5, leading=15, alignment=4)
h1 = ParagraphStyle('h1', parent=styles['Heading1'], fontSize=15)
h2 = ParagraphStyle('h2', parent=styles['Heading2'], fontSize=12)
cap = ParagraphStyle('cap', parent=styles['Normal'], fontSize=8.5, textColor=colors.grey, alignment=1)

writeup = (
    "Peak demand was regressed on high temperature using three models fit on an 80% "
    "training split and scored on the held-out 20% test set. The plain <b>linear</b> model "
    "fits a single slope and badly underfits the data (test R&sup2;&nbsp;=&nbsp;0.13, "
    "RMSE&nbsp;=&nbsp;2.10): the scatter is clearly U-shaped, with demand rising at both low "
    "(heating) and high (cooling) temperatures, which a straight line cannot capture. Adding "
    "<b>polynomial features up to degree&nbsp;5</b> lets the fit bend through this convex "
    "shape, sharply improving accuracy (R&sup2;&nbsp;=&nbsp;0.68, RMSE&nbsp;=&nbsp;1.27). "
    "Imposing an <b>L1 (Lasso) penalty</b> with &lambda;&nbsp;=&nbsp;10<super>-5</super> on the "
    "degree-5 model gives essentially identical predictions (R&sup2;&nbsp;=&nbsp;0.68); the "
    "penalty is so small it barely shrinks the coefficients, so the regularized and "
    "unregularized curves overlap. Overall, the non-linear models markedly outperform the "
    "linear one because the temperature&ndash;demand relationship is non-monotonic, while the "
    "tiny regularization term has negligible effect at this &lambda;."
)

res = pd.read_csv('q4_metrics.csv')
tbl_data = [['Model', 'MSE', 'RMSE', 'R²']]
for _, r in res.iterrows():
    tbl_data.append([r['Model'], f"{r['MSE']:.3f}", f"{r['RMSE']:.3f}", f"{r['R2']:.3f}"])

doc = SimpleDocTemplate('HW3_Problem4_Writeup.pdf', pagesize=letter,
                        topMargin=0.7*inch, bottomMargin=0.7*inch,
                        leftMargin=0.8*inch, rightMargin=0.8*inch)
story = []
story.append(Paragraph("HW3 &mdash; Problem 4: Demand Prediction with Data", h1))
story.append(Paragraph("Predicting peak demand from high temperature via linear and "
                       "non-linear regression (squared loss).", styles['Italic']))
story.append(Spacer(1, 10))

story.append(Paragraph("Answer", h2))
story.append(Paragraph(writeup, body))
story.append(Spacer(1, 12))

story.append(Paragraph("Test-set performance", h2))
t = Table(tbl_data, colWidths=[2.6*inch, 1.0*inch, 1.0*inch, 1.0*inch])
t.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2f4858')),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, -1), 9.5),
    ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#eef2f5')]),
    ('GRID', (0, 0), (-1, -1), 0.4, colors.grey),
    ('TOPPADDING', (0, 0), (-1, -1), 5), ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
]))
story.append(t)
story.append(Spacer(1, 16))

story.append(Image('q4_overlay.png', width=5.6*inch, height=3.85*inch))
story.append(Paragraph("Figure 1. All three fits overlaid on the full dataset using an "
                       "evenly spaced temperature grid.", cap))
story.append(Spacer(1, 12))
story.append(Image('q4_individual.png', width=6.4*inch, height=1.92*inch))
story.append(Paragraph("Figure 2. Individual model fits.", cap))

doc.build(story)
print("Wrote HW3_Problem4_Writeup.pdf")
