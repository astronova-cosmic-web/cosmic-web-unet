"""Build the progress-report PDF (A4, Noto Serif / Noto Sans / Consolas)."""
import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

F = r"C:\Windows\Fonts"
for name, file in [("Serif", "NotoSerif-Regular.ttf"), ("Serif-B", "NotoSerif-Bold.ttf"),
                   ("Serif-I", "NotoSerif-Italic.ttf"),
                   ("Sans", "NotoSans-Regular.ttf"), ("Sans-B", "NotoSans-Bold.ttf"),
                   ("Sans-I", "NotoSans-Italic.ttf"), ("Sans-BI", "NotoSans-BoldItalic.ttf"),
                   ("Mono", "consola.ttf")]:
    pdfmetrics.registerFont(TTFont(name, f"{F}\\{file}"))
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-B", italic="Sans-I", boldItalic="Sans-BI")
pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-B", italic="Serif-I", boldItalic="Serif-B")

INK = colors.HexColor("#1b2233")
MUTED = colors.HexColor("#5b6475")
NAVY = colors.HexColor("#14213d")
ACCENT = colors.HexColor("#c8553d")
TEAL = colors.HexColor("#2a6f77")
RULE = colors.HexColor("#d9dde5")
TINT = colors.HexColor("#f3f5f8")
TINT2 = colors.HexColor("#eaf2f3")

W, H = A4
M = 18 * mm

body = ParagraphStyle("body", fontName="Sans", fontSize=9.6, leading=14, textColor=INK, alignment=TA_LEFT)
small = ParagraphStyle("small", parent=body, fontSize=8.6, leading=12)
muted = ParagraphStyle("muted", parent=small, textColor=MUTED)
h1 = ParagraphStyle("h1", fontName="Serif-B", fontSize=15, leading=19, textColor=NAVY, spaceBefore=12, spaceAfter=6)
h2 = ParagraphStyle("h2", fontName="Sans-B", fontSize=9, leading=12, textColor=ACCENT, spaceBefore=8, spaceAfter=3)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=11, bulletIndent=1, spaceAfter=2.5, bulletFontName="Sans")
cell = ParagraphStyle("cell", parent=body, fontSize=8.8, leading=12.2)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Sans-B")
head = ParagraphStyle("head", parent=cell, fontName="Sans-B", textColor=colors.white, fontSize=8.4)
statn = ParagraphStyle("statn", fontName="Serif-B", fontSize=20, leading=23, textColor=NAVY)
statl = ParagraphStyle("statl", parent=small, textColor=MUTED, fontSize=8, leading=10.5)


def code(s):
    return f'<font name="Mono" size="8.6" color="#2a6f77">{s}</font>'


def bullets(items, style=bullet):
    return [Paragraph(t, style, bulletText="\u2022") for t in items]


def table(rows, widths, header=True, zebra=True):
    data = [[Paragraph(c, head if (header and i == 0) else cell) if isinstance(c, str) else c for c in r]
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
          ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
          ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("LINEBELOW", (0, 0), (-1, 0), 0, NAVY)]
    if zebra:
        for i in range(1 if header else 0, len(rows)):
            if (i - (1 if header else 0)) % 2 == 1:
                st.append(("BACKGROUND", (0, i), (-1, i), TINT))
    t.setStyle(TableStyle(st))
    return t


def stats(items):
    cells = [[Paragraph(n, statn), Paragraph(lbl, statl)] for n, lbl in items]
    inner = [Table([[c[0]], [c[1]]], colWidths=None,
                   style=[("LEFTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0),
                          ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]) for c in cells]
    w = (W - 2 * M) / len(items)
    t = Table([inner], colWidths=[w] * len(items))
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), TINT2),
                           ("LINEBEFORE", (1, 0), (-1, 0), 0.6, colors.white),
                           ("LINEABOVE", (0, 0), (-1, 0), 2, TEAL),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 9),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 9), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def first_page(c, doc):
    c.saveState()
    band = 46 * mm
    c.setFillColor(NAVY)
    c.rect(0, H - band, W, band, stroke=0, fill=1)
    c.setFillColor(ACCENT)
    c.rect(0, H - band, W, 1.6 * mm, stroke=0, fill=1)
    c.setFillColor(colors.HexColor("#9fb0cc"))
    c.setFont("Sans-B", 8.5)
    c.drawString(M, H - 14 * mm, "ASTRONOVA 2026  \u00b7  COSMIC-WEB U-NET")
    c.setFillColor(colors.white)
    c.setFont("Serif-B", 23)
    c.drawString(M, H - 26 * mm, "Progress report")
    c.setFont("Serif-I", 12)
    c.setFillColor(colors.HexColor("#dfe6f2"))
    c.drawString(M, H - 34 * mm, "Data pipeline, U-Net, training loop and real DES survey masks")
    c.setFont("Sans", 8.5)
    c.setFillColor(colors.HexColor("#9fb0cc"))
    c.drawRightString(W - M, H - 14 * mm, "28 November 2026")
    footer(c, doc)
    c.restoreState()


def footer(c, doc):
    c.saveState()
    c.setStrokeColor(RULE)
    c.setLineWidth(0.5)
    c.line(M, 12 * mm, W - M, 12 * mm)
    c.setFont("Sans", 7.5)
    c.setFillColor(MUTED)
    c.drawString(M, 8 * mm, "Weak-lensing mass-map reconstruction \u00b7 repository: astronova-cosmic-web/cosmic-web-unet")
    c.drawRightString(W - M, 8 * mm, f"{doc.page}")
    c.restoreState()


def later_pages(c, doc):
    footer(c, doc)


story = []
story.append(Paragraph(
    "The data pipeline and the U-Net are now merged into " + code("main") + ", and the training loop is "
    "in review. Since the last report (24 November) two things changed the inputs the network will see. "
    "First, a check against the DES and LSST papers showed our shape noise was about <b>1.4 times too "
    "low</b>; it is fixed. Second, the model can now be trained with <b>real DES survey masks</b>, cut from "
    "the official DES Year 6 footprint, instead of only synthetic holes. The next steps are building the "
    "mask bank and the GPU pilot run on Colab or Kaggle.", body))
story.append(Spacer(1, 9))
story.append(stats([("10,000", "convergence maps in dataset v1"),
                    ("7.24 M", "parameters in the default U-Net"),
                    ("4,031 deg²", "real DES Y6 survey area behind the new masks"),
                    ("2 + 2", "pull requests merged + in review, all green")]))

# --- What we built ---------------------------------------------------------------------------
story.append(Paragraph("What we built", h1))
CW = W - 2 * M
MERGED = '<font name="Sans-B" size="7.5" color="#2a6f77">MERGED</font>'
REVIEW = '<font name="Sans-B" size="7.5" color="#c8553d">IN REVIEW</font>'
story.append(table([
    ["PR", "What it adds", "Issues", "Tests"],
    [f"<b>#35</b> {MERGED}<br/>{code('feature/1.2-data-pipeline')}",
     "Combines nehanz's two branches into one tested package: shear forward model, galaxy shape noise, "
     "masks, archive reader, splits with leakage checks, dataset build, and a dataset class that adds "
     "noise and masks as it loads.", "#6\u2013#10", "69"],
    [f"<b>#36</b> {MERGED}<br/>{code('feature/2.1-unet')}",
     "The U-Net model: configurable width, depth, normalisation and padding.", "#12", "30"],
    [f"<b>#37</b> {REVIEW}<br/>{code('feature/2.2-training-pipeline')}",
     "Trainer with one YAML config per experiment, command-line script, Colab notebook, TensorBoard and "
     "CSV logging, checkpoints and exact resume after a disconnect.", "#13", "120"],
    [f"<b>#38</b> {REVIEW}<br/>{code('feature/1.4-des-masks')}",
     "Corrected shape-noise convention; a new mask level " + code("des") + " built from the DES Y6 "
     "footprint; a Colab notebook that builds the mask bank.", "#7, #8", "121"],
], [CW * 0.31, CW * 0.50, CW * 0.11, CW * 0.08]))
story.append(Spacer(1, 6))
story.append(Paragraph(
    "All four follow the team guide: branch names, one commit per issue, the PR template, and "
    "\u201cPart of #\u201d because the issues close only after training results exist. nehanz approved "
    "#35 and #36, which were squash-merged on 28 November; #37 was brought up to date with " + code("main") +
    " and nehanz is the reviewer on #37 and #38. The pipeline was run on the real data on Colab and the "
    "results are posted on #35.", body))

# --- Findings --------------------------------------------------------------------------------
# heading kept with its first block (no stranded heading at a page bottom)

story.append(KeepTogether([Paragraph("What we found", h1), Paragraph("ABOUT THE DATA", h2)] + bullets([
    "The MassiveNuS archive is one <b>52.7 GB</b> uncompressed tar with about 50,000 maps at several "
    "redshifts. Its contents are not stored in name order, so the reader scans the whole index first, "
    "with a progress bar, and retries reads that fail.",
    "File headers confirm each map covers <b>3.5\u00b0 at z = 0.5</b> (512 \u00d7 512 pixels). Each pixel "
    "is therefore 0.168 arcmin\u00b2, which sets the shape-noise level per pixel: "
    "\u03c3<sub>pix</sub> = \u03c3<sub>e</sub> / (n<sub>gal</sub> A<sub>pix</sub>)<super>1/2</super> "
    "(corrected on 28 November; see below).",
    "Dataset v1 holds <b>10,000 maps</b>, split 7,000 / 1,500 / 1,500 by line of sight, with no overlap "
    f"between splits by name, realisation or content. Fingerprint {code('aab7c9e55802405d')}. The example "
    "figures on real data look correct.",
    "Only clean \u03ba maps are stored. Noise and masks are added at load time with fixed seeds, so the "
    "whole noise \u00d7 mask grid comes from one dataset with no extra copies, and every noise level sees "
    "the same underlying random draws.",
])))

story.append(KeepTogether([Paragraph("ABOUT THE MODEL AND TRAINING", h2)] + bullets([
    "The default U-Net (base width 32, depth 4, BatchNorm) has <b>7.24 M parameters</b>. It upsamples "
    "with bilinear interpolation plus a 1 \u00d7 1 convolution instead of transposed convolutions, which "
    "avoids checkerboard artifacts. Inputs must divide evenly by 16; 512 does.",
    "Checkpoints are <b>87 MB</b> for " + code("last.pt") + " (everything needed to resume) and "
    "<b>29 MB</b> for " + code("best.pt") + " (weights only, for evaluation).",
    "A run resumed after a disconnect matches an uninterrupted run <b>exactly</b> on CPU; this is "
    "tested. On GPU results can differ in the last digits, because some CUDA operations are not "
    "deterministic.",
    "Validation inputs are fixed (no augmentation or resampling, enforced), so validation losses are "
    "comparable across epochs, seeds and runs.",
])))

story.append(Paragraph("BUGS FOUND AND FIXED ALONG THE WAY", h2))
story.append(table([
    ["Problem", "Effect", "Fix"],
    ["<b>Off-by-one on resume</b>", "Rows were dropped from " + code("metrics.csv") + " after a resume.",
     "Epoch numbering made consistent; tested, including a crash between log and checkpoint."],
    ["<b>Cosine schedule</b>", "With " + code("min_lr") + " above " + code("lr") + ", the learning rate went <i>up</i>.",
     "The config now rejects this."],
    ["<b>YAML numbers</b>", "YAML reads " + code("1e-4") + " as text, which would break learning-rate overrides.",
     "Values are converted to numbers."],
    ["<b>BatchNorm at lr 0</b>", "Running statistics still change, so a \u201cfrozen\u201d model isn't.",
     "Only affected a test, which now uses no normalisation."],
    ["<b>Windows file locks</b>", "Antivirus briefly locks newly written files.", "Saves now retry."],
    ["<b>" + code(".gitignore") + "</b>", "The rule " + code("data/") + " hid the " + code("src/cosmicweb/data") + " code folder.",
     "It now applies only to the top-level folder."],
], [CW * 0.22, CW * 0.43, CW * 0.35]))

# --- New since 24 November -------------------------------------------------------------------
story.append(Paragraph("New since the last report", h1))
story.append(Paragraph("SHAPE NOISE WAS ABOUT 1.4 TIMES TOO LOW (FIXED)", h2))
story.append(Paragraph(
    "The last report left open whether σ<sub>e</sub> is quoted per shear component or as the total "
    "ellipticity spread. The survey papers settle it: DES and LSST define it <b>per component</b> "
    "(σ<sub>e</sub>² is half the mean of e<sub>1</sub>² + e<sub>2</sub>²), so the noise "
    "per pixel is σ<sub>e</sub> / (n<sub>gal</sub> A<sub>pix</sub>)<super>1/2</super>. Our code "
    "divided by an extra 2<super>1/2</super>, which made every noise level about 1.4 times too quiet.", body))
story.append(Spacer(1, 6))
story.append(KeepTogether([table([
    ["Survey", "σ<sub>e</sub> per component", "n<sub>eff</sub> [arcmin<super>-2</super>]", "Source"],
    ["DES Year 3", "0.261", "5.59", "Gatti et al. 2021, Table 1"],
    ["DES Year 6", "0.289", "8.22", "Yamamoto et al. 2025, Table 3 and Eq. 13"],
    ["LSST forecast", "0.26", "–", "Chang et al. 2013, Section 2"],
], [CW * 0.20, CW * 0.22, CW * 0.20, CW * 0.38]), Spacer(1, 10), table([
    ["Noise level", "n<sub>gal</sub> [arcmin<super>-2</super>]", "σ<sub>pix</sub> before", "σ<sub>pix</sub> now"],
    ["low (LSST-like)", "30", "0.088", "<b>0.116</b>"],
    ["mid", "15", "0.125", "<b>0.164</b>"],
    ["high (now DES Year 3)", "5.59 (was 6)", "0.197", "<b>0.268</b>"],
], [CW * 0.30, CW * 0.24, CW * 0.23, CW * 0.23])]))
story.append(Spacer(1, 6))
story.append(Paragraph(
    "The code now uses σ<sub>e</sub> = 0.26, matching DES Year 3 and LSST. Any result made before "
    "this change used less noise and is <b>not comparable</b> with new runs. The values are survey-based "
    "defaults until the advisor confirms them.", body))

story.append(KeepTogether([Paragraph("REAL DES SURVEY MASKS (NEW MASK LEVEL “des”)", h2)] + bullets([
    "<b>Source:</b> the official <b>DES Year 6 joint footprint mask</b>, public in the DES Y6 release. "
    "It is the exact area used by every DES Y6 cosmology analysis (4,031 deg²) and already contains "
    "the holes around bright stars, large galaxies and other foregrounds. Its pixels are about "
    "1.6 arcsec across, 15 times finer than our 0.41 arcmin map pixels.",
    "<b>Cutting masks:</b> the footprint is tiled with non-overlapping 3.5° squares, the size of one "
    "map. Each map pixel is judged on 4 × 4 sub-samples. Squares that are at least 25% observed are "
    "kept, so the bank has both survey interiors and survey edges.",
    "<b>No leakage:</b> every mask goes to train, validation or test only, with a similar mix of edges "
    "in each, so the model is never tested on a mask it trained on.",
    "<b>Reproducible:</b> each map always gets the same mask and orientation, as with the synthetic "
    "masks; training can draw fresh ones every epoch.",
    "<b>Status:</b> code and tests are done (#38). The bank is built once on Colab with "
    + code("notebooks/des_masks.ipynb") + "; the DES server is too slow (about 150 KB/s) to fetch the "
    "696 MB file on a laptop.",
])))

# --- Smoke test --------------------------------------------------------------------------------
story.append(Paragraph("First training run on real data", h1))
story.append(Paragraph(
    "A short smoke test on a Colab <b>CPU</b> runtime (code " + code("e8e68fe") + "; 1 epoch limited to 5 "
    "training and 2 validation batches; high noise, mid mask, seed 0) checked every step of training on "
    "the real dataset before spending GPU time.", body))
story.append(Spacer(1, 6))
story.append(table([
    ["Check", "Result"],
    ["Dataset copied from Drive to local disk", "OK; fingerprint " + code("aab7c9e55802405d") + " matches dataset v1"],
    ["Data loading", "28,000 training crops per epoch (7,000 maps × 4); 6,000 validation tiles (1,500 × 4)"],
    ["Model", "7.24 M parameters, built and trained"],
    ["Training and validation steps", "Finite losses: train 0.0856, validation 0.0383, RMSE 0.0196 in κ units "
     "(after 5 steps, so not yet meaningful)"],
    ["Checkpoint written to Drive", code("last.pt") + " 87.0 MB, as expected"],
    ["Speed on CPU", "<b>About 0.4 crops/s</b> (229 s for the whole test)"],
], [CW * 0.36, CW * 0.64]))
story.append(Spacer(1, 7))
story.append(Paragraph(
    "<b>Conclusion.</b> The pipeline works end to end on the real data. At CPU speed one full epoch would "
    "take about <b>19 hours</b> and a 30-epoch baseline about <b>24 days</b>, so training must run on a GPU. "
    "(This test ran before the noise correction, so its loss values are not comparable with new runs; "
    "the speed and memory figures still hold.)", body))

story.append(KeepTogether([Paragraph("GPU PILOT PLAN (#15)", h2)] + bullets([
    "<b>Where:</b> Kaggle (free GPU quota, 4 CPU cores against Colab's 2) or a Colab T4. Kaggle cannot "
    "mount Google Drive, so dataset v1 (about 10.5 GB) is uploaded once from Colab to a <b>private</b> "
    "Kaggle dataset with the Kaggle API.",
    "<b>What runs:</b> 2 epochs of 300 training batches (epoch 1 includes GPU warm-up, so it is measured "
    "from epoch 2), with " + code("output.name=pilot_kaggle") + " so the real baseline folder stays clean.",
    "<b>What it measures:</b> crops per second, giving time per full epoch and per 30-epoch run; peak GPU "
    "memory; checkpoint size. Expected storage is about 120 MB per run, so about 7 GB for the full "
    "noise × mask grid (4 noise × 5 mask levels, including " + code("des") + ", × 3 seeds).",
    "<b>Watch for:</b> each sample's noise and mask are made on the CPU as it is loaded, so the CPU "
    "may limit speed rather than the GPU.",
])))

# --- Next ------------------------------------------------------------------------------------
story.append(Paragraph("Still open", h1))
nxt = [
    ["1", "<b>Reviews.</b> nehanz to review #37 (training) and #38 (noise fix and DES masks)."],
    ["2", "<b>Build the DES mask bank on Colab</b> with " + code("notebooks/des_masks.ipynb") + " (once), "
          "post its build time, memory and figures on #38, and regenerate the Phase 1 report with the "
          "corrected noise levels."],
    ["3", "<b>Advisor decisions.</b> Confirm the survey-based noise levels (\u03c3<sub>e</sub> = 0.26 per "
          "component; n<sub>gal</sub> 30 / 15 / 5.59) and which mask levels to use, including " + code("des") + "."],
    ["4", "<b>GPU pilot run (#15).</b> The CPU smoke test passed. Next: upload dataset v1 to a private "
          "Kaggle dataset, run the pilot, and post time per epoch, peak GPU memory and storage on the issue."],
    ["5", "<b>After #37 is merged.</b> Switch the training notebook's " + code("BRANCH") + " setting to "
          + code("main") + " (the data notebook already uses it)."],
]
t = Table([[Paragraph(f'<font name="Serif-B" size="13" color="#c8553d">{n}</font>', body), Paragraph(s, body)]
           for n, s in nxt], colWidths=[9 * mm, CW - 9 * mm])
t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                       ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                       ("LINEBELOW", (0, 0), (-1, -2), 0.4, RULE)]))
story.append(t)

doc = SimpleDocTemplate(sys.argv[1], pagesize=A4, leftMargin=M, rightMargin=M,
                        topMargin=M, bottomMargin=18 * mm,
                        title="Cosmic-web U-Net: progress report, 28 November 2026",
                        author="AstroNova cosmic-web team",
                        subject="Data pipeline, U-Net, training loop and DES survey masks")


def first(c, d):
    first_page(c, d)


# push content below the header band on page 1
story.insert(0, Spacer(1, 46 * mm - M + 6 * mm))
doc.build(story, onFirstPage=first, onLaterPages=later_pages)
print("wrote", sys.argv[1])
