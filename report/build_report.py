#!/usr/bin/env python3
"""Builds report/FA23-BCS-052.pdf  (run from anywhere:  python report/build_report.py).

Screenshots are read from report/screens/. A missing file is drawn as a grey placeholder box, so you
can add the screenshots later and just run the script again.  Needs:  pip install reportlab pillow pypdf
"""
import re
from pathlib import Path

from PIL import Image as PILImage
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "report" / "screens"
OUT = ROOT / "report" / "FA23-BCS-052.pdf"
W = A4[0] - 3.0 * cm          # usable width
missing = []
used = []


def clean(s):                 # the built-in PDF fonts only know cp1252
    return s.encode("cp1252", "replace").decode("cp1252")


ss = getSampleStyleSheet()
BODY = ParagraphStyle("b", parent=ss["Normal"], fontSize=8.6, leading=11.2, spaceAfter=3)
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=15, leading=18, spaceBefore=2, spaceAfter=4,
                    textColor=colors.HexColor("#14365d"))
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=10, leading=12, spaceBefore=5, spaceAfter=2)
CAP = ParagraphStyle("c", parent=BODY, fontSize=7, leading=8.4, alignment=TA_CENTER, textColor=colors.HexColor("#444"))
SMALL = ParagraphStyle("s", parent=BODY, fontSize=7.6, leading=9.6)
TITLE = ParagraphStyle("t", parent=ss["Title"], fontSize=17, leading=20, spaceAfter=1)
SUB = ParagraphStyle("sub", parent=BODY, alignment=TA_CENTER, fontSize=9, textColor=colors.HexColor("#333"))


def code(text, size=6.2):
    return Preformatted(clean(text), ParagraphStyle("code", fontName="Courier", fontSize=size, leading=size + 1.1,
                                                     backColor=colors.HexColor("#f4f5f7"), borderPadding=3,
                                                     borderColor=colors.HexColor("#d0d4da"), borderWidth=0.4))


def shot(name, caption, width, max_h=None):
    """One screenshot (or a placeholder) with a caption, `width` points wide."""
    p = SHOTS / name
    if p.exists():
        used.append(name)
        iw, ih = PILImage.open(p).size
        h = width * ih / iw
        w = width
        if max_h and h > max_h:
            w, h = w * max_h / h, max_h
        img = Image(str(p), width=w, height=h)
    else:
        missing.append(name)
        h = max_h or 3.6 * cm
        img = Table([[Paragraph(f"<b>INSERT SCREENSHOT</b><br/>{name}", CAP)]], width, h,
                    style=[("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#c0392b")),
                           ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fdecea")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE")])
    return [img, Paragraph(clean(caption), CAP)]


def row(items, max_h=None, gap=0.3 * cm):
    n = len(items)
    cw = (W - gap * (n - 1)) / n
    cells = [shot(f, c, cw - 4, max_h) for f, c in items]
    t = Table([cells], colWidths=[cw] * n)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 1),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 1), ("TOPPADDING", (0, 0), (-1, -1), 1),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return t


def table(data, widths, size=7.6, header=True):
    rows = [[Paragraph(clean(str(c)), ParagraphStyle("tc", parent=BODY, fontSize=size, leading=size + 2,
                                                      spaceAfter=0)) for c in r] for r in data]
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8bec7")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e3e9f2")))
    t.setStyle(TableStyle(st))
    return t


# ------------------------------------------------------------------ architecture diagram
def diagram():
    d = Drawing(W, 9.1 * cm)
    X = W / 520.0

    def box(x, y, w, h, title, sub="", fill="#e8f0fb", n=None):
        d.add(Rect(x * X, y, w * X, h, rx=4, ry=4, fillColor=colors.HexColor(fill), strokeColor=colors.HexColor("#46628a"),
                   strokeWidth=0.8))
        d.add(String((x + w / 2) * X, y + h - 11, title, textAnchor="middle", fontName="Helvetica-Bold", fontSize=7.4))
        for i, line in enumerate(sub.split("\n")):
            d.add(String((x + w / 2) * X, y + h - 21 - i * 8, line, textAnchor="middle", fontName="Helvetica", fontSize=6.3))
        if n:
            d.add(Rect((x - 3) * X, y + h - 9, 12, 12, rx=6, ry=6, fillColor=colors.HexColor("#14365d"), strokeColor=None))
            d.add(String((x - 3) * X + 6, y + h - 6, str(n), textAnchor="middle", fontName="Helvetica-Bold", fontSize=7,
                         fillColor=colors.white))

    def arrow(x1, y1, x2, y2, label="", dash=False):
        ln = Line(x1 * X, y1, x2 * X, y2, strokeColor=colors.HexColor("#333"), strokeWidth=1)
        if dash:
            ln.strokeDashArray = [3, 2]
        d.add(ln)
        import math
        a = math.atan2(y2 - y1, x2 * X - x1 * X)
        px, py = x2 * X, y2
        d.add(Polygon([px, py, px - 6 * math.cos(a - 0.4), py - 6 * math.sin(a - 0.4),
                       px - 6 * math.cos(a + 0.4), py - 6 * math.sin(a + 0.4)], fillColor=colors.HexColor("#333"),
                      strokeColor=None))
        if label:
            d.add(String(((x1 + x2) / 2) * X, (y1 + y2) / 2 + 3, label, textAnchor="middle", fontName="Helvetica-Oblique",
                         fontSize=5.8))

    H = 34
    # row 1 (top)
    box(5, 215, 100, H, "Grader / developer", "git push data/batch_XX.csv", "#fff4d6", 1)
    box(150, 215, 100, H, "GitHub repo", "pdc-a2-fa23-bcs-052", n=2)
    box(300, 215, 215, H, "Jenkins (EC2 VM, :8080)", "Freestyle job food101-pipeline\nGitHub hook trigger + Execute shell", n=3)
    arrow(105, 232, 150, 232)
    arrow(250, 232, 300, 232, "webhook")
    # row 2 (Kaggle)
    box(5, 128, 120, H + 6, "Kaggle dataset (private)", "food101-batches\nsplit.py + config + batch csv", "#e6f6ea", 4)
    box(165, 128, 175, H + 6, "Kaggle kernel food101-train", "GPU T4 x2 : load ckpt, retrain 5 epochs\non batch + 30,000 random train.txt", "#e6f6ea", 5)
    box(380, 128, 135, H + 6, "Kernel output", "model.pt + metrics.json\n(accuracy, gpus, minutes)", "#e6f6ea", 6)
    arrow(400, 215, 90, 168, "kaggle datasets version", dash=False)
    arrow(125, 148, 165, 148, "")
    arrow(340, 148, 380, 148, "")
    arrow(447, 168, 447, 215, "download + poll")
    # row 3
    box(5, 30, 140, H + 10, "Gate in Jenkins", "GET /accuracy of running app\n(0 if down)  vs  new accuracy", "#fde9d9", 7)
    box(185, 30, 150, H + 10, "better: DEPLOY", "ckpt dataset v+1, docker build,\npush :latest + :build-N, docker run", "#e6f6ea", 8)
    box(375, 30, 140, H + 10, "Docker Hub + web app", "abdullahcmd/fa23-bcs-052-food101\ncontainer food101 on :8000", "#e8f0fb", 9)
    arrow(447, 128, 145, 66, "metrics.json")
    arrow(145, 56, 185, 56, "yes")
    arrow(335, 56, 375, 56)
    d.add(String(5 * X, 20, 'not better: print "model rejected", change nothing (build still succeeds)', textAnchor="start",
                 fontName="Helvetica-Oblique", fontSize=6.5, fillColor=colors.HexColor("#8a3b12")))
    d.add(String(260 * X, 4, 'better: print "model deployed"', textAnchor="middle", fontName="Helvetica-Oblique",
                 fontSize=6.5, fillColor=colors.HexColor("#1d6b34")))
    return d


# ------------------------------------------------------------------ content
story = []
story += [Paragraph("PDC Assignment 2 - Food-101 CI/CD with Jenkins, Kaggle GPUs and Docker", TITLE),
          Paragraph("MUHAMMAD ABDULLAH &nbsp;|&nbsp; FA23-BCS-052 &nbsp;|&nbsp; CSC334 Parallel and Distributed Computing", SUB),
          Paragraph("Web app: http://100.60.254.49:8000 &nbsp;|&nbsp; Jenkins: http://100.60.254.49:8080/job/food101-pipeline/ "
                    "&nbsp;|&nbsp; GitHub: github.com/abdullahcmd/pdc-a2-fa23-bcs-052 &nbsp;|&nbsp; Docker Hub: "
                    "abdullahcmd/fa23-bcs-052-food101", ParagraphStyle("u", parent=SUB, fontSize=7.4)),
          Spacer(1, 4)]

# 1 Architecture
story += [Paragraph("Architecture", H1), diagram(), Spacer(1, 3),
          Paragraph("<b>Pipeline.</b> (1) A push of <font face='Courier'>data/batch_XX.csv</font> to GitHub (2) fires a webhook "
                    "to (3) Jenkins on the EC2 VM. Jenkins (4) uploads the batch as a new version of a private Kaggle dataset "
                    "and (5) pushes the Kaggle script kernel (GPU T4 x2), which loads the last checkpoint and fine-tunes it for 5 "
                    "epochs on the batch rows plus 30,000 random training images (anti-forgetting replay). (6) Jenkins polls "
                    "until the run completes (it waits while the run is queued or running and fails only if Kaggle reports an "
                    "error), downloads <font face='Courier'>model.pt</font> + <font face='Courier'>metrics.json</font> and "
                    "(7) compares the new accuracy with the <font face='Courier'>/accuracy</font> of the running app (0 if the "
                    "app is down). (8) If better it uploads the checkpoint, builds the image, pushes "
                    "<font face='Courier'>:latest</font> and <font face='Courier'>:build-N</font> and restarts the container "
                    "(<font face='Courier'>--restart always</font>) and prints <i>model deployed</i>; otherwise it prints "
                    "<i>model rejected</i> and leaves the app and image untouched. (9) The FastAPI app serves "
                    "<font face='Courier'>GET /accuracy</font> and <font face='Courier'>POST /predict</font> from the "
                    "<font face='Courier'>metrics.json</font> and <font face='Courier'>model.pt</font> baked into the image.",
                    BODY),
          table([["Part", "Choice"],
                 ["Model", "ResNet-50 (ImageNet weights) fine-tuned on this student's Food-101 split (70,700 train / 20,200 test, "
                           "seed 915433393; the 10% reserved images are never used). SGD+Nesterov, label smoothing 0.1, cosine "
                           "LR, AMP, in-RAM image store with GPU-side augmentation."],
                 ["First training", "Kaggle T4 x2 (nn.DataParallel), test accuracy 0.8347, gpus 2, train_minutes 81.1."],
                 ["Serving", "FastAPI + CPU PyTorch in python:3.11-slim, port 8000, started with docker run -d --restart always."]],
                [2.6 * cm, W - 2.6 * cm]),
          Spacer(1, 4)]

# 2 Jenkins
story += [Paragraph("Jenkins", H1),
          Paragraph("Freestyle job <b>food101-pipeline</b> on the same EC2 VM as the app. <b>SCM:</b> Git, the GitHub repo, branch "
                    "*/main. <b>Trigger:</b> \"GitHub hook trigger for GITScm polling\" with the repository webhook "
                    "<font face='Courier'>http://100.60.254.49:8080/github-webhook/</font> (push events). <b>Secrets</b> (Kaggle "
                    "username + token, Docker Hub user + token) are Jenkins Credentials bound as environment variables; nothing "
                    "secret is in the repo or in the log (Jenkins masks the values). <b>Security:</b> \"Logged-in users can do "
                    "anything\" with \"Allow anonymous read access\". <b>Build step:</b> one Execute shell step (script below).",
                    BODY),
          row([("01_jenkins_scm.png", "Source Code Management"), ("02_jenkins_trigger.png", "Build trigger"),
               ("13_github_webhook.png", "GitHub webhook (recent delivery OK)")], max_h=4.6 * cm),
          row([("03_jenkins_build_step.png", "Execute shell build step"), ("08_jenkins_job.png", "Job page and build history")],
              max_h=4.6 * cm),
          Paragraph("Execute shell script (identical to <font face='Courier'>jenkins/build.sh</font> in the repo):", H2),
          code((ROOT / "jenkins" / "build.sh").read_text(), 5.3),
          Spacer(1, 4)]

# 3 Dockerfile
story += [Paragraph("Dockerfile", H1),
          Paragraph("Inference only, so the image uses CPU PyTorch (small enough for the 2 GB VM). Jenkins puts the new "
                    "<font face='Courier'>model.pt</font> and <font face='Courier'>metrics.json</font> in the build context; "
                    "<font face='Courier'>/accuracy</font> reads the baked-in <font face='Courier'>metrics.json</font>.", BODY),
          code((ROOT / "Dockerfile").read_text(), 6.6),
          Paragraph("kaggle/kernel-metadata.json", H2),
          code((ROOT / "kaggle" / "kernel-metadata.json").read_text(), 6.6),
          Paragraph("<b>enable_gpu</b> + <b>--accelerator NvidiaTeslaT4</b> on <font face='Courier'>kaggle kernels push</font> gives the "
                    "T4 x2 session (the log prints <i>GPU count: 2</i>); the three <b>dataset_sources</b> are the Food-101 images "
                    "(stay on Kaggle), the per-build batch and the checkpoint of the deployed model.", BODY),
          row([("06_app_accuracy.png", "GET /accuracy of the running app (browser)")], max_h=2.3 * cm),
          row([("07_dockerhub_tags.png", "Docker Hub: public image abdullahcmd/fa23-bcs-052-food101 with latest + build-0 tags")], max_h=6.4 * cm),
          row([("09_github_repo.png", "GitHub repository layout")], max_h=5.2 * cm),
          Spacer(1, 4)]

# 4 Console log
_raw = clean((ROOT / "report" / "console_build4.txt").read_text()).split("\n")
_out, _i = [], 0
while _i < len(_raw):                                  # collapse runs of identical lines (the 30-second status polls)
    _j = _i
    while _j + 1 < len(_raw) and _raw[_j + 1] == _raw[_i]:
        _j += 1
    _out.append(_raw[_i])
    if _j > _i:
        _out.append("   ... the line above repeated %d more times (status polled every 30 s) ..." % (_j - _i))
    _i = _j + 1
log = "\n".join(_out)
story += [Paragraph("Console log", H1),
          Paragraph("Complete console output of Jenkins build #4, triggered by the push of <font face='Courier'>data/batch_test.csv</font> "
                    "(1,000 rows; secrets show as ****, download progress bars removed, repeated status lines collapsed). The retrained model scored 0.833, not "
                    "better than the running 0.8347, so the build ended with <i>model rejected</i>, <i>Finished: SUCCESS</i>, and the "
                    "app, accuracy and image digest stayed unchanged.", BODY),
          code(log, 5.5),
          row([("14_console_start.png", "Console of build #4: start (SCM checkout, batch found, upload)"),
               ("10_console_end.png", "Console of build #4: end (gate, \"model rejected\", Finished: SUCCESS)")], max_h=4.6 * cm),
          Spacer(1, 4)]

# 5 Speedup
story += [Paragraph("Speedup", H1),
          Paragraph("<b>Kaggle time: first training vs retrain</b> (both on GPU T4 x2; retrain = build #4, numbers from the Kaggle log).", H2),
          table([["", "First training (build-0)", "Retrain (build #4, batch_test.csv)"],
                 ["Images per epoch / epochs", "70,700 / 15 (20 planned, cut to fit the time budget)", "31,000 (1,000 batch + 30,000 replay) / 5"],
                 ["Resolution", "224 px for epoch 1, then 176 px", "176 px"],
                 ["Loading images into RAM", "~12.5 min (90,900 train+test images)", "8.1 min (483 s, 50,779 images)"],
                 ["Training time (metrics.json)", "81.1 min (epoch 1: 447 s, epochs 2-15: ~308 s)", "12.6 min (~133 s per epoch)"],
                 ["Whole Kaggle run", "105.5 min (6,331 s, includes the 1-GPU/2-GPU benchmark)", "21.3 min (1,276 s)"],
                 ["Jenkins build, push to result", "-", "22 min (00:24 to 00:46)"]],
                [4.3 * cm, (W - 4.3 * cm) / 2, (W - 4.3 * cm) / 2]),
          Paragraph("The retrain is about <b>6.4x</b> shorter in training time (81.1 vs 12.6 min) and about <b>5x</b> shorter end to end, because it "
                    "starts from the saved checkpoint and trains 5 epochs on 31,000 images instead of 15 epochs on 70,700.", BODY),
          Paragraph("<b>1 GPU vs 2 GPUs: time of one full epoch</b> (70,700 images, 224 px, same script, built-in benchmark of the first run).", H2),
          table([["Setup", "Epoch time", "Throughput", "Speedup"],
                 ["1 x T4 (batch 96)", "225.9 s", "313 img/s", "1.0x"],
                 ["2 x T4, nn.DataParallel (batch 192)", "454.9 s", "155 img/s", "0.5x (slower)"]],
                [6.5 * cm, 3.2 * cm, 3.2 * cm, W - 12.9 * cm]),
          Paragraph("<b>Result and analysis.</b> The job did use two GPUs (<i>gpus = 2</i> in metrics.json, log: GPU count 2), but in this "
                    "implementation two T4s were <b>not faster</b> than one: an epoch took twice as long. I measured it instead of assuming "
                    "a speedup. One hypothesis, that autocast (fp16) is not applied inside the nn.DataParallel worker threads so the replicas "
                    "run in fp32, was tested by forcing autocast inside the model's forward; the 2-GPU throughput stayed the same "
                    "(~230 img/s at 176 px before and after), so that was not the cause. The likely cause is the overhead of nn.DataParallel "
                    "on two PCIe T4s without NVLink (the model is replicated and gradients are gathered through GPU 0 on every step, which "
                    "costs more than the compute saved). I did not profile it further; "
                    "DistributedDataParallel (one process per GPU) is the next thing to try. Mixed precision, channels_last and keeping the "
                    "decoded images in RAM with GPU-side augmentation are what made the single-run training fit in 81 minutes on Kaggle's 4 CPU cores.", BODY),
          row([("15_kaggle_first_run.png", "Kaggle log of the first training: epoch 1 took 447 s at 224 px, so the time budget lowered it to 176 px and 15 epochs")], max_h=5.0 * cm),
          row([("12_kaggle_bench_1gpu.png", "Kaggle log: benchmark, 1 GPU: one epoch 225.9 s (313 img/s)")], max_h=5.0 * cm),
          row([("11_kaggle_bench.png", "Kaggle log: benchmark, 2 GPUs: one epoch 454.9 s (155 img/s), speedup 0.5x")], max_h=5.0 * cm)]


def footer(c, d):
    c.saveState()
    c.setFont("Helvetica", 7)
    c.setFillColor(colors.HexColor("#666"))
    c.drawString(1.5 * cm, 0.9 * cm, "FA23-BCS-052  MUHAMMAD ABDULLAH  -  CSC334 Assignment 2")
    c.drawRightString(A4[0] - 1.5 * cm, 0.9 * cm, f"Page {d.page}")
    c.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.3 * cm,
                        bottomMargin=1.6 * cm, title="FA23-BCS-052 - PDC Assignment 2", author="MUHAMMAD ABDULLAH")
doc.build(story, onFirstPage=footer, onLaterPages=footer)

from pypdf import PdfReader  # noqa: E402

pages = len(PdfReader(str(OUT)).pages)
have = len(set(used))
print(f"wrote {OUT}  ({pages} pages, limit 6)")
print(f"screenshots embedded: {have} (need >= 8)")
if missing:
    print("MISSING screenshots (red boxes in the PDF):", ", ".join(sorted(set(missing))))
if pages > 6:
    print("WARNING: more than 6 pages!")
