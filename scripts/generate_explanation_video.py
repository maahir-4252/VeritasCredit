"""Generate a detailed, narrated 1080p walkthrough & research explanation video for VeritasCredit."""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from typing import List, Tuple

import edge_tts
import imageio_ffmpeg
from moviepy import AudioFileClip
from PIL import Image, ImageDraw, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parent.parent
SHOT_DIR = ROOT / "outputs" / "video_assets" / "screenshots"
FIG_DIR = ROOT / "outputs" / "figures"
AUDIO_DIR = ROOT / "outputs" / "video_assets" / "audio"
SLIDE_DIR = ROOT / "outputs" / "video_assets" / "slides"
OUT_VIDEO = ROOT / "outputs" / "VeritasCredit_Explanation_Tutorial.mp4"
OUT_AUDIO = ROOT / "outputs" / "VeritasCredit_Easy_Audio_Explanation.mp3"
OUT_SCRIPT = ROOT / "outputs" / "Easy_Audio_Script.txt"

AUDIO_DIR.mkdir(parents=True, exist_ok=True)
SLIDE_DIR.mkdir(parents=True, exist_ok=True)

W, H = 1920, 1080
FPS = 30

# Fonts
FONT_BOLD = r"C:\Windows\Fonts\segoeuib.ttf"
FONT_SEMI = r"C:\Windows\Fonts\seguisb.ttf"
FONT_REG = r"C:\Windows\Fonts\segoeui.ttf"
FONT_MONO = r"C:\Windows\Fonts\consola.ttf"

# Palette matching VeritasCredit & editorial tutorial style
BG_CANVAS = (250, 249, 246)     # #FAF9F6
HEADER_GREEN = (15, 81, 50)     # #0F5132
BRAND_GREEN = (20, 83, 61)      # #14533D
MINT_BG = (214, 245, 227)       # #D6F5E3
MINT_TEXT = (15, 107, 67)       # #0F6B43
INK_DARK = (20, 20, 19)         # #141413
INK_MUTED = (87, 86, 79)        # #57564F
BORDER_LIGHT = (229, 227, 220)  # #E5E3DC
CARD_BG = (255, 255, 255)


def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size=size)
    except Exception:
        return ImageFont.truetype(FONT_REG, size=size)


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> List[str]:
    words = text.split()
    lines: List[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), cand, font=font)
        if bbox[2] - bbox[0] <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _draw_shadow_card(
    canvas: Image.Image,
    xy: Tuple[int, int, int, int],
    radius: int = 18,
    fill: Tuple[int, int, int] = CARD_BG,
    accent_left: Tuple[int, int, int] | None = None,
) -> None:
    x0, y0, x1, y1 = xy
    # Soft subtle shadow
    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.rounded_rectangle([x0 + 2, y0 + 5, x1 + 2, y1 + 8], radius=radius, fill=(15, 23, 42, 18))
    shadow = shadow.filter(ImageFilter.GaussianBlur(8))
    canvas.paste(Image.alpha_composite(canvas.convert("RGBA"), shadow).convert("RGB"))

    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=fill, outline=BORDER_LIGHT, width=2)
    if accent_left is not None:
        draw.rounded_rectangle([x0, y0 + 8, x0 + 7, y1 - 8], radius=3, fill=accent_left)


def _paste_fitted_image(
    canvas: Image.Image,
    img_path: Path,
    box: Tuple[int, int, int, int],
    caption: str | None = None,
) -> None:
    x0, y0, x1, y1 = box
    _draw_shadow_card(canvas, (x0, y0, x1, y1), radius=20, fill=(255, 255, 255))

    pad = 16
    cap_h = 34 if caption else 0
    avail_w = (x1 - x0) - 2 * pad
    avail_h = (y1 - y0) - 2 * pad - cap_h

    src = Image.open(img_path).convert("RGB")
    scale = min(avail_w / src.width, avail_h / src.height)
    nw, nh = max(1, int(src.width * scale)), max(1, int(src.height * scale))
    resized = src.resize((nw, nh), Image.Resampling.LANCZOS)

    px = x0 + pad + (avail_w - nw) // 2
    py = y0 + pad + (avail_h - nh) // 2
    canvas.paste(resized, (px, py))

    if caption:
        draw = ImageDraw.Draw(canvas)
        f_cap = _load_font(FONT_REG, 19)
        draw.text((x0 + pad + 6, y1 - cap_h - 6), caption, font=f_cap, fill=INK_MUTED)


def _paste_dual_figures(
    canvas: Image.Image,
    fig_top: Path,
    fig_bot: Path,
    box: Tuple[int, int, int, int],
) -> None:
    x0, y0, x1, y1 = box
    gap = 20
    mid_y = (y0 + y1) // 2
    _paste_fitted_image(canvas, fig_top, (x0, y0, x1, mid_y - gap // 2))
    _paste_fitted_image(canvas, fig_bot, (x0, mid_y + gap // 2, x1, y1))


def _draw_overview_diagram(canvas: Image.Image, box: Tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    _draw_shadow_card(canvas, (x0, y0, x1, y1), radius=22, fill=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    steps = [
        ("1", "Loan Intake & Model Scoring", "14 structured features across 5 regimes · Logistic, RF, GBDT, MLP"),
        ("2", "Type-Aware Stress Probes (σ)", "Continuous Gaussian · Skewed Log-Normal · Discrete Int · Binary Flips"),
        ("3", "SHAP & LIME Stability Audit", "Measures Cosine, Top-3 Jaccard, Spearman ρ & Sign-Flip Rate"),
        ("4", "Compliance Gate & Recourse", "Auto-issue ECOA Notice if stable · Escalate to Officer if fragile"),
    ]
    f_num = _load_font(FONT_BOLD, 24)
    f_title = _load_font(FONT_BOLD, 25)
    f_sub = _load_font(FONT_REG, 20)
    f_arrow = _load_font(FONT_BOLD, 28)

    pad_x = 34
    cur_y = y0 + 36
    card_h = 132
    gap_y = 48

    for idx, (num, title, desc) in enumerate(steps):
        cx0, cy0, cx1, cy1 = x0 + pad_x, cur_y, x1 - pad_x, cur_y + card_h
        draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=16, fill=(246, 245, 241), outline=BORDER_LIGHT, width=2)
        # Circle badge
        bx, by = cx0 + 28, (cy0 + cy1) // 2 - 24
        draw.ellipse([bx, by, bx + 48, by + 48], fill=BRAND_GREEN)
        nb = draw.textbbox((0, 0), num, font=f_num)
        draw.text((bx + (48 - (nb[2] - nb[0])) // 2, by + 9), num, font=f_num, fill=(255, 255, 255))

        draw.text((bx + 70, cy0 + 26), title, font=f_title, fill=INK_DARK)
        draw.text((bx + 70, cy0 + 68), desc, font=f_sub, fill=INK_MUTED)

        if idx < len(steps) - 1:
            ax = (cx0 + cx1) // 2 - 8
            ay = cy1 + 8
            draw.text((ax, ay), "↓", font=f_arrow, fill=MINT_TEXT)
        cur_y += card_h + gap_y


SLIDES = [
    {
        "tag": "TRUSTWORTHY AI • OVERVIEW",
        "title": "Explainability Under Pressure",
        "subtitle": "VeritasCredit: Compliant Lending & XAI Stability Auditing",
        "cards": [
            (
                "What Our Application Does",
                "VeritasCredit is a smart bank loan checking app. It scores a customer's loan form, explains why it said Approved or Denied, and tests whether that reason stays steady before sending any letter.",
            ),
            (
                "Why We Built It (The Problem)",
                "If minor rounding or a $50 change makes the AI give a totally different rejection reason for the same Denied decision, customers get unfair, confusing answers.",
            ),
            (
                "What We Test Under the Hood",
                "We evaluate 2,304 cases across 4 AI models, SHAP vs. LIME, 6 shaking strengths, and 5 feature types—holding unstable notices for human review.",
            ),
        ],
        "visual": ("diagram", None),
        "narration": (
            "Hi! Let's start with what our application actually does, in very simple words. "
            "We built a smart bank loan checking app called VeritasCredit. When a customer applies for a loan, an AI looks at their details—like their income, savings, and credit score—and decides Approved or Denied, along with a reason why. "
            "Now, here is what makes our app special: before sending an automatic rejection letter to the customer, our app adds a safety check. "
            "It gently shakes the customer's numbers a few times—just like small real-world changes or rounding, say fifty dollars more in savings—to see if the AI's reason stays honest and steady. "
            "If the reason stays steady, the app sends the letter automatically. If the AI's reason keeps changing and contradicting itself, our app stops the letter and hands the file to a real human manager to review! "
            "That safety idea is our Trustworthy AI topic, Explainability Under Pressure—and inside this project, we test two popular explanation tools, SHAP and LIME, across different AI models, shaking levels, and data types to see when explanations can be trusted."
        ),
    },
    {
        "tag": "STEP 1 • UNDERWRITING DESK",
        "title": "Borderline Case & Pressure Gate",
        "subtitle": "Blocking Unstable Adverse-Action Notices in Real Time",
        "cards": [
            (
                "Applicant Intake & Scoring",
                "Loan officers enter or load applicant profiles across 14 structured features—covering Continuous, Skewed, Discrete, Binary, and Correlated regimes.",
            ),
            (
                "Monte-Carlo Stress Probes",
                "For each application, the backend runs N type-aware perturbations at verification jitter σ = 0.14 and evaluates both SHAP and LIME stability.",
            ),
            (
                "Automated Notice Blocked",
                "For borderline applicant Rohan Kulkarni (50.8% default risk), the decision holds in only 50% of probes—so the gate blocks the automated notice and flags it for review.",
            ),
        ],
        "visual": ("image", SHOT_DIR / "ui_1_underwriting_borderline.png", "Live Underwriting Desk: Borderline applicant LN-2026-1016 blocked by Compliance Gate"),
        "narration": (
            "Let's walk through a real example inside our VeritasCredit app. "
            "On the left side, a bank officer enters Rohan Kulkarni's details—his income of about 22 thousand dollars, his loan request of 31 thousand dollars, and his credit score. "
            "When we click Run Underwriting, the AI predicts a 50.8 percent chance that Rohan might miss payments. That is barely above the 50 percent cutoff, so the AI says Denied. "
            "Now here is the smart part. Before trusting that rejection, our app gently shakes Rohan's numbers six times, just like normal day-to-day changes in bank balances or credit card bills. "
            "In half of those tiny shakes, the AI flips its answer, and the explanation trust score drops to 75 out of 100. "
            "So our safety gate steps in and says: Stop! Do not send an automatic rejection letter. Instead, it holds the letter and sends Rohan's file to a human manager to double-check."
        ),
    },
    {
        "tag": "STEP 2 • RECOURSE & STABILITY",
        "title": "Path to Approval & Stress Envelope",
        "subtitle": "Verifying Feature Attributions & Actionable Counterfactuals",
        "cards": [
            (
                "Actionable Path to Approval",
                "Our sparse counterfactual engine identifies minimal, domain-valid adjustments—here, lifting Bureau Score from 740.7 to 744.9 reduces risk from 50.8% to 47.8%.",
            ),
            (
                "One-Click Recourse Simulation",
                "Underwriters or applicants can click Simulate Recommended Changes to immediately re-run the scoring model and verify stability at the improved profile.",
            ),
            (
                "SHAP vs. LIME Probe Envelopes",
                "The Matplotlib stress envelope contrasts clean attributions against mean plus-or-minus one standard deviation error bars across all stress probes.",
            ),
        ],
        "visual": ("image", SHOT_DIR / "ui_2_stability_envelope.png", "Matplotlib & Seaborn Decision Attribution Stability Certificate (Clean vs. Stress Envelope)"),
        "narration": (
            "Now, what if Rohan asks: What small change can I make so I actually get approved? "
            "Our app automatically searches for the smallest realistic fixes—without suggesting impossible things like changing your age—and shows him a clear Path to Approval. "
            "Here, raising his credit score by just four points lowers his risk from 50.8 percent down to 47.8 percent, turning Denial into Approval. "
            "Below that, we compare the two popular explanation tools: SHAP and LIME. "
            "Think of SHAP like a fair accountant who checks every possible combination of your details to split credit accurately. "
            "Think of LIME like someone throwing random darts near your profile to guess a quick local rule. "
            "In our chart on the right, SHAP's bars stay tight and steady when we shake the numbers, while LIME's error bars wobble much wider."
        ),
    },
    {
        "tag": "STEP 3 • CERTIFIED APPROVAL",
        "title": "Prime Applicant: Gate Passed",
        "subtitle": "When Decisions & Top Reason Codes Hold Steady Under Pressure",
        "cards": [
            (
                "Far-From-Boundary Robustness",
                "For Prime Applicant Priya Nair, default risk is low and well away from the 50% threshold—preserving the Approval decision in 100% of stress probes.",
            ),
            (
                "Consistent SHAP & LIME Reasons",
                "Both SHAP and LIME retain high cosine alignment and zero top-five sign flips, earning a passing Composite Explanation Trust Score.",
            ),
            (
                "Auto-Issued Customer Notice",
                "Because the Compliance Gate passes, the official loan approval summary and ECOA-mapped reason codes are cleared for automated delivery.",
            ),
        ],
        "visual": ("image", SHOT_DIR / "ui_3_prime_approved.png", "Prime Approved profile passing Compliance Gate with Auto-Issued status"),
        "narration": (
            "Now compare Rohan's tricky borderline case with an easy approval case: Priya Nair. "
            "Priya has strong income, healthy savings, and a clean payment history, so she is nowhere near the 50-50 danger zone. "
            "When our app shakes her numbers six times, the AI says Approved every single time—100 percent steady—and both SHAP and LIME keep pointing to the exact same top reasons without flipping. "
            "Because the explanation is rock-solid, the safety gate turns green and sends out her approval notice automatically. "
            "This proves our safety gate does not slow down clear applications—it only pauses the risky, unstable ones."
        ),
    },
    {
        "tag": "STEP 4 • HUMAN OVERSIGHT",
        "title": "Underwriter Escalation Queue",
        "subtitle": "Human-in-the-Loop Resolution & Compliance Audit Ledger",
        "cards": [
            (
                "Live Underwriting Pipeline",
                "Every evaluated loan enters the bank's operational ledger, separating Auto-Issued compliant notices from Escalated cases held due to XAI instability.",
            ),
            (
                "Diagnostic Case Review Drawer",
                "Clicking any escalated case (such as LN-2026-1001) surfaces the exact gate trigger, SHAP/LIME cosine metrics, and any features that flipped signs under stress.",
            ),
            (
                "Officer Disposition & CSV Export",
                "Senior underwriters log verification notes, execute Approve Override or Confirm Denial, and export the full compliance ledger as CSV.",
            ),
        ],
        "visual": ("image", SHOT_DIR / "ui_4_escalation_queue.png", "Escalation Queue: 15 screened applications with Officer Review Drawer and CSV Export"),
        "narration": (
            "So where do all those paused applications go? They go straight into the Escalation Queue, shown here. "
            "Out of 15 loan applications, 7 were steady enough to handle automatically, while 8 were held back for a human officer. "
            "When the officer clicks on an escalated case like Aarav Mehta on the right, they immediately see why the system paused it, along with the provisional reasons like late payments or income. "
            "After checking real documents, the officer writes a quick note and clicks Approve Override or Confirm Denial, and every decision is saved in an audit table ready to export."
        ),
    },
    {
        "tag": "STEP 5 • CROSS-DOMAIN & BYO DATA",
        "title": "Clinical Triage & Custom CSV",
        "subtitle": "Generalizing Pressure Audits Beyond Credit Underwriting",
        "cards": [
            (
                "Clinical Oncology & Diabetes Screening",
                "The same portfolio compliance screen audits Breast Cancer Wisconsin biopsy models (ROC-AUC 0.993) and Diabetes Progression biomarkers.",
            ),
            (
                "Bring-Your-Own-CSV Auto-Profiler",
                "Upload any tabular CSV file: the profiler detects Binary, Correlated (|r| ≥ 0.80), Discrete, Skewed, and Continuous columns automatically.",
            ),
            (
                "Portfolio Risk vs. Trust Matrix",
                "Our Matplotlib scatter plot maps every case's predicted risk probability against its composite Trust Score, highlighting the Flagged Human-Review Zone (< 65).",
            ),
        ],
        "visual": ("image", SHOT_DIR / "ui_5_clinical_audit.png", "Cross-Domain Clinical Oncology Screening with Portfolio Compliance Scatter Plot"),
        "narration": (
            "Does Explainability Under Pressure only matter for banks? Not at all! "
            "In the Clinical and CSV tab, we run the exact same check on medical data—like cancer biopsy screening and diabetes risk—where an unstable explanation could confuse a doctor. "
            "You can even upload your own CSV spreadsheet from any topic. Our app automatically inspects each column, trains a model, and draws a simple safety map: green dots at the top mean the explanation is safe to trust, while red dots at the bottom warn that a human expert should review the case."
        ),
    },
    {
        "tag": "RESEARCH RQ1 & RQ2 • MODELS & σ",
        "title": "Model Geometry & Noise Decay",
        "subtitle": "2,304 Paired Evaluations Across 4 Architectures & 6 Stress Levels",
        "cards": [
            (
                "SHAP Outperforms LIME Across All Models",
                "Across 2,304 evaluations, SHAP averages 0.927 cosine similarity and 0.851 Spearman correlation, versus LIME at 0.840 cosine and 0.677 Spearman.",
            ),
            (
                "Exact vs. Sampling-Based Explainers",
                "At σ = 0.20, LinearSHAP (Logistic Regression) achieves 0.914 Spearman rank correlation and TreeSHAP (GBDT / RF) achieves 0.868 / 0.864, while MLP KernelSHAP drops to 0.779.",
            ),
            (
                "LIME Degrades Uniformly (~0.65–0.70)",
                "Because LIME relies on local perturbation sampling and continuous binning, its rank stability drops to 0.651–0.696 even on smooth linear models.",
            ),
        ],
        "visual": ("dual", FIG_DIR / "fig1_stability_curves_cosine.png", FIG_DIR / "fig2_model_explainer_heatmap.png"),
        "narration": (
            "Now let's look at the research experiments we ran to prove all of this with real measurements—over 2,300 tests across three datasets. "
            "First, we checked what happens as we shake the inputs harder—from a tiny 2 percent shake up to a large 50 percent shake—across four different kinds of AI models: "
            "a simple straight-line model called Logistic Regression, two decision-tree models called Random Forest and Gradient Boosting, and a brain-like Neural Network. "
            "Look at the blue line versus the orange line: SHAP stays much steadier than LIME on every single model. Under a 20 percent shake, exact SHAP scores around 0.86 to 0.91 out of 1.0 on linear and tree models, while LIME drops down to 0.65 to 0.70—even on the simplest model!"
        ),
    },
    {
        "tag": "RESEARCH RQ3 & RQ4 • FEATURE TYPES",
        "title": "Feature Regimes & The Trust Gap",
        "subtitle": "Why Skewed, Discrete & Binary Features Break Explanations",
        "cards": [
            (
                "The Trustworthy AI Gap (σ = 0.20)",
                "Models preserve their predicted class 95.8% of the time at σ = 0.20—yet among those identical decisions, LIME's Top-3 feature agreement falls to 0.657 with 7.5% sign flips.",
            ),
            (
                "Skewed & Discrete Vulnerability (LIME)",
                "On Credit Risk at σ = 0.20, Skewed and Discrete features suffer ~26–29% sign-flip rates under LIME because quartile discretization creates brittle bin-edge jumps.",
            ),
            (
                "Binary Feature Sensitivity (SHAP)",
                "Under SHAP, Binary indicators exhibit the highest sign-flip probability (~8.5%) when discrete flips shift tree split paths.",
            ),
        ],
        "visual": ("dual", FIG_DIR / "fig4_trustworthy_ai_gap.png", FIG_DIR / "fig3_feature_type_vulnerability.png"),
        "narration": (
            "This slide shows the two most important discoveries of our research. "
            "First, look at the top chart, which we call the Trustworthy AI Gap. Under a 20 percent shake, the AI keeps the exact same Yes or No answer 95.8 percent of the time—that is the black dashed line near the top. "
            "Yet LIME's top three reasons fall down to 0.657—the orange line! In plain words: the AI gives the same decision, but invents a different excuse. "
            "Second, look at the bottom chart, where we tested five different kinds of columns: normal numbers like age, uneven money numbers like income, whole counts like late payments, Yes/No switches like homeownership, and twin columns like credit score and risk index. "
            "Uneven money numbers and whole-number counts broke the most under LIME—flipping direction 26 to 29 percent of the time—because LIME chops numbers into rigid buckets, so nudging a number slightly makes it jump across a bucket wall!"
        ),
    },
    {
        "tag": "ZERO-NOISE TEST & CONCLUSION",
        "title": "Stochasticity at σ = 0.0 & Takeaways",
        "subtitle": "Why Stability Certification Belongs in Production AI",
        "cards": [
            (
                "Zero-Noise Seed Instability (σ = 0.0)",
                "Even with zero input perturbation, changing LIME's random seed drops median Spearman rank correlation down to ~0.74 on Random Forest; MLP KernelSHAP also shows sampling variance.",
            ),
            (
                "Deterministic Exact SHAP",
                "LinearSHAP and TreeSHAP remain 100% deterministic (1.000 across seeds), eliminating explainer-induced randomness at zero noise.",
            ),
            (
                "Key Takeaway for Trustworthy AI",
                "Accuracy alone is insufficient: VeritasCredit demonstrates how runtime explanation stress-testing turns XAI research into an actionable compliance safeguard.",
            ),
        ],
        "visual": ("image", FIG_DIR / "fig5_zero_noise_stochasticity.png", "Zero-Noise Multi-Seed Stability (σ = 0.0): Exact SHAP (1.000) vs. LIME & KernelSHAP Variance"),
        "narration": (
            "Finally, we ran one surprise test with zero shaking at all. We kept the exact same customer numbers and simply asked SHAP and LIME to explain the decision multiple times with different random seeds. "
            "Exact SHAP on linear and tree models gave the exact same answer 100 percent of the time—flat at 1.0. "
            "But because LIME throws random darts every time it runs, even on the exact same customer with zero input changes, LIME's ranking consistency drops to around 0.74 on Random Forest! "
            "So here is the big takeaway: an accurate AI is not automatically a trustworthy AI. By testing Explainability Under Pressure across models, noise levels, and feature types—and building that check straight into VeritasCredit—we make AI decisions steady, honest, and safe for real people. Thank you!"
        ),
    },
]


async def _synth_edge_tts(text: str, out_mp3: Path, voice: str = "en-US-AndrewNeural") -> None:
    comm = edge_tts.Communicate(text, voice=voice, rate="-2%")
    await comm.save(str(out_mp3))


def _render_slide_image(idx: int, total: int, slide: dict) -> Path:
    img = Image.new("RGB", (W, H), BG_CANVAS)
    draw = ImageDraw.Draw(img)

    # Top Header Bar
    draw.rectangle([0, 0, W, 74], fill=HEADER_GREEN)
    f_logo = _load_font(FONT_BOLD, 20)
    f_hdr = _load_font(FONT_BOLD, 26)
    f_prog = _load_font(FONT_SEMI, 22)

    # Brand pill
    draw.rounded_rectangle([38, 17, 78, 57], radius=9, fill=(255, 255, 255))
    draw.text((45, 24), "VC", font=f_logo, fill=HEADER_GREEN)
    draw.text((94, 21), "VeritasCredit — Explainability Under Pressure", font=f_hdr, fill=(255, 255, 255))

    # Right progress bar
    prog_text = f"Slide {idx + 1} of {total}"
    draw.text((1525, 24), prog_text, font=f_prog, fill=(220, 242, 230))
    bar_x0, bar_y0, bar_x1, bar_y1 = 1665, 31, 1872, 43
    draw.rounded_rectangle([bar_x0, bar_y0, bar_x1, bar_y1], radius=6, fill=(10, 56, 35))
    fill_w = int((bar_x1 - bar_x0) * ((idx + 1) / total))
    draw.rounded_rectangle([bar_x0, bar_y0, bar_x0 + fill_w, bar_y1], radius=6, fill=(74, 222, 128))

    # Left Column Content
    lx = 58
    lw = 755

    # Mint tag pill
    f_tag = _load_font(FONT_BOLD, 17)
    tb = draw.textbbox((0, 0), slide["tag"], font=f_tag)
    pill_w = (tb[2] - tb[0]) + 34
    draw.rounded_rectangle([lx, 122, lx + pill_w, 158], radius=18, fill=MINT_BG)
    draw.text((lx + 17, 129), slide["tag"], font=f_tag, fill=MINT_TEXT)

    # Title + Subtitle
    f_title = _load_font(FONT_BOLD, 48)
    f_sub = _load_font(FONT_SEMI, 24)
    draw.text((lx, 178), slide["title"], font=f_title, fill=INK_DARK)
    draw.text((lx, 244), slide["subtitle"], font=f_sub, fill=MINT_TEXT)

    # 3 Left Info Cards
    f_ctitle = _load_font(FONT_BOLD, 24)
    f_cbody = _load_font(FONT_REG, 20)
    cy = 308
    card_gap = 22
    for c_title, c_body in slide["cards"]:
        lines = _wrap_text(draw, c_body, f_cbody, lw - 52)
        ch = 68 + len(lines) * 29 + 18
        _draw_shadow_card(img, (lx, cy, lx + lw, cy + ch), radius=14, accent_left=MINT_TEXT)
        draw = ImageDraw.Draw(img)
        draw.text((lx + 28, cy + 20), c_title, font=f_ctitle, fill=BRAND_GREEN)
        ty = cy + 56
        for line in lines:
            draw.text((lx + 28, ty), line, font=f_cbody, fill=INK_MUTED)
            ty += 29
        cy += ch + card_gap

    # Right Visual Panel
    rbox = (862, 122, 1862, 1020)
    vis = slide["visual"]
    if vis[0] == "diagram":
        _draw_overview_diagram(img, rbox)
    elif vis[0] == "image":
        _paste_fitted_image(img, vis[1], rbox, caption=vis[2])
    elif vis[0] == "dual":
        _paste_dual_figures(img, vis[1], vis[2], rbox)

    out_png = SLIDE_DIR / f"slide_{idx + 1:02d}.png"
    img.save(out_png, quality=95)
    return out_png


async def build_all_audio() -> List[Path]:
    paths: List[Path] = []
    script_lines: List[str] = []
    for i, slide in enumerate(SLIDES):
        mp3 = AUDIO_DIR / f"slide_{i + 1:02d}.mp3"
        if not mp3.exists():
            await _synth_edge_tts(slide["narration"], mp3)
            print(f"Synthesized easy audio {i + 1}/{len(SLIDES)}: {mp3.name}")
        paths.append(mp3)
        script_lines.append(f"=== Slide {i + 1}: {slide['title']} ===\n{slide['narration']}\n")
    OUT_SCRIPT.write_text("\n".join(script_lines), encoding="utf-8")
    return paths


def main():
    audio_paths = asyncio.run(build_all_audio())
    slide_imgs = [_render_slide_image(i, len(SLIDES), s) for i, s in enumerate(SLIDES)]

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    seg_dir = ROOT / "outputs" / "video_assets" / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    seg_paths: List[Path] = []
    total_dur = 0.0
    for i, (img_path, mp3_path) in enumerate(zip(slide_imgs, audio_paths)):
        aclip = AudioFileClip(str(mp3_path))
        aud_dur = float(aclip.duration)
        aclip.close()

        seg_dur = aud_dur + 1.1
        total_dur += seg_dur
        seg_mp4 = seg_dir / f"seg_{i + 1:02d}.mp4"
        if not seg_mp4.exists():
            fade_out_start = max(0.5, seg_dur - 0.30)
            cmd = [
                ffmpeg,
                "-y",
                "-loop", "1",
                "-framerate", str(FPS),
                "-t", f"{seg_dur:.3f}",
                "-i", str(img_path),
                "-i", str(mp3_path),
                "-filter_complex",
                (
                    f"[0:v]scale=1920:1080,fade=t=in:st=0:d=0.30,fade=t=out:st={fade_out_start:.3f}:d=0.30,format=yuv420p[v];"
                    f"[1:a]adelay=350|350,apad=whole_dur={seg_dur:.3f}[a]"
                ),
                "-map", "[v]",
                "-map", "[a]",
                "-c:v", "libx264",
                "-tune", "stillimage",
                "-preset", "fast",
                "-crf", "18",
                "-c:a", "aac",
                "-b:a", "192k",
                "-ar", "44100",
                "-ac", "2",
                "-t", f"{seg_dur:.3f}",
                str(seg_mp4),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            print(f"Encoded segment {i + 1}/{len(SLIDES)} ({seg_dur:.2f}s)")
        seg_paths.append(seg_mp4)

    concat_list = seg_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in seg_paths),
        encoding="utf-8",
    )
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_list),
            "-c", "copy",
            str(OUT_VIDEO),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    # Also export a standalone combined MP3 audio explanation
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_list),
            "-vn",
            "-c:a", "libmp3lame",
            "-b:a", "192k",
            str(OUT_AUDIO),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    print(f"Saved video: {OUT_VIDEO} (total duration={total_dur:.2f}s)")
    print(f"Saved audio: {OUT_AUDIO}")


if __name__ == "__main__":
    main()
