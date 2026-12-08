"""Record a real step-by-step live-clicking walkthrough video with left-side plain-English text."""

from __future__ import annotations

import asyncio
import subprocess
import time
from pathlib import Path
from typing import List, Tuple

import edge_tts
import imageio_ffmpeg
from moviepy import AudioFileClip
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from selenium import webdriver
from selenium.webdriver.chrome.options import Options as ChromeOptions
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.edge.options import Options as EdgeOptions
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait


ROOT = Path(__file__).resolve().parent.parent
LIVE_DIR = ROOT / "outputs" / "video_assets" / "live_walkthrough"
FRAMES_DIR = LIVE_DIR / "frames"
AUDIO_DIR = LIVE_DIR / "audio"
SEG_DIR = LIVE_DIR / "segments"
OUT_VIDEO = ROOT / "outputs" / "VeritasCredit_Live_Walkthrough.mp4"
OUT_AUDIO = ROOT / "outputs" / "VeritasCredit_Live_Walkthrough_Audio.mp3"

for d in (FRAMES_DIR, AUDIO_DIR, SEG_DIR):
    d.mkdir(parents=True, exist_ok=True)

W, H = 1920, 1080
FPS = 24
BROWSER_W, BROWSER_H = 1240, 920

FONT_BOLD = r"C:\Windows\Fonts\segoeuib.ttf"
FONT_SEMI = r"C:\Windows\Fonts\seguisb.ttf"
FONT_REG = r"C:\Windows\Fonts\segoeui.ttf"

BG_CANVAS = (250, 249, 246)
HEADER_GREEN = (15, 81, 50)
BRAND_GREEN = (20, 83, 61)
MINT_BG = (214, 245, 227)
MINT_TEXT = (15, 107, 67)
INK_DARK = (20, 20, 19)
INK_MUTED = (87, 86, 79)
BORDER_LIGHT = (229, 227, 220)


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size=size)
    except Exception:
        return ImageFont.truetype(FONT_REG, size=size)


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> List[str]:
    words = text.split()
    lines, cur = [], ""
    for w in words:
        cand = f"{cur} {w}".strip()
        bb = draw.textbbox((0, 0), cand, font=font)
        if bb[2] - bb[0] <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _create_driver():
    for browser in ("edge", "chrome"):
        try:
            if browser == "edge":
                opts = EdgeOptions()
                opts.add_argument("--headless=new")
                opts.add_argument(f"--window-size={BROWSER_W},{BROWSER_H}")
                opts.add_argument("--force-device-scale-factor=1")
                return webdriver.Edge(options=opts)
            else:
                opts = ChromeOptions()
                opts.add_argument("--headless=new")
                opts.add_argument(f"--window-size={BROWSER_W},{BROWSER_H}")
                opts.add_argument("--force-device-scale-factor=1")
                return webdriver.Chrome(options=opts)
        except Exception:
            continue
    raise RuntimeError("No headless browser available.")


def _elem_center(driver, el) -> Tuple[int, int]:
    rect = driver.execute_script(
        "const r = arguments[0].getBoundingClientRect(); return {x: r.left + r.width/2, y: r.top + r.height/2};",
        el,
    )
    return int(rect["x"]), int(rect["y"])


def _draw_cursor_and_ripple(
    img: Image.Image,
    browser_box: Tuple[int, int, int, int],
    scale: float,
    offset_xy: Tuple[int, int],
    cursor_xy: Tuple[int, int] | None,
    ripple_r: int = 0,
) -> None:
    if cursor_xy is None:
        return
    bx0, by0 = offset_xy
    cx = int(bx0 + cursor_xy[0] * scale)
    cy = int(by0 + cursor_xy[1] * scale)
    draw = ImageDraw.Draw(img, "RGBA")
    if ripple_r > 0:
        alpha = max(30, 210 - ripple_r * 4)
        draw.ellipse(
            [cx - ripple_r, cy - ripple_r, cx + ripple_r, cy + ripple_r],
            outline=(22, 163, 74, alpha),
            width=4,
        )
    # Crisp mouse arrow
    pts = [(cx, cy), (cx, cy + 24), (cx + 7, cy + 18), (cx + 12, cy + 28), (cx + 16, cy + 26), (cx + 11, cy + 16), (cx + 20, cy + 16)]
    draw.polygon(pts, fill=(15, 23, 42, 245), outline=(255, 255, 255, 255))


def _render_left_panel_base(step_idx: int, total: int, step_meta: dict) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    img = Image.new("RGB", (W, H), BG_CANVAS)
    draw = ImageDraw.Draw(img)

    # Top bar
    draw.rectangle([0, 0, W, 70], fill=HEADER_GREEN)
    f_logo = _font(FONT_BOLD, 19)
    f_hdr = _font(FONT_BOLD, 24)
    f_prog = _font(FONT_SEMI, 20)
    draw.rounded_rectangle([36, 15, 76, 55], radius=9, fill=(255, 255, 255))
    draw.text((43, 22), "VC", font=f_logo, fill=HEADER_GREEN)
    draw.text((92, 20), "VeritasCredit — Live Step-by-Step Walkthrough", font=f_hdr, fill=(255, 255, 255))

    draw.text((1515, 22), f"Step {step_idx + 1} of {total}", font=f_prog, fill=(220, 242, 230))
    bx0, by0, bx1, by1 = 1660, 29, 1874, 41
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=6, fill=(10, 56, 35))
    fw = int((bx1 - bx0) * ((step_idx + 1) / total))
    draw.rounded_rectangle([bx0, by0, bx0 + fw, by1], radius=6, fill=(74, 222, 128))

    # Left explanation column
    lx, lw = 48, 670
    f_tag = _font(FONT_BOLD, 16)
    tb = draw.textbbox((0, 0), step_meta["badge"], font=f_tag)
    draw.rounded_rectangle([lx, 110, lx + (tb[2] - tb[0]) + 32, 144], radius=16, fill=MINT_BG)
    draw.text((lx + 16, 117), step_meta["badge"], font=f_tag, fill=MINT_TEXT)

    f_title = _font(FONT_BOLD, 40)
    f_sub = _font(FONT_SEMI, 21)
    draw.text((lx, 162), step_meta["title"], font=f_title, fill=INK_DARK)
    draw.text((lx, 216), step_meta["subtitle"], font=f_sub, fill=MINT_TEXT)

    f_ctitle = _font(FONT_BOLD, 22)
    f_cbody = _font(FONT_REG, 19)
    cy = 272
    for c_title, c_body in step_meta["cards"]:
        lines = _wrap(draw, c_body, f_cbody, lw - 48)
        ch = 62 + len(lines) * 27 + 16
        # Shadow
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh)
        sd.rounded_rectangle([lx + 2, cy + 4, lx + lw + 2, cy + ch + 6], radius=14, fill=(15, 23, 42, 18))
        sh = sh.filter(ImageFilter.GaussianBlur(7))
        img = Image.alpha_composite(img.convert("RGBA"), sh).convert("RGB")
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle([lx, cy, lx + lw, cy + ch], radius=14, fill=(255, 255, 255), outline=BORDER_LIGHT, width=2)
        draw.rounded_rectangle([lx, cy + 8, lx + 6, cy + ch - 8], radius=3, fill=MINT_TEXT)
        draw.text((lx + 24, cy + 16), c_title, font=f_ctitle, fill=BRAND_GREEN)
        ty = cy + 50
        for line in lines:
            draw.text((lx + 24, ty), line, font=f_cbody, fill=INK_MUTED)
            ty += 27
        cy += ch + 18

    # Right browser card frame
    rbox = (756, 108, 1876, 1032)
    sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh)
    sd.rounded_rectangle([rbox[0] + 3, rbox[1] + 5, rbox[2] + 3, rbox[3] + 8], radius=18, fill=(15, 23, 42, 22))
    sh = sh.filter(ImageFilter.GaussianBlur(8))
    img = Image.alpha_composite(img.convert("RGBA"), sh).convert("RGB")
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(rbox, radius=18, fill=(255, 255, 255), outline=BORDER_LIGHT, width=2)
    return img, rbox


def _composite_browser_frame(
    base_img: Image.Image,
    rbox: Tuple[int, int, int, int],
    shot_path: Path,
    cursor_xy: Tuple[int, int] | None = None,
    ripple_r: int = 0,
) -> Image.Image:
    frame = base_img.copy()
    x0, y0, x1, y1 = rbox
    pad = 12
    aw, ah = (x1 - x0) - 2 * pad, (y1 - y0) - 2 * pad
    src = Image.open(shot_path).convert("RGB")
    scale = min(aw / src.width, ah / src.height)
    nw, nh = int(src.width * scale), int(src.height * scale)
    resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
    ox = x0 + pad + (aw - nw) // 2
    oy = y0 + pad + (ah - nh) // 2
    frame.paste(resized, (ox, oy))
    _draw_cursor_and_ripple(frame, rbox, scale, (ox, oy), cursor_xy, ripple_r)
    return frame


STEPS_META = [
    {
        "badge": "STEP 1 • OPENING THE APP",
        "title": "Borderline Loan & Safety Gate",
        "subtitle": "What happens when a customer is right on the 50/50 edge",
        "cards": [
            ("Left Controls (Navigation)", "Use the left menu to switch between Underwriting Desk, Escalation Queue, Clinical & CSV Audit, and Model Governance."),
            ("Loan Application Form", "We clicked Borderline Case (Rohan Kulkarni): $22.2k income, $31.2k loan request. Real-Time Sync is turned On."),
            ("Why the Notice Is Blocked", "AI says Denied (50.8% risk). Because 50% of shaken test probes flip the answer, the safety gate stops the automatic letter!"),
        ],
        "narration": "Step one: let's open VeritasCredit on the Underwriting Desk. On the right screen, we clicked Borderline Case for Rohan Kulkarni, who earns 22 thousand dollars and asks for a 31 thousand dollar loan. The AI says Denied at 50.8 percent risk. Because half of our six shaken checks flip the decision, the yellow safety gate immediately blocks the automatic rejection letter so nobody receives an unreliable answer.",
    },
    {
        "badge": "STEP 2 • LIVE REAL-TIME SYNC",
        "title": "Editing Income Live (22k → 85k)",
        "subtitle": "Watch every badge and score recalculate automatically",
        "cards": [
            ("Clicking Annual Income Box", "We click the Annual Income field on the form and type 85 without pressing any Submit button."),
            ("Real-Time Re-Scoring", "Because Real-Time Sync is On, Default Risk immediately drops from 50.8% down to 39.9%, flipping Denied to Approved!"),
            ("Compliance Gate Turns Green", "Explanation Trust climbs to 87 out of 100 and Decision Hold reaches 100%—clearing the notice as Auto-Issued."),
        ],
        "narration": "Step two: watch Real-Time Sync in action. We click right into the Annual Income box and change Rohan's income from 22 thousand to 85 thousand dollars—without even clicking Submit. Instantly, Default Risk drops to 39.9 percent, the red Denied badge flips to green Approved, and the yellow Blocked gate turns into Auto-Issued!",
    },
    {
        "badge": "STEP 3 • ACTIONABLE FIX",
        "title": "Path to Approval & Simulation",
        "subtitle": "Showing a denied customer the smallest change to qualify",
        "cards": [
            ("Reset to Borderline Case", "We click Borderline Case again so Rohan goes back to Denied (50.8% risk)."),
            ("Smallest Realistic Fix", "The Path to Approval box calculates that raising Bureau Score from 740.7 to 744.9 drops risk below 50%."),
            ("Clicking Simulate Recommended", "Clicking Simulate Recommended Changes applies that 4-point fix and flips the decision live to Approved!"),
        ],
        "narration": "Step three: let's click Borderline Case again to bring Rohan back to Denied, and look at Actionable Path to Approval on the bottom right. It tells us raising his Bureau Score by just four points drops his risk below 50 percent. When we click Simulate Recommended Changes, the app applies that exact fix and flips his decision live to Approved!",
    },
    {
        "badge": "STEP 4 • SHAP VS. LIME",
        "title": "Matplotlib Stress Envelope",
        "subtitle": "Comparing clean reasons against shaken probe spreads",
        "cards": [
            ("Clicking Matplotlib Envelope", "Below the decision card, we click the Matplotlib Envelope tab to inspect feature-by-feature stability."),
            ("SHAP (Blue) Stays Tight", "Blue bars and short black error bars show SHAP gives almost identical credit to top features across all shakes."),
            ("LIME (Orange) Wobbles Wider", "Orange LIME bars show wider error spreads—visually proving why relying on LIME alone can flip customer reasons."),
        ],
        "narration": "Step four: let's scroll down and click the Matplotlib Envelope tab. On the left in blue, SHAP's bars and short error bars stay tight across all six shakes. On the right in orange, LIME's error bars spread wider—visually showing how easy it is for LIME's guesses to wobble under pressure.",
    },
    {
        "badge": "STEP 5 • ESCALATION QUEUE",
        "title": "Human Manager Case Review",
        "subtitle": "Resolving blocked applications with full audit notes",
        "cards": [
            ("Clicking Escalation Queue", "We click Escalation Queue in the left rail—showing 15 screened applications, with 8 held for human review."),
            ("Inspecting Case LN-2026-1001", "On the right panel, the manager sees the exact gate trigger, SHAP/LIME scores, and provisional reason codes."),
            ("Clicking Approve Override", "After verifying documents, we click Approve Override—updating the case to Human-Approved and reducing the queue badge!"),
        ],
        "narration": "Step five: we click Escalation Queue in the left sidebar. Here, a human manager sees all 15 applications—7 auto-issued and 8 paused. Clicking Approve Override on Aarav Mehta's file immediately resolves his case to Human-Approved and lowers the pending queue counter from 8 to 7.",
    },
    {
        "badge": "STEP 6 • BEYOND BANKING",
        "title": "Clinical Oncology & CSV Audit",
        "subtitle": "Same stability safeguard for healthcare and custom spreadsheets",
        "cards": [
            ("Clicking Clinical & CSV Audit", "We open Clinical & CSV Audit, which screens Breast Cancer biopsy predictions (ROC-AUC 0.993) under verification noise."),
            ("Switching to Diabetes Triage", "Clicking Diabetes Triage re-runs the compliance screen live on medical biomarkers and draws the safety scatter chart."),
            ("Custom CSV Upload Ready", "Clicking Upload Custom CSV lets anyone upload any spreadsheet, auto-detect column types, and flag fragile cases."),
        ],
        "narration": "Step six: we click Clinical and CSV Audit in the left menu. First it screens real cancer biopsy data, and when we click Diabetes Triage, it re-runs the same stability check live on medical biomarkers—plotting safe green dots at the top and warning flags below. You can also upload any custom CSV spreadsheet here.",
    },
    {
        "badge": "STEP 7 • RESEARCH BENCHMARK",
        "title": "Model Governance & Research",
        "subtitle": "Clicking through all 2,304 empirical Trustworthy AI tests",
        "cards": [
            ("Clicking Model Governance", "Displays 2,304 paired evaluations: 95.8% prediction hold at σ=0.20, SHAP 0.948 vs. LIME 0.837 stability."),
            ("Feature-Type Vulnerability", "Clicking Feature-Type Vulnerability shows Skewed and Discrete columns flipping 26–29% under LIME."),
            ("Trustworthy Gap & σ = 0", "Clicking Trustworthy Gap & σ=0 reveals LIME shifting even at zero noise (~0.74 on Random Forest), while exact SHAP stays 1.000."),
        ],
        "narration": "Step seven: finally we click Model Governance to inspect our 2,304-test research benchmark. Clicking through Feature-Type Vulnerability and Trustworthy Gap and sigma zero shows our Matplotlib and Seaborn proofs: predictions hold steady 95.8 percent of the time while LIME flips on uneven money and count columns—and even changes with zero input noise—proving why our VeritasCredit safety gate is essential. Thank you!",
    },
]


async def _synth_audio():
    paths = []
    for i, s in enumerate(STEPS_META):
        mp3 = AUDIO_DIR / f"step_{i + 1:02d}.mp3"
        comm = edge_tts.Communicate(s["narration"], voice="en-US-AndrewNeural", rate="-2%")
        await comm.save(str(mp3))
        paths.append(mp3)
        print(f"Audio {i + 1}/{len(STEPS_META)} ready")
    return paths


def _capture_step_keyframes(driver) -> List[List[Tuple[Path, Tuple[int, int] | None, int]]]:
    """Drive the live app step-by-step and return per-step keyframes (shot_path, cursor_xy, ripple_r)."""
    wait = WebDriverWait(driver, 25)
    driver.get("http://localhost:8000")
    wait.until(EC.presence_of_element_located((By.XPATH, "//*[contains(text(), 'DECISION:')]")))
    time.sleep(1.0)

    all_steps: List[List[Tuple[Path, Tuple[int, int] | None, int]]] = []

    def snap(name: str) -> Path:
        p = FRAMES_DIR / f"{name}.png"
        driver.save_screenshot(str(p))
        return p

    # Step 1: Borderline overview
    driver.execute_script("window.scrollTo(0, 0);")
    time.sleep(0.3)
    b_btn = driver.find_element(By.XPATH, "//button[contains(., 'Borderline Case')]")
    b_xy = _elem_center(driver, b_btn)
    s1_a = snap("s1_a")
    b_btn.click()
    time.sleep(0.9)
    s1_b = snap("s1_b")
    all_steps.append([(s1_a, b_xy, 0), (s1_a, b_xy, 22), (s1_b, b_xy, 0)])

    # Step 2: Live edit Annual Income 22.199 -> 85
    inc_input = driver.find_element(
        By.XPATH, "//label[contains(., 'Annual Income')]/following-sibling::div//input"
    )
    inc_xy = _elem_center(driver, inc_input)
    s2_a = snap("s2_a")
    inc_input.click()
    inc_input.send_keys(Keys.CONTROL, "a")
    inc_input.send_keys("85")
    time.sleep(1.4)  # wait for 420ms debounce + API call
    wait.until(EC.presence_of_element_located((By.XPATH, "//*[contains(text(), 'DECISION: APPROVED')]")))
    s2_b = snap("s2_b")
    all_steps.append([(s2_a, inc_xy, 0), (s2_a, inc_xy, 24), (s2_b, inc_xy, 0)])

    # Step 3: Reset to Borderline & click Simulate Recommended Changes
    b_btn = driver.find_element(By.XPATH, "//button[contains(., 'Borderline Case')]")
    b_xy = _elem_center(driver, b_btn)
    b_btn.click()
    wait.until(EC.presence_of_element_located((By.XPATH, "//*[contains(text(), 'DECISION: DENIED')]")))
    time.sleep(0.5)
    sim_btn = driver.find_element(By.XPATH, "//button[contains(., 'Simulate Recommended Changes')]")
    sim_xy = _elem_center(driver, sim_btn)
    s3_a = snap("s3_a")
    sim_btn.click()
    wait.until(EC.presence_of_element_located((By.XPATH, "//*[contains(text(), 'DECISION: APPROVED')]")))
    time.sleep(0.6)
    s3_b = snap("s3_b")
    all_steps.append([(s3_a, sim_xy, 0), (s3_a, sim_xy, 24), (s3_b, sim_xy, 0)])

    # Step 4: Scroll down and click Matplotlib Envelope
    env_btn = driver.find_element(By.XPATH, "//button[contains(., 'Matplotlib Envelope')]")
    driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", env_btn)
    time.sleep(0.4)
    env_xy = _elem_center(driver, env_btn)
    s4_a = snap("s4_a")
    env_btn.click()
    time.sleep(0.7)
    s4_b = snap("s4_b")
    all_steps.append([(s4_a, env_xy, 0), (s4_a, env_xy, 24), (s4_b, env_xy, 0)])

    # Step 5: Click Escalation Queue & Approve Override
    driver.execute_script("window.scrollTo(0, 0);")
    q_nav = driver.find_element(By.XPATH, "//aside//button[contains(., 'Escalation Queue')]")
    q_xy = _elem_center(driver, q_nav)
    s5_a = snap("s5_a")
    q_nav.click()
    wait.until(EC.presence_of_element_located((By.XPATH, "//button[contains(., 'Approve Override')]")))
    time.sleep(0.6)
    app_btn = driver.find_element(By.XPATH, "//button[contains(., 'Approve Override')]")
    app_xy = _elem_center(driver, app_btn)
    s5_b = snap("s5_b")
    app_btn.click()
    time.sleep(0.7)
    s5_c = snap("s5_c")
    all_steps.append([(s5_a, q_xy, 20), (s5_b, app_xy, 0), (s5_b, app_xy, 24), (s5_c, app_xy, 0)])

    # Step 6: Click Clinical & CSV Audit & switch to Diabetes Triage
    cd_nav = driver.find_element(By.XPATH, "//aside//button[contains(., 'Clinical & CSV Audit')]")
    cd_xy = _elem_center(driver, cd_nav)
    s6_a = snap("s6_a")
    cd_nav.click()
    wait.until(EC.presence_of_element_located((By.XPATH, "//*[contains(text(), 'Screened Decisions')]")))
    time.sleep(0.7)
    diab_btn = driver.find_element(By.XPATH, "//button[contains(., 'Diabetes Triage')]")
    diab_xy = _elem_center(driver, diab_btn)
    s6_b = snap("s6_b")
    diab_btn.click()
    time.sleep(1.4)
    s6_c = snap("s6_c")
    all_steps.append([(s6_a, cd_xy, 20), (s6_b, diab_xy, 0), (s6_b, diab_xy, 24), (s6_c, diab_xy, 0)])

    # Step 7: Click Model Governance & switch through sub-tabs
    gov_nav = driver.find_element(By.XPATH, "//aside//button[contains(., 'Model Governance')]")
    gov_xy = _elem_center(driver, gov_nav)
    s7_a = snap("s7_a")
    gov_nav.click()
    wait.until(EC.presence_of_element_located((By.XPATH, "//*[contains(text(), 'Stress Evaluations')]")))
    time.sleep(1.0)
    ft_btn = driver.find_element(By.XPATH, "//button[contains(., 'Feature-Type Vulnerability')]")
    ft_xy = _elem_center(driver, ft_btn)
    s7_b = snap("s7_b")
    ft_btn.click()
    time.sleep(1.1)
    gap_btn = driver.find_element(By.XPATH, "//button[contains(., 'Trustworthy Gap')]")
    gap_xy = _elem_center(driver, gap_btn)
    s7_c = snap("s7_c")
    gap_btn.click()
    time.sleep(1.1)
    s7_d = snap("s7_d")
    all_steps.append([
        (s7_a, gov_xy, 20),
        (s7_b, ft_xy, 0),
        (s7_b, ft_xy, 24),
        (s7_c, gap_xy, 0),
        (s7_c, gap_xy, 24),
        (s7_d, gap_xy, 0),
    ])

    return all_steps


def main():
    audio_paths = asyncio.run(_synth_audio())
    driver = _create_driver()
    try:
        keyframe_groups = _capture_step_keyframes(driver)
    finally:
        driver.quit()

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    seg_paths: List[Path] = []
    total_dur = 0.0

    for i, (step_meta, keyframes, mp3_path) in enumerate(zip(STEPS_META, keyframe_groups, audio_paths)):
        aclip = AudioFileClip(str(mp3_path))
        aud_dur = float(aclip.duration)
        aclip.close()

        seg_dur = aud_dur + 1.0
        total_dur += seg_dur

        base_img, rbox = _render_left_panel_base(i, len(STEPS_META), step_meta)
        # Render composed frames for this step's keyframes
        n_kf = len(keyframes)
        sub_clips = []
        # Give slightly more hold time to the final post-click frame
        weights = [1.0] * (n_kf - 1) + [2.2]
        w_sum = sum(weights)
        sub_durs = [seg_dur * (w / w_sum) for w in weights]

        for j, ((shot_p, cxy, rr), sdur) in enumerate(zip(keyframes, sub_durs)):
            comp = _composite_browser_frame(base_img, rbox, shot_p, cxy, rr)
            comp_path = FRAMES_DIR / f"comp_{i + 1}_{j + 1}.png"
            comp.save(comp_path, quality=94)
            sub_mp4 = SEG_DIR / f"sub_{i + 1}_{j + 1}.mp4"
            subprocess.run(
                [
                    ffmpeg, "-y", "-loop", "1", "-framerate", str(FPS),
                    "-t", f"{sdur:.3f}", "-i", str(comp_path),
                    "-vf", "scale=1920:1080,format=yuv420p",
                    "-c:v", "libx264", "-tune", "stillimage", "-preset", "fast", "-crf", "18",
                    str(sub_mp4),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
            sub_clips.append(sub_mp4)

        sub_list = SEG_DIR / f"sublist_{i + 1}.txt"
        sub_list.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in sub_clips), encoding="utf-8")
        step_vid = SEG_DIR / f"step_vid_{i + 1:02d}.mp4"
        subprocess.run(
            [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(sub_list), "-c", "copy", str(step_vid)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )

        # Mux video + delayed audio
        seg_mp4 = SEG_DIR / f"seg_{i + 1:02d}.mp4"
        subprocess.run(
            [
                ffmpeg, "-y", "-i", str(step_vid), "-i", str(mp3_path),
                "-filter_complex", f"[1:a]adelay=300|300,apad=whole_dur={seg_dur:.3f}[a]",
                "-map", "0:v", "-map", "[a]",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
                "-t", f"{seg_dur:.3f}", str(seg_mp4),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        seg_paths.append(seg_mp4)
        print(f"Built live step {i + 1}/{len(STEPS_META)} ({seg_dur:.2f}s)")

    concat_list = SEG_DIR / "concat_all.txt"
    concat_list.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in seg_paths), encoding="utf-8")
    subprocess.run(
        [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(OUT_VIDEO)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    subprocess.run(
        [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-vn", "-c:a", "libmp3lame", "-b:a", "192k", str(OUT_AUDIO)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    print(f"Saved Live Walkthrough Video: {OUT_VIDEO} ({total_dur:.2f}s)")


if __name__ == "__main__":
    main()
