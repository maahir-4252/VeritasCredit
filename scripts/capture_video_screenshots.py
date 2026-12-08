"""Capture crisp 1360x920 screenshots of the live VeritasCredit UI for the explanation video."""

from __future__ import annotations

import time
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.edge.options import Options as EdgeOptions
from selenium.webdriver.chrome.options import Options as ChromeOptions
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait


ROOT = Path(__file__).resolve().parent.parent
SHOT_DIR = ROOT / "outputs" / "video_assets" / "screenshots"
SHOT_DIR.mkdir(parents=True, exist_ok=True)


def _create_driver():
    # Try Edge first (standard on Windows), fallback to Chrome
    for browser in ("edge", "chrome"):
        try:
            if browser == "edge":
                opts = EdgeOptions()
                opts.add_argument("--headless=new")
                opts.add_argument("--window-size=1320,960")
                opts.add_argument("--force-device-scale-factor=1")
                return webdriver.Edge(options=opts)
            else:
                opts = ChromeOptions()
                opts.add_argument("--headless=new")
                opts.add_argument("--window-size=1320,960")
                opts.add_argument("--force-device-scale-factor=1")
                return webdriver.Chrome(options=opts)
        except Exception:
            continue
    raise RuntimeError("Neither Edge nor Chrome WebDriver could be initialized.")


def main():
    driver = _create_driver()
    wait = WebDriverWait(driver, 25)
    try:
        driver.get("http://localhost:8000")
        wait.until(EC.presence_of_element_located((By.XPATH, "//*[contains(text(), 'Loan Application')]")))
        wait.until(EC.presence_of_element_located((By.XPATH, "//*[contains(text(), 'DECISION:')]")))
        time.sleep(1.2)

        # Shot 1: Underwriting Desk - Borderline Denied & Blocked Gate
        driver.execute_script("window.scrollTo(0, 0);")
        time.sleep(0.4)
        driver.save_screenshot(str(SHOT_DIR / "ui_1_underwriting_borderline.png"))

        # Shot 2: Click Matplotlib Stress Envelope tab & scroll to Reason-Code Stability
        env_btn = driver.find_element(By.XPATH, "//button[contains(., 'Matplotlib Stress Envelope')]")
        driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", env_btn)
        env_btn.click()
        time.sleep(0.8)
        driver.save_screenshot(str(SHOT_DIR / "ui_2_stability_envelope.png"))

        # Shot 3: Click Prime Approved preset & scroll top
        driver.execute_script("window.scrollTo(0, 0);")
        time.sleep(0.3)
        prime_btn = driver.find_element(By.XPATH, "//button[contains(., 'Prime Approved')]")
        prime_btn.click()
        wait.until(EC.presence_of_element_located((By.XPATH, "//*[contains(text(), 'DECISION: APPROVED')]")))
        time.sleep(0.9)
        driver.save_screenshot(str(SHOT_DIR / "ui_3_prime_approved.png"))

        # Shot 4: Click Escalation Queue in left nav
        q_nav = driver.find_element(By.XPATH, "//aside//button[contains(., 'Escalation Queue')]")
        q_nav.click()
        wait.until(EC.presence_of_element_located((By.XPATH, "//*[contains(text(), 'Applications Screened')]")))
        time.sleep(0.8)
        driver.save_screenshot(str(SHOT_DIR / "ui_4_escalation_queue.png"))

        # Shot 5: Click Clinical & CSV Audit in left nav
        cd_nav = driver.find_element(By.XPATH, "//aside//button[contains(., 'Clinical & CSV Audit')]")
        cd_nav.click()
        wait.until(EC.presence_of_element_located((By.XPATH, "//*[contains(text(), 'Screened Decisions')]")))
        time.sleep(1.0)
        driver.save_screenshot(str(SHOT_DIR / "ui_5_clinical_audit.png"))

        # Shot 6: Click Model Governance in left nav
        gov_nav = driver.find_element(By.XPATH, "//aside//button[contains(., 'Model Governance')]")
        gov_nav.click()
        wait.until(EC.presence_of_element_located((By.XPATH, "//*[contains(text(), 'Stress Evaluations')]")))
        time.sleep(1.2)
        driver.save_screenshot(str(SHOT_DIR / "ui_6_governance.png"))

        print("Saved all 6 UI screenshots to:", SHOT_DIR)
    finally:
        driver.quit()


if __name__ == "__main__":
    main()
