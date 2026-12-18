"""Capture live Streamlit UI screenshots and generate PDF project documentation."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fpdf import FPDF
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.edge.options import Options as EdgeOptions
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

BASE_DIR = Path(__file__).resolve().parent
METADATA_PATH = BASE_DIR / "model_metadata.json"
REQ_PATH = BASE_DIR / "requirements.txt"
PDF_PATH = BASE_DIR / "Laptop_Price_Predictor_Documentation.pdf"

SHOT_INPUT = BASE_DIR / "ui_input.png"
SHOT_PRED = BASE_DIR / "ui_prediction.png"
SHOT_METRICS = BASE_DIR / "ui_metrics.png"


def capture_ui_screenshots(url: str = "http://localhost:8501") -> None:
    """Open the running Streamlit app in headless Edge and capture UI screenshots."""
    options = EdgeOptions()
    options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--window-size=1440,1080")
    options.add_argument("--no-sandbox")

    driver = webdriver.Edge(options=options)
    try:
        driver.get(url)
        wait = WebDriverWait(driver, 25)
        wait.until(EC.presence_of_element_located((By.XPATH, "//*[contains(text(), 'Configure Laptop Specifications')]")))
        time.sleep(2)
        driver.save_screenshot(str(SHOT_INPUT))

        predict_btn = wait.until(EC.element_to_be_clickable((By.XPATH, "//button[.//p[contains(text(), 'Predict Price')] or contains(., 'Predict Price')]")))
        predict_btn.click()
        wait.until(EC.presence_of_element_located((By.XPATH, "//*[contains(text(), 'Estimated Price')]")))
        time.sleep(1.5)
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(0.5)
        driver.save_screenshot(str(SHOT_PRED))

        driver.execute_script("window.scrollTo(0, 0);")
        time.sleep(0.5)
        perf_tab = wait.until(EC.element_to_be_clickable((By.XPATH, "//button[@role='tab' and contains(., 'Model Performance')]")))
        perf_tab.click()
        wait.until(EC.presence_of_element_located((By.XPATH, "//*[contains(text(), 'Model Evaluation & Comparison')]")))
        time.sleep(2)
        driver.execute_script("window.scrollTo(0, 0);")
        time.sleep(0.5)
        driver.save_screenshot(str(SHOT_METRICS))
    finally:
        driver.quit()


class ProjectPDF(FPDF):
    """Custom PDF layout with header and footer."""

    def header(self) -> None:
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 9)
            self.set_text_color(100, 116, 139)
            self.cell(0, 8, "Laptop Price Prediction App - Project Documentation", align="R", new_x="LMARGIN", new_y="NEXT")

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 9)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")

    def section_title(self, title: str) -> None:
        self.ln(4)
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(15, 23, 42)
        self.cell(0, 9, title, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(59, 130, 246)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(3)

    def body_text(self, text: str) -> None:
        self.set_font("Helvetica", "", 10.5)
        self.set_text_color(30, 41, 59)
        self.multi_cell(0, 6, text)
        self.ln(1)

    def code_block(self, code: str) -> None:
        self.set_fill_color(241, 245, 249)
        self.set_font("Courier", "", 9.5)
        self.set_text_color(15, 23, 42)
        self.multi_cell(0, 5.5, code.strip(), border=1, fill=True)
        self.ln(2)


def build_pdf() -> None:
    """Generate the final PDF document with instructions, metrics, and UI screenshots."""
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    requirements_text = REQ_PATH.read_text(encoding="utf-8").strip()

    pdf = ProjectPDF()
    pdf.set_auto_page_break(auto=True, margin=16)

    # Page 1: Overview, Setup & Model Summary
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 12, "Laptop Price Prediction App", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(71, 85, 105)
    pdf.cell(0, 7, "Python + scikit-learn + Streamlit Machine Learning Project", new_x="LMARGIN", new_y="NEXT")

    pdf.section_title("1. Project Overview")
    pdf.body_text(
        f"This application predicts laptop prices from hardware and software specifications using a "
        f"scikit-learn regression pipeline trained on laptops.csv ({metadata['dataset_rows']} records). "
        f"Feature engineering extracts numeric RAM (Ram_GB), storage capacity (Storage_GB), storage "
        f"technology (Storage_Type), Touchscreen, and IPS display flags alongside categorical attributes."
    )
    pdf.body_text(
        f"Selected Best Model: {metadata['best_model']} (chosen by lowest 5-fold cross-validation RMSE)."
    )

    pdf.section_title("2. Project Files")
    pdf.body_text(
        "- app.py: Interactive Streamlit UI with Predict Price, Model Performance, and Dataset Explorer tabs.\n"
        "- train_model.py: Trains and compares 4 regression models, then saves laptop_price_model.joblib and model_metadata.json.\n"
        "- features.py: Shared data cleaning and feature-engineering helpers.\n"
        "- laptops.csv: Source dataset containing 1,000 laptop configurations and prices.\n"
        "- requirements.txt: Python package dependencies."
    )

    pdf.section_title("3. Requirements (requirements.txt)")
    pdf.code_block(requirements_text)

    pdf.section_title("4. Setup & Run Instructions")
    pdf.body_text("1) Create and activate a Python virtual environment, then install dependencies:")
    pdf.code_block(
        "python -m venv .venv\n"
        ".\\.venv\\Scripts\\Activate.ps1\n"
        "pip install -r requirements.txt"
    )
    pdf.body_text("2) (Optional) Train or retrain the model from laptops.csv:")
    pdf.code_block("python train_model.py")
    pdf.body_text("3) Launch the Streamlit web UI:")
    pdf.code_block("streamlit run app.py")

    pdf.section_title("5. Model Evaluation Summary")
    col_widths = [52, 22, 26, 26, 22, 22, 20]
    headers = ["Model", "CV R2", "CV RMSE", "CV MAE", "Test R2", "Test RMSE", "Test MAE"]
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_fill_color(226, 232, 240)
    for w, h in zip(col_widths, headers):
        pdf.cell(w, 7, h, border=1, fill=True, align="C")
    pdf.ln()

    pdf.set_font("Helvetica", "", 8.5)
    for row in metadata["model_comparison"]:
        vals = [
            row["model"],
            f"{row['cv_r2']:.4f}",
            f"{row['cv_rmse']:.2f}",
            f"{row['cv_mae']:.2f}",
            f"{row['test_r2']:.4f}",
            f"{row['test_rmse']:.2f}",
            f"{row['test_mae']:.2f}",
        ]
        for idx, (w, val) in enumerate(zip(col_widths, vals)):
            pdf.cell(w, 6.5, val, border=1, align="L" if idx == 0 else "R")
        pdf.ln()

    # Page 2: UI Input Screenshot
    pdf.add_page()
    pdf.section_title("6. Streamlit UI - Input Configuration Form")
    pdf.body_text(
        "Users select laptop brand, type, OS, screen size, CPU, RAM, storage, weight, GPU, and "
        "screen resolution in the Predict Price tab."
    )
    if SHOT_INPUT.exists():
        pdf.image(str(SHOT_INPUT), x=10, w=190)

    # Page 3: UI Prediction Output & Model Performance Screenshots
    pdf.add_page()
    pdf.section_title("7. Streamlit UI - Price Prediction Output")
    pdf.body_text(
        "After clicking 'Predict Price', the app displays the estimated price, dataset average price, "
        "and percentage difference."
    )
    if SHOT_PRED.exists():
        pdf.image(str(SHOT_PRED), x=10, w=190)

    if SHOT_METRICS.exists():
        pdf.add_page()
        pdf.section_title("8. Streamlit UI - Model Performance Tab")
        pdf.body_text(
            "The Model Performance tab compares all candidate models across cross-validation and test metrics."
        )
        pdf.image(str(SHOT_METRICS), x=10, w=190)

    pdf.output(str(PDF_PATH))
    print(f"Generated PDF: {PDF_PATH}")


if __name__ == "__main__":
    if not SHOT_INPUT.exists() or not SHOT_PRED.exists():
        capture_ui_screenshots()
    build_pdf()
