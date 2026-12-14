import json
import datetime
from fpdf import FPDF
from typing import Dict, List

class MedicalReportGenerator:
    """Формирование клинического заключения по стандарту ACMG."""

    def __init__(self, state: Dict, candidates: List[Dict]):
        self.state = state
        self.candidates = candidates
        self.timestamp = datetime.datetime.now()

    def to_json(self, path: str) -> str:
        payload = {
            "report_id": f"P-{self.timestamp.strftime('%Y%m%d%H%M%S')}",
            "generated_at": self.timestamp.isoformat(),
            "candidates": self.candidates,
            "acmg_summary": self.state.get("acmg_criteria", []),
            "final_class": self.state.get("final_class"),
            "reasoning": self.state.get("reasoning")
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return path

    def to_pdf(self, path: str) -> str:
        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_font("DejaVu", "", "fonts/DejaVuSans.ttf", uni=True)
        pdf.set_font("DejaVu", size=12)

        pdf.cell(0, 10, "МОЛЕКУЛЯРНО-ГЕНЕТИЧЕСКОЕ ЗАКЛЮЧЕНИЕ", ln=True, align="C")
        pdf.ln(5)
        pdf.cell(0, 8, f"Дата: {self.timestamp:%d.%m.%Y %H:%M}", ln=True)
        pdf.cell(0, 8, f"Итоговый класс ACMG: {self.state.get('final_class', 'VUS')}", ln=True)
        pdf.ln(3)

        pdf.set_font("DejaVu", size=11)
        pdf.cell(0, 8, "Применённые критерии:", ln=True)
        for c in self.state.get("acmg_criteria", []):
            pdf.cell(10)
            pdf.cell(0, 6, f"- {c}", ln=True)

        pdf.ln(3)
        pdf.cell(0, 8, "Обоснование:", ln=True)
        pdf.multi_cell(0, 6, self.state.get("reasoning", ""))

        pdf.output(path)
        return path
