import sys, os, datetime, re
import pyttsx3
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QSize
from PyQt6.QtGui import QPixmap, QTextCursor, QColor, QIcon
from PyQt6.QtWidgets import (
    QHBoxLayout, QVBoxLayout, QMainWindow, QPushButton, QWidget,
    QCheckBox, QComboBox, QTextEdit, QFileDialog, QMessageBox,
    QApplication, QInputDialog, QLabel, QFrame, QGraphicsDropShadowEffect, QScrollArea, QLineEdit
)

# --- HELPER FOR PYINSTALLER ONEFILE ---
def resource_path(relative_path): 
    """ Get absolute path to resource, works for dev and for PyInstaller """
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

# Engine & Utility Imports
try:
    from engine.model_router import route_model
    from utils.report_templates import generate_report
    from llama_cpp import Llama  # Local GGUF Inference
    from utils.pdf_export import export_pdf
except ImportError as e:
    print(f"Import Error: {e}")


# --- GGUF MODEL WORKER THREAD ---
class AIWorker(QThread):
    finished = pyqtSignal(str)

    def __init__(self, history_context, finding, conf, model_type, target_lang):
        super().__init__()
        self.history_context = history_context
        self.finding = finding
        self.conf = conf
        self.model_type = model_type
        self.target_lang = target_lang
        # UPDATED: Use resource_path for the GGUF model
        self.model_path = resource_path(os.path.join("engine", "tinyllama.gguf"))

    def run(self):
        try:
            if not os.path.exists(self.model_path):
                self.finished.emit(f"Error: tinyllama.gguf not found at {self.model_path}")
                return

            # OPTIMIZED: n_threads=4 for i3 and n_ctx=512
            llm = Llama(
                model_path=self.model_path,
                n_ctx=512,
                n_threads=4,
                verbose=False
            )

            lang_prompt = "English"
            if self.target_lang == "Tamil":
                lang_prompt = "strictly TAMIL language using Tamil script (தமிழ்)"
            elif self.target_lang == "Hindi":
                lang_prompt = "strictly HINDI language using Devanagari script (हिंदी)"

            system_prompt = (
                f"You are a Senior Radiologist Consultant. Respond ONLY in {lang_prompt}. "
                f"Generate a professional Structured Radiology Report. "
                f"Format: 1. Technical Quality, 2. Lungs and Pleura, 3. Cardiomediastinal Silhouette, "
                f"4. Osseous Structures, and final Impression. "
                f"Focus on the finding: {self.finding} ({self.conf}% confidence)."
            )

            prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n" \
                     f"<|im_start|>user\n{self.history_context}<|im_end|>\n" \
                     f"<|im_start|>assistant\n"

            output = llm(
                prompt,
                max_tokens=800,
                stop=["<|im_end|>"],
                echo=False,
                temperature=0.3
            )

            response = output['choices'][0]['text'].strip()
            clean = re.sub(r'\b(CT|MRI|Magnetic Resonance Imaging|CT scan)\b', 'Radiograph', response,
                           flags=re.IGNORECASE)
            self.finished.emit(clean)

        except Exception as e:
            self.finished.emit(f"AI Engine Error: {str(e)}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RadExplainAI - Radiology Analysis & Diagnostic Explainable AI")

        self.resize(1150, 780)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint)

        self.chat_history = []
        self.image_path = None
        self.last_raw_ai_text = ""
        self.current_report_data = {}

        try:
            self.tts_engine = pyttsx3.init('sapi5')
            self.tts_engine.setProperty('rate', 155)
        except:
            self.tts_engine = None

        self.init_ui()

    def init_ui(self):
        self.central_container = QFrame()
        self.central_container.setObjectName("MainFrame")
        self.central_container.setStyleSheet("""
            #MainFrame { background: #eef2f7; border-radius: 12px; border: 1px solid #ccc; }
            QLabel { font-family: 'Segoe UI', sans-serif; color: #333; }
            QPushButton#ActionBtn { border-radius: 8px; font-weight: bold; font-size: 13px; }
        """)

        self.main_vbox = QVBoxLayout(self.central_container)
        self.main_vbox.setContentsMargins(0, 0, 0, 0)
        self.main_vbox.setSpacing(0)

        self.setup_title_bar()

        self.body_widget = QWidget()
        self.body_layout = QHBoxLayout(self.body_widget)
        self.body_layout.setContentsMargins(15, 10, 15, 15)
        self.body_layout.setSpacing(20)

        # LEFT COLUMN
        self.left_scroll = QScrollArea()
        self.left_scroll.setWidgetResizable(True)
        self.left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.left_container = QWidget()
        self.left_col = QVBoxLayout(self.left_container)
        self.left_col.setSpacing(12)

        self.orig_card = self.create_image_card("Original Radiograph", "Upload Image")
        self.heat_card = self.create_image_card("AI Localization Heatmap", "Analysis View")
        self.orig_view = self.orig_card.findChild(QLabel, "display_label")
        self.heat_view = self.heat_card.findChild(QLabel, "display_label")

        self.model_selector = QComboBox()
        self.model_selector.addItems(["Chest X-ray", "Limb X-ray"])
        self.upload_btn = QPushButton("📁 Upload X-ray")
        self.run_btn = QPushButton("🚀 RUN ANALYSIS")
        self.run_btn.setObjectName("ActionBtn")
        self.run_btn.setStyleSheet("background: #00897b; color: white; height: 40px;")

        self.left_col.addWidget(self.orig_card)
        self.left_col.addWidget(self.heat_card)
        self.left_col.addWidget(QLabel("<b>Model Selection:</b>"))
        self.left_col.addWidget(self.model_selector)
        self.left_col.addWidget(self.upload_btn)
        self.left_col.addWidget(self.run_btn)
        self.left_scroll.setWidget(self.left_container)

        # RIGHT COLUMN
        self.right_col = QVBoxLayout()
        self.right_col.setSpacing(10)

        self.report_container = QFrame()
        self.report_container.setStyleSheet("background: white; border-radius: 12px; border: 1px solid #d1d9e6;")
        self.report_vbox = QVBoxLayout(self.report_container)
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setStyleSheet("background: #fff9f0; border: none; padding: 12px;")
        self.report_vbox.addWidget(QLabel("<b>Clinical Diagnostic Report</b>"))
        self.report_vbox.addWidget(self.result_text)

        # AI Agent Panel
        self.ai_panel = QFrame()
        self.ai_panel.setStyleSheet("background: #f8f9fa; border-radius: 10px; border: 1px solid #dee2e6;")
        self.ai_layout = QVBoxLayout(self.ai_panel)

        self.lang_panel = QHBoxLayout()
        self.lang_selector = QComboBox()
        self.lang_selector.addItems(["English", "Tamil", "Hindi"])
        self.lang_selector.setFixedWidth(100)
        self.lang_panel.addWidget(QLabel("<b>Language:</b>"))
        self.lang_panel.addWidget(self.lang_selector)
        self.lang_panel.addStretch()

        self.chat_input = QLineEdit()
        self.chat_input.setPlaceholderText("Ask the Expert Agent...")
        self.chat_input.setStyleSheet("background: #fff; border: 2px solid #3498db; border-radius: 8px; padding: 10px;")

        self.action_bar = QHBoxLayout()
        self.ask_btn = QPushButton("💬 Consult")
        self.read_btn = QPushButton("🎧 Listen")
        self.pdf_btn = QPushButton("📄 PDF")
        for b in [self.ask_btn, self.read_btn, self.pdf_btn]:
            b.setObjectName("ActionBtn")
            b.setFixedHeight(40)
            b.setStyleSheet("background: #4a90e2; color: white;")

        self.action_bar.addWidget(self.ask_btn, 2)
        self.action_bar.addWidget(self.read_btn, 1)
        self.action_bar.addWidget(self.pdf_btn, 1)

        self.ai_layout.addLayout(self.lang_panel)
        self.ai_layout.addWidget(self.chat_input)
        self.ai_layout.addLayout(self.action_bar)

        self.right_col.addWidget(self.report_container, 7)
        self.right_col.addWidget(self.ai_panel, 3)

        self.body_layout.addWidget(self.left_scroll, 2)
        self.body_layout.addLayout(self.right_col, 3)
        self.main_vbox.addWidget(self.body_widget)
        self.setCentralWidget(self.central_container)

        # Connections
        self.upload_btn.clicked.connect(self.upload_image)
        self.run_btn.clicked.connect(self.run_analysis)
        self.ask_btn.clicked.connect(self.consult_agent)
        self.chat_input.returnPressed.connect(self.consult_agent)
        self.read_btn.clicked.connect(self.read_response_aloud)
        self.pdf_btn.clicked.connect(self.export_report_pdf)

    def setup_title_bar(self):
        tbar = QFrame()
        tbar.setFixedHeight(45)
        tbar.setStyleSheet("background: #1a1a1d; border-top-left-radius: 12px; border-top-right-radius: 12px;")
        layout = QHBoxLayout(tbar)

        self.min_btn = QPushButton("−")
        self.max_btn = QPushButton("□")
        self.close_btn = QPushButton("✕")

        btn_style = "border-radius: 13px; border: none; font-weight: bold; color: white; font-size: 14px;"

        self.min_btn.setFixedSize(26, 26)
        self.min_btn.setStyleSheet(f"background: #f1c40f; {btn_style}")
        self.min_btn.clicked.connect(self.showMinimized)

        self.max_btn.setFixedSize(26, 26)
        self.max_btn.setStyleSheet(f"background: #2ecc71; {btn_style}")
        self.max_btn.clicked.connect(self.toggle_maximize)

        self.close_btn.setFixedSize(26, 26)
        self.close_btn.setStyleSheet(f"background: #e74c3c; {btn_style}")
        self.close_btn.clicked.connect(self.close)

        layout.addWidget(QLabel("<font color='white'><b>RadExplainAI</b></font>"))
        layout.addStretch()
        layout.addWidget(self.min_btn)
        layout.addWidget(self.max_btn)
        layout.addWidget(self.close_btn)
        self.main_vbox.addWidget(tbar)

    def toggle_maximize(self):
        if self.isMaximized():
            self.showNormal()
            self.central_container.setStyleSheet(
                "#MainFrame { background: #eef2f7; border-radius: 12px; border: 1px solid #ccc; }")
        else:
            self.showMaximized()
            self.central_container.setStyleSheet(
                "#MainFrame { background: #eef2f7; border-radius: 0px; border: none; }")

    def create_image_card(self, title, placeholder):
        card = QFrame()
        card.setStyleSheet("background: #2c3e50; border-radius: 10px;")
        layout = QVBoxLayout(card)
        lbl_display = QLabel(placeholder)
        lbl_display.setObjectName("display_label")
        lbl_display.setFixedSize(380, 240)
        lbl_display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_display.setStyleSheet("background: #34495e; border-radius: 8px; color: #bdc3c7;")
        layout.addWidget(QLabel(f"<font color='white'><b>{title}</b></font>"))
        layout.addWidget(lbl_display)
        return card

    def upload_image(self):
        file, _ = QFileDialog.getOpenFileName(self, "Select X-ray Image", "", "Images (*.png *.jpg *.jpeg)")
        if file:
            self.image_path = file
            self.orig_view.setPixmap(QPixmap(file).scaled(380, 240, Qt.AspectRatioMode.KeepAspectRatio))

    def run_analysis(self):
        if not self.image_path:
            QMessageBox.warning(self, "Warning", "Please upload an X-ray image first.")
            return
        p_name, ok1 = QInputDialog.getText(self, "Patient Entry", "Patient Name:")
        p_age, ok2 = QInputDialog.getText(self, "Patient Entry", "Age:")
        if ok1 and ok2:
            model_type = self.model_selector.currentText()
            label, conf, h_map, _ = route_model(model_type, self.image_path)
            self.heat_view.setPixmap(h_map.scaled(380, 240, Qt.AspectRatioMode.KeepAspectRatio))
            report = generate_report(model_type, label, conf, patient_name=p_name, age=p_age)
            self.current_report_data = {
                "name": p_name,
                "age": p_age,
                "finding": label,
                "conf": conf,
                "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
            }
            self.result_text.setHtml(report)
            self.chat_history = [f"System Analysis: Detected {label} with {conf}% confidence."]

    def consult_agent(self):
        query = self.chat_input.text().strip()
        if not query or not self.current_report_data: return

        self.ask_btn.setEnabled(False)
        self.ask_btn.setText("Analyzing...")
        self.chat_history.append(f"User: {query}")

        self.ai_thread = AIWorker(
            "\n".join(self.chat_history[-4:]),
            self.current_report_data['finding'],
            self.current_report_data['conf'],
            self.model_selector.currentText(),
            self.lang_selector.currentText()
        )
        self.ai_thread.finished.connect(self.display_ai_response)
        self.ai_thread.start()

    def display_ai_response(self, response):
        self.last_raw_ai_text = response
        self.result_text.append(f"<br><b style='color:#2980b9;'>Expert Analysis:</b><br>{response}")
        self.ask_btn.setText("💬 Consult")
        self.ask_btn.setEnabled(True)
        self.chat_input.clear()
        self.result_text.moveCursor(QTextCursor.MoveOperation.End)

    def read_response_aloud(self):
        if self.last_raw_ai_text and self.tts_engine:
            clean_text = re.sub('<[^<]+?>', '', self.last_raw_ai_text)
            self.tts_engine.say(clean_text)
            self.tts_engine.runAndWait()

    def export_report_pdf(self):
        if not self.current_report_data:
            QMessageBox.warning(self, "Error", "No analysis data found.")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Report",
            f"{self.current_report_data.get('name', 'Patient')}_Report.pdf",
            "PDF Files (*.pdf)"
        )

        if file_path:
            try:
                export_pdf(
                    file_path,
                    self.current_report_data,
                    self.last_raw_ai_text,
                    self.image_path
                )
                QMessageBox.information(self, "Success", f"Report exported successfully to {file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Export Error", f"Failed to save PDF: {str(e)}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())