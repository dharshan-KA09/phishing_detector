"""
Phishing Detection System - Main UI Application.
Tkinter-based GUI matching the provided sample UI design.

Features:
- URL input (single or batch)
- Load/Save/Browse model files
- Real-time prediction with three-component analysis
- Database lookup and caching
- Detailed explainable AI report
- Results table with export
"""
import os
import sys
import re
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import queue
import warnings
import traceback

warnings.filterwarnings('ignore')

# ─── Input validation ──────────────────────────────────────────────────────
# Regex for something that looks like a URL or domain (not a sentence).
_URL_PATTERN = re.compile(
    r'^'
    r'(?:https?://)?' # optional protocol
    r'(?:[\w-]+\.)+' # at least one dot-separated segment
    r'[a-zA-Z]{2,}' # TLD (at least 2 letters)
    r'(?::\d{1,5})?' # optional port
    r'(?:[/\\?#]\S*)?$', # optional path / query / fragment
    re.IGNORECASE
)

# Also allow bare IP addresses
_IP_PATTERN = re.compile(
    r'^(?:https?://)?'
    r'(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}'
    r'(?:25[0-5]|2[0-4]\d|[01]?\d\d?)'
    r'(?::\d{1,5})?'
    r'(?:[/\\?#]\S*)?$'
)


def is_valid_url_input(text):
    """
    Check whether *text* looks like a URL or domain name.
    Returns False for sentences, paragraphs, or random text.
    """
    text = text.strip()
    if not text:
        return False
    # Quick heuristic: if it contains spaces → not a URL
    if ' ' in text or '\t' in text:
        return False
    if len(text) > 2048:
        return False
    return bool(_URL_PATTERN.match(text) or _IP_PATTERN.match(text))

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    PHISHING_THRESHOLD, LABEL_MAP, MODEL_DIR, FUSION_MODEL_PATH,
    URL_MODEL_PATH, SSL_MODEL_PATH, CONTENT_MODEL_PATH
)
from url_analyzer import URLAnalyzer
from ssl_analyzer import SSLAnalyzer
from content_analyzer import ContentAnalyzer
from fusion_model import FusionModel
from explainer import PhishingExplainer
from database import PhishingDatabase


class PhishingDetectorApp:
    """Main application class for the Phishing Detection UI."""

    def __init__(self, root):
        self.root = root
        self.root.title("Hybrid Phishing Detector - URL | SSL | LLM Content Analysis")
        self.root.geometry("1200x800")
        self.root.minsize(1000, 700)

        # State
        self.url_analyzer = None
        self.ssl_analyzer = None
        self.content_analyzer = None
        self.fusion_model = None
        self.explainer_module = None
        self.database = None
        self.results = []
        self.task_queue = queue.Queue()
        self.models_loaded = False

        # Style
        self._setup_style()

        # Build UI
        self._build_ui()

        # Auto-load models and database
        self.root.after(100, self._auto_load)

        # Process queue
        self.root.after(200, self._process_queue)

    def _setup_style(self):
        """Configure ttk styles."""
        style = ttk.Style()
        style.theme_use('clam')

        # Custom styles
        style.configure('Title.TLabel', font=('Segoe UI', 14, 'bold'))
        style.configure('Header.TLabel', font=('Segoe UI', 10, 'bold'))
        style.configure('Status.TLabel', font=('Segoe UI', 9))
        style.configure('Score.TLabel', font=('Consolas', 11, 'bold'))
        style.configure('Phishing.TLabel', foreground='#d32f2f',
                        font=('Segoe UI', 12, 'bold'))
        style.configure('Legitimate.TLabel', foreground='#388e3c',
                        font=('Segoe UI', 12, 'bold'))
        style.configure('Suspicious.TLabel', foreground='#f57c00',
                        font=('Segoe UI', 12, 'bold'))
        style.configure('Invalid.TLabel', foreground='#757575',
                        font=('Segoe UI', 12, 'bold'))
        style.configure('Action.TButton', font=('Segoe UI', 9, 'bold'))

        # Treeview
        style.configure('Results.Treeview', font=('Consolas', 9), rowheight=25)
        style.configure('Results.Treeview.Heading', font=('Segoe UI', 9, 'bold'))

    def _build_ui(self):
        """Build the complete UI layout."""
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # ── Top: Model controls ──
        self._build_model_bar(main_frame)

        # ── Input section ──
        self._build_input_section(main_frame)

        # ── Action buttons ──
        self._build_action_buttons(main_frame)

        # ── Results section (tabbed) ──
        self._build_results_section(main_frame)

        # ── Status bar ──
        self._build_status_bar(main_frame)

    def _build_model_bar(self, parent):
        """Build model file controls bar."""
        frame = ttk.LabelFrame(parent, text="Model Configuration", padding=5)
        frame.pack(fill=tk.X, pady=(0, 5))

        # Model path
        ttk.Label(frame, text="Model Dir:").pack(side=tk.LEFT, padx=(0, 5))
        self.model_path_var = tk.StringVar(value=MODEL_DIR)
        model_entry = ttk.Entry(frame, textvariable=self.model_path_var, width=50)
        model_entry.pack(side=tk.LEFT, padx=(0, 5))

        ttk.Button(frame, text="Load", command=self._load_models,
                   style='Action.TButton').pack(side=tk.LEFT, padx=2)
        ttk.Button(frame, text="Browse", command=self._browse_model_dir).pack(
            side=tk.LEFT, padx=2)
        ttk.Button(frame, text="Load Default", command=self._load_default_models,
                   style='Action.TButton').pack(side=tk.LEFT, padx=2)

        # Model status indicator
        self.model_status_var = tk.StringVar(value="Models: Not Loaded")
        ttk.Label(frame, textvariable=self.model_status_var,
                  style='Status.TLabel').pack(side=tk.RIGHT, padx=10)

    def _build_input_section(self, parent):
        """Build URL input section."""
        frame = ttk.LabelFrame(parent, text="Enter one or multiple URLs/texts (one per line):",
                               padding=5)
        frame.pack(fill=tk.X, pady=(0, 5))

        self.url_input = scrolledtext.ScrolledText(
            frame, height=6, font=('Consolas', 10),
            wrap=tk.WORD
        )
        self.url_input.pack(fill=tk.X, padx=2, pady=2)

        # File load / Save buttons
        btn_frame = ttk.Frame(frame)
        btn_frame.pack(fill=tk.X, pady=(2, 0))

        ttk.Button(btn_frame, text="Load from file",
                   command=self._load_urls_from_file).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Save results",
                   command=self._save_results).pack(side=tk.LEFT, padx=2)

    def _build_action_buttons(self, parent):
        """Build prediction action buttons."""
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=(0, 5))

        ttk.Button(frame, text="Predict", command=self._on_predict,
                   style='Action.TButton').pack(side=tk.LEFT, padx=2)
        ttk.Button(frame, text="Clear input",
                   command=self._clear_input).pack(side=tk.LEFT, padx=2)
        ttk.Button(frame, text="Clear results",
                   command=self._clear_results).pack(side=tk.LEFT, padx=2)
        ttk.Button(frame, text="DB Stats",
                   command=self._show_db_stats).pack(side=tk.LEFT, padx=10)

        # Progress bar
        self.progress = ttk.Progressbar(frame, mode='indeterminate', length=200)
        self.progress.pack(side=tk.RIGHT, padx=10)

    def _build_results_section(self, parent):
        """Build tabbed results area."""
        notebook = ttk.Notebook(parent)
        notebook.pack(fill=tk.BOTH, expand=True, pady=(0, 5))

        # ── Tab 1: Prediction summary ──
        tab_summary = ttk.Frame(notebook, padding=5)
        notebook.add(tab_summary, text="  Prediction  ")

        # Prediction display
        pred_frame = ttk.Frame(tab_summary)
        pred_frame.pack(fill=tk.X, pady=(0, 5))

        ttk.Label(pred_frame, text="Prediction (single-line / selected):",
                  style='Header.TLabel').pack(anchor=tk.W)

        self.prediction_var = tk.StringVar(value="—")
        self.prediction_label = ttk.Label(
            pred_frame, textvariable=self.prediction_var,
            font=('Segoe UI', 16, 'bold'))
        self.prediction_label.pack(anchor=tk.W, pady=(2, 0))

        # Score display
        self.score_text = scrolledtext.ScrolledText(
            tab_summary, height=4, font=('Consolas', 10),
            state='disabled', bg='#f5f5f5'
        )
        self.score_text.pack(fill=tk.X, pady=(0, 5))

        # Results table
        table_frame = ttk.Frame(tab_summary)
        table_frame.pack(fill=tk.BOTH, expand=True)

        columns = ('source', 'prediction', 'phishing_score',
                   'url_score', 'ssl_score', 'content_score', 'db_match')
        self.results_tree = ttk.Treeview(
            table_frame, columns=columns, show='headings',
            style='Results.Treeview', selectmode='browse'
        )

        self.results_tree.heading('source', text='Source URL')
        self.results_tree.heading('prediction', text='Prediction')
        self.results_tree.heading('phishing_score', text='Phishing Score')
        self.results_tree.heading('url_score', text='URL Score')
        self.results_tree.heading('ssl_score', text='SSL Score')
        self.results_tree.heading('content_score', text='Content Score')
        self.results_tree.heading('db_match', text='DB Match')

        self.results_tree.column('source', width=250, minwidth=150)
        self.results_tree.column('prediction', width=100, anchor=tk.CENTER)
        self.results_tree.column('phishing_score', width=120, anchor=tk.CENTER)
        self.results_tree.column('url_score', width=100, anchor=tk.CENTER)
        self.results_tree.column('ssl_score', width=100, anchor=tk.CENTER)
        self.results_tree.column('content_score', width=100, anchor=tk.CENTER)
        self.results_tree.column('db_match', width=80, anchor=tk.CENTER)

        # Scrollbar
        scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL,
                                  command=self.results_tree.yview)
        self.results_tree.configure(yscrollcommand=scrollbar.set)
        self.results_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Bind row selection
        self.results_tree.bind('<<TreeviewSelect>>', self._on_row_select)

        # ── Tab 2: Detailed Explanation ──
        tab_explain = ttk.Frame(notebook, padding=5)
        notebook.add(tab_explain, text="  Explanation (XAI)  ")

        self.explain_text = scrolledtext.ScrolledText(
            tab_explain, font=('Consolas', 9), wrap=tk.WORD,
            state='disabled', bg='#fafafa'
        )
        self.explain_text.pack(fill=tk.BOTH, expand=True)

        # ── Tab 3: Component Details ──
        tab_components = ttk.Frame(notebook, padding=5)
        notebook.add(tab_components, text="  Component Details  ")

        self.component_text = scrolledtext.ScrolledText(
            tab_components, font=('Consolas', 9), wrap=tk.WORD,
            state='disabled', bg='#fafafa'
        )
        self.component_text.pack(fill=tk.BOTH, expand=True)

        # ── Tab 4: Database ──
        tab_db = ttk.Frame(notebook, padding=5)
        notebook.add(tab_db, text="  Database  ")

        db_top = ttk.Frame(tab_db)
        db_top.pack(fill=tk.X, pady=(0, 5))
        ttk.Button(db_top, text="Refresh Stats",
                   command=self._show_db_stats).pack(side=tk.LEFT)
        ttk.Button(db_top, text="Load Dataset into DB",
                   command=self._load_dataset_to_db).pack(side=tk.LEFT, padx=5)
        ttk.Button(db_top, text="Recent Predictions",
                   command=self._show_recent_predictions).pack(side=tk.LEFT, padx=5)

        self.db_text = scrolledtext.ScrolledText(
            tab_db, font=('Consolas', 9), wrap=tk.WORD,
            state='disabled', bg='#fafafa'
        )
        self.db_text.pack(fill=tk.BOTH, expand=True)

    def _build_status_bar(self, parent):
        """Build status bar at bottom."""
        status_frame = ttk.Frame(parent)
        status_frame.pack(fill=tk.X)

        self.status_var = tk.StringVar(value="Ready. Load models to begin.")
        ttk.Label(status_frame, textvariable=self.status_var,
                  style='Status.TLabel').pack(side=tk.LEFT)

        self.db_status_var = tk.StringVar(value="DB: Not connected")
        ttk.Label(status_frame, textvariable=self.db_status_var,
                  style='Status.TLabel').pack(side=tk.RIGHT)

    # ── Event handlers ──────────────────────────────────────────────────

    def _auto_load(self):
        """Auto-load models and database on startup."""
        self._set_status("Initializing database...")
        try:
            self.database = PhishingDatabase()
            stats = self.database.get_stats()
            self.db_status_var.set(
                f"DB: {stats['total_urls']} URLs | "
                f"{stats['phishing_count']} phishing | "
                f"{stats['legitimate_count']} legit"
            )
        except Exception as e:
            self.db_status_var.set(f"DB: Error - {e}")

        # Try auto-loading models
        self._load_default_models()

    def _load_models(self):
        """Load models from specified directory."""
        model_dir = self.model_path_var.get()
        self._load_models_from_dir(model_dir)

    def _load_default_models(self):
        """Load models from default directory."""
        self._load_models_from_dir(MODEL_DIR)

    def _load_models_from_dir(self, model_dir):
        """Load all model components."""
        self._set_status("Loading models...")
        self.model_status_var.set("Models: Loading...")

        def load_task():
            loaded = []
            errors = []

            # URL Analyzer
            try:
                self.url_analyzer = URLAnalyzer()
                self.url_analyzer.load()
                loaded.append("URL")
            except Exception as e:
                errors.append(f"URL: {e}")
                self.url_analyzer = URLAnalyzer()

            # SSL Analyzer
            try:
                self.ssl_analyzer = SSLAnalyzer()
                self.ssl_analyzer.load()
                loaded.append("SSL")
            except Exception:
                self.ssl_analyzer = SSLAnalyzer()
                loaded.append("SSL (rule-based)")

            # Content Analyzer
            try:
                self.content_analyzer = ContentAnalyzer()
                self.content_analyzer.load()
                loaded.append("Content")
            except Exception:
                self.content_analyzer = ContentAnalyzer()
                loaded.append("Content (heuristic)")

            # Fusion Model
            try:
                self.fusion_model = FusionModel()
                self.fusion_model.load()
                loaded.append("Fusion MLP")
            except Exception:
                self.fusion_model = FusionModel()
                loaded.append("Fusion (weighted avg)")

            # Explainer
            self.explainer_module = PhishingExplainer(url_analyzer=self.url_analyzer)

            self.models_loaded = True

            self.task_queue.put(('model_loaded', loaded, errors))

        threading.Thread(target=load_task, daemon=True).start()

    def _browse_model_dir(self):
        """Browse for model directory."""
        path = filedialog.askdirectory(initialdir=MODEL_DIR)
        if path:
            self.model_path_var.set(path)
            self._load_models_from_dir(path)

    def _load_urls_from_file(self):
        """Load URLs from a text file."""
        path = filedialog.askopenfilename(
            filetypes=[("Text files", "*.txt"), ("CSV files", "*.csv"),
                       ("All files", "*.*")]
        )
        if path:
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    content = f.read()
                self.url_input.delete('1.0', tk.END)
                self.url_input.insert('1.0', content)
                self._set_status(f"Loaded URLs from {os.path.basename(path)}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load file: {e}")

    def _save_results(self):
        """Save results to CSV file."""
        if not self.results:
            messagebox.showwarning("No Results", "No results to save.")
            return

        path = filedialog.asksaveasfilename(
            defaultextension='.csv',
            filetypes=[("CSV files", "*.csv"), ("Text files", "*.txt")]
        )
        if path:
            try:
                import csv
                with open(path, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow(['source', 'prediction', 'phishing_score',
                                     'url_score', 'ssl_score', 'content_score',
                                     'db_match', 'explanation'])
                    for r in self.results:
                        writer.writerow([
                            r.get('url', ''),
                            r.get('prediction', ''),
                            r.get('final_score', ''),
                            r.get('url_score', ''),
                            r.get('ssl_score', ''),
                            r.get('content_score', ''),
                            r.get('db_match', ''),
                            r.get('explanation_summary', '')
                        ])
                self._set_status(f"Results saved to {os.path.basename(path)}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save: {e}")

    def _clear_input(self):
        """Clear URL input."""
        self.url_input.delete('1.0', tk.END)

    def _clear_results(self):
        """Clear all results."""
        self.results = []
        for item in self.results_tree.get_children():
            self.results_tree.delete(item)
        self.prediction_var.set("—")
        self._set_text_widget(self.score_text, "")
        self._set_text_widget(self.explain_text, "")
        self._set_text_widget(self.component_text, "")

    def _on_predict(self):
        """Handle Predict button click with input validation."""
        text = self.url_input.get('1.0', tk.END).strip()
        if not text:
            messagebox.showwarning("No Input", "Please enter one or more URLs.")
            return

        raw_lines = [line.strip() for line in text.split('\n') if line.strip()]
        if not raw_lines:
            messagebox.showwarning("No Input", "Please enter valid URLs.")
            return

        # Validate each line — separate valid URLs from invalid inputs
        urls = []
        invalid_inputs = []
        for line in raw_lines:
            if is_valid_url_input(line):
                urls.append(line)
            else:
                invalid_inputs.append(line)

        # Show invalid inputs immediately in the results table
        if invalid_inputs:
            invalid_results = []
            for inp in invalid_inputs:
                invalid_results.append({
                    'url': inp,
                    'prediction': 'invalid_input',
                    'final_score': None,
                    'url_score': None,
                    'ssl_score': None,
                    'content_score': None,
                    'db_match': 'N/A',
                    'explanation_summary': 'Invalid input — not a valid URL or domain format.',
                    'explanation_full': None,
                    'url_result': None,
                    'ssl_result': None,
                    'content_result': None,
                    'fusion_result': {
                        'final_score': None,
                        'prediction': 'invalid_input',
                        'fusion_mode': 'N/A — invalid input',
                        'confidence': 0,
                        'content_skipped': True,
                        'component_scores': {}
                    }
                })
            self.results.extend(invalid_results)
            self._populate_results_table(invalid_results)

            if len(invalid_inputs) == len(raw_lines):
                # All inputs were invalid → nothing left to analyze
                self._set_status(
                    f"All {len(invalid_inputs)} input(s) are invalid. "
                    "Please enter valid URLs or domain names."
                )
                if len(invalid_inputs) == 1:
                    self._display_single_result(invalid_results[0])
                return

        if not urls:
            return

        self._set_status(f"Analyzing {len(urls)} URL(s)...")
        self.progress.start()

        # Run prediction in background thread
        threading.Thread(target=self._predict_urls, args=(urls,),
                         daemon=True).start()

    def _predict_urls(self, urls):
        """Run predictions in background thread."""
        try:
            results = []
            for i, url in enumerate(urls):
                self.task_queue.put(('status', f"Analyzing ({i+1}/{len(urls)}): {url}"))

                result = self._analyze_single_url(url)
                results.append(result)

                # Save to database
                if self.database:
                    try:
                        label = 1 if result['prediction'] == 'phishing' else 0
                        self.database.save_prediction(
                            url=url,
                            label=label,
                            prediction=result['prediction'],
                            phishing_score=result.get('final_score'),
                            url_score=result.get('url_score'),
                            ssl_score=result.get('ssl_score'),
                            content_score=result.get('content_score'),
                            explanation=result.get('explanation_summary', '')
                        )
                    except Exception:
                        pass

            self.task_queue.put(('results', results))

        except Exception as e:
            self.task_queue.put(('error', str(e), traceback.format_exc()))

    def _analyze_single_url(self, url):
        """Analyze a single URL through all three components + fusion."""
        result = {
            'url': url,
            'prediction': 'unknown',
            'final_score': 0.5,
            'url_score': None,
            'ssl_score': None,
            'content_score': None,
            'db_match': 'No',
            'explanation_summary': '',
            'explanation_full': None,
            'url_result': None,
            'ssl_result': None,
            'content_result': None,
            'fusion_result': None
        }

        # ── Step 0: Check database first ──
        if self.database:
            db_entry = self.database.lookup_url(url)
            if db_entry and db_entry.get('source') == 'dataset':
                result['db_match'] = 'Yes'
                result['prediction'] = db_entry['prediction']
                result['final_score'] = db_entry.get('phishing_score')

                # Still run analysis for detailed report
                if db_entry['prediction'] == 'phishing':
                    result['explanation_summary'] = (
                        f"Found in dataset as PHISHING. "
                        f"Running full analysis for detailed report..."
                    )
                else:
                    result['explanation_summary'] = (
                        f"Found in dataset as LEGITIMATE. "
                        f"Running full analysis for detailed report..."
                    )

        # ── Step 1: URL Analysis ──
        try:
            if self.url_analyzer:
                url_result = self.url_analyzer.predict(url)
                result['url_score'] = url_result['score']
                result['url_result'] = url_result
        except Exception as e:
            result['url_score'] = 0.5
            result['url_result'] = {'score': 0.5, 'features': {}, 
                                     'feature_importance': [], 'error': str(e)}

        # ── Step 2: SSL Analysis ──
        try:
            if self.ssl_analyzer:
                ssl_result = self.ssl_analyzer.predict(url)
                result['ssl_score'] = ssl_result['score']
                result['ssl_result'] = ssl_result
        except Exception as e:
            result['ssl_score'] = 0.5
            result['ssl_result'] = {'score': 0.5, 'features': {}, 
                                     'ssl_available': False, 'explanation': [str(e)]}

        # ── Step 3: Content Analysis ──
        try:
            if self.content_analyzer:
                content_result = self.content_analyzer.predict(url)
                result['content_score'] = content_result['score']
                result['content_result'] = content_result
        except Exception as e:
            result['content_score'] = None
            result['content_result'] = {'score': None, 'requires_auth': False,
                                         'content_available': False,
                                         'explanation': [str(e)], 'phishing_terms': []}

        # ── Step 4: Fusion ──
        try:
            if self.fusion_model:
                fusion_result = self.fusion_model.predict(
                    result['url_score'] or 0.5,
                    result['content_score'],
                    result['ssl_score'] or 0.5
                )
                result['final_score'] = fusion_result['final_score']
                result['prediction'] = fusion_result['prediction']
                result['fusion_result'] = fusion_result
        except Exception:
            # Fallback
            scores = [s for s in [result['url_score'], result['content_score'],
                                  result['ssl_score']] if s is not None]
            if scores:
                result['final_score'] = sum(scores) / len(scores)
            result['prediction'] = ('phishing' if result['final_score'] >= PHISHING_THRESHOLD
                                    else 'legitimate')
            result['fusion_result'] = {
                'final_score': result['final_score'],
                'prediction': result['prediction'],
                'component_scores': {
                    'url_score': result['url_score'],
                    'content_score': result['content_score'],
                    'ssl_score': result['ssl_score']
                },
                'content_skipped': result['content_score'] is None,
                'confidence': abs(result['final_score'] - 0.5) * 2
            }

        # ── Step 5: Explainability ──
        try:
            if self.explainer_module:
                explanation = self.explainer_module.explain(
                    url,
                    result.get('url_result', {}),
                    result.get('ssl_result', {}),
                    result.get('content_result', {}),
                    result.get('fusion_result', {})
                )
                result['explanation_full'] = explanation
                result['explanation_summary'] = explanation.get('summary', '')
        except Exception as e:
            result['explanation_summary'] = f"Explanation error: {e}"

        # Use DB as supporting info, but do NOT blindly override
        # a high-confidence model prediction.  The model may have
        # detected a brand-new threat the dataset didn't label.
        if result['db_match'] == 'Yes' and db_entry:
            model_score = result.get('final_score', 0.5)
            model_confidence = abs(model_score - 0.5) * 2  # 0..1
            db_pred = db_entry['prediction']

            # Only override if model is NOT highly confident in the
            # opposite direction.  Threshold: confidence < 0.70
            if model_confidence < 0.70:
                result['prediction'] = db_pred
            else:
                # Keep model prediction but note DB disagreement
                if result['prediction'] != db_pred:
                    result['explanation_summary'] = (
                        f"Model predicts {result['prediction'].upper()} "
                        f"(score {model_score:.3f}), but dataset labels "
                        f"this URL as {db_pred}. "
                        + result.get('explanation_summary', '')
                    )

        return result

    def _on_row_select(self, event):
        """Handle selection of a result row."""
        selected = self.results_tree.selection()
        if not selected:
            return

        idx = self.results_tree.index(selected[0])
        if idx < len(self.results):
            result = self.results[idx]
            self._display_single_result(result)

    def _display_single_result(self, result):
        """Display detailed result for a single URL."""
        prediction = result.get('prediction', 'unknown')
        final_score = result.get('final_score')

        # Update prediction label
        self.prediction_var.set(prediction.upper())
        if prediction == 'phishing':
            self.prediction_label.configure(style='Phishing.TLabel')
        elif prediction == 'suspicious':
            self.prediction_label.configure(style='Suspicious.TLabel')
        elif prediction == 'invalid_input':
            self.prediction_label.configure(style='Invalid.TLabel')
        else:
            self.prediction_label.configure(style='Legitimate.TLabel')

        # Update score display
        score_lines = []
        if final_score is not None:
            score_lines.append(f"phishing:   {final_score:.4f}")
            score_lines.append(f"legitimate: {1 - final_score:.4f}")
        if result.get('url_score') is not None:
            score_lines.append(f"url_score:  {result['url_score']:.4f}")
        if result.get('ssl_score') is not None:
            score_lines.append(f"ssl_score:  {result['ssl_score']:.4f}")
        if result.get('content_score') is not None:
            score_lines.append(f"content:    {result['content_score']:.4f}")
        else:
            score_lines.append(f"content:    skipped (auth required or unavailable)")
        if result.get('db_match') == 'Yes':
            score_lines.append(f"db_match:   found in dataset")

        self._set_text_widget(self.score_text, '\n'.join(score_lines))

        # Update explanation tab
        explanation = result.get('explanation_full')
        if explanation:
            explain_text = PhishingExplainer.format_explanation_text(explanation)
            self._set_text_widget(self.explain_text, explain_text)
        else:
            self._set_text_widget(self.explain_text,
                                  result.get('explanation_summary', 'No explanation available.'))

        # Update component details tab
        comp_lines = []
        comp_lines.append(f"URL: {result['url']}")
        comp_lines.append(f"{'='*60}")

        # URL component
        url_result = result.get('url_result', {})
        comp_lines.append(f"\n--- URL-Centric Analysis (XGBoost) ---")
        comp_lines.append(f"Score: {result.get('url_score', 'N/A')}")
        if url_result:
            features = url_result.get('features', {})
            for k, v in features.items():
                comp_lines.append(f"  {k}: {v}")
            importance = url_result.get('feature_importance', [])
            if importance:
                comp_lines.append(f"\n  Top suspicious features:")
                for reason, imp in importance:
                    comp_lines.append(f"    [{imp:.2f}] {reason}")

        # SSL component
        ssl_result = result.get('ssl_result', {})
        comp_lines.append(f"\n--- SSL Certificate Analysis ---")
        comp_lines.append(f"Score: {result.get('ssl_score', 'N/A')}")
        comp_lines.append(f"SSL Available: {ssl_result.get('ssl_available', 'N/A')}")
        if ssl_result:
            for reason in ssl_result.get('explanation', []):
                comp_lines.append(f"  - {reason}")
            features = ssl_result.get('features', {})
            if features:
                comp_lines.append(f"\n  SSL Features:")
                for k, v in features.items():
                    comp_lines.append(f"    {k}: {v}")

        # Content component
        content_result = result.get('content_result', {})
        comp_lines.append(f"\n--- Webpage Content Analysis (N-Gram/LLM) ---")
        comp_lines.append(f"Score: {result.get('content_score', 'Skipped')}")
        if content_result:
            comp_lines.append(f"Content Available: {content_result.get('content_available', 'N/A')}")
            comp_lines.append(f"Requires Auth: {content_result.get('requires_auth', 'N/A')}")
            if content_result.get('title'):
                comp_lines.append(f"Page Title: {content_result['title']}")
            phishing_terms = content_result.get('phishing_terms', [])
            if phishing_terms:
                comp_lines.append(f"Phishing Terms Found: {', '.join(phishing_terms)}")
            for reason in content_result.get('explanation', []):
                comp_lines.append(f"  - {reason}")

        # Fusion
        fusion_result = result.get('fusion_result', {})
        comp_lines.append(f"\n--- Adaptive MLP Fusion Layer ---")
        comp_lines.append(f"Fusion Mode: {fusion_result.get('fusion_mode', 'N/A')}")
        comp_lines.append(f"Final Score: {result.get('final_score', 'N/A')}")
        comp_lines.append(f"Prediction: {result.get('prediction', 'N/A')}")
        comp_lines.append(f"Content Skipped: {fusion_result.get('content_skipped', 'N/A')}")
        comp_lines.append(f"Confidence: {fusion_result.get('confidence', 'N/A')}")

        self._set_text_widget(self.component_text, '\n'.join(comp_lines))

    def _process_queue(self):
        """Process queued results from background threads."""
        try:
            while True:
                msg = self.task_queue.get_nowait()

                if msg[0] == 'status':
                    self._set_status(msg[1])

                elif msg[0] == 'model_loaded':
                    loaded, errors = msg[1], msg[2]
                    status_text = f"Models: {', '.join(loaded)}"
                    self.model_status_var.set(status_text)
                    if errors:
                        self._set_status(f"Some models failed: {'; '.join(errors)}")
                    else:
                        self._set_status("Models loaded successfully. Ready for predictions.")

                elif msg[0] == 'results':
                    self.progress.stop()
                    results = msg[1]
                    self.results.extend(results)
                    self._populate_results_table(results)

                    if len(results) == 1:
                        self._display_single_result(results[0])
                    else:
                        self._set_status(
                            f"Completed {len(results)} predictions. "
                            f"Click a row for details."
                        )

                    # Update DB status
                    if self.database:
                        stats = self.database.get_stats()
                        self.db_status_var.set(
                            f"DB: {stats['total_urls']} URLs | "
                            f"{stats['total_predictions']} predictions"
                        )

                elif msg[0] == 'error':
                    self.progress.stop()
                    error_msg = msg[1]
                    tb = msg[2] if len(msg) > 2 else ''
                    self._set_status(f"Error: {error_msg}")
                    messagebox.showerror("Prediction Error", f"{error_msg}\n\n{tb}")

                elif msg[0] == 'db_loaded':
                    self._set_status(msg[1])
                    if self.database:
                        stats = self.database.get_stats()
                        self.db_status_var.set(
                            f"DB: {stats['total_urls']} URLs | "
                            f"{stats['phishing_count']} phishing | "
                            f"{stats['legitimate_count']} legit"
                        )

        except queue.Empty:
            pass

        self.root.after(200, self._process_queue)

    def _populate_results_table(self, results):
        """Add results to the treeview table."""
        for r in results:
            url = r.get('url', '')
            prediction = r.get('prediction', '')
            final = r.get('final_score')
            url_s = r.get('url_score')
            ssl_s = r.get('ssl_score')
            content_s = r.get('content_score')
            db = r.get('db_match', 'No')

            values = (
                url,
                prediction,
                f"{final:.4f}" if final is not None else "N/A",
                f"{url_s:.4f}" if url_s is not None else "N/A",
                f"{ssl_s:.4f}" if ssl_s is not None else "N/A",
                f"{content_s:.4f}" if content_s is not None else "Skipped",
                db
            )

            if prediction == 'phishing':
                tag = 'phishing'
            elif prediction == 'suspicious':
                tag = 'suspicious'
            elif prediction == 'invalid_input':
                tag = 'invalid'
            else:
                tag = 'legitimate'
            self.results_tree.insert('', tk.END, values=values, tags=(tag,))

        # Color rows
        self.results_tree.tag_configure('phishing', background='#ffebee')
        self.results_tree.tag_configure('legitimate', background='#e8f5e9')
        self.results_tree.tag_configure('suspicious', background='#fff3e0')
        self.results_tree.tag_configure('invalid', background='#f5f5f5')

        if results:
            self._set_status(
                f"Analysis complete. {len(results)} URL(s) analyzed."
            )

    def _show_db_stats(self):
        """Show database statistics."""
        if not self.database:
            self.database = PhishingDatabase()

        stats = self.database.get_stats()
        text = (
            f"Database Statistics\n"
            f"{'='*40}\n"
            f"Total URLs:         {stats['total_urls']:,}\n"
            f"Phishing URLs:      {stats['phishing_count']:,}\n"
            f"Legitimate URLs:    {stats['legitimate_count']:,}\n"
            f"From Dataset:       {stats['from_dataset']:,}\n"
            f"From Predictions:   {stats['from_prediction']:,}\n"
            f"Total Predictions:  {stats['total_predictions']:,}\n"
        )
        self._set_text_widget(self.db_text, text)

    def _load_dataset_to_db(self):
        """Load the CSV dataset into the database."""
        self._set_status("Loading dataset into database (this may take a moment)...")
        self.progress.start()

        def load_task():
            try:
                if not self.database:
                    self.database = PhishingDatabase()
                self.database.load_dataset()
                self.task_queue.put(('db_loaded', "Dataset loaded into database."))
            except Exception as e:
                self.task_queue.put(('db_loaded', f"DB load error: {e}"))
            self.task_queue.put(('stop_progress', None))

        threading.Thread(target=load_task, daemon=True).start()

    def _show_recent_predictions(self):
        """Show recent prediction history."""
        if not self.database:
            self.database = PhishingDatabase()

        predictions = self.database.get_recent_predictions(limit=50)
        lines = [f"Recent Predictions (last 50)", "=" * 60]
        for p in predictions:
            lines.append(
                f"[{p['predicted_at']}] {p['url'][:60]:<60} "
                f"{p['prediction']:<12} Score: {p['phishing_score'] or 'N/A'}"
            )
        if not predictions:
            lines.append("No predictions recorded yet.")

        self._set_text_widget(self.db_text, '\n'.join(lines))

    # ── Utility methods ─────────────────────────────────────────────────

    def _set_status(self, text):
        """Update status bar."""
        self.status_var.set(text)

    def _set_text_widget(self, widget, text):
        """Set text in a read-only ScrolledText widget."""
        widget.configure(state='normal')
        widget.delete('1.0', tk.END)
        widget.insert('1.0', text)
        widget.configure(state='disabled')


def main():
    """Launch the application."""
    root = tk.Tk()

    # Set icon if available
    try:
        root.iconbitmap(default='')
    except Exception:
        pass

    app = PhishingDetectorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
