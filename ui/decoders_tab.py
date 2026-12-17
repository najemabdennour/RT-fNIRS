"""
Decoder Evaluation & Training tab: cross-validates registered decoders on preprocessed datasets,
ranks feature / channel importance and selects channels from it, and
trains/exports the chosen decoder (optionally on the selected channels).
"""
import os
import html
import time
from datetime import datetime
import pandas as pd
import numpy as np
import joblib

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, 
    QLineEdit, QPushButton, QCheckBox, QGroupBox, QTextEdit, \
    QFileDialog, QMessageBox, QApplication, QComboBox, QProgressDialog,
    QTableWidget, QTableWidgetItem, QAbstractItemView, QHeaderView,
    QScrollArea, QFrame, QListWidget, QListWidgetItem, QDoubleSpinBox, QSpinBox, QProgressBar
)
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal

import config
from core.decoders import (decoder_selection, DECODER_REGISTRY, TREE_DECODERS, build_cv,
                           cross_validate_decoder, EvaluationCancelled, parallel_fold_jobs,
                           set_fit_n_jobs)
from core import feature_importance as fi
from core.channel_lists import save_channel_list
from core.io_utils import read_csv, write_csv
from ui.components import CollapsibleSection
from ui.themes import set_role


class _TaskWorker(QThread):
    """
    Runs a long computation (fn(progress) -> result) off the GUI thread.
    fn reports through progress(done, total, message), which returns False
    once cancel() was called (core.feature_importance then stops).
    """
    progress = pyqtSignal(float, str)   # fraction done (0-1), message
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, fn):
        """Stores the function to run."""
        super().__init__()
        self.fn = fn
        self.cancelled = False

    def run(self):
        """Runs fn, emitting done(result), or failed(message) (also on cancel)."""
        try:
            self.done.emit(self.fn(self._progress))
        except fi.RankingCancelled:
            self.failed.emit("Cancelled.")
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")

    def _progress(self, done, total, message):
        """Forwards progress to the GUI; returns False when cancelled."""
        self.progress.emit(done / total if total else 1.0, message)
        return not self.cancelled

    def cancel(self):
        """Asks the computation to stop at its next progress report."""
        self.cancelled = True


def _format_duration(seconds):
    """Formats seconds as m:ss (or h:mm:ss)."""
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


class _EvaluationWorker(QThread):
    """
    Step 2 off the GUI thread: cross-validates every decoder on every file,
    fold by fold (core.decoders.cross_validate_decoder), reporting the phase,
    each fold's scores, warnings and each decoder's result as it goes.
    With parallel=True the folds of a decoder run at once in worker
    processes (one per fold, up to the CPU count). cancel() stops at the
    next fold boundary (a fit in progress cannot be interrupted).
    """
    phase = pyqtSignal(float, str)       # overall fraction done (0-1), what is running now
    log = pyqtSignal(str, str)           # level, message for the console
    result = pyqtSignal(dict)            # one finished (file, decoder) record
    finished_all = pyqtSignal(bool)      # True when cancelled

    def __init__(self, file_paths, decoders, cv_method, loader, parallel=False):
        """Stores the jobs; loader(path, log_callback) -> (data, labels, groups)."""
        super().__init__()
        self.file_paths, self.decoders, self.cv_method, self.loader = list(file_paths), list(decoders), cv_method, loader
        self.parallel = parallel
        self.cancelled = False

    def cancel(self):
        """Asks the evaluation to stop after the current fold."""
        self.cancelled = True

    def run(self):
        """Loops over files and decoders; emits finished_all(cancelled) at the end."""
        n_files, n_dec = len(self.file_paths), len(self.decoders)
        try:
            for fi_idx, path in enumerate(self.file_paths):
                name = os.path.basename(path)
                file_tag = f"File {fi_idx + 1}/{n_files}"
                self.phase.emit(fi_idx / n_files, f"{file_tag} · loading '{name}'...")
                self.log.emit("INFO", f"{file_tag}: loading '{name}'...")
                try:
                    t0 = time.perf_counter()
                    data, labels, groups = self.loader(path, lambda m: self.log.emit("WARNING", m))
                except Exception as e:
                    self.log.emit("ERROR", f"Skipped file '{name}': {e}")
                    continue
                classes = ", ".join(f"{k}: {v}" for k, v in labels.value_counts().sort_index().items())
                n_folds = build_cv(self.cv_method).get_n_splits(data, labels, groups=groups)
                n_jobs = parallel_fold_jobs(n_folds) if self.parallel else 1
                mode = (f"parallel on {n_jobs} of {os.cpu_count()} cores" if n_jobs > 1 else "one fold at a time")
                self.log.emit("INFO", f"{file_tag}: {len(data)} samples × {data.shape[1]} features, "
                                      f"{len(np.unique(groups))} run(s), classes {{{classes}}} - "
                                      f"{n_folds} {self.cv_method} folds, {mode} "
                                      f"(loaded in {time.perf_counter() - t0:.1f} s).")

                for dec_idx, decoder in enumerate(self.decoders):
                    if self.cancelled:
                        raise EvaluationCancelled()
                    self._run_decoder(path, name, data, labels, groups, decoder, n_jobs,
                                      unit=fi_idx * n_dec + dec_idx, n_units=n_files * n_dec,
                                      tag=f"{file_tag} · Decoder {dec_idx + 1}/{n_dec} · {decoder.upper()}")
            self.finished_all.emit(False)
        except EvaluationCancelled:
            self.finished_all.emit(True)
        except Exception as e:  # never let the thread die silently
            self.log.emit("ERROR", f"Evaluation stopped: {type(e).__name__}: {e}")
            self.finished_all.emit(False)

    def _run_decoder(self, path, name, data, labels, groups, decoder, n_jobs, unit, n_units, tag):
        """Cross-validates one decoder on one file, emitting fold progress, warnings and the result."""
        def where(info):
            """Which data a fold tests on."""
            if self.cv_method == "leaveonegroupout":
                return f"test run {', '.join(map(str, info['test_groups']))}"
            return "random split"

        def on_fold(phase, fold, n_folds, info):
            """Translates fold events into progress text and console lines."""
            done = info['n_done']
            if phase == 'fit':
                self.phase.emit((unit + done / n_folds) / n_units,
                                f"{tag}\nFold {fold}/{n_folds} ({where(info)}) · fitting on {info['n_train']} "
                                f"samples, then scoring {info['n_test']} held-out samples...")
            elif phase == 'start':
                self.phase.emit(unit / n_units,
                                f"{tag}\nRunning {n_folds} folds in parallel on {info['n_jobs']} cores "
                                f"(~{info['n_train']} training samples each) · 0/{n_folds} done...")
            else:
                auc = "-" if np.isnan(info['auc']) else f"{100 * info['auc']:.1f}%"
                n_warn = sum(info['warnings'].values())
                self.log.emit("FOLD", f"{decoder.upper()} fold {fold}/{n_folds} ({where(info)}; "
                                      f"{info['n_train']} train / {info['n_test']} test): "
                                      f"F1 {100 * info['f1']:.1f}%, AUC {auc}, fit {info['fit_s']:.2f} s"
                                      + (f", {n_warn} warning(s)" if n_warn else ""))
                text = (f"{tag}\n{done}/{n_folds} folds done (last: fold {fold}, F1 {100 * info['f1']:.1f}%)"
                        + (f" · {n_jobs} running in parallel" if n_jobs > 1 and done < n_folds else ""))
                self.phase.emit((unit + done / n_folds) / n_units, text)
            return not self.cancelled

        t0 = time.perf_counter()
        try:
            folds = cross_validate_decoder(decoder, data, labels, groups, self.cv_method, on_fold, n_jobs=n_jobs)
        except EvaluationCancelled:
            raise
        except Exception as e:
            self.log.emit("WARNING", f"{decoder.upper()} skipped on '{name}': {type(e).__name__}: {e}")
            return
        f1 = np.array([r['f1'] for r in folds]) * 100
        auc = np.array([r['auc'] for r in folds]) * 100
        record = {'file_name': name, 'file_path': path, 'decoder': decoder,
                  'f1': float(f1.mean()), 'f1_std': float(f1.std()),
                  'auc': float(np.nanmean(auc)) if np.isfinite(auc).any() else float('nan'),
                  'n_folds': len(folds), 'seconds': time.perf_counter() - t0}
        self.log.emit("SUCCESS", f"{decoder.upper()} on '{name}': F1 {record['f1']:.1f}% (± {record['f1_std']:.1f}), "
                                 f"AUC {record['auc']:.1f}% over {len(folds)} folds in {record['seconds']:.1f} s.")
        # Caught warnings: one line per distinct warning, with how many folds raised it.
        per_warning = {}
        for r in folds:
            for text, count in r['warnings'].items():
                n_f, n_total = per_warning.get(text, (0, 0))
                per_warning[text] = (n_f + 1, n_total + count)
        for text, (n_f, n_total) in per_warning.items():
            self.log.emit("WARNING", f"{decoder.upper()} on '{name}': {text} "
                                     f"(in {n_f}/{len(folds)} folds" + (f", {n_total}×)" if n_total != n_f else ")"))
        record['warnings'] = sum(n for _, n in per_warning.values())
        self.result.emit(record)


class DecoderTrainingTab(QWidget):
    """Decoder benchmarking and training workspace.

    Cross-validates every checked decoder on every listed preprocessed CSV
    (step 2), ranks feature / channel importance and selects channels from it
    (step 3, core.feature_importance), and fits the chosen decoder on a full
    dataset - optionally on the selected channels only - saving it with
    joblib to ./decoders/<name>.pkl (step 4).
    """
    def __init__(self, parent=None):
        """Builds the tab UI and initialises the evaluation and importance state."""
        super().__init__(parent)
        self.evaluation_results = []  # one dict per (file, decoder): file_name, file_path, decoder, f1, auc
        self.importance = None        # core.feature_importance.ImportanceResult of the last ranking
        self.importance_file = None   # dataset file that ranking was computed on
        self.selection = []           # currently selected items (channels or features), best first
        self._worker = None           # step-3 task worker
        self._eval_worker = None      # step-2 evaluation worker
        self._eval_started = 0.0
        self._eval_fraction = 0.0

        self.init_ui()

    def init_ui(self):
        """Builds the scrollable left control column and the right-hand log console."""
        master_layout = QHBoxLayout(self)
        master_layout.setContentsMargins(12, 12, 12, 12)
        master_layout.setSpacing(15)

        # Scroll area keeps the left column usable on low-resolution monitors.
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.NoFrame)
        
        scroll_content = QWidget()
        left_column = QVBoxLayout(scroll_content)
        left_column.setContentsMargins(0, 0, 8, 0)
        left_column.setSpacing(14)

        # Panel 1: dataset list, CV strategy and decoder checklist
        data_section = CollapsibleSection("1. Evaluation Dataset Browser / Cross-Validation Config")
        data_section.set_expanded(True)
        data_layout = QVBoxLayout()
        data_layout.setSpacing(10)
        
        data_layout.addWidget(QLabel("Target Evaluation Dataset Files Pool:"))
        self.data_files_list = QListWidget()
        self.data_files_list.setSelectionMode(QAbstractItemView.NoSelection)
        self.data_files_list.setFixedHeight(120)
        data_layout.addWidget(self.data_files_list)

        btn_grid = QHBoxLayout()
        btn_grid.setSpacing(8)
        
        btn_add_files = QPushButton("➕ Add Preprocessed Data File(s)...")
        set_role(btn_add_files, "secondary")
        btn_add_files.clicked.connect(self.browse_and_append_data_files)
        
        btn_clear_files = QPushButton("🗑️ Clear List")
        set_role(btn_clear_files, "danger")
        btn_clear_files.clicked.connect(self.data_files_list.clear)
        btn_clear_files.clicked.connect(self._refresh_importance_files)
        
        btn_grid.addWidget(btn_add_files)
        btn_grid.addWidget(btn_clear_files)
        data_layout.addLayout(btn_grid)

        cv_grid = QGridLayout()
        cv_grid.setSpacing(8)
        cv_grid.addWidget(QLabel("Cross-Validation Split Strategy:"), 0, 0)
        self.combo_cv = QComboBox()
        self.combo_cv.addItems(["leaveonegroupout", "stratifiedshufflesplit"])
        cv_grid.addWidget(self.combo_cv, 0, 1)
        cv_grid.addWidget(QLabel("Fold Execution:"), 1, 0)
        self.combo_fold_execution = QComboBox()
        self.combo_fold_execution.addItem("Ask before each evaluation", "ask")
        self.combo_fold_execution.addItem(f"Parallel (one fold per core, up to {os.cpu_count()} cores)", "parallel")
        self.combo_fold_execution.addItem("Sequential (one fold at a time)", "sequential")
        self.combo_fold_execution.setToolTip(
            "Parallel runs the folds of each decoder at the same time in separate processes - "
            "several times faster on large files, with the same results (up to floating-point differences), but it keeps the CPU busy "
            "and uses more memory. Applies to step 2.")
        cv_grid.addWidget(self.combo_fold_execution, 1, 1)
        data_layout.addLayout(cv_grid)

        # Every registered decoder, checked by default; unchecked ones are skipped.
        data_layout.addWidget(QLabel("Decoders to Evaluate:"))
        self.decoder_checklist = QListWidget()
        self.decoder_checklist.setFixedHeight(160)
        for key in DECODER_REGISTRY.keys():
            item = QListWidgetItem(key.upper())
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            item.setData(Qt.UserRole, key)  # the actual registry key (lowercase), for lookup at run time
            self.decoder_checklist.addItem(item)
        data_layout.addWidget(self.decoder_checklist)

        decoder_btn_grid = QHBoxLayout()
        decoder_btn_grid.setSpacing(8)
        btn_select_all_decoders = QPushButton("Select All")
        set_role(btn_select_all_decoders, "secondary")
        btn_select_all_decoders.clicked.connect(lambda: self._set_all_decoder_checks(Qt.Checked))
        btn_deselect_all_decoders = QPushButton("Deselect All")
        set_role(btn_deselect_all_decoders, "secondary")
        btn_deselect_all_decoders.clicked.connect(lambda: self._set_all_decoder_checks(Qt.Unchecked))
        decoder_btn_grid.addWidget(btn_select_all_decoders)
        decoder_btn_grid.addWidget(btn_deselect_all_decoders)
        data_layout.addLayout(decoder_btn_grid)

        data_section.set_content_layout(data_layout)
        left_column.addWidget(data_section)

        # Panel 2: evaluation results table
        results_section = CollapsibleSection("2. Model Evaluation Rankings Matrix")
        results_section.set_expanded(True)
        results_layout = QVBoxLayout()
        results_layout.setSpacing(12)

        self.btn_run_eval = QPushButton("Run Comparative Multi-Decoder Evaluation Routine")
        set_role(self.btn_run_eval, "primary")
        self.btn_run_eval.clicked.connect(self.execute_comparative_evaluations)
        results_layout.addWidget(self.btn_run_eval)

        # Inline, non-blocking progress panel (the rest of the app stays usable while it runs).
        self.eval_progress_panel = QFrame()
        panel_layout = QVBoxLayout(self.eval_progress_panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        panel_layout.setSpacing(6)
        self.lbl_eval_phase = QLabel("")
        self.lbl_eval_phase.setWordWrap(True)
        panel_layout.addWidget(self.lbl_eval_phase)
        self.bar_eval = QProgressBar()
        self.bar_eval.setRange(0, 1000)
        self.bar_eval.setFormat("%p%")
        panel_layout.addWidget(self.bar_eval)
        timing_row = QHBoxLayout()
        self.lbl_eval_timing = QLabel("")
        set_role(self.lbl_eval_timing, "muted")
        timing_row.addWidget(self.lbl_eval_timing, stretch=1)
        self.btn_abort_eval = QPushButton("Abort Evaluation")
        set_role(self.btn_abort_eval, "danger")
        self.btn_abort_eval.setToolTip("Stops after the current fold (a model being fitted cannot be interrupted; "
                                       "parallel folds already running finish in the background).")
        self.btn_abort_eval.clicked.connect(self.abort_comparative_evaluations)
        timing_row.addWidget(self.btn_abort_eval)
        panel_layout.addLayout(timing_row)
        self.chk_log_folds = QCheckBox("Log every fold's scores to the console")
        self.chk_log_folds.setChecked(True)
        panel_layout.addWidget(self.chk_log_folds)
        self.eval_progress_panel.setVisible(False)
        results_layout.addWidget(self.eval_progress_panel)
        self._eval_timer = QTimer(self)
        self._eval_timer.setInterval(1000)
        self._eval_timer.timeout.connect(self._update_eval_timing)

        self.table_results = QTableWidget(0, 5)
        self.table_results.setHorizontalHeaderLabels(["Target File Name", "Decoder Architecture", "F1-Score (Macro, ± std)", "ROC AUC", "Full Absolute Path"])
        self.table_results.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table_results.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table_results.verticalHeader().setVisible(True)
        self.table_results.setAlternatingRowColors(True)
        
        self.table_results.horizontalHeader().setSectionResizeMode(0, QHeaderView.Interactive)
        self.table_results.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table_results.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table_results.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table_results.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.table_results.setColumnWidth(0, 220)
        
        self.table_results.setFixedHeight(260)
        self.table_results.itemSelectionChanged.connect(self.on_table_row_selected)
        results_layout.addWidget(self.table_results)

        self.btn_save_csv = QPushButton("Save Evaluation Table (CSV)...")
        self.btn_save_csv.setEnabled(False)
        set_role(self.btn_save_csv, "secondary")
        self.btn_save_csv.clicked.connect(self.save_evaluation_table_csv)
        results_layout.addWidget(self.btn_save_csv)

        results_section.set_content_layout(results_layout)
        left_column.addWidget(results_section)

        left_column.addWidget(self._build_importance_section())

        # Panel 4: full-data training and export
        train_section = CollapsibleSection("4. Fit and Train a Decoder on the Full Data")
        train_layout = QGridLayout()
        train_layout.setSpacing(10)

        train_layout.addWidget(QLabel("Target Training Dataset:"), 0, 0)
        self.lbl_selected_model_info = QLabel("None Selected (Pick a row from the ranking table above)")
        set_role(self.lbl_selected_model_info, "muted")
        train_layout.addWidget(self.lbl_selected_model_info, 0, 1, 1, 2)

        train_layout.addWidget(QLabel("Decoder to Train:"), 1, 0)
        self.combo_train_decoder = QComboBox()
        self.combo_train_decoder.addItems([key.upper() for key in DECODER_REGISTRY.keys()])
        self.combo_train_decoder.setToolTip(
            "Defaults to the decoder from whichever ranking row you select, but you can pick any "
            "other registered decoder to fit on the full dataset instead."
        )
        train_layout.addWidget(self.combo_train_decoder, 1, 1, 1, 2)

        train_layout.addWidget(QLabel("Custom Model Name:"), 2, 0)
        self.txt_model_filename = QLineEdit()
        self.txt_model_filename.setPlaceholderText("e.g., optimized_svm_filtered_run")
        train_layout.addWidget(self.txt_model_filename, 2, 1, 1, 2)

        self.chk_use_selection = QCheckBox("Train on the channels selected in step 3 only")
        self.chk_use_selection.setEnabled(False)
        self.chk_use_selection.setToolTip(
            "The saved model then carries its channel selection: the live pipeline can keep "
            "producing every channel, and the model uses only the selected ones.")
        self.chk_use_selection.toggled.connect(self._update_model_name_suffix)
        train_layout.addWidget(self.chk_use_selection, 3, 0, 1, 3)

        self.btn_train_save = QPushButton("Fit and Train Selected Decoder on Full Data")
        self.btn_train_save.setEnabled(False)
        set_role(self.btn_train_save, "success")
        self.btn_train_save.clicked.connect(self.execute_final_training_and_export)
        train_layout.addWidget(self.btn_train_save, 4, 0, 1, 3)

        train_section.set_content_layout(train_layout)
        left_column.addWidget(train_section)

        scroll_area.setWidget(scroll_content)
        master_layout.addWidget(scroll_area, stretch=5)

        # Right column: log console
        log_group = QGroupBox("Model Analytics Terminal Dashboard")
        log_layout = QVBoxLayout(log_group)
        log_layout.setContentsMargins(8, 12, 8, 8)
        
        self.txt_console_logs = QTextEdit()
        self.txt_console_logs.setReadOnly(True)
        set_role(self.txt_console_logs, "console")
        log_layout.addWidget(self.txt_console_logs)
        master_layout.addWidget(log_group, stretch=5)

        self.append_status_log("SYSTEM", "Decoder Orchestration Workspace initialized safely. Load data files above to begin benchmarking loops.")
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._stop_workers)

    # --- Step 3: feature / channel importance ---

    def _build_importance_section(self):
        """Builds step 3: ranking settings, ranking table, selection rule, nested evaluation and exports."""
        section = CollapsibleSection("3. Feature / Channel Importance and Selection")
        section.set_expanded(True)
        layout = QVBoxLayout()
        layout.setSpacing(10)

        grid = QGridLayout()
        grid.setSpacing(8)
        grid.addWidget(QLabel("Dataset:"), 0, 0)
        self.combo_importance_file = QComboBox()
        self.combo_importance_file.setToolTip("A file from the step 1 pool (defaults to the selected ranking row's file).")
        grid.addWidget(self.combo_importance_file, 0, 1, 1, 3)

        grid.addWidget(QLabel("Method:"), 1, 0)
        self.combo_importance_method = QComboBox()
        self.combo_importance_method.addItem("Tree importance (fast)", "tree")
        self.combo_importance_method.addItem("Permutation importance (any decoder, slower)", "permutation")
        self.combo_importance_method.setToolTip(
            "Tree: impurity importance of a tree ensemble fitted on each training fold.\n"
            "Permutation: drop in macro F1 on each held-out fold when a channel's features are shuffled - "
            "works with any decoder and measures what generalizes.")
        self.combo_importance_method.currentIndexChanged.connect(self._on_importance_method_changed)
        grid.addWidget(self.combo_importance_method, 1, 1)

        grid.addWidget(QLabel("Ranking model:"), 1, 2)
        self.combo_importance_model = QComboBox()
        grid.addWidget(self.combo_importance_model, 1, 3)

        grid.addWidget(QLabel("Rank:"), 2, 0)
        self.combo_importance_level = QComboBox()
        self.combo_importance_level.addItem("Per channel (all features of a channel together)", "channel")
        self.combo_importance_level.addItem("Per feature", "feature")
        grid.addWidget(self.combo_importance_level, 2, 1)

        grid.addWidget(QLabel("Permutation repeats:"), 2, 2)
        self.spin_importance_repeats = QSpinBox()
        self.spin_importance_repeats.setRange(1, 50)
        self.spin_importance_repeats.setValue(5)
        grid.addWidget(self.spin_importance_repeats, 2, 3)
        layout.addLayout(grid)

        note = QLabel("Uses the cross-validation strategy from step 1: each fold's importances are normalized to "
                      "100 % and averaged; Std shows how stable an item's importance is across folds.")
        note.setWordWrap(True)
        set_role(note, "muted")
        layout.addWidget(note)

        self.btn_run_importance = QPushButton("Run Importance Ranking")
        set_role(self.btn_run_importance, "primary")
        self.btn_run_importance.clicked.connect(self.run_importance_ranking)
        layout.addWidget(self.btn_run_importance)

        self.lbl_importance_info = QLabel("No ranking yet.")
        set_role(self.lbl_importance_info, "muted")
        layout.addWidget(self.lbl_importance_info)

        self.table_importance = QTableWidget(0, 8)
        self.table_importance.setHorizontalHeaderLabels(
            ["Rank", "Channel", "Importance (%)", "Std (%)", "Cumulative (%)", "In top-k (% folds)", "Features", "Selected"])
        self.table_importance.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table_importance.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table_importance.setAlternatingRowColors(True)
        self.table_importance.verticalHeader().setVisible(False)
        header = self.table_importance.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        self.table_importance.setFixedHeight(280)
        layout.addWidget(self.table_importance)

        sel_grid = QGridLayout()
        sel_grid.setSpacing(8)
        sel_grid.addWidget(QLabel("Select:"), 0, 0)
        self.combo_selection_mode = QComboBox()
        for key, label in fi.SELECTION_MODES.items():
            self.combo_selection_mode.addItem(label, key)
        self.combo_selection_mode.currentIndexChanged.connect(self._on_selection_mode_changed)
        sel_grid.addWidget(self.combo_selection_mode, 0, 1)
        self.spin_selection_value = QDoubleSpinBox()
        self.spin_selection_value.valueChanged.connect(self._update_selection)
        sel_grid.addWidget(self.spin_selection_value, 0, 2)
        self.lbl_selection_summary = QLabel("")
        self.lbl_selection_summary.setWordWrap(True)
        sel_grid.addWidget(self.lbl_selection_summary, 1, 0, 1, 3)
        layout.addLayout(sel_grid)

        buttons = QHBoxLayout()
        self.btn_nested_eval = QPushButton("Evaluate Selection (nested CV)")
        set_role(self.btn_nested_eval, "primary")
        self.btn_nested_eval.setToolTip(
            "For each step-1 decoder: cross-validated F1 / AUC with all channels and with the selection, where "
            "the ranking and selection are redone inside every training fold, so the test trials never "
            "influence which channels are kept.")
        self.btn_nested_eval.clicked.connect(self.run_nested_evaluation)
        buttons.addWidget(self.btn_nested_eval)
        self.btn_save_ranking = QPushButton("Save Ranking (CSV)...")
        set_role(self.btn_save_ranking, "secondary")
        self.btn_save_ranking.clicked.connect(self.save_importance_ranking)
        buttons.addWidget(self.btn_save_ranking)
        self.btn_save_selected = QPushButton("Save Selected List...")
        set_role(self.btn_save_selected, "secondary")
        self.btn_save_selected.setToolTip("The selected channels (or features), as a channel list file.")
        self.btn_save_selected.clicked.connect(lambda: self.save_selection_list(selected=True))
        buttons.addWidget(self.btn_save_selected)
        self.btn_save_excluded = QPushButton("Save Excluded List...")
        set_role(self.btn_save_excluded, "secondary")
        self.btn_save_excluded.setToolTip("The channels NOT selected, as a channel list file - load it in the Offline or "
                                          "Neurofeedback tab's channel filter to drop them from the pipeline.")
        self.btn_save_excluded.clicked.connect(lambda: self.save_selection_list(selected=False))
        buttons.addWidget(self.btn_save_excluded)
        layout.addLayout(buttons)

        self.table_nested = QTableWidget(0, 6)
        self.table_nested.setHorizontalHeaderLabels(
            ["Decoder", "F1 all (%)", "F1 selected (%)", "AUC all (%)", "AUC selected (%)", "Kept (mean)"])
        self.table_nested.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table_nested.verticalHeader().setVisible(False)
        self.table_nested.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table_nested.setFixedHeight(150)
        self.table_nested.setVisible(False)
        layout.addWidget(self.table_nested)

        section.set_content_layout(layout)
        self._on_importance_method_changed()
        self._on_selection_mode_changed()
        self._set_importance_controls(has_result=False)
        self.data_files_list.model().rowsInserted.connect(lambda *_: self._refresh_importance_files())
        return section

    def _refresh_importance_files(self):
        """Keeps the step-3 dataset choices in step with the step-1 file pool."""
        current = self.combo_importance_file.currentData()
        self.combo_importance_file.clear()
        for i in range(self.data_files_list.count()):
            path = self.data_files_list.item(i).text()
            self.combo_importance_file.addItem(os.path.basename(path), path)
        index = self.combo_importance_file.findData(current)
        if index >= 0:
            self.combo_importance_file.setCurrentIndex(index)

    def _on_importance_method_changed(self, *_):
        """Offers tree decoders for tree importance and every decoder for permutation importance."""
        method = self.combo_importance_method.currentData()
        keys = TREE_DECODERS if method == 'tree' else list(DECODER_REGISTRY)
        current = self.combo_importance_model.currentData()
        self.combo_importance_model.clear()
        for key in keys:
            self.combo_importance_model.addItem(key.upper(), key)
        default = current if current in keys else ('extratrees' if method == 'tree' else 'logisticregression')
        self.combo_importance_model.setCurrentIndex(max(0, self.combo_importance_model.findData(default)))
        self.spin_importance_repeats.setEnabled(method == 'permutation')

    def _on_selection_mode_changed(self, *_):
        """Sets the selection value's range, unit and a sensible default for the chosen rule."""
        mode = self.combo_selection_mode.currentData()
        n_items = len(self.importance.names) if self.importance is not None else 1000
        spin = self.spin_selection_value
        spin.blockSignals(True)
        if mode == 'top_n':
            spin.setDecimals(0); spin.setRange(1, max(1, n_items)); spin.setSuffix(""); spin.setSingleStep(1)
            spin.setValue(min(10, n_items))
        elif mode == 'top_percent':
            spin.setDecimals(1); spin.setRange(0.1, 100); spin.setSuffix(" %"); spin.setSingleStep(5); spin.setValue(20)
        elif mode == 'threshold':
            spin.setDecimals(3); spin.setRange(0, 100); spin.setSuffix(" %"); spin.setSingleStep(0.05)
            spin.setValue(round(100 / max(n_items, 1), 3))  # the importance of an item if all were equal
        else:
            spin.setDecimals(1); spin.setRange(1, 100); spin.setSuffix(" %"); spin.setSingleStep(5); spin.setValue(80)
        spin.blockSignals(False)
        self._update_selection()

    def _set_importance_controls(self, has_result):
        """Enables the selection, evaluation and export controls once a ranking exists."""
        for widget in (self.combo_selection_mode, self.spin_selection_value, self.btn_nested_eval,
                       self.btn_save_ranking, self.btn_save_selected, self.btn_save_excluded):
            widget.setEnabled(has_result)

    def _start_task(self, fn, title, on_done):
        """Runs fn on a _TaskWorker with a cancellable progress dialog; on_done(result) on success."""
        self.btn_run_importance.setEnabled(False)
        self.btn_nested_eval.setEnabled(False)
        dialog = QProgressDialog(title, "Cancel", 0, 1000, self)
        dialog.setWindowModality(Qt.WindowModal)
        dialog.setMinimumDuration(0)
        worker = _TaskWorker(fn)
        worker.progress.connect(lambda frac, msg: (dialog.setValue(int(frac * 1000)), dialog.setLabelText(msg)))
        dialog.canceled.connect(worker.cancel)

        def finish():
            """Closes the dialog and re-enables the step-3 buttons."""
            dialog.reset()
            self.btn_run_importance.setEnabled(True)
            self._set_importance_controls(self.importance is not None)

        def succeeded(result):
            """Hands the result over, then cleans up."""
            finish()
            on_done(result)

        def failed(message):
            """Logs the failure (or cancellation), then cleans up."""
            finish()
            level = "WARNING" if message == "Cancelled." else "ERROR"
            self.append_status_log(level, f"{title} {message}")
            if level == "ERROR":
                QMessageBox.critical(self, "Importance Failed", message)

        worker.done.connect(succeeded)
        worker.failed.connect(failed)
        self._worker = worker
        worker.start()

    def run_importance_ranking(self):
        """Ranks feature / channel importance on the chosen dataset with the step-1 CV strategy."""
        path = self.combo_importance_file.currentData()
        if not path:
            QMessageBox.warning(self, "Dataset Needed", "Add a preprocessed dataset in step 1 first.")
            return
        try:
            data, labels, groups = self.load_dataset_from_path(path)
        except Exception as e:
            QMessageBox.critical(self, "Load Failed", str(e))
            return
        method = self.combo_importance_method.currentData()
        model = self.combo_importance_model.currentData()
        level = self.combo_importance_level.currentData()
        repeats = self.spin_importance_repeats.value()
        cv_name = self.combo_cv.currentText()
        self.append_status_log("SYSTEM", f"Ranking {level} importance on '{os.path.basename(path)}' "
                                         f"({data.shape[1]} features, {len(data)} samples) with {method} importance "
                                         f"({model.upper()}, {cv_name})...")

        def task(progress):
            """The ranking itself (runs on the worker thread)."""
            return fi.rank_features(data, labels, groups, build_cv(cv_name), method, model, level, repeats, progress)

        def done(result):
            """Stores and shows the new ranking."""
            self.importance, self.importance_file = result, path
            self._on_selection_mode_changed()
            mean_f1 = 100 * np.mean(result.fold_scores)
            self.lbl_importance_info.setText(
                f"{len(result.names)} {result.level}s ranked by {result.method} importance ({result.decoder_key.upper()}) "
                f"over {len(result.fold_scores)} folds - ranking model F1 {mean_f1:.1f}% "
                f"(± {100 * np.std(result.fold_scores):.1f}).")
            self.append_status_log("SUCCESS", f"Importance ranking done: top {result.level}s "
                                              f"{', '.join(result.ranked().name[:5])}. Ranking model F1 {mean_f1:.1f}%.")

        self._start_task(task, "Importance ranking:", done)

    def _update_selection(self, *_):
        """Applies the selection rule: fills the ranking table, the 'Selected' column and the summary."""
        if self.importance is None:
            self.selection = []
            self.lbl_selection_summary.setText("")
            self._update_training_selection_state()
            return
        mode = self.combo_selection_mode.currentData()
        self.selection = self.importance.select(mode, self.spin_selection_value.value())
        table = self.importance.ranked(top_k=max(len(self.selection), 1))
        selected = set(self.selection)

        widget = self.table_importance
        widget.setSortingEnabled(False)
        widget.setHorizontalHeaderItem(1, QTableWidgetItem("Channel" if self.importance.level == 'channel' else "Feature"))
        widget.setHorizontalHeaderItem(5, QTableWidgetItem(f"In top-{max(len(self.selection), 1)} (% folds)"))
        widget.setRowCount(len(table))
        for row, rec in enumerate(table.itertuples(index=False)):
            cells = [rec.rank, rec.name, round(rec.importance_pct, 4), round(rec.std_pct, 4),
                     round(rec.cumulative_pct, 2), round(rec.in_top_k_pct, 1), rec.n_features,
                     "\u2713" if rec.name in selected else ""]
            for col, value in enumerate(cells):
                item = QTableWidgetItem()
                item.setData(Qt.DisplayRole, value)
                if col == 1 or col == 7:
                    item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                if rec.name in selected:
                    font = item.font(); font.setBold(True); item.setFont(font)
                widget.setItem(row, col, item)
        widget.setSortingEnabled(True)

        covered = table.loc[table.name.isin(selected), 'importance_pct'].sum()
        n_features = len(self.importance.features_of(self.selection))
        self.lbl_selection_summary.setText(
            f"Selected {len(self.selection)} of {len(table)} {self.importance.level}s "
            f"({n_features} features), covering {covered:.1f}% of the total importance."
            + ("" if self.selection else "  Nothing is selected - loosen the rule."))
        self._update_training_selection_state()

    def run_nested_evaluation(self):
        """Compares each checked decoder with all channels vs the selection, selecting inside every training fold."""
        if self.importance is None or not self.selection:
            QMessageBox.warning(self, "Selection Needed", "Run a ranking and select at least one channel first.")
            return
        keys = [self.decoder_checklist.item(i).data(Qt.UserRole) for i in range(self.decoder_checklist.count())
                if self.decoder_checklist.item(i).checkState() == Qt.Checked]
        if not keys:
            QMessageBox.warning(self, "Decoders Needed", "Check at least one decoder in step 1.")
            return
        try:
            data, labels, groups = self.load_dataset_from_path(self.importance_file)
        except Exception as e:
            QMessageBox.critical(self, "Load Failed", str(e))
            return
        res = self.importance
        mode, value = self.combo_selection_mode.currentData(), self.spin_selection_value.value()
        repeats, cv_name = self.spin_importance_repeats.value(), self.combo_cv.currentText()
        self.append_status_log("SYSTEM", f"Nested evaluation of the selection rule "
                                         f"'{self.combo_selection_mode.currentText()} {value:g}' on {len(keys)} decoder(s)...")

        def task(progress):
            """The nested evaluation itself (runs on the worker thread)."""
            return fi.nested_selection_evaluation(data, labels, groups, build_cv(cv_name), keys, res.method,
                                                  res.decoder_key, res.level, mode, value, repeats, progress)

        def done(result):
            """Shows the per-decoder comparison and how stable the selection was across folds."""
            summary, selections = result
            self.table_nested.setVisible(True)
            self.table_nested.setRowCount(len(summary))
            for row, rec in enumerate(summary.itertuples(index=False)):
                cells = [rec.decoder.upper(), rec.f1_all, rec.f1_selected, rec.auc_all, rec.auc_selected, rec.n_selected]
                for col, v in enumerate(cells):
                    item = QTableWidgetItem(v if isinstance(v, str) else ("-" if np.isnan(v) else f"{v:.1f}"))
                    item.setTextAlignment(Qt.AlignCenter)
                    self.table_nested.setItem(row, col, item)
            counts = pd.Series([n for s in selections for n in s]).value_counts()
            always = int((counts == len(selections)).sum())
            self.append_status_log("SUCCESS", f"Nested evaluation done over {len(selections)} folds. "
                                              f"{always} {res.level}(s) were selected in every fold.")
            for rec in summary.itertuples(index=False):
                self.append_status_log("INFO", f"{rec.decoder.upper()}: F1 {rec.f1_all:.1f}% (all) -> "
                                               f"{rec.f1_selected:.1f}% (selected).")

        self._start_task(task, "Nested evaluation:", done)

    def save_importance_ranking(self):
        """Writes the ranking table (with the current selection marked) to CSV."""
        if self.importance is None:
            return
        suggested = f"importance_ranking_{datetime.now().strftime('%Y-%m-%d_%H%M%S')}.csv"
        path, _ = QFileDialog.getSaveFileName(self, "Save Importance Ranking", suggested, "CSV Files (*.csv)")
        if not path:
            return
        table = self.importance.ranked(top_k=max(len(self.selection), 1))
        table['selected'] = table.name.isin(set(self.selection))
        table.insert(1, 'level', self.importance.level)
        table['method'] = self.importance.method
        table['ranking_model'] = self.importance.decoder_key
        table['dataset'] = os.path.basename(self.importance_file)
        try:
            write_csv(table, path)
        except Exception as e:
            QMessageBox.critical(self, "Save Failed", str(e))
            return
        self.append_status_log("SUCCESS", f"Importance ranking saved to: {path}")

    def save_selection_list(self, selected=True):
        """Saves the selected (or the excluded) channels as a channel list file (core.channel_lists)."""
        if self.importance is None:
            return
        chosen = set(self.selection)
        names = [n for n in self.importance.names if (n in chosen) == selected]
        kind = "selected" if selected else "excluded"
        if not names:
            QMessageBox.information(self, "Nothing to Save", f"No {self.importance.level} is {kind}.")
            return
        suggested = f"{kind}_{self.importance.level}s_{datetime.now().strftime('%Y-%m-%d')}.json"
        path, _ = QFileDialog.getSaveFileName(self, f"Save {kind.capitalize()} List", suggested, "JSON Files (*.json)")
        if not path:
            return
        notes = (f"{kind.capitalize()} {self.importance.level}s from a {self.importance.method} importance ranking "
                 f"({self.importance.decoder_key}) of {os.path.basename(self.importance_file)}, rule "
                 f"'{self.combo_selection_mode.currentText()} {self.spin_selection_value.value():g}'.")
        try:
            saved = save_channel_list(path, names, notes=notes)
        except Exception as e:
            QMessageBox.critical(self, "Save Failed", str(e))
            return
        self.append_status_log("SUCCESS", f"Saved {len(saved)} {kind} {self.importance.level}(s) to: {path}")

    def _update_training_selection_state(self):
        """Enables step 4's 'train on selection' option when a non-empty selection exists."""
        if not hasattr(self, 'chk_use_selection'):  # step 4 is built after step 3
            return
        has = bool(self.selection)
        self.chk_use_selection.setEnabled(has)
        if has:
            n = len(self.importance.features_of(self.selection))
            self.chk_use_selection.setText(f"Train on the {len(self.selection)} {self.importance.level}(s) selected "
                                           f"in step 3 only ({n} features, from {os.path.basename(self.importance_file)})")
        else:
            self.chk_use_selection.setChecked(False)
            self.chk_use_selection.setText("Train on the channels selected in step 3 only")
        self._update_model_name_suffix()

    def _update_model_name_suffix(self, *_):
        """Adds or removes a '_sel<N>' suffix on the model name to match the training option."""
        name = self.txt_model_filename.text()
        base = name.rsplit('_sel', 1)[0] if '_sel' in name else name
        if self.chk_use_selection.isChecked() and self.selection and base:
            self.txt_model_filename.setText(f"{base}_sel{len(self.selection)}")
        else:
            self.txt_model_filename.setText(base)

    def append_status_log(self, status_level, message, flush=True):
        """Appends a timestamped, colour-coded line to the log console.

        Args:
            status_level: One of SYSTEM, SUCCESS, WARNING, ERROR, INFO (sets the colour).
            message: Text to log (plain text; HTML is escaped).
            flush: repaint immediately (needed during GUI-thread work such as
                training; off for lines coming from a worker thread's signals).
        """
        timestamp = datetime.now().strftime('%H:%M:%S')
        color_map = {"SYSTEM": "#0099ff", "SUCCESS": "#00ff66", "WARNING": "#ffaa00", "ERROR": "#ff3333", "INFO": "#ffffff"}
        color = color_map.get(status_level, "#ffffff")
        html_msg = f"<span style='color: #666666;'>[{timestamp}]</span> <span style='color: {color}; font-weight: bold;'>[{status_level}]</span> <span style='color: #dcdcdc; white-space: pre-wrap;'>{html.escape(str(message))}</span>"
        self.txt_console_logs.append(html_msg)
        if flush:
            QApplication.processEvents()

    def _set_all_decoder_checks(self, state):
        """Sets every item in the decoder checklist to the given Qt check state."""
        for i in range(self.decoder_checklist.count()):
            self.decoder_checklist.item(i).setCheckState(state)

    def browse_and_append_data_files(self):
        """Opens a multi-file picker (starting in ../2_data) and appends new CSV paths to the dataset list."""
        base_data_path = os.path.join(os.path.abspath(os.path.join(os.getcwd(), os.pardir)), "2_data")
        file_paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Preprocessed Dataset Files for Comparison", 
            base_data_path, "CSV Data Matrices (*.csv)"
        )
        if file_paths:
            for path in file_paths:
                existing_items = [self.data_files_list.item(i).text() for i in range(self.data_files_list.count())]
                if path not in existing_items:
                    self.data_files_list.addItem(path)
                    self.append_status_log("INFO", f"Registered dataset target array: {os.path.basename(path)}")

    def load_dataset_from_path(self, file_path, log_callback=None):
        """Loads a preprocessed CSV and splits it into features, labels and CV groups.

        log_callback(message) receives load warnings (default: the console;
        worker threads pass their own, since widgets are GUI-thread only).

        Returns:
            (data, labels, groups): features with config.NON_SIGNAL_COLUMNS dropped,
            the 'target' column, and the 'run' values used as CV groups.

        Raises:
            FileNotFoundError: if the file does not exist.
            KeyError: if the 'target' or 'run' column is missing.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Selected file targets missing on system: {file_path}")
            
        if log_callback is None:
            log_callback = lambda m: self.append_status_log("WARNING", m)
        loaded_data = read_csv(file_path, log_callback=log_callback)
        
        if "target" not in loaded_data.columns or "run" not in loaded_data.columns:
            raise KeyError("Invalid internal file structure. Data must contain explicit columns labeled 'target' and 'run'.")

        excluded_cols = config.NON_SIGNAL_COLUMNS

        groups = loaded_data["run"].values
        labels = loaded_data["target"]
        
        # Only drop columns that exist, so both epoch-level and block-averaged files work.
        data = loaded_data.drop([col for col in excluded_cols if col in loaded_data.columns], axis=1)
        return data, labels, groups

    def execute_comparative_evaluations(self):
        """Starts cross-validating each checked decoder on each listed dataset file, on a background thread.

        Uses core.decoders.cross_validate_decoder (build_cv: leave-one-run-out,
        or 10 seeded stratified shuffle splits; score_fold per fold), storing
        mean macro F1 (± std across folds) and ROC AUC (in %) per file/decoder.
        Progress (file, decoder, fold and phase) shows in an inline panel and
        the console; results fill the table as each decoder finishes. Files
        that fail to load and decoders that raise are logged and skipped.
        """
        file_count = self.data_files_list.count()
        if file_count == 0:
            QMessageBox.warning(self, "Datasets Needed", "Please load at least one data file using the file browser before running evaluations.")
            return

        classifiers = [
            self.decoder_checklist.item(i).data(Qt.UserRole)
            for i in range(self.decoder_checklist.count())
            if self.decoder_checklist.item(i).checkState() == Qt.Checked
        ]
        if not classifiers:
            QMessageBox.warning(self, "Decoders Needed", "Select at least one decoder from the checklist before running evaluations.")
            return

        parallel = self._confirm_parallel_folds()
        if parallel is None:
            return

        cv_method = self.combo_cv.currentText()
        self.evaluation_results.clear()
        self.table_results.setRowCount(0)
        self.btn_save_csv.setEnabled(False)
        self.btn_run_eval.setEnabled(False)
        self.btn_abort_eval.setEnabled(True)
        self.append_status_log("SYSTEM", f"Starting cross-validation ({cv_method}) across {file_count} dataset(s) and "
                                         f"{len(classifiers)} decoder(s) on a background thread - the rest of the app stays usable.")

        paths = [self.data_files_list.item(i).text() for i in range(file_count)]
        worker = _EvaluationWorker(paths, classifiers, cv_method, self.load_dataset_from_path, parallel=parallel)
        worker.phase.connect(self._on_eval_phase)
        worker.log.connect(self._on_eval_log)
        worker.result.connect(self._on_eval_result)
        worker.finished_all.connect(self._on_eval_finished)
        self._eval_worker = worker
        self._eval_started, self._eval_fraction = time.monotonic(), 0.0
        self.bar_eval.setValue(0)
        self.lbl_eval_phase.setText("Starting...")
        self.lbl_eval_timing.setText("")
        self.eval_progress_panel.setVisible(True)
        self._eval_timer.start()
        worker.start()

    def _confirm_parallel_folds(self):
        """
        Returns True (parallel folds), False (sequential) or None (cancelled),
        following the 'Fold Execution' setting; 'Ask' asks the user, with an
        option to remember the answer in that setting.
        """
        mode = self.combo_fold_execution.currentData()
        if mode != "ask":
            return mode == "parallel"
        cores = os.cpu_count() or 1
        if cores <= 1:
            return False
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle("Run Folds in Parallel?")
        box.setText(f"Run the cross-validation folds in parallel on up to {cores} CPU cores?")
        box.setInformativeText(
            "Each decoder's folds then run at the same time in separate processes: several times faster "
            "on large files, with the same results (up to tiny floating-point differences). The computer will be busy (avoid running a live "
            "neurofeedback session meanwhile) and memory use grows with the number of cores.\n\n"
            "Parallel: use the cores.  Sequential: one fold at a time.")
        btn_parallel = box.addButton("Parallel", QMessageBox.AcceptRole)
        btn_sequential = box.addButton("Sequential", QMessageBox.RejectRole)
        box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(btn_parallel)
        remember = QCheckBox("Remember my choice (change it under 'Fold Execution' in step 1)")
        box.setCheckBox(remember)
        box.exec_()
        clicked = box.clickedButton()
        if clicked not in (btn_parallel, btn_sequential):
            return None
        parallel = clicked is btn_parallel
        if remember.isChecked():
            self.combo_fold_execution.setCurrentIndex(
                self.combo_fold_execution.findData("parallel" if parallel else "sequential"))
        return parallel

    def abort_comparative_evaluations(self):
        """Asks the running evaluation to stop after its current fold."""
        if self._eval_worker is not None and self._eval_worker.isRunning():
            self._eval_worker.cancel()
            self.btn_abort_eval.setEnabled(False)
            self.lbl_eval_phase.setText(self.lbl_eval_phase.text() + "\nAborting after the current fold...")
            self.append_status_log("WARNING", "Abort requested - stopping after the current fold.")

    def _on_eval_phase(self, fraction, text):
        """Shows the evaluation's current phase and overall progress."""
        self._eval_fraction = fraction
        self.bar_eval.setValue(int(round(fraction * 1000)))
        if self.btn_abort_eval.isEnabled():  # keep the 'aborting' note once requested
            self.lbl_eval_phase.setText(text)
        self._update_eval_timing()

    def _update_eval_timing(self):
        """Shows elapsed time and a linear estimate of the time remaining."""
        elapsed = time.monotonic() - self._eval_started
        text = f"Elapsed {_format_duration(elapsed)}"
        if self._eval_fraction > 0.02:
            text += f" · about {_format_duration(elapsed * (1 - self._eval_fraction) / self._eval_fraction)} remaining"
        self.lbl_eval_timing.setText(text)

    def _on_eval_log(self, level, message):
        """Writes worker messages to the console (fold lines only when enabled)."""
        if level == "FOLD":
            if self.chk_log_folds.isChecked():
                self.append_status_log("INFO", "    " + message, flush=False)
            return
        self.append_status_log(level, message, flush=False)

    def _on_eval_result(self, record):
        """Adds one finished (file, decoder) result to the table, kept sorted by F1."""
        self.evaluation_results.append(record)
        self.populate_and_sort_results_matrix(final=False)

    def _on_eval_finished(self, cancelled):
        """Hides the progress panel, logs the outcome and finalizes the table."""
        self._eval_timer.stop()
        elapsed = _format_duration(time.monotonic() - self._eval_started)
        self.eval_progress_panel.setVisible(False)
        self.btn_run_eval.setEnabled(True)
        if cancelled:
            self.append_status_log("WARNING", f"Evaluation aborted after {elapsed}; "
                                              f"{len(self.evaluation_results)} result(s) kept.")
        else:
            self.append_status_log("SYSTEM", f"Evaluation finished in {elapsed}.")
        self.populate_and_sort_results_matrix(final=True)

    def _stop_workers(self):
        """On application exit: asks running workers to stop and waits briefly for them."""
        for worker in (self._eval_worker, self._worker):
            if worker is not None and worker.isRunning():
                worker.cancel()
                worker.wait(10000)

    def populate_and_sort_results_matrix(self, final=True):
        """Sorts results by F1 (descending) and fills the results table.

        With final=True (the run is over) also logs the best configuration,
        selects the top row and enables the CSV export.
        """
        self.evaluation_results.sort(key=lambda x: x['f1'], reverse=True)
        selected = self.table_results.selectedRanges()
        selected_key = None
        if selected and not final:
            row = selected[0].topRow()
            selected_key = (self.table_results.item(row, 4).text(), self.table_results.item(row, 1).text().lower())
        self.table_results.blockSignals(True)
        
        self.table_results.setRowCount(len(self.evaluation_results))
        for idx, record in enumerate(self.evaluation_results):
            self.table_results.setRowHeight(idx, 40)
            
            item_file = QTableWidgetItem(record['file_name'])
            item_decoder = QTableWidgetItem(record['decoder'].upper())
            f1_text = f"{record['f1']:.2f}%"
            if 'f1_std' in record:
                f1_text += f" ± {record['f1_std']:.1f}"
            item_f1 = QTableWidgetItem(f1_text)
            item_auc = QTableWidgetItem("-" if np.isnan(record['auc']) else f"{record['auc']:.2f}%")
            item_f1.setToolTip(f"{record.get('n_folds', '?')} folds, {record.get('seconds', float('nan')):.1f} s")
            item_path = QTableWidgetItem(record['file_path'])

            item_file.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            item_path.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            for item in [item_decoder, item_f1, item_auc]:
                item.setTextAlignment(Qt.AlignCenter)

            # Read-only cells
            for item in [item_file, item_decoder, item_f1, item_auc, item_path]:
                item.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled)

            self.table_results.setItem(idx, 0, item_file)
            self.table_results.setItem(idx, 1, item_decoder)
            self.table_results.setItem(idx, 2, item_f1)
            self.table_results.setItem(idx, 3, item_auc)
            self.table_results.setItem(idx, 4, item_path)
        self.table_results.blockSignals(False)

        if not final:
            if selected_key is not None:  # keep the user's row selected while results stream in
                for idx, record in enumerate(self.evaluation_results):
                    if (record['file_path'], record['decoder']) == selected_key:
                        self.table_results.selectRow(idx)
            return

        if self.evaluation_results:
            best_record = self.evaluation_results[0]
            self.append_status_log("SUCCESS", f"Evaluation cycles completed. Top configuration identified: {best_record['decoder'].upper()} on '{best_record['file_name']}' ({best_record['f1']:.2f}% F1).")
            self.table_results.selectRow(0) 
        else:
            self.append_status_log("WARNING", "No model metrics generated. Ensure your loaded CSVs possess valid structural configurations.")

        self.btn_save_csv.setEnabled(bool(self.evaluation_results))

    def save_evaluation_table_csv(self):
        """Exports the current ranked evaluation results to a CSV file."""
        if not self.evaluation_results:
            QMessageBox.warning(self, "No Results", "Run an evaluation first - there's nothing to save yet.")
            return

        suggested_name = f"decoder_evaluation_{datetime.now().strftime('%Y-%m-%d_%H%M%S')}.csv"
        file_path, _ = QFileDialog.getSaveFileName(self, "Save Evaluation Results", suggested_name, "CSV Files (*.csv)")
        if not file_path:
            return

        try:
            export_df = pd.DataFrame(self.evaluation_results).rename(columns={
                'file_name': 'Target File Name',
                'decoder': 'Decoder Architecture',
                'f1': 'F1-Score (Macro, %)',
                'f1_std': 'F1 Std Across Folds (%)',
                'auc': 'ROC AUC (%)',
                'n_folds': 'Folds',
                'seconds': 'Evaluation Time (s)',
                'file_path': 'Full Absolute Path',
            })[['Target File Name', 'Decoder Architecture', 'F1-Score (Macro, %)', 'F1 Std Across Folds (%)',
                'ROC AUC (%)', 'Folds', 'Evaluation Time (s)', 'Full Absolute Path']]
            write_csv(export_df, file_path)
            self.append_status_log("SUCCESS", f"Evaluation table exported to: {file_path}")
            QMessageBox.information(self, "Export Complete", f"Evaluation results saved to:\n{file_path}")
        except Exception as e:
            self.append_status_log("ERROR", f"Failed to export evaluation table: {str(e)}")
            QMessageBox.critical(self, "Export Failed", str(e))

    def on_table_row_selected(self):
        """Uses the selected ranking row to pre-fill the training decoder and default model name."""
        selected_ranges = self.table_results.selectedRanges()
        if not selected_ranges:
            self.btn_train_save.setEnabled(False)
            return

        target_row = selected_ranges[0].topRow()
        file_name = self.table_results.item(target_row, 0).text()
        decoder = self.table_results.item(target_row, 1).text().lower()

        self.lbl_selected_model_info.setText(f"File: {file_name}")
        set_role(self.lbl_selected_model_info, "ok")

        # Default to the ranked decoder; the user can still pick another one.
        combo_idx = self.combo_train_decoder.findText(decoder.upper())
        if combo_idx >= 0:
            self.combo_train_decoder.setCurrentIndex(combo_idx)

        clean_file_root = os.path.splitext(file_name)[0].replace(" ", "_")
        self.txt_model_filename.setText(f"model_{decoder}_{clean_file_root}")
        self._update_model_name_suffix()
        self.btn_train_save.setEnabled(True)

        path_index = self.combo_importance_file.findData(self.table_results.item(target_row, 4).text())
        if path_index >= 0 and self.importance is None:
            self.combo_importance_file.setCurrentIndex(path_index)

    def execute_final_training_and_export(self):
        """Fits the chosen decoder on the selected row's full dataset and saves it.

        With 'Train on the channels selected in step 3' checked, the pipeline
        starts with a ColumnSelector of the selected features, so the saved model
        keeps its selection. The fitted pipeline is written with joblib to
        ./decoders/<model name>.pkl (relative to the current working directory).
        """
        selected_ranges = self.table_results.selectedRanges()
        if not selected_ranges: return

        target_row = selected_ranges[0].topRow()
        file_path = self.table_results.item(target_row, 4).text()
        decoder = self.combo_train_decoder.currentText().lower()
        
        raw_name = self.txt_model_filename.text().strip().replace(" ", "_")
        if not raw_name:
            QMessageBox.warning(self, "Invalid Identifier", "Please state a valid label string to name the compiled model file.")
            return

        # Models go to ./decoders under the current working directory.
        decoders_dir = os.path.join(os.path.abspath(os.getcwd()), "decoders")
        os.makedirs(decoders_dir, exist_ok=True)
        export_target_path = os.path.join(decoders_dir, f"{raw_name}.pkl")

        self.btn_train_save.setEnabled(False)
        self.append_status_log("SYSTEM", f"Starting full-set production training for model '{decoder.upper()}' using file: {os.path.basename(file_path)}...")

        feature_columns = None
        if self.chk_use_selection.isChecked() and self.selection:
            feature_columns = self.importance.features_of(self.selection)
            if os.path.abspath(file_path) != os.path.abspath(self.importance_file) and QMessageBox.question(
                    self, "Different Dataset",
                    f"The selection was ranked on '{os.path.basename(self.importance_file)}' but you are training "
                    f"on '{os.path.basename(file_path)}'. Train anyway?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                self.btn_train_save.setEnabled(True)
                return

        try:
            data, labels, _ = self.load_dataset_from_path(file_path)

            production_pipeline = decoder_selection(preprocessing=True, selected_method=decoder,
                                                    feature_columns=feature_columns)
            # Fit forest decoders on every core, then reset n_jobs so live single-trial
            # predictions in the neurofeedback loop do not start a thread pool each time.
            multi_core = set_fit_n_jobs(production_pipeline, -1)
            t0 = time.perf_counter()
            production_pipeline.fit(data, labels)
            if multi_core:
                set_fit_n_jobs(production_pipeline, None)
            self.append_status_log("INFO", f"Fitted {decoder.upper()} on {len(data)} samples × {data.shape[1]} features "
                                           f"in {time.perf_counter() - t0:.1f} s"
                                           + (f" using all {os.cpu_count()} cores." if multi_core else "."))
            if feature_columns is not None:
                self.append_status_log("INFO", f"Trained on {len(self.selection)} selected "
                                               f"{self.importance.level}(s) ({len(feature_columns)} features).")

            joblib.dump(production_pipeline, export_target_path)
            
            self.append_status_log("SUCCESS", f"Production model deployed seamlessly to system location: {export_target_path}")
            QMessageBox.information(self, "Export Complete", f"Trained production decoder saved successfully to:\n{export_target_path}")
        except Exception as e:
            self.append_status_log("ERROR", f"Production compilation process encountered a fatal error: {str(e)}")
            QMessageBox.critical(self, "Compilation Error", str(e))
        finally:
            self.btn_train_save.setEnabled(True)