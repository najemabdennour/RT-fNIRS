# `ui/` Reference

## `main_window.py` — `LSLVisualizerApp`

The top bar holds the theme selector, a **Font size** box (7–24 pt) that
rescales the whole interface live and saves the size to `config.py`
(`UI_FONT_SIZE`, used at the next start), and the fullscreen toggle.

The top-level `QMainWindow`. Owns the single shared
`core.data_manager.DataSession` (`self.global_session_cache`), the theme
switcher (backed by `ui.themes.THEMES`), a fullscreen toggle, and registers
the tabs in workflow order: **Online Stream Recording**
(`OnlineStreamingTab`), **Offline Preprocessing** (`OfflineAnalysisTab`),
**Decoder Evaluation & Training** (`DecoderTrainingTab`), **Participant
Stimulus Presentation** (`ExperimentDesignTab`), **Real-Time Neurofeedback**
(`NeurofeedbackTab`), **Settings** (`SettingsTab`) and **User Guide**
(`DocsTab`). See [`user_guide.md`](user_guide.md) for how they are used
together.

## `exception_handler.py`

Global handler for uncaught exceptions, installed by `main.py`
(`install_exception_hook()`, right after the `QApplication` is created).
Uncaught exceptions **never close the app**. Instead, each one is:

1. printed to the terminal (stderr) as a timestamped block with its origin —
   `GUI thread`, `QThread <WorkerClass>`, or `thread '<name>'` — and the full
   traceback;
2. shown in an **Unhandled Exception** dialog: exception type and origin,
   the message, and the full traceback under *Show Details...*.

It covers Qt slots on the GUI thread and `QThread.run()` (via
`sys.excepthook`) and plain Python threads (via `threading.excepthook`).
Dialogs are always opened from the GUI thread's event loop via a queued
signal, never from inside the hook itself. Only one dialog is open at a
time: exceptions raised while it is open (e.g. a timer slot failing
repeatedly) are printed to the terminal and summarized as
"N further exception(s)" when it closes. Ctrl+C (`KeyboardInterrupt`) keeps
Python's default behavior. `report_exception(exc_type, exc_value, exc_tb)`
can also be called directly to report a caught exception the same way.

The handler is a safety net, not error handling: expected failures (bad
input, missing files) should still be caught where they happen and shown
with a specific message, as the tabs already do.

## `themes.py`

Fourteen themes in `THEMES`: **Dark Studio**, **Classic Light**,
**Cyberpunk Neon**, **Matrix Hacker**, and the dark variants of ten
community color schemes — **Ayu Dark**, **Catppuccin Mocha**, **Dracula**,
**Eldritch**, **Gruvbox Dark**, **Kanagawa**, **Noctalia**, **Nord**,
**Rosé Pine**, **Tokyo Night**. `DEFAULT_THEME` (**Gruvbox Dark**) is
applied at start-up. Combo boxes use a plain drop-down list
(`combobox-popup: 0`) so the item under the mouse never changes when the
list opens. The community themes are short palette
specs (`_PALETTE_THEMES`: surface, panel, outline, text, muted, accent and
its text, ok / warn / error) expanded to the full token set by
`palette_theme()`; success / danger buttons get dark or light text,
whichever contrasts better (optional `success_text` / `danger_text`
tokens, white by default). To add a scheme, add one entry to
`_PALETTE_THEMES`. Each is a set of color tokens
(`colors`: window, panel, input, text, muted, border, accent, success,
danger, console, …) plus `bg`/`fg` for the matplotlib views.
`apply_theme(name)` (called by `main_window.apply_theme_config`) installs,
on the whole `QApplication`, Qt's Fusion style, a `QPalette` and one
stylesheet, both generated from the tokens (`build_palette`, `build_qss`).
So every widget, dialog, drop-down list and tooltip follows the theme,
never the desktop's own colors. `apply_theme(name, font_pt)` also sets the
base font size: every font size in the stylesheet is relative to it
(descriptions 2 pt smaller, titles 1 pt larger, the `display` readout ×2.6).

Widgets don't hard-code colors; they declare a role with
`set_role(widget, role)`: buttons `primary` (default), `secondary`,
`success`, `danger`; labels `muted`, `title`, `display`, `status`, `ok` / `warn` /
`error`; text boxes `console` (log terminals, dark in every theme). The
collapsible-section header is styled by its object name `SectionHeader`.

## `components.py`

Shared widgets used by more than one tab:

- **`CollapsibleSection(title)`** — an accordion widget, collapsed by
  default (`set_expanded(bool)` to force a state). Used to keep
  infrequently-touched panels (e.g. the real-time pipeline, advanced marker
  config) out of the way until needed.
- **`StepDescriptionWidget(title, subtitle)`** — compact title+subtitle
  label pair for a pipeline step row.
- **`PipelineStepTable(steps, show_checkpoint=True, row_height=56)`** — a
  reorderable table of pipeline steps, each with an Execute toggle and an
  optional Checkpoint (save) toggle, plus Move Up/Down buttons. Shared by
  the Offline tab and the Neurofeedback tab, so both drive the exact same
  step-table UI and `compiled_steps()` → `{'id', 'run'[, 'save']}` contract
  into `SignalPreprocessor.run_steps`. Rows are
  `(step_id, title, subtitle, default_run[, default_save])` tuples — see
  [`developer_guide.md`](developer_guide.md#44-the-ui-offline-tab-uioffline_tabpy).

---

## `online_tab.py` — `OnlineStreamingTab` (Online Stream Recording)

Live acquisition dashboard. Lets you pick a target signal type
(NIRS/EEG/MEG), optionally enable a marker stream, and resolve both via
`core.lsl_client.AdvancedStreamResolver`. A "Use Synthetic Data" mode spins
up `core.simulators.SyntheticNIRSThread`/`SyntheticMarkerThread` instead of
requiring real hardware. Once connected, it plots up to 15 selected channels
with vertical marker lines and exports the accumulated session to CSV on
demand.

The right-hand panel has three sub-tabs: **Live Plots**, **2D Layout** and **3D Layout**.

**2D Layout** (`ui/montage_view.py`, `MontageView`) draws the montage
described by the stream's own metadata (`core.montage`): every tile shaded
in its own color and named, sources (red circles) and detectors (blue
squares), and a line for each source-detector pair up to a chosen **max
channel length** (default 30 mm). The channels selected for the live plots
are highlighted in their plot colors, with ringed optodes.

- **System line:** device, hub serial, cap id, acquisition software and
  rate from the stream (e.g. `LUMO · hub HA00053 · cap GA00396 · lumox
  2.2.3 · 6.67 Hz`).
- **Head outline:** from the stream's head landmarks (Nasion, Inion, ears,
  Cz) when present; otherwise an estimated outline (dashed, labelled
  *approximate*) around the optodes.
- **Empty helmet slots:** with a helmet template (below), slots with no
  tile in this session are drawn as dashed outlines labelled `#<slot>`.
- The view **frames all tiles and slots** (the whole head once they cover
  most of it); *Full head* always shows the whole head.
- **Hover** over an optode, a channel line or an empty slot for details
  (name, role, tile and serial, helmet slot, distance, channel names per
  wavelength, tiles previously seen in a slot).
- Marker and label sizes follow the optode spacing and the canvas size
  (re-computed after a resize), so dense montages stay readable. The
  toolbar above the canvas zooms, pans and saves a picture.
- *Tile names* / *Optode names* toggle the labels; optode names are the
  short ids (`A`, `1`...) since the tile name gives the rest.
- **Load Layout File...** applies a saved layout table to the current
  stream's channels (matched by name) - for streams whose metadata has no
  optode positions. **Save Layout Table (CSV)...** writes one row per channel
  (see `core.montage.montage_table`).
- In **Dev Mode**, the simulator streams the montage in
  `config.SIMULATOR_LAYOUT_FILE`, so the layout appears without hardware.
  If that table has system columns, the simulated stream reuses the
  recorded system name, so the same helmet template applies.

**Helmet templates** (`core.helmet_templates`) supply the empty slots,
which a stream's metadata never lists. They are built only from LSL stream
metadata and stored per helmet in `config.HELMET_TEMPLATE_DIR`, named after
the stream's cap id:

- **Save as Helmet Template...** (option A): with every slot of the helmet
  populated, records the complete helmet once. Replaces the existing
  template, after a confirmation that says how many of its slots would be
  removed.
- **Learn slots from each stream** (option B, on by default): every stream
  connected (or layout file loaded) adds its tiles' positions to the
  template, so it fills up as different slots are used across sessions.
- **Helmet template** selector: *Auto* uses the template of the stream's
  cap id; any saved template can be chosen instead, or *None*.

Tiles are matched to slots by optode position (median distance ≤ 5 mm),
not by tile name, because LUMO's `N` numbering follows how the tiles are
connected and can change between sessions. Tiles that match no slot are
reported in the summary line.

The layout is drawn once per stream / option change - never per sample -
and only while its tab is visible.

**3D Layout** (`ui/montage_view_3d.py`, `MontageView3D`) shows the same
montage as the 2D Layout (it follows it via `MontageView.add_listener`:
same stream, helmet template, empty slots and live-plot highlights) at the
optodes' true 3D positions: tiles as shaded patches, empty helmet slots as
dashed outlines, sources, detectors, channel lines up to its own *max
channel length*, the head landmarks, a translucent *head surface* and a
*face* (nose, eyes, mouth, ears, with *Front* / *Left* / *Right* labels)
so the tiles' orientation is obvious. Head and face are placed from the
stream's landmarks (sphere through Nasion/Inion/ears, ears at Al/Ar, nose
below the Nasion); without landmarks a sphere is fitted to the optodes and
LUMO's axes are assumed (+x right ear, +y nose, +z up), which the plot
states. Drag to rotate, scroll to zoom, use the *Top / Front / Back / Left /
Right* buttons for standard views, hover an optode or empty slot for
details. Above the plot it shows the same system line
(device · hub · cap · software · rate) and helmet line (tile/optode/channel
counts, layout file, helmet template and slots used) as the 2D Layout. It
also has the same **Helmet template** selector, **Learn slots from each
stream**, **Save as Helmet Template...**, **Load Layout File...** and
**Save Layout Table (CSV)...** controls; they act on the 2D Layout's shared
state, so changing the template or loading a layout in either tab updates
both. Matplotlib's 3D draws everything see-through, so after each
rotation the tiles, slots, channels and face parts on the far side of the
head are faded to 12% and only the side facing you is solid. The rotation
is kept when the view is redrawn, and it is drawn only on changes while
visible.

**Recording and display are decoupled** so a busy GUI never slows the
recording and recording never stalls the GUI:

- **Recording** runs on a `core.lsl_client.StreamAcquisitionWorker` thread,
  which pulls LSL chunks into `parent_win.global_session_cache` (the single
  shared, thread-safe `DataSession`). It keeps recording even if the GUI
  thread is blocked (verified: no samples lost during a 3 s GUI freeze), and
  CSV export works while recording continues.
- **Display** runs on a ~10 Hz `QTimer` that reads a consistent
  `DataSession.snapshot()` of the last 100 samples. Axes, legends and
  layout are built once per channel selection / layout / theme change
  (`_rebuild_plot_axes`); each update only moves the data and marker lines
  and **blits** them over a cached background (`_update_plot_data`). A full
  re-render happens only when an axis range must change: the y-range is
  kept with hysteresis (25% margin, reset only when the data leaves it or
  uses under 25% of it), and the x-range is sized for the full display
  window from the start.

On a replayed LUMO session (3,096 channels, 15 plots) an update costs about
50 ms instead of about 490 ms for the previous full-figure rebuild.

**Start** begins a fresh recording: it clears the shared `DataSession`
(and the frame counter / last-marker label). If the buffer holds samples
recorded since the last export, a **Discard Unsaved Recording?** dialog
first offers *Export...* (save, then start — only if the export succeeds),
*Discard* (start without saving) or *Cancel* (keep everything, including a
running stream). A failed export is reported and the start is aborted. **Stop** returns in a few milliseconds: liblsl needs about
0.5 s to tear down each inlet, so the inlets are handed to
`core.lsl_client.release_inlets_async` and released on a background thread,
and the Dev Mode simulators stop immediately (their waits are
interruptible).

---

## `offline_tab.py` — `OfflineAnalysisTab` (Offline Preprocessing)

Three concerns in one tab:

1. **Session merge** — a thin UI over `core.offline_processor.OfflineSessionCombiner`: pick or auto-discover today's recordings/behavioral folders, combine per-run CSVs into one session file.
2. **Pipeline inputs / experiment profile** — the *Active Experiment* dropdown lists `config.EXPERIMENT_PROFILES` (default `config.DEFAULT_EXPERIMENT`). The selection is read from the dropdown and passed explicitly to the session merge and the pipeline (`params['active_experiment']`); it decides whether a behavioral log is mandatory and how `epoch_prep` aligns it. *Register Profile* adds a session-only profile from a name + comma-separated column list via `config.register_experiment_profile()` (label column = `condition` if listed).
3. **Pipeline** — a `PipelineStepTable` (default order: optical_density, channel_filter, sci, sqa, tddr, short_channel_regression, short_channel_rejection, mbll, filter, detrend, epoch_prep, scaling, averaging, block_avg — filtering and detrending run on the continuous signal, before epoch slicing) driving `core.offline_processor.OfflineDataPreprocessor.run_preprocessing_pipeline`, with per-step checkpoint export. The **Pipeline Variant Name** (section 2) is added to every checkpoint file name (`data_checkpoint_<step>_<variant>_<date>.csv`, see `core.offline_processor.checkpoint_path`); before a run, if checkpoints it would write already exist, it asks before overwriting them. Engine warnings (e.g. a skipped filter) appear in the log terminal at WARNING level.

Also hosts the **Manual Channel Filter List** panel: type/paste channel
names or load a saved list, and — after a run where SCI, SQA or
short-channel rejection actually dropped something — **Save Rejected
Channels...** exports them via `core.channel_lists.save_channel_list` for
reuse in the Neurofeedback tab.

And the **Short-Separation Channels** panel for the two short-channel
steps: the *Channel Layout Table* (default `config.CHANNEL_LAYOUT_FILE`)
that supplies each channel's source–detector distance and optode positions,
and the *Short Channel Max Distance* (default 8.4 mm, the adult optimum
from Brigadoi & Cooper 2015 — raise it to your montage's shortest pairs,
e.g. 11 mm for LUMO). Both steps run by default; with no table, or no
channel at or below the threshold, they log a warning and skip.

---

## `decoders_tab.py` — `DecoderTrainingTab` (Decoder Evaluation & Training)

Four steps. Every CSV needs `target` and `run` columns; every column in
`config.NON_SIGNAL_COLUMNS` is dropped from the feature set, and leaked
index columns are stripped on load.

1. **Dataset pool and CV** — the preprocessed CSVs, the CV strategy
   (`core.decoders.build_cv`: leave-one-run-out, or 10 seeded stratified
   shuffle splits), the decoders to benchmark, and *Fold Execution*:
   *Ask before each evaluation* (default), *Parallel* (one fold per CPU
   core, in separate processes) or *Sequential*. "Ask" shows a dialog at
   each step-2 run (Parallel / Sequential / Cancel) with a *Remember my
   choice* box that sets this option.
2. **Evaluation rankings** — cross-validates every checked decoder on every
   file (`core.decoders.cross_validate_decoder`: macro F1 ± std across
   folds, and ROC AUC), sorted by F1. It runs on a background thread
   (`_EvaluationWorker`), so the whole app stays usable. An inline panel
   shows the file, decoder, fold and phase (loading / fitting / scoring),
   overall progress, elapsed and estimated remaining time, and an *Abort*
   button that stops after the current fold and keeps the finished results.
   In parallel mode the panel shows how many folds are done and running.
   The console logs each file's shape, runs, classes, fold count and
   execution mode, every fold's F1 / AUC / fit time and warning count
   (optional checkbox), each decoder's summary, and one line per distinct
   warning the decoder raised (e.g. a `ConvergenceWarning`, with the number
   of folds that raised it) instead of the raw terminal output. Results fill the table as each decoder finishes. A decoder that
   fails on a file is logged as a warning and skipped. The CSV export adds
   the F1 std, fold count and evaluation time. Selecting a row pre-fills
   step 4 (and step 3's dataset, before the first ranking).
3. **Feature / channel importance and selection** —
   `core.feature_importance` on one pool file, with the step-1 CV:
   - *Method*: tree importance (tree decoders only, fast) or permutation
     importance (any decoder, with *Permutation repeats*); *Rank*: per
     channel (all its features together) or per feature.
   - *Run Importance Ranking* runs on a background thread with a
     cancellable progress dialog. The table shows rank, importance %, std %
     across folds, cumulative %, the % of folds where the item was in the
     current top k, the feature count, and whether it is selected (columns
     sort numerically).
   - *Select*: top N, top % of all items, importance at or above a threshold
     % (default: the share every item would have if all were equal), or
     cumulative importance up to %. The table and the summary update live.
   - *Evaluate Selection (nested CV)* compares each checked step-1 decoder
     with all channels vs the selection rule, re-ranking inside every
     training fold, so the score is not biased by the selection.
   - *Save Ranking (CSV)*, *Save Selected List* and *Save Excluded List*
     (channel list JSON files — load the excluded list in a channel filter
     to drop those channels from the pipeline).
4. **Fit and train** — fits the decoder from the selected step-2 row on
   that file's full data and saves `decoders/<name>.pkl` via
   `decoder_selection(preprocessing=True, ...)`. Random forest and
   ExtraTrees fit on every CPU core; `n_jobs` is reset before saving so
   live predictions stay single-threaded. *Train on the channels
   selected in step 3 only* adds a `ColumnSelector` of the selected
   features (and a `_sel<N>` suffix to the name); the saved model then
   picks its own channels from the full live feature set. Training on a
   different file than the ranking asks for confirmation first.

---

## `neurofeedback_tab.py` — `NeurofeedbackTab` / `NeurofeedbackWorker` (Real-Time Neurofeedback)

The real-time engine. `NeurofeedbackTab` is the UI shell; the actual decode
loop runs on a background `QThread`, `NeurofeedbackWorker`.

**UI panels** (top to bottom):

- **Signal Source** — target stream type selector (NIRS/EEG/MEG), mirroring `online_tab.py`.
- **Neurofeedback Decoder Configuration** — model path, co-adaptation toggle + decoder choice + base training data path, and a **"Use Co-adapted Decoder for Live Predictions"** checkbox (see Co-adaptation below).
- **Channel Filter List** — load a channel-exclusion list (e.g. one exported from the Offline tab) for the real-time `channel_filter` step.
- **Short-channel geometry** needs no file: the worker reads each channel's source–detector distance and optode positions from the stream's own metadata (`core.montage.parse_montage` → `channel_geometry`), falling back to `config.CHANNEL_LAYOUT_FILE` matched by channel name for streams without geometry, and logs how many pairs are at or below the threshold.
- **Real-Time Preprocessing Pipeline** (`CollapsibleSection`, collapsed by default) — a `PipelineStepTable` (optical_density, channel_filter, sci, sqa, tddr, short_channel_regression, short_channel_rejection, mbll, filter, detrend, scaling, `averaging (feature_vector)`), plus the numeric threshold/filter/scaler parameter fields and the *Short Channel Max Distance (mm)*. `optical_density`, `tddr`, `short_channel_regression` and `short_channel_rejection` run by default (`config.DEFAULT_PREPROC_CONFIG` `enable_od` / `enable_tddr` / `enable_ssr` / `enable_short_rejection`); every other step is unchecked. Enable a step only if the deployed model was trained on data processed the same way.

**Worker lifecycle (`NeurofeedbackWorker.run()`):**

1. Loads the model and warns if it was trained with leaked CSV index
   columns (`Unnamed: N`) as features, since live predictions would then
   fail on a feature-name mismatch. Resolves the data stream and the marker stream, each via
   `_resolve_stream_with_retry()` — polls every 2s and checks the
   cooperative `is_running` flag between attempts, so starting the tab
   before the NIRS hardware or the stimulus presentation script is running
   just waits (with live status/log feedback) instead of failing after a
   fixed timeout. Resolves channel names via `resolve_channel_names(data_inlet.info())`
   — the connected inlet's full metadata, not the lightweight discovery
   record.
2. Waits through the baseline period, buffering samples.
3. Per trial: buffers the trial window, and on `request_feedback`, calls
   `_process_and_predict()`, which concatenates baseline+trial buffers,
   runs them through the same `SignalPreprocessor.run_steps()` as the
   offline path, slices back to the trial portion, predicts, and pushes
   `["probability", <value>]` out over the `Neurofeedback_Out` LSL stream.

**Co-adaptation:** the co-adaptive model starts as the loaded base model.
Each trial whose target-class probability exceeds
`config.COADAPTATION_ACCEPTANCE_CRITERIA` is appended (labelled with the
current target class) to the base training CSV's rows; once at least two
classes are present, a fresh decoder from `core.decoders.decoder_selection()`
is refit on the accumulated set and saved as `<model>_coadapted.pkl`. This *training* is controlled solely by the
"Enable Co-adaptation" checkbox. Whether that retrained model is actually
**used** for this session's live predictions is a separate toggle
("Use Co-adapted Decoder for Live Predictions") — unchecking it keeps
predictions (and therefore trial-acceptance decisions) on the stable base
model while co-adaptation still trains and saves in the background.

**Stop button (`stop()`):** sets `is_running = False` and calls
`self.wait()`, blocking until the thread has actually exited before the UI
re-enables Start — this matters because the retry-resolve loop, the
baseline wait, and the trial loop all check `is_running` cooperatively.

**Automatic reset:** the worker's `QThread.finished` signal is connected to
`_on_worker_finished`, so Start is re-enabled (and Stop disabled) whenever
the worker ends on its own — a `run_offset` marker, a failed model load, or
an exception — not only when Stop is pressed. Signals from an older worker
are ignored, so a finished previous run can't reset a newly started one.

---

## `experiment_tab.py` — `ExperimentDesignTab` (Participant Stimulus Presentation)

A visual stimulus-sequence builder that emits a self-contained Pygame+LSL script
(`RUNNER_CODE`, written to a temp file and launched via `subprocess`) —
functionally the data-driven successor to `experiment_skeleton.py`.

**Step table** columns: Step Type, Content/Stimulus, Color, Size, Duration,
LSL Marker. The Content/Stimulus column's widget changes based on Step
Type:

| Step Type | Content column shows |
|---|---|
| Fixation Cross | (disabled — only Color/Size apply) |
| Text Prompt | free text field |
| Shape | shape picker (Circle/Square/Triangle/Rectangle/Diamond) |
| Image | file path + Browse button |
| Feedback Window | `FeedbackConfigCell`: style dropdown + two checkboxes (see below) |

**Feedback Window display** (per-step, via `FeedbackConfigCell`):
- **Style**: `Text`, `Progress Bar (Horizontal)`, `Progress Bar (Vertical)`, or `Disk`.
- **Show 'Feedback' Label** checkbox.
- **Show Percentage Text** checkbox (Progress Bar/Disk only — Text style always shows the percentage, since that's its entire content).

The Disk style draws three concentric circles: a filled red performance
circle sized by
`circle_radius(prob, chance_level, chance_level_radius) = prob * chance_level_radius / chance_level`
(exactly matching the yellow ring at chance level), a yellow unfilled
chance-level reference ring, and a white unfilled maximum-performance
reference ring. `CHANCE_LEVEL` (0.5), `CHANCE_LEVEL_RADIUS` (50px), and
`MAX_RADIUS` (100px) are fixed constants in the runner, not user-configurable.
The vertical progress bar fills bottom-to-top; both bar orientations draw a
chance-level tick mark. The "Feedback" label's vertical clearance is
computed per-style from that style's own half-height, so it never
overlaps whichever display is drawn below it.

**Trial Target Class Sequence** — a comma-separated sequence (e.g. `0,1,0,1`)
that cycles to fill however many trials are configured, with a **Shuffle**
button that expands it to the exact trial count and randomizes order
(preserving class balance). One `target_class` marker is pushed per trial,
before that trial's steps run. Leave it blank to skip sending a
`target_class` marker entirely.

**System LSL Markers** panel — customizes the names of the lifecycle
markers the runner fires on its own (`baseline_start`, `baseline_end`,
`run_onset`, `run_offset`, `trial_index`, `target_class`). Per-step markers
are always free text in the step table itself. See the `target_class`
naming caveat in [`architecture.md`](architecture.md).

Also includes an **`LSLStreamCatcher`** to preview `Neurofeedback_Out`
samples live inside the tab, and a **Custom Script Executor** sub-tab that
runs an arbitrary `.py` file as a subprocess (the more general-purpose
successor to always launching the generated runner).

---

## `settings_tab.py` — `SettingsTab`

Edits every setting of `config.py` from the GUI (see
[`configuration.md`](configuration.md) for how saving keeps the file
hand-editable). Sections: **General** (default experiment, co-adaptation
threshold), **Preprocessing defaults** (one typed field per
`DEFAULT_PREPROC_CONFIG` entry, grouped under the file's section comments,
plus the extinction-coefficient table), **Folders and files** (with
Browse), **Columns** (non-signal columns) and **Experiment profiles** (an
editable table; add/remove rows). Every field shows its `config.py`
comment. **Save to config.py** validates the form (e.g. MBLL wavelengths
need extinction coefficients, the default experiment must exist), lists
the changes for confirmation, writes them and applies them to the running
app; **Reload from config.py** discards unsaved edits.

---

## `docs_tab.py` — `DocsTab` (User Guide)

Reads the documentation inside the app. Opens on `DOCS/user_guide.md`; the
side list offers every other document (the order is `DOCUMENTS`; any other
`DOCS/*.md` file is listed after them), including the project README.

- Markdown is rendered by a `QTextBrowser`. Links to other `.md` files open
  in the tab, relative to the current page, with **Back / Forward**
  history; `#heading` links scroll to the heading (GitHub-style anchors,
  `heading_slug`). Web links, code files and folders open in the system's
  default application.
- **Section** jumps to any heading of the current page; **Find in page**
  (Enter / ▲ ▼) searches with wrap-around. **Open DOCS Folder** opens the
  folder in the file manager.
- Code (inline and blocks, e.g. the ASCII diagrams) is shown in a real
  monospace font (`monospace_family`: the system fixed font if it is
  monospace, else a common installed one), since Qt's Markdown import only
  marks it as fixed-pitch.
