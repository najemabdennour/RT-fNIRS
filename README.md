# Real-Time fNIRS & Physiological Signals Toolbox

A PyQt5 desktop application for acquiring, preprocessing, and
running real-time neurofeedback experiments on fNIRS (and other LSL-streamed
physiological) signals — from live hardware or from LUMO-style optode
recordings — with a shared signal-processing engine used identically offline
and in real time.

## What it does

- **Acquire** live NIRS/EEG/MEG streams over [Lab Streaming Layer](https://labstreaminglayer.org/) (LSL), synced to experiment event markers.
- **Present** visual stimuli and neurofeedback to the participant: design the trial sequence without writing Pygame code, and run it as a generated, self-contained script.
- **Preprocess** recordings — optical density, SCI/SQA quality control, TDDR motion correction, short-separation channel regression and rejection, MBLL concentration conversion, filtering, detrending, scaling, epoching — through one engine shared by the offline and real-time paths.
- **Train** and benchmark decoders across a dozen scikit-learn classifiers, rank channel importance and select channels, then deploy the winner.
- **Run real-time neurofeedback**: live prediction, probability feedback pushed back over LSL to the experiment display, and optional co-adaptive retraining during the session.

## Requirements

- Python 3.9–3.14 with pip, or Python 3.14 with [uv](https://docs.astral.sh/uv/) (`pyproject.toml` requires `>=3.14`)
- [liblsl](https://github.com/sccn/liblsl) installed system-wide (`pylsl` is only a wrapper around it — neither pip nor uv installs it)
- Python packages: PyQt5, pandas, numpy, scipy, scikit-learn, joblib, matplotlib, pylsl, pygame (listed in both `requirements.txt` and `pyproject.toml`)

## Installation

### Option A: uv (recommended)

The project ships a `pyproject.toml`, a `uv.lock` (the exact, tested package versions) and a `.python-version` (3.14). From the project folder:

```bash
# Install uv once, if needed: https://docs.astral.sh/uv/getting-started/installation/
uv sync            # creates .venv with Python 3.14 and the locked package versions
```

uv downloads Python 3.14 itself if it isn't installed. Run `uv sync` again after pulling changes to `pyproject.toml` or `uv.lock`. Prefix commands with `uv run` (no need to activate the environment), or activate it with `source .venv/bin/activate` (Linux/macOS) or `.venv\Scripts\activate` (Windows).

To add or upgrade a package, use `uv add <package>` / `uv lock --upgrade-package <package>` rather than `uv pip install`, which `uv sync` would undo.

### Option B: pip

```bash
python -m venv .venv && source .venv/bin/activate   # optional, recommended
pip install -r requirements.txt
```

## Quick start

```bash
uv run main.py          # with uv (or: uv run rt-fnris, which works from any folder)
python main.py          # with pip (environment activated)
```

This opens the main window with its tabs in workflow order — Online Stream Recording, Offline Preprocessing, Decoder Evaluation & Training, Participant Stimulus Presentation, Real-Time Neurofeedback — then Settings and User Guide, which shows this documentation inside the app (see [`DOCS/user_guide.md`](DOCS/user_guide.md) for how to use them and [`DOCS/ui_reference.md`](DOCS/ui_reference.md) for full detail on each). If you don't have real hardware or a running experiment handy, you can exercise the whole pipeline with synthetic data:

```bash
# Terminal 1: fake NIRS hardware + a dummy decoder to predict against
uv run test_neurofeedback.py      # or: python test_neurofeedback.py

# Terminal 2: the app itself
uv run main.py                    # or: python main.py
```

Then, in the app: **Online Stream Recording** to watch the fake signal arrive, **Real-Time Neurofeedback** to load the dummy model and start decoding, **Participant Stimulus Presentation** to launch a generated experiment that requests feedback and displays it live.

New to the toolbox? The [user guide](DOCS/user_guide.md) walks through the whole workflow, tab by tab.

## Project structure

```
main.py                    Entry point - installs the exception handler, launches the PyQt5 app
config.py                  Preprocessing defaults, paths, non-signal columns, experiment profiles
pyproject.toml             Project metadata and dependencies (uv); uv.lock pins exact versions, .python-version picks 3.14
src/rt_fnris/              uv package stub: the `rt-fnris` command, which starts main.py from the project root
requirements.txt           The same dependencies, for pip
experiment_skeleton.py     Hand-editable Pygame+LSL experiment template
test_neurofeedback.py      Synthetic/real-data LSL harness for testing the neurofeedback pipeline

core/                      Backend logic - no PyQt imports except QThread workers
  math_kernel.py             Filtering, SCI, CV, MBLL inversion - pure numpy
  signal_pipeline.py          SignalPreprocessor: the shared channel-level pipeline engine
  channel_lists.py            Save/load named channel-inclusion/exclusion lists
  decoders.py                  Classifier registry + factory, CV and scoring helpers, ColumnSelector
  feature_importance.py        Feature / channel importance ranking, selection, nested evaluation
  offline_processor.py         Session merging + full offline pipeline orchestration
  lsl_client.py                 Async LSL stream resolution workers
  lsl_utils.py                  Channel-name resolution from LSL stream metadata
  simulators.py                  Synthetic LSL data/marker generators (dev mode)
  data_manager.py                Real-time sample/marker buffering + CSV export
  io_utils.py                    CSV read/write that strips leaked index columns
  montage.py                     Optode/tile layout from LSL stream metadata, 2D projection, layout table
  helmet_templates.py            All tile slots of a helmet, learned from LSL streams (empty-slot drawing)
  config_io.py                   Reads/edits config.py in place for the Settings tab

ui/                         PyQt5 tabs and shared widgets
  main_window.py              Top-level window, tab registry, theming
  online_tab.py                 Online Stream Recording: live acquisition, plotting, 2D/3D layout
  montage_view.py                2D channel/tile layout view + layout table export
  montage_view_3d.py             3D channel/tile layout view (rotatable)
  settings_tab.py                Settings tab: edits config.py (comments kept)
  offline_tab.py                 Offline Preprocessing: session merge + offline pipeline UI
  decoders_tab.py                 Decoder Evaluation & Training: benchmarking, channel importance/selection, training
  neurofeedback_tab.py             Real-Time Neurofeedback: live decoding + co-adaptation
  experiment_tab.py                 Participant Stimulus Presentation: visual stimulus designer + runner
  docs_tab.py                        User Guide: reads the DOCS/ documentation inside the app
  components.py                       Shared widgets (PipelineStepTable, CollapsibleSection)
  exception_handler.py                 Reports uncaught exceptions (terminal + dialog) without exiting
  themes.py                            Color themes (14, incl. Catppuccin, Dracula, Gruvbox, Nord, Tokyo Night...)

decoders/                  Trained model .pkl files land here
data/                       Default recordings/behavioral/preprocessed output tree
DOCS/                       Detailed documentation (see below)
```

## Documentation

- [`DOCS/user_guide.md`](DOCS/user_guide.md) — **start here as a user**: the workflow from recording to real-time neurofeedback, tab by tab
- [`DOCS/architecture.md`](DOCS/architecture.md) — data flow, the shared pipeline engine, shared conventions, LSL stream/marker conventions, channel naming
- [`DOCS/core_reference.md`](DOCS/core_reference.md) — every module under `core/`
- [`DOCS/ui_reference.md`](DOCS/ui_reference.md) — every tab under `ui/`
- [`DOCS/configuration.md`](DOCS/configuration.md) — `config.py` field-by-field reference, including experiment profiles
- [`DOCS/dev_tools.md`](DOCS/dev_tools.md) — `test_neurofeedback.py` and `experiment_skeleton.py`
- [`DOCS/developer_guide.md`](DOCS/developer_guide.md) — how to work on the package: ground rules, adding signal-pipeline steps (with UI), offline steps, decoders, experiment profiles and tabs

## Known limitations

- `neurofeedback_tab.py` matches the target-class marker by the literal string `"target_class"`, while the Experiment tab's "System LSL Markers" panel lets you rename it — if you rename it there, the Neurofeedback tab won't recognize it. Leave it at the default unless you update both.
- `core/offline_processor.py`'s `discover_folders_by_date` silently falls back to the root recordings/behavioral folder when no date-matched subfolder is found, rather than raising — fine for a single flat folder, but can quietly process the wrong directory if you expected an error.
