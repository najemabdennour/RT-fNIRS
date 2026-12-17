# User Guide

This guide walks through the toolbox the way you use it in a study: record
fNIRS data, preprocess it, find a decoder that works, present stimuli to the
participant, and run real-time neurofeedback. Each section covers one tab.
For installation, see the [project README](../README.md); for every control
in detail, see [`ui_reference.md`](ui_reference.md). This guide and the rest
of the documentation can also be read in the app, in the **User Guide** tab.

## The workflow at a glance

The tabs are ordered like the workflow:

| # | Tab | What you do there | Input | Output |
|---|---|---|---|---|
| 1 | **Online Stream Recording** | Record the fNIRS stream and the event markers, one file per run | LSL data stream + LSL marker stream | One recording CSV per run |
| 2 | **Offline Preprocessing** | Merge the runs, align the behavior log, run the preprocessing pipeline | Recording CSVs (+ behavior logs) | Checkpoint CSVs (preprocessed datasets) |
| 3 | **Decoder Evaluation & Training** | Compare decoders and pipelines, rank channels, train the final decoder | Checkpoint CSVs | A decoder file (`decoders/<name>.pkl`) |
| 4 | **Participant Stimulus Presentation** | Show the stimuli (and the feedback) to the participant; send the event markers | Your trial design | LSL marker stream, a window for the participant |
| 5 | **Real-Time Neurofeedback** | Decode each trial live and send the result to the presentation | Decoder + live LSL streams | Probability per trial over LSL |
| – | **Settings** | Change the defaults in `config.py` | | |
| – | **User Guide** | Read this guide and the rest of the documentation | | |

Tabs 1 and 4 are used together in two situations: a **calibration session**
(record data to train a decoder) and a **neurofeedback session** (tabs 4
and 5 run together, and you can keep recording in tab 1).

### The LSL streams

Everything talks over [Lab Streaming Layer](https://labstreaminglayer.org/):

| Stream | Sent by | Used by |
|---|---|---|
| fNIRS data (type `NIRS`; EEG/MEG also possible) | Your device's LSL app (e.g. LUMO), or the Dev Mode simulator | Recording, Neurofeedback |
| Event markers, named `OpenSesame_Markers` | Participant Stimulus Presentation, OpenSesame, or any software that sends LSL markers | Recording, Neurofeedback |
| `Neurofeedback_Out` (probability per trial) | Real-Time Neurofeedback | Participant Stimulus Presentation (Feedback Window) |

The marker names the toolbox understands:

| Marker | Meaning | Used by |
|---|---|---|
| `run_onset` / `run_offset` | Start / end of a run | Recording (saved), merge step (trims each run to its `run_onset`), Neurofeedback (stops at `run_offset`) |
| `trial_onset` / `trial_offset` | Start / end of a trial | Recording (saved), epoching, Neurofeedback (trial buffer) |
| `baseline_start` / `baseline_end` | Resting baseline before the trials | Neurofeedback |
| `trial_index` | Trial number | Neurofeedback (logs) |
| `target_class` | The class the participant is cued to produce this trial (e.g. `0` or `1`) | Neurofeedback |
| `request_feedback` | "Decode the trial now" | Neurofeedback |

---

## 1. Online Stream Recording

Records the fNIRS LSL stream together with the event-marker LSL stream, and
shows the signal live.

**To record a run:**

1. Choose the stream type (NIRS), and enter the marker stream name
   (`OpenSesame_Markers` by default). Tick *Enable Marker Input Tracking*;
   *Ping Marker Stream* checks that the marker stream can be found.
2. **Initialize LSL Stream** connects and starts recording. It always starts
   a fresh recording: if the buffer still holds unsaved data, you are asked
   to export or discard it first.
3. Start your stimulus presentation (tab 4 or OpenSesame).
4. **Stop LSL Stream**, then **Export Dataset (CSV)**. Save **one file per
   run**, in one folder per session (e.g. `data/raw/recordings/<date>/`),
   named so they sort in recording order (`run1.csv`, `run2.csv`, ... or
   timestamped names).

**What a recording contains:** one row per sample, one column per channel,
`timestamps`, and four marker columns: `trial_onset`, `trial_offset`,
`run_onset` and `run_offset`. Each marker's LSL time is written on the
sample where it arrived. Other markers (`target_class`, `trial_index`,
`request_feedback`, your own) are drawn on the live plot but **not saved**.

**Views:** *Live Plots* (up to 15 chosen channels, with marker lines), and
the *2D Layout* / *3D Layout* of the optodes and channels, read from the
stream's metadata. Helmet templates show the empty tile slots of your
helmet; the layout can be saved as a CSV table (the offline short-channel
steps need it, see below).

**Dev Mode:** tick *Enable LSL Simulators (Dev Mode)* to stream synthetic
fNIRS data and markers without any hardware - handy to learn the toolbox or
to test a pipeline. `test_neurofeedback.py` (see
[`dev_tools.md`](dev_tools.md)) goes further: it can replay a real recording
as a live stream.

---

## 2. Offline Preprocessing

Turns recordings into datasets a decoder can learn from. Three sections,
used top to bottom.

### 2.1 Merging runs (section 1, *Session Run Aggregator*)

Point *Raw Signals Dir* to the folder with the session's recording CSVs,
and *Behavior Logs Dir* to the folder with its behavior logs (if any), then
**Consolidate & Merge Session Runs**:

- Recordings are taken **in file-name order** and numbered `run1`, `run2`,
  ... in a new `run` column. Each is trimmed to start at its first
  `run_onset` marker, then they are joined into `Session_<date>.csv`.
- Behavior logs are taken in file-name order too, and the *k*-th log is
  tagged as the *k*-th run (extra logs are ignored). They are joined into
  `behav_<date>.csv`.
- The two output files are filled in automatically in section 2.

This step is optional: you can also give section 2 a single recording.

### What the behavior log is for

A behavior log is the per-trial table written by your presentation
software - for example OpenSesame's log file: one row per trial, in the
order the trials were shown, with columns such as the condition, the
response or whether it was correct.

- **It does not synchronize time.** Timing comes only from the LSL markers
  in the recording. The log is matched to the trials **by order**: its
  *k*-th row belongs to the *k*-th `trial_onset` marker. So the log must
  have exactly one row per trial, in order, and the recording must contain
  every trial's `trial_onset` marker.
- **It is not where `run` comes from.** The `run` column is created by the
  merge step from the recording files.
- **It is where the labels come from.** The experiment profile names the
  log column that becomes `target` - the class the decoder learns (e.g.
  `condition`). The log can also add per-trial information to every sample
  (e.g. `response`), and filter trials (e.g. keep only correct ones).
- **Without a behavior log,** every trial gets `target = 1`. Preprocessing
  works, but no decoder can be trained (it needs at least two classes).

> **Current limitation:** the Participant Stimulus Presentation tab sends
> each trial's `target_class` as an LSL marker but does not write a
> behavior log, and the recording does not save `target_class` markers. So
> for a calibration session you currently need a behavior log - from
> OpenSesame, or a CSV you write with one row per trial and a label column.

### 2.2 Pipeline inputs and the experiment profile (section 2)

**Active Experiment** selects an *experiment profile*, which tells the
pipeline how to read that experiment's behavior log:

- **columns** - every column the log may contain. They are carried along
  with the data but **never processed as channels** (not filtered, scaled
  or used as decoder features);
- **label column** - the log column copied into `target`;
- **carry columns** - log columns copied onto every sample of their trial;
- **keep trials where** - e.g. `correct = True` keeps only correct trials;
- **behavior required** - refuse to run without a log.

The structural columns (`timestamps`, the marker columns, `run`, `target`,
...) are never processed as channels either; their list is in
*Settings → Columns*.

**Epoching does not use columns you define**: it cuts each trial from its
`trial_onset` marker plus the *Peak Onset / Offset Buffer* parameters (see
2.4).

**Register Profile** adds a quick profile from a name and a comma-separated
column list, for the current session only; a column named `condition`
becomes the label column. For a permanent profile with every option (label
column, trial filter, ...), use *Settings → Experiment profiles*.

Then choose the **Target Signal File** (the merged session, or one
recording), the **Target Behavior File** (optional unless the profile
requires it), the **Preproc Save Dir** where checkpoints are written, and
optionally a **Pipeline Variant Name** (see checkpoints below).

### 2.3 The pipeline sequence (section 3)

The table lists the processing steps from top to bottom:

- **Execute** (checkbox): only checked steps run; unchecked ones are
  skipped.
- **Move Up / Move Down** reorders the steps; they run in the table's
  order.
- **Checkpoint** (checkbox): after that step, the data is saved as
  `data_checkpoint_<step>_<date>.csv` in the save dir.

**Checkpoints are the pipeline's only output** - nothing is saved unless at
least one checkpoint is checked. They let you compare pipelines: save a
checkpoint, change the steps, their order or the parameters, run again, and
compare the resulting datasets side by side in the Decoder tab.

Give each pipeline you want to compare its own **Pipeline Variant Name**
(e.g. `filter_first`, `no_ssr`). It is added to the checkpoint file names -
`data_checkpoint_averaging_filter_first_<date>.csv` - so the variants don't
overwrite each other, and the same step of every variant sorts together.
If a run would overwrite existing checkpoints (same step, variant and day),
you are asked first.

**The steps:**

| Step | What it does | Notes |
|---|---|---|
| Optical Density Conversion | Raw light intensity → optical density | Run first on raw intensity data |
| Manual Channel Filter | Drops the channels listed in *Manual Channel Filter List* | E.g. a list of bad channels from an earlier run |
| Scalp Coupling Index (SCI) | Drops channel pairs whose two wavelengths correlate below *SCI Correlation Min* (poor optode contact) | |
| Signal Quality Assessment (SQA) | Drops channels whose coefficient of variation is above *SQA CV Limit (%)* | |
| TDDR Motion Correction | Removes motion spikes and baseline shifts (Fishburn et al. 2019) | Needs optical density; no parameters |
| Short-Channel Regression | Removes the scalp signal: regresses each long channel's nearest short-separation channel out of it | Needs optical density and the channel layout table |
| Short-Channel Rejection | Drops the short-separation channels so they never become decoder features | After the regression, which needs them |
| Convert to HbO/HbR (MBLL) | Optical density → HbO / HbR concentration changes | |
| Butterworth Bandpass Filter | Zero-phase band-pass between *Filter Low / High Cut* | On the continuous signal |
| Linear Detrending | Removes each channel's straight-line drift | On the continuous signal |
| Epoch Slicing & Behavioral Setup | Aligns the behavior log onto the trials, adds `target`, keeps only the epoch windows and numbers them | |
| Signal Amplitude Scaling | Standardizes (z-score) or min-max scales every channel | *Scaler* parameter |
| Trial-Level Averaging | One row per trial: the mean of its epoch window, with its `target` and `run` | The usual decoder input |
| Block Condition Averaging | One row per block of consecutive trials of the same class | |

The default order filters and detrends the continuous recording, then cuts
the epochs, so the filter never runs across the joins between epoch
windows.

### 2.4 Parameters

| Parameter | Default | Used by |
|---|---|---|
| SQA CV Limit (%) | 7.5 | SQA |
| SCI Correlation Min | 0.5 | SCI |
| Filter Low / High Cut (Hz) | 0.05 / 0.5 | Bandpass filter |
| Peak Onset / Offset Buffer (s) | 4 / 9 | Epoch slicing: each trial's window runs from 4 s to 9 s after its `trial_onset`, around the hemodynamic response peak |
| Sampling Frequency (Fs) | 6.6 Hz | Filter, TDDR - set it to your device's rate |
| Scaler | standard | Scaling |
| Short Channel Max Distance (mm) | 8.4 | Short-channel steps: channels at or below this source–detector distance are short (8.4 mm is the adult optimum from Brigadoi & Cooper 2015; for LUMO use about 11 mm) |
| Channel Layout Table | `config.CHANNEL_LAYOUT_FILE` | Short-channel steps: each channel's source–detector distance (save one from the Recording tab's layout views) |

After a run where SCI, SQA or short-channel rejection dropped channels,
**Save Rejected Channels...** exports their names. Load that list in the
Real-Time Neurofeedback tab so the live pipeline drops the same channels
(see 5.2).

---

## 3. Decoder Evaluation & Training

Finds out which decoder - and which preprocessing - separates the classes
best, then trains the final decoder. Every dataset must have `target` and
`run` columns (checkpoints from tab 2 do).

**Step 1 - datasets and settings.** Add the checkpoint CSVs to compare
(several pipeline variants at once is the point), choose the
cross-validation and the decoders to test:

- *leaveonegroupout* trains on all runs but one and tests on the left-out
  run, for each run. This is the honest estimate for neurofeedback, where
  the decoder always meets a new run. *stratifiedshufflesplit* mixes
  samples from every run and is usually optimistic.
- *Fold Execution*: run the folds in parallel on several CPU cores (much
  faster on large files), one at a time, or ask each time.

**Step 2 - evaluation.** Cross-validates every decoder on every file and
ranks them by F1 score (± its spread across folds) and ROC AUC. It runs in
the background with live progress: the file, decoder and fold, and an
*Abort* button. The console logs every fold and any warnings. Results can
be saved as CSV; selecting a row prepares step 4.

**Step 3 - feature / channel importance (optional).** Ranks which channels
(or single features) the decoder relies on:

- *Tree importance* (fast) or *permutation importance* (works with any
  decoder: how much the score drops when a channel is shuffled).
- *Select* channels by top N, top %, an importance threshold, or a
  cumulative-importance share; the table shows each channel's rank,
  importance and how stable it is across folds.
- **Evaluate Selection (nested CV)** checks whether the selection really
  helps: it repeats ranking and selection inside every training fold, so the
  test data never influence which channels are kept.
- Save the ranking, the selected channels, or the excluded channels (to
  drop them in a pipeline's channel filter).

**Step 4 - fit and train on the full data.** Trains the chosen decoder on
all of the selected dataset and saves it to `decoders/<name>.pkl`.
Optionally train on the step-3 channel selection only: the saved decoder
then picks its own channels from the full live data.

---

## 4. Participant Stimulus Presentation

Builds and runs what the participant sees, and sends the event markers.
Use it for **calibration sessions** (record data to train a decoder) and
for **neurofeedback sessions** (show the decoder's output live).

**Visual Sequence Builder:**

- *Experiment Global Parameters*: baseline duration, number of trials, the
  pre-baseline countdown (gives the Neurofeedback tab time to connect),
  screen size, font size, fullscreen.
- *Trial Target Class Sequence*: the class cued in each trial, e.g.
  `0,1,0,1` (repeated to the number of trials; *Shuffle* randomizes it,
  keeping classes balanced). Sent as a `target_class` marker before each
  trial.
- *Trial Step Sequence*: the steps of one trial - Fixation Cross, Text
  Prompt, Shape, Image or Feedback Window - each with a duration and an
  optional LSL marker sent when it starts (e.g. `trial_onset` on the task
  step, `request_feedback` on the step before the feedback).
- *Feedback Window* shows the latest probability from the Neurofeedback
  tab as text, a horizontal or vertical bar, or a disk, with a chance-level
  mark.
- **Run Visual Experiment** runs it in its own window. The runner sends
  `baseline_start`/`baseline_end`, `run_onset`/`run_offset`, `trial_index`
  and `target_class` itself.

The right panel shows the `Neurofeedback_Out` probabilities as they arrive.

**Custom Script Executor:** runs your own Python presentation script and
shows its output. `experiment_skeleton.py` is a starting point. OpenSesame
(or any other software) works too, as long as it sends the markers in the
table above on an LSL stream named `OpenSesame_Markers`.

---

## 5. Real-Time Neurofeedback

Decodes each trial as it happens and sends the result to the participant's
screen.

### 5.1 What happens during a run

1. The engine connects to the data stream and the marker stream (it waits
   until both exist).
2. Between `baseline_start` and `baseline_end` it buffers a resting
   baseline.
3. For each trial it buffers the samples from `trial_onset`. On
   `request_feedback` it preprocesses baseline + trial with the live
   pipeline, keeps the trial part, and the decoder predicts. The probability
   of the trial's cued class (`target_class`) is sent on `Neurofeedback_Out`
   and shown by the Feedback Window.
4. It stops at `run_offset` or when you press Stop.

**Order of operations:** start the data stream → **Start Neurofeedback
Loop** → wait for the *LSL network locked* message → launch the
presentation (its countdown must end after that).

### 5.2 Matching the offline pipeline

The decoder only works if the live data look like the data it was trained
on. Configure the *Real-Time Preprocessing Pipeline* to reproduce the
pipeline of the checkpoint that gave the best evaluation in tab 3:

- **Same steps, same order, same parameters** (filter band, sampling rate,
  scaler, short-channel distance ...).
- **Same channels.** Don't let SCI/SQA decide again on a short live
  buffer - they could drop different channels and the decoder would miss
  features. Instead, load the offline run's *Save Rejected Channels* list
  in *Channel Filter List* and enable *Manual Channel Filter*.
- **Same kind of row.** A decoder trained on the *Trial-Level Averaging*
  checkpoint expects one averaged row per trial: enable *averaging
  (feature_vector)* live.
- **Same time window.** Offline, a trial's features come from its epoch
  window (*Peak Onset/Offset Buffer*, 4–9 s after onset by default). Live,
  they come from `trial_onset` to `request_feedback`. Place
  `request_feedback` so the two windows correspond as closely as possible.
- Epoch slicing and block averaging have no live equivalent (the
  presentation's markers do that job), and scaling is computed on the
  live buffer rather than the whole session, so expect some difference.

### 5.3 Co-adaptation

Co-adaptation updates the decoder during the session with the participant's
own new data, not only the data recorded and preprocessed offline:

- Choose a decoder type and the **base training data** - the same
  checkpoint CSV the model was trained on, so the columns match the live
  features.
- After each trial whose probability for the cued class is above the
  acceptance threshold (`COADAPTATION_ACCEPTANCE_CRITERIA`, 0.8, in
  Settings), that trial is added to the training data **with its cued
  class as label**, and a fresh decoder is trained on base data + accepted
  live trials. It is saved as `<model>_coadapted.pkl` after every update.
- *Use Co-adapted Decoder for Live Predictions* decides whether the
  feedback comes from the updated decoder or stays on the original one
  (co-adaptation still trains and saves in the background).
- Only trials the decoder already found convincing are added; lowering the
  threshold adds more trials but also more mistakes.

---

## 6. Settings and User Guide

Edits `config.py` from the GUI: preprocessing defaults (the initial values
of the pipeline parameters and which steps run), folders and files, the
non-signal columns, the experiment profiles and the co-adaptation
threshold. **Save to config.py** shows the changes and writes them;
comments in the file are kept. See [`configuration.md`](configuration.md)
for every field.

**User Guide** shows this guide inside the app, with the rest of the
documentation in the side list (architecture, configuration, the reference
pages, the developer guide). Links between documents work, and you can jump
to a section or search the page.
