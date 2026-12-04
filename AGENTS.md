# Distilaide Mandates

Rules only. The reasons are the records of [`docs/architecture.md`](docs/architecture.md) (cited as §N); usage is the
[README](README.md); open work is [`TASKS.md`](TASKS.md). Workspace rules are not repeated here. A bare `::name` is a
test in the file its rule or topic names.

## What it is

Image restoration (image → image; the canonical task is Gaussian denoising) on eight training engines driven by one
config: `lightning`, `torch` (a hand-written loop), `fastai`, `keras`, `tensorflow`, `jax`, `mlx`, `huggingface`
(Swin2SR). Package `distilaide`, published on PyPI as a pre-release. Entry point: the `distilaide` CLI
(`distilaide.cli:main`: `train` / `evaluate` / `predict` / `frameworks`). The core depends on matrainer, recordstream,
confluid, liquifai and loggair and installs no framework; each engine is the extra of its name, plus `bm3d`, `mlflow`
and `tensorboard`.

## Structure

One runnable module per engine, `distilaide/<engine>_restorer.py` = task hooks (here) + a matrainer machinery base +
its own full flat `__init__`:

| engines | task hooks | matrainer base |
|---|---|---|
| lightning · torch · fastai | `RestorationTorchHooks` | `LightningRunnable` · `TorchLoopRunnable` · `FastaiRunnable` |
| keras · tensorflow | `RestorationKerasHooks` | `KerasRunnable` · `TensorFlowRunnable` |
| huggingface · jax · mlx | `RestorationBase` | `HuggingFaceRunnable` · `JaxLoopRunnable` · `MlxLoopRunnable` |

| module | holds |
|---|---|
| `restoration_base.py` | the torch-free task base: split preparation, the trainable-model gate, `data_range` |
| `restoration_torch.py`, `restoration_keras.py` | the per-family task hooks |
| `torch_restoration.py`, `keras_restoration.py` | the registered losses and metrics, one module per engine family |
| `deepinv_model.py`, `huggingface_model.py` | the zoo wrappers (`DeepInvModel`, 14 `arch:` values, learned and classical; `HuggingFaceRestorationModel`, Swin2SR) |
| `iq_denoiser.py` | `IqUNet` (a 1D U-Net over `[N, 2, L]` recordings) and `IqDenoisingLoss` (L1 plus a multi-resolution STFT term), torch |
| `dncnn/` | `spec.py` plus five implementations of one DnCNN (torch, keras, tensorflow, flax, mlx) |
| `graphs/` | the flow graph a model package is written from (`deepinv_denoiser.model.yaml`) |
| `_keras.py`, `_tensorflow.py` | the Keras import shims |
| `cli.py` | the `FRAMEWORKS` table only, on `matrainer.cli` |
| `__init__.py` | lazy exports (`_BACKEND_NAMES`) |

A batch is a record dict: `input_key="image"` is the degraded input, `target_key="target"` the clean ground truth.
`examples/`: `train_dncnn_denoising.yaml` (the example config), `package_deepinv.yaml` (writes a model package),
`sweep/` (`sweep.yaml`, `all_backends.yaml`). Docs: `docs/architecture.md` (the records).

## Architecture decisions

Each is a record of `docs/architecture.md`, by number.

- Engines: §5 the bare-torch backend is the control experiment · §8 Swin2SR gives the HuggingFace backend a loss slot
  · §11 the backends run on matrainer's trainer bases.
- Registry and slots: §12 `trackers` is one constructor slot.
- Task: §1 the pair is made in the config · §2 `data_range` is this task's `num_classes` · §4 a metric is
  accumulated, never averaged per batch · §7 every engine reports PSNR over differing vocabularies.
- Models: §3 learned and classical models share one slot · §6 the shared DnCNN spec · §10 a model seed that restores
  the RNG reproduces nothing.
- Sweep: §9 the sweep is an overlay, the model a second dimension.

## Rules

### Ownership

- **recordstream owns** records, the ops that build the pair, collate, batch readers, `RestorationOutput` and source
  warming; **matrainer owns** the trainer machinery, tracking, metric naming and merging, the squared-error
  accumulator, the CLI factory and the sweep driver; **distilaide owns** the restoration hooks, models, the DnCNN
  spec, registrations and configs. Never add a collate, a noise op, a batch reader or a CLI helper here.

### Backends

- **One module per engine, each with its FULL flat `__init__`:** introspection reads it.
- **Extend through the hooks, never shadow the machinery (§11):** `initialize`, `fit`, `_build_trainer`,
  `_log_run_context`, `_callbacks`, `_epoch_metrics`, `_run_epoch`, `_live_trackers`, `_run_eval`,
  `_report_epoch_metrics` are matrainer's; never derive hyperparameters locally. `run()` is matrainer's and
  dispatches through `run_entrypoint`: never a `{task: method}` dict. A machinery change goes into matrainer, with
  every consumer updated (the fleet source scans of `tests/test_restorers.py`,
  `::test_no_backend_dispatches_through_a_hand_written_task_dict`).
- **A new engine joins every list:** `FRAMEWORKS`, an extra, an entry point, `_BACKEND_NAMES`, the fleet tables of
  `tests/test_restorers.py` and `tests/test_sweep_config.py::MATRIX`; the tables are checked against `*_restorer.py`
  on disk.
- **`task: fit` over a parameter-free model is refused by name on every backend (§3)**
  (`RestorationBase._require_a_trainable_model`); the same model is accepted for evaluation. The gate skips a
  `parameters()` that is not torch's (`::test_every_backend_refuses_to_fit_a_parameter_free_model`,
  `::test_the_trainable_gate_skips_a_non_torch_parameters_contract`).
- **`torch` imports no training framework (§5),** not even through `matrainer.lightning`
  (`::test_it_needs_no_training_framework`). It keeps `device`, `checkpoint_dir`, `grad_clip` and a `history`
  output; no callback protocol, no distributed strategy.
- **`fastai` (§7):** metrics are names. `psnr` is the one configured alias (`fastai_restorer.PeakSignalNoiseRatio`),
  tried before `fastai.metrics`: it accumulates the squared error, converts once, reports as `psnr`, and calls
  `.detach().cpu()` before matrainer's numpy accumulator (`tests/test_fastai_psnr.py`). The default loss stays plain
  `torch.nn.L1Loss`.
- **`jax` / `mlx` take losses and optimizers by NAME;** never add a wrapper class. `"l1"` is resolved in
  `JaxRestorer._loss_fn` because optax has none, every other name goes to `optax.losses`; `mlx` uses the upstream
  `l1_loss`. *(unpinned)*
- **`huggingface` has a loss slot (§8):** a `Trainer` subclass applies `loss_fn`, because Swin2SR refuses `labels=`,
  and `registrations` is the torch loss module. The model `forward` accepts `images` and `pixel_values` and declares
  `labels` only to ignore it; never pass `labels=` to the model. No `train_metrics` slot.

### Config and CLI

All pinned in `tests/test_cli_frameworks.py` unless a rule names another file.

- **The backend is a flag:** `--framework X` → `!scope:framework=X`. No backend subcommands, no CLI machinery in
  `cli.py`; it lives in `matrainer.cli`. The verbs `train` / `evaluate` / `predict` set the task `fit` / `test` /
  `predict` and win over the YAML's `task:`.
- **`--framework tensorflow` setdefaults `KERAS_BACKEND=tensorflow` BEFORE the registration import;** no other
  framework touches it.
- **`runnable`, `model`, `metrics` and `preprocess` are TOP-LEVEL siblings:** `runnable:` sits inside each
  `!scope:framework=` block, `default_scopes: [framework=lightning]` picks the default; never nest `model:` in
  `runnable:`.
- **A non-torch block sets `val_metrics: null` and never inherits the torchmetrics mapping;** the fastai block
  restates `metrics:` as names.
- **Every metric is a `!lazy:` template, never an eager `!class:...()` (§2):** `data_range` is injected into it, and
  a template that sets its own keeps it
  (`tests/test_restorers.py::test_a_template_that_pins_its_own_data_range_keeps_it`).
- **MS-SSIM is validation-only,** and the reason the example raster is 192 px: its five scales need more than
  160 px. `betas` cannot be trimmed from YAML (torchmetrics wants a tuple).

### Registrations and discovery

- **Register upstream classes; never reimplement one (§7).** The project owns exactly two metric classes: the Keras
  PSNR shim (`keras_restoration.PeakSignalNoiseRatio`, holding an upstream `MeanSquaredError` and converting once in
  `result()`; *unpinned*) and the fastai alias. SSIM stays out of the Keras family.
- **One registration module per engine family:** `torch_restoration.py` and `keras_restoration.py` (shared by
  `keras` and `tensorflow`); jax and mlx register nothing. Every registered class is in the literal `__all__`
  (`tests/test_categories.py`). Never register `LearnedPerceptualImagePatchSimilarity` (it downloads weights) or the
  no-reference and distribution metrics.
- **Every registering module gets its `confluid.configurables` entry point in the SAME change:** entries are modules,
  never `module:attr` (`tests/test_entry_points.py`).
- **Every class carries `task="restoration"`, a `role` (`trainer` / `model` / `loss` / `metric`) and a
  `framework`:** the API it is wired to — `torch` (the torch family, both zoo wrappers), `keras` (keras and
  tensorflow), `jax`, `mlx`. One class per backend serves evaluate, test and predict through its `@entrypoint`
  methods; no `role="evaluator"` (`tests/test_categories.py`).
- **`torch_restoration.py` imports torch at module level ON PURPOSE:** a missing extra drops the set.

### Task pipeline

- **The pair is built in the config (§1):** resize (`ConvertToImage`) → `CopyField(src=image, dst=target)` → degrade
  the input. What must reach both halves goes ABOVE the copy; what degrades only the input goes BELOW it
  (`tests/test_examples_load.py::test_a_resize_after_the_copy_would_unpair_the_record`).
- **Both halves end in `[0, 1]`, so `data_range: 1.0` is true on every engine (§1).** `ToTensor` only reorders to
  CHW: the torch chain puts `recordstream.ops.numpy.Scale {}` before its two `ToTensor` steps, a channels-last chain
  puts `albumentations.Normalize` (`std: 1`, `max_pixel_value: 255`) above the copy
  (`::test_both_halves_land_in_the_same_value_range`, torch chain only).
- **Every `GaussNoise` sits inside a one-element `albumentations.Compose` with `seed:` (§10),** the only place
  albumentations accepts a seed (`::TestTheConfigIsSeeded`).
- **Sources are warmed in the parent by the inherited `initialize`,** through
  `recordstream.prepare_record_dataset`: a forked worker that builds a lazy source can SIGSEGV with no traceback.
  Never shadow `initialize`, and never answer a worker crash with `num_workers: 0` (`tests/test_restorers.py`).
- **Predictions are `RestorationOutput`** (one key, `image`, in the input's value range), never a bare tensor
  (`tests/test_restorers.py`).
- **A score is read against the do-nothing baseline** — the noisy input scored against the target (README →
  "Reading the numbers"). A first epoch far from that floor means the pair is wrong, not that the model is good.

### Slots, metrics, outputs

Pinned in `tests/test_restorers.py` unless a rule names another file.

- **Every slot flowed at run time is `Partial[T]`** (`Mandatory[Partial[T]]` when required): never `Any`, never
  `Union[X, Fluid]`. The `model` slot names its type (`Partial[nn.Module]`), never `Partial[Any]`; dataset slots use
  `recordstream.RecordSource` (`tests/test_lazy_slots.py`).
- **`trackers` is a constructor param (§12),** `Optional[Union[Partial[Tracker], Iterable[Partial[Tracker]]]]`,
  stored verbatim. There is no `logger:` slot.
- **`loss_fn` (`loss` on fastai) and `metrics` default to `None`, meaning "not chosen";** a wired value is never
  replaced. The default loss is L1 on all eight backends; the torch default metrics are PSNR + SSIM.
- **Every backend takes `metric_names` and puts its metrics on the trackers;** per-split metrics are combined only
  through `matrainer.metric_slots.merge_metric_specs`.
- **A metric is accumulated over the split and reduced once (§4);** never average PSNR per batch. A loop this
  project owns shows its accumulator.

### Models

- **Every model builds once and caches, in a public submodule.** `DeepInvModel` (§3, `tests/test_deepinv_model.py`)
  does no work in `__init__` and builds into `restorer`, never `model` (the Lightning checkpoint strip would eat that
  name); `solidify()`, `backbone` and `forward` share the cache. `arch` is a closed Literal whose every member
  resolves to a real `deepinv.models` class. One channel knob, translated by inspecting the target's signature,
  never a per-architecture table. `sigma` is a model knob, passed positionally; `pretrained` defaults to `None`
  (from scratch).
- **A model wrapper's `seed` seeds at build time and never restores the RNG (§10).**
- **`model_refs` reads stored config only and never builds:** `[]` when nothing external was loaded,
  `file_model_ref` for a checkpoint. The zoo URI is `deepinv://<arch>?weights=<set>`, with no `url`
  (`tests/test_model_refs.py`).
- **The `dncnn/` package (§6, `tests/test_dncnn_spec.py`, `tests/test_sweep_config.py`)** holds the spec
  implementations; zoo wrappers stay top-level `<library>_model.py`. Each implementation is `<framework>_dncnn.py`
  and reports the count `spec.py` derives, also under custom `depth` / `width`, excluding batch-norm running
  statistics; all take `input_shape` as `(H, W, C)` and a `seed`; `TorchDnCNN` serves all three torch backends
  (there is no `fastai_dncnn.py`); MLX keeps the network in the public `net`, Flax wraps the lazy build in
  `nnx.data`; `__init__.py` imports nothing; there is no size divisor; `huggingface` gets no DnCNN — never teach
  the spec transformers' keyword names.
- **`IqUNet` builds nothing in its constructor, takes any recording length and refuses another shape;** it reads
  the restoration batch (`input_key` the noisy tensor, `target_key` the clean one), so `TorchRestorer` trains it
  unchanged (`tests/test_iq_denoiser.py`).
- **`distilaide/graphs/*.model.yaml` are the flow graphs a model package is written from,** shipped as package data.
  The stages are declared by the config that writes the package (`examples/package_deepinv.yaml`), never in the
  graph. The graph prepares the picture with recordstream's ops into its own entry (`model_input`) and gives the
  same pixels as the training example's `preprocess` without its noise; the resize writes the `model` frame
  (`ResizeDetection(frame=)`)
  (`tests/test_staged_package.py::test_the_picture_is_prepared_as_the_training_example_prepares_it`).

### Sweep

- **`examples/sweep/sweep.yaml` is the 11-cell matrix, `all_backends.yaml` its overlay (§9);** the driver is
  `matrainer sweep backends|trackers|all examples/sweep/sweep.yaml` (`tests/test_sweep_config.py`).
- **In the overlay:** a framework block is restated in full (`include:` does not deep-merge scope blocks); the fastai
  and huggingface metric lists are runnable constructor kwargs, not sibling keys (a top-level key only the overlay
  adds lands after the block and wins); the `!scope:model=dncnn` block lives in the example, and the non-torch
  blocks come after it and wire their own DnCNN, in that pinned order; tracker blocks use `!ref:experiment_name` /
  `!ref:run_name`; output goes under `./runs/`.
- **The shared columns are `psnr` + `mse`;** SSIM and MS-SSIM are left out. Never ask an engine for a metric another
  cannot produce. A blank cell is a backend defect to fix, not a column to drop.
- **No row pins an engine,** and `num_workers` stays above 0 so the fork path runs.

### Packaging and release

- **`pip install distilaide` installs no framework.** Every backend name in `__init__.py` is lazy
  (`matrainer._exports.lazy_exports`) and names the smallest extra that supplies it; `_BACKEND_NAMES` stays in step
  with the extras. `bm3d` is its own extra (`release.yml` smoke test).
- **`fastcore<2` and `fastprogress<1.1` are upstream breaks, not hardcoded versions:** the symptoms are in
  `pyproject.toml`, their removal in the workspace `TASKS.md`.
- **Releases go through the hand-written `.github/workflows/release.yml`,** never a generated one. README links are
  absolute GitHub URLs (`tests/test_docs_links.py`); the newest CHANGELOG entry is the declared version, an
  `[Unreleased]` section above it allowed (`tests/test_packaging.py`); the wheel ships the configs and graphs
  (`tests/test_wheel_ships_configs.py`). Dependency floors are what a clean, PyPI-only venv runs against.
- **No file names a private project or a company, and the docs name no project that depends on this one.**

## Standing user rulings

- The framework axis is the training engines: one module per engine, as the table in "Structure" lists them. A new
  engine joins the list; it never replaces one.
- Each release raises every workspace floor, core and extras, to the newest release and runs the suite there; a
  dependent's next release raises its `distilaide>=` the same way (2026-11-26).

## Working on it

- **Gates:** from this folder `../.venv/bin/isort .`, `../.venv/bin/black .`, `../.venv/bin/flake8`; mypy from the
  workspace root; `pytest` here. After touching an entry point: `uv pip install -e ./distilaide --no-deps` from the
  workspace root.
- **Fleet rules are source or config scans,** so they run without every framework installed. Write new fleet checks
  the same way.
- **CI (`.github/workflows/ci.yml`) runs `mypy .` here with only the extras of its install line:** every
  extra-gated import is listed in `[[tool.mypy.overrides]]`, and `warn_unused_ignores` fails a dead
  `# type: ignore` the workspace-root run passes. Reproduce CI in a clean Python 3.12 venv with CI's install line
  before pushing.
