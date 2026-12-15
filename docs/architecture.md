# Distilaide architecture decisions

Why the mechanisms in this project exist, what they protect, and what a change would ripple into.
User-facing usage lives in `README.md`; the agent-facing rulebook is `AGENTS.md`. These records
answer a different question from either: *why does this exist at all?*

---

## 1. The pair is MADE, not found — the degradation is a config line

### Context

A classification or per-pixel task reads its target from the dataset. Image restoration's target is another
IMAGE, and the obvious move is a paired noisy/clean dataset. That search was run against the Hugging Face API
and gave nothing a `HuggingFaceSource` can load: pairs stored as raw `{bytes, path}` structs instead of `Image`
features (`huggan/facades`), `lr` / `hr` columns that are strings of a script-based dataset (`eugenesiow/Div2k`),
the two halves as separate rows told apart by a `ClassLabel` (`geekyrakshit/LoL-Dataset`), 5 GB
(`deepinv/drunet_dataset`) or 6 rows (`deepinv/denoising`). Stitching two repositories row by row is not a
recordstream source either.

### Decision

Derive the target, with ops that already existed:

1. `ConvertToImage` — resize, before anything is copied;
2. `CopyField(src="image", dst="target")` — the clean copy IS the ground truth;
3. `albumentations.GaussNoise` — degrade the input alone;
4. scale BOTH halves to floats in `[0, 1]`, the range `data_range: 1.0` (record 2) declares.

This is what the field does, not a workaround: DnCNN, DRUNet and SCUNet were trained this way, because a real
noisy photograph has no noise-free twin.

### Consequences

* **The dataset is interchangeable and the DEGRADATION is the task.** Oxford-IIIT Pet is in the example because
  it is natural photography and small, not because it is a denoising set.
* **Restoration needed ONE new upstream primitive, and it was not an op:** the prediction contract
  `recordstream.RestorationOutput`. No distilaide collate, no distilaide noise op.
* **Op ORDER is load-bearing, and silently so.** A bare albumentations transform receives only albumentations'
  own keys (recordstream's `_ALB_KEYS`), so `target` is invisible to it. What must reach both halves goes above
  the copy; what degrades the input goes below it.
* **The scaling is an op of its own**, because recordstream's `ToTensor` only reorders HWC → CHW. Left as uint8
  in `[0, 255]`, a Keras run reported `psnr: -27` and `mse: 548`. The torch chain puts
  `recordstream.ops.numpy.Scale {}` (no `field`: `image` AND `target`) before its two `ToTensor` steps. A
  channels-last chain has no `ToTensor`, so it puts `albumentations.Normalize` (`std: 1`,
  `max_pixel_value: 255`) ABOVE the copy and both halves inherit it.
* In the channels-last chain `GaussNoise` runs on float data, where albumentations reads `std_range` against a
  maximum of 1.0 instead of 255: the same `[0.1, 0.1]` is the same sigma in both chains (measured: 0.0992
  realised, against the torch chain's 0.0993).
* A real paired dataset still works: point `input_feature` at one column and add a
  `ConvertToImage(field=…, output="target")` for the other. No runnable assumes the target was synthesised.

### Example

```yaml
preprocess:                                          # torch chain
  - !class:recordstream.ops.image.ConvertToImage {keys: {array: image}, width: 192, height: 192}
  - !class:recordstream.ops.structure.CopyField  {src: image, dst: target}
  - !class:albumentations.Compose                    # the seed's carrier: record 10
    seed: 0
    transforms:
      - !class:albumentations.GaussNoise {std_range: [0.1, 0.1], p: 1.0}
  - !class:recordstream.ops.numpy.Scale {}           # both halves -> float in [0, 1]
  - !class:recordstream.ops.torch.ToTensor {field: image}
  - !class:recordstream.ops.torch.ToTensor {field: target}

keras: !scope:framework=keras
  preprocess:                                        # channels-last: scale ABOVE the copy
    - !class:recordstream.ops.image.ConvertToImage {keys: {array: image}, width: 192, height: 192}
    - !class:albumentations.Normalize {mean: [0.0, 0.0, 0.0], std: [1.0, 1.0, 1.0], max_pixel_value: 255.0}
    - !class:recordstream.ops.structure.CopyField  {src: image, dst: target}
    # ... the seeded GaussNoise Compose, as above
```

### What you may change

The degradation (a blur, a downsample, a JPEG round-trip — the runnables do not know which one ran), the
dataset, the raster, the scaling op as long as both halves end in the range `data_range` declares. Not the
ordering rule: a geometric op below the copy unpairs every record while still producing a valid-looking batch.
Not: scaling one half only, or the channels-last `Normalize` below the copy.

---

## 2. `data_range` is this task's `num_classes`

### Context

A classification task sizes its metrics with `num_classes`, resolved at run time and injected into every metric
template. Restoration has no class count, but an equally load-bearing run-level scalar: the span of the target's
values, which every full-reference image metric is defined against. Getting it wrong is silent. Measured on one
batch of `[0, 1]` images: `data_range: 1.0` gives 20.46 dB PSNR, `255.0` gives 68.59 dB on the same tensors — no
error, no warning, a model that looks nearly perfect.

### Decision

`data_range: float = 1.0` is a constructor param on every backend, injected into every metric template through
`build_metric_collection(spec, data_range=self.data_range)`, as a segmentation task injects `num_classes=`.
Metrics are therefore `!lazy:` TEMPLATES, never eager `!class:…()` instances. torchmetrics makes `data_range` a
required argument of `PeakSignalNoiseRatio`, so a template that never received one fails to BUILD instead of
scoring against an inferred range.

### Consequences

* **Only a template that DECLARES the dimension gets it.** Of the seven full-reference image metrics,
  `PeakSignalNoiseRatio` requires `data_range`, `StructuralSimilarityIndexMeasure` and
  `MultiScaleStructuralSimilarityIndexMeasure` take it, and `ErrorRelativeGlobalDimensionlessSynthesis`,
  `RootMeanSquaredErrorUsingSlidingWindow`, `SpectralAngleMapper` and `UniversalImageQualityIndex` do not: a
  blanket flow of every dimension into every template broke the whole collection as soon as one of the last four
  was wired. `matrainer.torch.metrics._sizing_kwargs` filters twice: the target must declare the parameter, and
  must not already have pinned it.
* **The injection is a FLOOR, not an override:** a template writing its own `data_range: 2.0` keeps it
  (`tests/test_restorers.py::test_a_template_that_pins_its_own_data_range_keeps_it`).
* The declaration check is `inspect.signature`, deliberately not `confluid.accepts_key`: every torchmetrics
  metric takes `**kwargs` and then rejects what it does not know, so `accepts_key` answers yes for all of them.

### Example

```yaml
data_range: 1.0

val_metrics:
  sam: !lazy:torchmetrics.image.SpectralAngleMapper   # takes no data_range — and is left alone
```

### What you may change

The value, per run. Not: a metric's scale passed twice (here and on the template), or a blanket flow of every
dimension into every template.

---

## 3. Learned and classical models share ONE slot

### Context

This project's predecessor was a `denoise(signal, method=...)` dispatcher over four libraries. Its classical
methods (BM3D, spectral gating) and its learned ones (DnCNN, DRUNet, SwinIR) were separate code paths with no
metric at either end, so it could not answer the question a user has: *which of these is better on my data?*

### Decision

`DeepInvModel` wraps deepinv's zoo behind one closed `arch:` Literal spanning both kinds: the learned nets and
the classical algorithms, which have zero parameters and wear the `nn.Module` interface anyway. Both go in the
same `model:` slot.

Three facts about the zoo are ENCODED rather than restated per architecture, because deepinv ships no factory
and a per-architecture table would be a second description a release could outdate:

1. **The channel knob has five names** (`in_channels` / `in_nc` / `in_chans` / `img_channels` / `channels`, and
   none on the classical ones), so one declared knob is translated by inspecting the target's signature.
2. **`sigma` is a MODEL knob**, because only the architecture decides whether it matters: `drunet`, `bm3d`, `tv`
   and `tgv` require it, `dncnn` and `unet` are blind. It is passed POSITIONALLY: the zoo agrees on the
   argument's position (`Denoiser.forward(x, sigma)`), not its name (`TVDenoiser` calls it `ths`).
3. **`pretrained` defaults to `None`**, unlike deepinv's own `"download"`: a training project must not silently
   start from somebody else's weights.

### Consequences

* **`distilaide evaluate` scores BM3D and a trained DnCNN through the same PSNR/SSIM path**, on the same data,
  into the same tracker. That comparison is the reason both live in one slot.
* **`task: fit` over a parameter-free model is refused BY NAME on every backend**, pointing at `evaluate`
  (`RestorationBase._require_a_trainable_model`). Without it torch reports "optimizer got an empty parameter
  list" several frames from the `arch:` line that caused it. The refusal is TASK-scoped, never model-scoped:
  the same object is right for an evaluation, and a run refused by one backend and accepted by another would
  make the cross-backend comparison a lie.

### Example

```yaml
# the same slot, the same evaluate path, two very different models
model: !lazy:distilaide.DeepInvModel {arch: dncnn}              # trains
model: !lazy:distilaide.DeepInvModel {arch: bm3d, sigma: 0.1}   # evaluates only
```

### What you may change

Add an architecture by extending the Literal and the class-name table (`_ARCH_CLASS_NAMES`); the knob
translation follows from inspection. Not: the classical models in a second slot or a second class — that
recreates the predecessor's two code paths.

---

## 4. A restoration metric is ACCUMULATED, never averaged per batch

### Context

A backend whose engine owns the loop gets stateful metrics for free (`update()` per batch, `compute()` once). A
backend whose loop is written out sees one batch at a time, and the obvious shape — `fn(preds, target)` averaged
over the epoch — is available and wrong.

### Decision

Every backend `update()`s per batch and `compute()`s once at epoch end.

### Consequences

* PSNR is a LOGARITHM of a mean squared error, so the mean of per-batch PSNRs is not the PSNR of the split.
  Measured on four ragged batches: accumulating gives 7.796619, equal to torchmetrics to six decimals and to
  one single batch; the per-batch mean gives 7.771327.
* Accumulating keeps two runs at different batch sizes comparable, and makes the columns of a cross-backend
  table (record 9) mean the same thing.
* Every full-reference image metric is a SCALAR, so nothing is routed around `log_dict`. `scalar_metrics`
  still guards the call, because a config may wire a metric that is not.

### Example

```python
# matrainer.lightning.LightningRunnable, inherited by LightningRestorer (record 11)
def _report_epoch_metrics(self, collection):
    if not isinstance(collection, (Metric, MetricCollection)):
        return
    values = self._reportable(collection.compute())      # ONE reduction, at epoch end
    self.log_dict(scalar_metrics(values))
```

### What you may change

Which metrics a split measures. Not: a loop "simplified" to a per-batch average.

---

## 5. The bare-torch backend is the control experiment

### Context

Every backend claims "swap the runnable, keep the config". A claim like that needs something to falsify it.

### Decision

`TorchRestorer` removes the training FRAMEWORK entirely: `zero_grad` / `backward` / `step` written out, an
explicit device, explicit `model.train()` / `model.eval()`, an explicit `torch.no_grad()` on the eval pass (the
loop itself is `matrainer.torch.TorchLoopRunnable`, record 11) — and the config still does not change.

### Consequences

* Its `!scope:framework=torch` block names the runnable and `device`, nothing else.
* If a knob only worked because Lightning implemented it, this backend is where that shows.
* **What it lacks is on purpose:** no `lightning:` Trainer slot, no framework loggers, no callback protocol, no
  distributed strategy. Multi-GPU is what Lightning is for, and a half-`Trainer` here would be a worse one.
* It has three knobs the others have no equivalent for — `device`, `checkpoint_dir`, `grad_clip` — and a
  `history` `@output`, because a loop that owns its epochs has to accumulate what a `Trainer`'s logger would.
* It must not import Lightning even transitively. `matrainer.lightning`'s package `__init__` runs
  `require("pytorch_lightning")`, so the guard is an AST scan of this module's imports, not a `sys.modules`
  check (`tests/test_restorers.py::test_it_needs_no_training_framework`).

### Example

```yaml
torch: !scope:framework=torch
  runnable: !class:distilaide.TorchRestorer
    device: auto
```

### What you may change

The loop's details (in matrainer). Not: a partial `Trainer` grown here, or a Lightning import.

---

## 6. The shared DnCNN spec — five frameworks, one network

### Context

Four of the eight backends (Keras, TensorFlow, JAX, MLX) have no restoration zoo to reach for: deepinv is
torch-only, `transformers` dropped Flax in v5, nothing publishes MLX denoising weights. A cross-framework
comparison built on zoos could only include the torch backends, and four backends each wrapping whatever their
ecosystem has would compare four different networks and say nothing about the frameworks.

### Decision

Specify ONE architecture — DnCNN, the canonical learned denoiser — in `distilaide/dncnn/spec.py`, and implement
it natively five times (`torch_dncnn.py`, `keras_dncnn.py`, `tensorflow_dncnn.py`, `flax_dncnn.py`,
`mlx_dncnn.py`). The spec owns the constants AND derives `trainable_parameter_count`, so each implementation is
checked against the CLAIM, not against whichever was written first.

### Consequences

* **All five report 57,635 parameters**, also under custom `depth` / `width`. That number is the only thing
  holding them together: different APIs cannot share code, so the layer order is prose.
* **Batch norm averages at one pace** (`spec.BATCH_NORM_UPDATE`, passed by all five): the engines' own defaults differ
  tenfold, which the count does not see, and the slow one scores a short training on averages still near their start
  (`tests/test_dncnn_spec.py::test_batch_norm_averages_at_the_specs_pace_in_every_implementation`).
* **Excluding batch norm's running statistics takes a different mechanism per framework:**

  | framework | how the running stats are excluded |
  |---|---|
  | torch | they are BUFFERS — filter on `requires_grad` |
  | Keras | non-trainable WEIGHTS — read `trainable_weights` |
  | raw TensorFlow | declared `trainable=False` |
  | Flax | `nnx.BatchStat` — a different variable TYPE in one state tree |
  | **MLX** | **the SAME tree as the weights — a NAME filter is the only way** |

* **The residual connection costs nothing:** DnCNN predicts the noise and subtracts it, so approximate identity
  is its cheapest local optimum and a run's first epoch lands on the do-nothing baseline (a training property,
  not an initialization one — measured).
* Two per-framework traps are silent when wrong. MLX filters underscore-prefixed attributes out of
  `parameters()`, so the built network lives in the PUBLIC `net`: as `_model` the optimizer would see an empty
  tree and train nothing, without raising. An nnx attribute first assigned `None` becomes STATIC in Flax's
  pytree, so the lazy build is wrapped in `nnx.data`.
* There is **no size divisor**: DnCNN never changes the spatial size.

### Example

```python
from distilaide.dncnn import spec
from distilaide.dncnn.mlx_dncnn import MlxDnCNN

assert MlxDnCNN().trainable_parameter_count == spec.trainable_parameter_count() == 57_635
```

### What you may change

The constants, the depth, the width — the derivation follows. Not: one implementation drifting, or a sixth that
is not an instance of its framework's own module type.

---

## 7. Every engine reports PSNR, and the vocabularies differ underneath

### Context

PSNR is the field's primary score, and a cross-engine table is worthless without it in every row. No non-torch
engine ships it: `keras.metrics` has no image metric, optax and `mlx.nn` have none, `fastai.metrics` has `mse` /
`mae` / `rmse` / `msle` and nothing scale-aware, and a `transformers.Trainer` computes whatever its
`compute_metrics` hook returns.

### Decision

Four answers, one per engine family, chosen by what each ecosystem provides:

| family | how PSNR is obtained |
|---|---|
| torch (lightning / torch) | `torchmetrics.image.PeakSignalNoiseRatio` — upstream, registered |
| fastai | a **configured alias**, `distilaide.fastai_restorer.PeakSignalNoiseRatio`: a fastai `Metric` holding the shared squared-error accumulator |
| Keras (keras / tensorflow) | a **shim**, `distilaide.keras_restoration.PeakSignalNoiseRatio`, over `keras.ops.psnr`, holding an upstream `MeanSquaredError` |
| owned loops (jax / mlx / huggingface) | `matrainer.metric_functions` — the shared squared-error accumulator |

All four agree to six decimal places on the same arrays, which is what makes one column called `psnr` mean one
thing. Each accumulates and converts once (record 4).

### Consequences

* **The Keras shim and the fastai alias are the two metric classes this project owns.** Neither wraps an
  upstream metric: `keras.ops.psnr` is a FUNCTION, which confluid's `register` (it tags classes) cannot reach,
  and fastai has no PSNR. Each holds an accumulator and converts once — no error arithmetic of its own.
* **The fastai alias** is named `psnr`, not its class name, so it fills the same column as the other engines. It
  is tried BEFORE `fastai.metrics`, and it is why the fastai backend takes a `data_range`. It calls
  `.detach().cpu()` before accumulating: the shared accumulator is numpy-only and `np.asarray` cannot read a
  live accelerator tensor (a CPU-tensor unit test passed while the first MPS run crashed). Pin:
  `tests/test_fastai_psnr.py`.
* **SSIM is deliberately absent from the Keras family.** `keras.ops` has none and the only implementations are
  engine-specific: wiring `tf.image.ssim` would make `--framework tensorflow` compute a metric
  `--framework keras` cannot, from the same config.
* The accumulator lives in matrainer, written once, under that package's rule for metrics an owned loop cannot
  average.

### Example

```python
from matrainer.metric_functions import zero_squared_error, accumulate_squared_error, psnr

totals = zero_squared_error()
for restored, clean in batches:
    accumulate_squared_error(totals, restored, clean)
print(psnr(totals, data_range=1.0))     # one reduction, at the end
```

```yaml
fastai: !scope:framework=fastai
  runnable: !class:distilaide.FastaiRestorer
    metrics: [psnr, mse]      # psnr -> the alias; mse -> fastai.metrics.mse
```

### What you may change

Which metrics a split reports; an alias where an engine lacks a quantity the others report. Not: one engine
given a metric another cannot compute from the same config, an upstream metric wrapped to make it registrable,
or PSNR averaged per batch (record 4).

---

## 8. Swin2SR refuses to train itself, which gives this task's HuggingFace backend a loss slot

### Context

A HuggingFace backend normally registers NO losses: an `AutoModelForImageClassification` /
`…ForSemanticSegmentation` handed `labels=` computes its own loss inside `forward`, so there is nothing a config
could wire. `transformers` 5.x maps exactly ONE architecture for image-to-image
(`MODEL_FOR_IMAGE_TO_IMAGE_MAPPING_NAMES == {"swin2sr": …}`), and it does the opposite:

```
Swin2SRForImageSuperResolution(pixel_values=x, labels=y)
-> NotImplementedError: Training is not supported at the moment
```

### Decision

`HuggingFaceRestorer` gives a `Trainer` SUBCLASS (through matrainer's `_trainer_factory` seam) whose
`compute_loss` pops the target and applies the runnable's own `loss_fn`, and
`FRAMEWORKS["huggingface"].registrations` points at the TORCH loss module.

### Consequences

* This HuggingFace backend has a real `loss_fn` slot, and that is the model's doing, not a design choice. A
  `torch.nn` loss serves it unchanged, so no new registration module was needed.
* **The wrapper's `forward` takes both `images` and `pixel_values`, and declares `labels` only to ignore it.** A
  `Trainer`'s evaluation path calls `model(**inputs)` DIRECTLY, bypassing `compute_loss` (a positional-only
  wrapper died with *"got an unexpected keyword argument 'pixel_values'"* on the first eval), and `Trainer`
  derives `label_names` from the forward SIGNATURE — so declaring the parameter is what routes evaluation back
  through `compute_loss`.
* **Every published Swin2SR checkpoint upscales (x2/x4)**, so a same-size denoising run cannot use pretrained
  weights. The architecture does same-size restoration at `upscale=1` with an empty upsampler, so the backend
  trains from scratch.
* There is no `train_metrics` slot: `compute_metrics` is an evaluation hook, so honouring one would cost a
  second forward pass over the train split every epoch.

### Example

```yaml
huggingface: !scope:framework=huggingface
  runnable: !class:distilaide.HuggingFaceRestorer
    learning_rate: 0.0002
  model: !lazy:distilaide.HuggingFaceRestorationModel
    upscale: 1          # same-size restoration; every published checkpoint upscales
```

### What you may change

The loss, the `TrainingArguments` (a config key WINS over the derived floor), the whole `Trainer` through its
slot. Not: `labels=` passed to the model.

---

## 9. The sweep is an overlay, and the model is a second dimension

### Context

The project's claim is that the config is the program: one file trains under eight engines and only a
`!scope:framework=` block changes. Each backend verified alone does not EXECUTE that claim, and a results table
assembled by hand mixes two model sizes: the torch backends wire the deepinv zoo (a 668K DnCNN) and the rest the
shared 57,635-parameter spec (record 6), so it reads as a ranking of frameworks when its biggest term is the
network.

### Decision

* `examples/sweep/sweep.yaml` is the matrix; `examples/sweep/all_backends.yaml` is an overlay that `include:`s
  the example and adds two things: a `tracker` dimension and one metric vocabulary (`psnr` + `mse`).
* The `!scope:model=dncnn` dimension lives in the **example**, not the overlay, so the shared spec is reachable
  on a default checkout (`--model dncnn`).
* The driver, the experiment naming and the report are `matrainer sweep`'s: both are queries against a tracker
  (matrainer's `docs/architecture.md` record 8).

### Consequences

* **Eleven cells, and both gaps are structural.** No non-torch restoration zoo exists to wrap (record 6). And
  `huggingface` takes no `dncnn`, because of the CALLING CONVENTION: `Trainer.prediction_step` calls
  `model(**inputs)`, and `TorchDnCNN.forward(images)` takes no `pixel_values=` keyword. Measured: it trains,
  then dies on the first eval. The loss is not the obstacle here (record 8).
* **That gap is UNREACHABLE, not merely documented:** the huggingface block is spliced after the top-level
  `dncnn:` one, so `--model dncnn` leaves that row alone.
* **A sweep runs a backend the way a reader would, and that finds what a single verified run hides.**
  `distilaide train --framework tensorflow` died on a default checkout, because the registration import bound
  Keras to the torch engine before `KERAS_BACKEND` was set; the earlier tensorflow number had been taken with
  the variable already exported. The fastai PSNR alias crashed on an accelerator while its CPU unit test passed
  (record 7).
* **No row pins an engine, and that is a result.** Restoration's Keras metrics are `keras.ops.psnr` and a mean
  squared error — no per-pixel scatter through a Python loop — so the keras row runs on whichever engine is
  bound.
* The README's sweep table was read from MLflow after a `--tracker mlflow --epochs 5` sweep with the config
  seeded (record 10): 11 of 11 cells finished.

### Example

```bash
matrainer sweep backends examples/sweep/sweep.yaml --tracker csv --save-dir ./runs --epochs 5
matrainer sweep report csv Thu_Aug_6_2026_1 --save-dir ./runs --all
```

### What you may change

The cells, the shared metric pair, the tracker. Not: an engine asked for a metric another cannot produce from
the same config — that turns a comparison back into a list of runs.

---

## 10. A model seed that restores the RNG reproduces nothing

### Context

A sweep row means something only if it repeats. Two runs of the identical `--framework torch` cell gave 22.7530
and 22.5188 dB. The obvious diagnosis was wrong: the `dncnn` cell was already bit-identical run to run while the
zoo cell was not, and the only difference between them is the MODEL — which reads as "the initialization is the
whole variance, the data order and the noise draw are irrelevant". Both halves of that are false.

### Decision

Two seeds, neither sufficient alone:

1. **`seed:` on a model wrapper calls `torch.manual_seed` when the network is built, and does NOT restore the
   previous state.**
2. **The degradation is wrapped in a one-element `albumentations.Compose` carrying `seed:`.**

### Consequences

* **The measurements are the argument** (PSNR in dB, two runs of the same cell):

  | seeded | run 1 | run 2 | spread |
  |---|---|---|---|
  | nothing | 22.7530 | 22.5188 | 0.234 dB |
  | model, saving+restoring the RNG | 22.1891 | 21.9956 | 0.193 dB |
  | model, leaving the RNG seeded | 22.1058 | 22.1707 | 0.065 dB |
  | model + degradation | **22.1886** | **22.1886** | **0** |

* **The leak is the mechanism.** A save-and-restore seed gives a reproducible MODEL inside a run that is not
  reproducible. The build happens once, before any training randomness is drawn, so seeding there is a
  run-level seed applied at the earliest useful moment; it fixes the loader's shuffle order too.
* **The `dncnn` cell reproduced for that same reason**, not because init is the whole story:
  `TorchDnCNN.solidify` seeds the global RNG and never restores it. A measurement that looks like a clean
  isolation can be an accident of another class's implementation.
* **A bare albumentations transform cannot be seeded.** It builds its RNG from OS entropy and refuses the
  argument: *"Argument(s) 'seed' are not valid for transform GaussNoise"*. Only a `Compose` accepts one, hence
  the one-element Compose in every chain instead of a knob.
* **Two fresh seeded Composes draw identically; one Compose called twice does not** — right for a per-record
  stream: the run reproduces, and every record still gets its own noise.
* Kernel nondeterminism was NOT a factor at this size: CPU and MPS were both non-reproducible before the
  degradation seed and both exact after.

### Example

```yaml
model: !lazy:distilaide.DeepInvModel {arch: dncnn, seed: 0}

preprocess:
  - !class:albumentations.Compose
    seed: 0
    transforms:
      - !class:albumentations.GaussNoise {std_range: [0.1, 0.1], p: 1.0}
```

### What you may change

The seed values. Not: a model seed that restores the RNG state, or a `GaussNoise` moved out of its `Compose` —
each looks tidier and each silently unseeds the run.

---

## 11. Every backend runs on matrainer's trainer bases

### Context

A task project with one merged train / evaluate / test / predict runnable per engine repeats two things: the
machinery (tracker wiring, trainer construction, step skeletons, epoch reporting, sidecars, outputs), which was
40–61% byte-identical across task projects, and the task logic, near-identical across this project's own
engines.

### Decision

The trainer machinery is matrainer's (its `docs/architecture.md` record 9 holds the shape: a neutral
`TrainerRunnable`, a family base pinning the framework types, one machinery base per framework). This project
keeps only its task half, written once for the engine fleet:

| engines | task hooks | matrainer base |
|---|---|---|
| lightning · torch · fastai | `RestorationTorchHooks` (`restoration_torch.py`) | `LightningRunnable` · `TorchLoopRunnable` · `FastaiRunnable` |
| keras · tensorflow | `RestorationKerasHooks` (`restoration_keras.py`) | `KerasRunnable` · `TensorFlowRunnable` |
| huggingface · jax · mlx | `RestorationBase` (`restoration_base.py`, torch-free) | `HuggingFaceRunnable` · `JaxLoopRunnable` · `MlxLoopRunnable` |

A concrete class is that composition plus its own full flat constructor: the confluid introspection surface.

### Consequences

* One task behaviour is one hook implementation, not one copy per engine. The fleet drift tests check "inherits
  the shared base and does not shadow its wiring" (the source scans of `tests/test_restorers.py`).
* matrainer is load-bearing for training: a base change ships with every consumer updated.
* The engine's own vocabulary enters as hooks: the fastai `psnr` alias (record 7), the `compute_loss` `Trainer`
  subclass on `_trainer_factory` (record 8), the squared-error accumulator as the jax / mlx split-state hooks
  (`_new_split_state` / `_score_batch` / `_split_scores`), `l1` written out in `JaxRestorer` because optax ships
  none, the upstream `l1_loss` on MLX.
* `RestorationBase`'s trainable-model gate (record 3) skips a `parameters()` that is not torch's: MLX's has
  another contract.
* Every backend's `evaluate` scores the VAL split.

### Example

```python
@configurable(task="restoration", role="trainer", framework="torch")
class LightningRestorer(RestorationTorchHooks, LightningRunnable):
    def __init__(self, model, train_set=None, ..., data_range=1.0):
        super().__init__(model=model, train_set=train_set, ...)  # shared slots
        self.data_range = float(data_range)                      # task-specific state
```

### What you may change

Hook implementations and task state; the concrete signature (it is the config surface). Not: shadowing the
inherited machinery (`_build_trainer` / `_live_trackers` / `_run_eval` / `_report_epoch_metrics`) — extend
through the hooks, or change the base in matrainer with every consumer updated in the same change.

---

## 12. A run's output wiring is the `trackers` constructor slot

### Context

The trackers ARE a run's metric sinks and its provenance store: Lightning adapts each one through
`matrainer.lightning.TrackerLogger`, and the other backends call matrainer's tracking functions. The obvious
shape, a post-construction attribute, silently breaks YAML. confluid broadcasts a LIST onto a slot only when the
slot's ANNOTATION admits one, so as an attribute a `trackers: [...]` key does nothing. Every unit test still
passes, because the tests assign `.trackers` in Python.

### Decision

`trackers` is a constructor param of every concrete backend, annotated
`Optional[Union[Partial[Tracker], Iterable[Partial[Tracker]]]]`, and stored VERBATIM. There is no `logger:`
slot: framework loggers are not a second output path.

### Consequences

* Normalizing in `__init__` would iterate the value, and a deferred `Fluid` is not iterable. So normalizing
  waits for matrainer's `_live_trackers()`, which flows the slot ONCE and writes the result back. A `Fluid`
  flowed twice would be built twice: two MLflow runs for one training run.
* The slot is declared on `matrainer.runnable.TrainerRunnable`, but each concrete restates it in its own flat
  `__init__`, because that signature is what introspection reads (record 11).

### Example

```yaml
trackers:
  - !class:matrainer.MlflowTracker
    experiment_name: gaussian_denoising
  - !class:matrainer.CsvTracker
    save_dir: ./runs
```

### What you may change

Add a tracker kind. Do not move `trackers` off the constructor, narrow it to a bare `List`, normalize it in
`__init__`, or add a `logger:` slot. Pins: `tests/test_restorers.py::test_trackers_is_a_constructor_param`,
`tests/test_restorers.py::test_the_constructor_stores_trackers_verbatim`.
