# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the versioning is
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- **The shared DnCNN learns at one pace in every framework:** `KerasDnCNN`, `FlaxDnCNN` and `TensorFlowDnCNN` update
  batch norm's running averages by a tenth per step, as `TorchDnCNN` and `MlxDnCNN` do, instead of a hundredth
  (`spec.BATCH_NORM_UPDATE`). A short training scores better: 40 epochs on 16 pictures end at a PSNR of 22.3 dB instead
  of 19.7 (JAX), 23.0 instead of 21.0 (Keras) and 26.3 instead of 21.2 (TensorFlow). A model trained before loads and
  answers as it did.

### Added
- **The wheel on PyPI tells a coding agent how to use distilaide.** It carries the README and the docs pages as an agent
  skill, at `distilaide/.agents/skills/distilaide/` in the installed package.
- **A JAX or MLX training keeps its model** — `JaxRestorer` and `MlxRestorer` write
  `model.safetensors` into their `checkpoint_dir` after the last epoch, and `FlaxDnCNN` and `MlxDnCNN` read it back
  through `checkpoint_path`. `distilaide[jax]` installs `safetensors`.
- **A deepinv denoiser as a model package with stages** — `distilaide/graphs/deepinv_denoiser.model.yaml` runs the
  denoiser on one record: the picture prepared as the training example prepares the model's input (the same pixels,
  without the noise), the denoiser, and the restored picture; beside them the activations of the network's middle
  layer and the frame the network saw the picture in. `examples/package_deepinv.yaml` writes it as a package
  declaring `model_input`, `feature_map` and `output`, so an analysis reads every record inside the denoiser
  (`matrainer.model_stages.ModelStage`, `to: feature_map`).

## [0.1.0a2] — 2026-11-26

### Changed
- **distilaide requires the newest workspace releases** — confluid 0.5.0 (was `>=0.3.1`), liquifai 0.4.0 (was
  `>=0.3.0`), loggair 0.3.0 (was `>=0.2.0`), recordstream 0.1.0a4 (was `>=0.1.0a2`) and matrainer 0.1.0a3 (was
  `>=0.1.0a1`), in the core and in every extra; the suite is tested against them.
- **The licence is now the PolyForm Noncommercial License 1.0.0** (`LICENSE`, `pyproject.toml`): free for personal, academic and other noncommercial use; commercial use needs a separate licence from the author. It was MIT; the versions released under MIT keep that licence.

## [0.1.0a1] — 2026-09-28

First public pre-release. The surface it ships:

### Backends
- **Eight training engines over one config**, each a runnable class behind its own extra:
  `LightningRestorer` (`[lightning]`, the reference), `TorchRestorer` (`[torch]`, a
  hand-written loop), `FastaiRestorer` (`[fastai]`), `KerasRestorer` (`[keras]`),
  `TensorFlowRestorer` (`[tensorflow]`), `JaxRestorer` (`[jax]`), `MlxRestorer` (`[mlx]`,
  Apple silicon) and `HuggingFaceRestorer` (`[huggingface]`). Each runnable dispatches on
  `task`: `fit` / `evaluate` / `test` / `predict`.
- **Backend-free core:** `import distilaide` loads no ML framework. Touching a backend that is not
  installed raises an `ImportError` naming the extra to install.

### Models
- `DeepInvModel` — deepinv's restoration zoo by `arch`: learned models (DnCNN, DRUNet, SCUNet,
  SwinIR, Restormer, …) and classical ones (BM3D with `[bm3d]`, TV/TGV, wavelet, median,
  bilateral) in the same model slot, so a classical baseline is scored exactly like a trained
  network.
- `HuggingFaceRestorationModel` (Swin2SR).
- The `distilaide.dncnn` package: one DnCNN spec with five native implementations, for comparing
  engines on one network.

### Task, losses and metrics
- Gaussian denoising built from clean images alone: the noisy input is derived from the target by
  ops in the config, so no paired dataset is needed.
- Registered restoration losses and PSNR/SSIM metrics per engine, with per-split metric choices.

### Command line
- `distilaide train | evaluate | predict <config.yaml> [--framework <name>]` and
  `distilaide frameworks`; the same config also runs under `recordstream run`.
