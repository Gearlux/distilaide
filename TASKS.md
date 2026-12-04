# distilaide — backlog

Open work for this project. Cross-cutting / multi-project initiatives live in the
workspace root `TASKS.md`. Completed items are not archived here — git history is the record.

## Degradations

- [ ] **Degradations beyond additive Gaussian noise** (blur, downsample, JPEG) @medium —
  `examples/train_dncnn_denoising.yaml` degrades with `albumentations.GaussNoise` only. Each is an existing
  albumentations transform, so the work is the config surface and the README, not new ops. The huggingface backend
  wants a downsample: Swin2SR's published checkpoints all upscale, so `pretrained: true` is only reachable through
  a super-resolution degradation. Done: an example config per added degradation that trains and scores.
- [ ] **A benchmark config against `deepinv/CBSD68`** (the canonical colour denoising set) @low — none exists in
  `examples/`. Done: a config separate from the fast example that evaluates a model on it.
- [ ] **Random crops instead of a whole-image resize for training** @low — the example resizes (`ConvertToImage`).
  The crop must be joint across the pair, so it goes ABOVE the `CopyField` in the chain. Done: the example's
  `preprocess` crops patches and the pair stays aligned under a test.

## The comparison

- [ ] **Run-to-run reproducibility on keras, tensorflow, jax and mlx** @medium — every model carries a build-time
  `seed:` and every degradation sits in a seeded `Compose` (`tests/test_examples_load.py::TestTheConfigIsSeeded`),
  but two identical runs giving the same score is checked only for `--framework torch`. Each other engine seeds its
  own loop differently (`keras.utils.set_random_seed`, `mx.random.seed`, an explicit `nnx.Rngs`). Done: two
  identical runs per engine give the same validation PSNR, or the engine's gap is stated in the README.

## Defects and drift

- [ ] **`distilaide evaluate examples/train_dncnn_denoising.yaml` (README, first code block) raises** @small @bug —
  `evaluate` runs the `test` task (`VERB_TASKS` in `matrainer.cli`), which needs a `test_set`
  (`ValueError: … .test() requires a 'test_set'.`); the example wires only `train_set` and `val_set`. Done: the
  example wires a `test_set:` (`deepinv/CBSD68`, which the README recommends) or the README command changes, and the
  command runs.
- [ ] **The ordering pins never read the example config** @small @tests — `_example_chain` in
  `tests/test_examples_load.py` rebuilds the example's `preprocess` chain in Python, so
  `test_the_resize_happens_before_the_copy` and `test_both_halves_land_in_the_same_value_range` pass whatever
  `examples/train_dncnn_denoising.yaml` says, and the four channels-last chains are unpinned. Done: the tests load
  the YAML's own chains, every framework block's included.
- [ ] **Five restorer modules restate the closed task set** @low @cleanup —
  `distilaide/{keras,tensorflow,jax,mlx,huggingface}_restorer.py` each write
  `RestorerTask = Literal["fit", "evaluate", "test", "predict"]`, while the lightning, torch and fastai modules
  alias `recordstream.runnable.RunnableTask`. Done: all eight alias `RunnableTask`.
