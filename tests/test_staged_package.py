"""A deepinv denoiser as a model package with stages: the shipped graph, run end to end.

A small DnCNN with random weights stands in for a trained denoiser. What is checked is what an analysis relies on:
the package prepares a picture exactly as the training example prepares the model's input (without its noise), the
frames take the network's 192x192 picture back to the stored one, and the feature map and the restored picture are
the trained network's own.
"""

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("deepinv")

from matrainer.model_package import PackageModel  # noqa: E402
from matrainer.model_stages import AnalysisModel, ModelStage, stage_space_id  # noqa: E402
from recordstream import Stream  # noqa: E402
from recordstream.frames import frames_of  # noqa: E402

from distilaide.deepinv_model import DeepInvModel  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]
_GRAPH = _ROOT / "distilaide" / "graphs" / "deepinv_denoiser.model.yaml"
_SLOT = "flow.restore.op.model.checkpoint_path"

# A small DnCNN: 4 layers of 8 channels. Its middle layer is layer 2, the ReLU after its second convolution.
_SMALL: Dict[str, Any] = {
    "flow.restore.op.model.depth": 4,
    "flow.restore.op.model.nf": 8,
    "flow.restore.op.taps": {"feature_map": "restorer.nl_list.1"},
    "flow.restore.op.device": "cpu",
}


@pytest.fixture(scope="module")
def trained() -> DeepInvModel:
    # seed 1, where the graph's model builds with seed 0: weights that did not load would give another answer.
    model = DeepInvModel(arch="dncnn", in_channels=3, depth=4, nf=8, seed=1)
    model.solidify()
    return model.eval()


@pytest.fixture(scope="module")
def package(tmp_path_factory: pytest.TempPathFactory, trained: DeepInvModel) -> str:
    folder = tmp_path_factory.mktemp("staged")
    weights = folder / "denoiser.pt"
    torch.save(trained.state_dict(), weights)
    example = (_ROOT / "examples" / "package_deepinv.yaml").read_text()
    declared = yaml.safe_load(example[example.index("  stages:") :].replace("  stages:", "stages:", 1))["stages"]
    return PackageModel(
        graph=str(_GRAPH), weights={_SLOT: str(weights)}, output_dir=str(folder / "package"), stages=declared
    ).run()


def _record() -> Dict[str, Any]:
    """A photo as stored: 48 high, 64 wide, RGB."""
    return {"image": np.random.default_rng(0).integers(0, 255, (48, 64, 3), dtype=np.uint8)}


def test_the_example_declares_the_stages_the_graph_gives(package: str) -> None:
    stages = AnalysisModel(package).stages()
    assert list(stages) == ["model_input", "feature_map", "output"]
    assert {name: stages[name].type for name in stages} == {
        "model_input": "Image",
        "feature_map": "FeatureMap",
        "output": "Image",
    }
    assert [stages[name].step for name in stages] == ["tensor", "restore", "restore"]
    assert [stages[name].entry for name in stages] == ["model_input", "feature_map", "restored"]
    assert all(stages[name].per == "record" and stages[name].frame == "model" for name in stages)
    assert stages["feature_map"].more == {"stride": 1}


def test_the_picture_is_prepared_as_the_training_example_prepares_it(package: str) -> None:
    """The training example's own `preprocess`, run as written, keeps the clean half of its pair under `target`:
    the picture prepared for the model before the noise is added to `image`."""
    import confluid

    record = _record()
    handed = AnalysisModel(package, overrides=_SMALL).transform(record, to="model_input")
    preprocess = confluid.load(str(_ROOT / "examples" / "train_dncnn_denoising.yaml"))["preprocess"]
    (prepared,) = list(Stream(source=[dict(record)], ops=preprocess))
    clean, noisy = (np.asarray(prepared[key].detach().numpy()) for key in ("target", "image"))
    assert tuple(handed.shape) == (3, 192, 192)
    assert np.allclose(np.asarray(handed), clean, atol=1e-6)
    assert not np.allclose(np.asarray(handed), noisy, atol=1e-2), "the noise is the training pairs', not the input's"
    assert record["image"].shape == (48, 64, 3), "the stored picture is left as it was"


def test_the_frames_take_the_networks_picture_back_to_the_stored_one(package: str) -> None:
    out = ModelStage(path=package, to="model_input", overrides=_SMALL)(_record())
    assert out is not None
    assert frames_of(out).into("model") == pytest.approx((192 / 64, 192 / 48, 0.0, 0.0))


def test_the_feature_map_and_the_restored_picture_are_the_trained_networks_own(
    package: str, trained: DeepInvModel
) -> None:
    record = _record()
    model = AnalysisModel(package, overrides=_SMALL)
    handed = torch.as_tensor(np.asarray(model.transform(record, to="model_input")))[None]
    network: Any = trained.restorer  # deepinv's DnCNN: its layers, by hand
    with torch.no_grad():
        middle = network.nl_list[1](network.conv_list[0](network.nl_list[0](network.in_conv(handed))))[0].numpy()
        restored = trained(handed)[0].permute(1, 2, 0).numpy()  # channels last, as the prediction is stamped
    feature_map = np.asarray(model.transform(record, to="feature_map"))
    assert feature_map.shape == (8, 192, 192) and np.allclose(feature_map, middle, rtol=1e-5, atol=1e-6)
    output = np.asarray(model.transform(record))
    assert output.shape == (192, 192, 3) and np.allclose(output, restored, rtol=1e-5, atol=1e-6)


def test_the_feature_map_can_be_differentiated_with_respect_to_the_picture(package: str) -> None:
    """The graph writes no `raw`: the network's output is the restored picture, so the one gradient path is the
    feature map's. The prediction is stamped as an array and keeps no gradients."""
    model = AnalysisModel(package, overrides=_SMALL)
    assert model.gradient_paths() == [("model_input", "feature_map")]
    picture = model.transform(_record(), to="model_input").clone().requires_grad_()
    model.forward(picture[None], to="feature_map").sum().backward()
    assert picture.grad is not None and picture.grad.shape == picture.shape and float(picture.grad.abs().sum()) > 0
    with pytest.raises(ValueError, match="keeps no gradients"):
        model.forward(picture[None], to="output")


def test_the_pictures_space_does_not_depend_on_the_network(package: str) -> None:
    other_net = {**_SMALL, "flow.restore.op.model.nf": 16}
    assert stage_space_id(package, "model_input", _SMALL) == stage_space_id(package, "model_input", other_net)
    assert stage_space_id(package, "feature_map", _SMALL) != stage_space_id(package, "feature_map", other_net)
