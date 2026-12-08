"""Tests for binary semantic and instance-embedding UNetV3."""

import numpy as np
import pytest
import torch
from PIL import Image

from src.model import InstanSegModel, UNetV3, UNetV3Loss, UNetV3Output
from src.model.utils import load_config


def test_unet_v3_random_512_input_and_foreground_only_clustering():
    """The two heads preserve 512x512 size and clustering uses only foreground."""
    model = UNetV3(in_channels=1, channels=(4, 8)).eval()
    with torch.no_grad():
        model.semantic_head.weight.zero_()
        model.semantic_head.bias.fill_(1.0)
        model.embedding_head.weight.zero_()
        model.embedding_head.bias.zero_()
        outputs = model(torch.rand(1, 512, 512))
        semantic = model.predict_classes(torch.rand(1, 512, 512))
        instances = model.predict_instances(torch.rand(1, 32, 32), cluster_eps=0.5)

    assert outputs.semantic_logits.shape == (1, 1, 512, 512)
    assert outputs.embeddings.shape == (1, 4, 512, 512)
    assert semantic.shape == (1, 512, 512)
    assert set(torch.unique(semantic).tolist()) == {1}
    assert instances.shape == (1, 32, 32)
    assert torch.equal(instances > 0, torch.ones_like(instances, dtype=torch.bool))
    assert set(torch.unique(instances).tolist()) == {1}


def test_unet_v3_pads_non_divisible_shapes_and_crops_outputs():
    """Unusual source dimensions remain aligned through the U-Net skip paths."""
    model = UNetV3(
        in_channels=1,
        channels=(4, 8, 16, 32, 64),
        embedding_dim=6,
    ).eval()

    with torch.no_grad():
        outputs = model(torch.rand(1, 1, 29, 35))

    assert outputs.semantic_logits.shape == (1, 1, 29, 35)
    assert outputs.embeddings.shape == (1, 6, 29, 35)


def test_unet_v3_discriminative_loss_ignores_background_embeddings():
    """Background pixels affect BCE but receive no embedding-loss gradients."""
    logits = torch.zeros((1, 1, 8, 8), requires_grad=True)
    embeddings = torch.randn((1, 4, 8, 8), requires_grad=True)
    labels = torch.zeros((1, 8, 8), dtype=torch.int64)
    labels[:, 1:4, 1:4] = 100
    labels[:, 4:7, 4:7] = 900
    labels[:, 0, 0] = -1

    loss_fn = UNetV3Loss()
    loss = loss_fn(UNetV3Output(logits, embeddings), labels)
    loss.backward()

    assert torch.isfinite(loss)
    assert embeddings.grad is not None
    assert torch.count_nonzero(embeddings.grad[:, :, labels[0] == 0]) == 0
    assert torch.count_nonzero(embeddings.grad[:, :, labels[0] > 0]) > 0
    assert logits.grad is not None
    assert set(loss_fn.last_components) == {
        "semantic_loss",
        "variance_loss",
        "distance_loss",
        "regularization_loss",
        "loss",
    }


def test_unet_v3_loss_handles_empty_instances_and_validates_embedding_shape():
    """All-background masks produce a differentiable semantic-only objective."""
    logits = torch.zeros((1, 1, 4, 4), requires_grad=True)
    embeddings = torch.randn((1, 3, 4, 4), requires_grad=True)
    labels = torch.zeros((1, 4, 4), dtype=torch.int64)
    loss = UNetV3Loss(embedding_dim=3)(
        UNetV3Output(logits, embeddings), labels
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert torch.count_nonzero(embeddings.grad) == 0
    with pytest.raises(ValueError, match="embeddings"):
        UNetV3Loss(embedding_dim=4)(
            UNetV3Output(logits, embeddings), labels
        )

def test_unet_v3_config_supports_loss_section_and_flat_overrides():
    """Embedding dimensions and objective parameters are configurable."""
    assert load_config()["unet_v3_loss"]["embedding_dim"] == 4
    config = load_config(
        overrides={
            "model_name": "unet_v3",
            "embedding_dim": 8,
            "variance_weight": 2.0,
            "unet_v3_loss": {"delta_distance": 2.0},
        }
    )

    assert config["unet_v3_loss"]["embedding_dim"] == 8
    assert config["unet_v3_loss"]["variance_weight"] == 2.0
    assert config["unet_v3_loss"]["delta_distance"] == 2.0


def test_unet_v3_facade_trains_evaluates_and_visualizes(tmp_path, monkeypatch):
    """The training facade preserves instance targets through its full run path."""
    import src.model.model as model_module

    data_dir = tmp_path / "data"
    for split in ("train", "val", "test"):
        image_dir = data_dir / split / "images"
        mask_dir = data_dir / split / "masks"
        image_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)
        image = np.full((32, 32), 120, dtype=np.uint8)
        mask = np.zeros((32, 32), dtype=np.uint16)
        mask[5:16, 5:16] = 40001
        mask[16:27, 16:27] = 50002
        Image.fromarray(image).save(image_dir / "sample.png")
        Image.fromarray(mask).save(mask_dir / "sample.png")

    monkeypatch.setattr(model_module, "PROJECT_ROOT", tmp_path)
    trainer = InstanSegModel(
        data_dir=str(data_dir),
        experiment_name="unet_v3_integration",
        model_name="unet_v3",
        imgsz=32,
        batch_size=1,
        epochs=1,
        warmup_epochs=0,
        num_workers=0,
        input_channels=1,
        dim_in=1,
        unet_channels=[4, 8],
        embedding_dim=3,
        save_visualizations=True,
        visualization_samples=1,
    )
    history = trainer.train(embedding_dim=4)
    metrics = trainer.eval(subset="test")
    run_dir = tmp_path / "runs" / "unet_v3_integration"

    assert len(history) == 1
    assert isinstance(trainer.model, UNetV3)
    assert trainer.model.embedding_dim == 4
    assert (run_dir / "checkpoints" / "best.pt").is_file()
    assert {"precision", "recall", "f1", "iou"} <= set(metrics)
    assert (run_dir / "visualizations" / "test" / "metadata.json").is_file()
