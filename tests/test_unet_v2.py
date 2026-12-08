"""Unit and integration tests for the UNetV2 model, preprocessing, and loss."""

import numpy as np
import pytest
import torch
from PIL import Image
from scipy import ndimage
from torch.utils.data import DataLoader

from src.dataset import Segmentation_Dataset, build_unet_v2_targets, collate_fn
from src.model import (
    InstanSegModel,
    UNetV2,
    UNetV2Loss,
    eval_unet_v2_epoch,
)
from src.model.utils import load_config


def _brute_force_eroded_targets(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reference per-instance 3x3 erosion implementation directly from the spec."""
    kernel = np.ones((3, 3), dtype=bool)
    semantic = np.zeros_like(mask, dtype=np.int32)
    layer_map = np.zeros_like(mask, dtype=np.int32)
    for inst_id in np.unique(mask):
        if inst_id <= 0:
            continue
        m0 = mask == inst_id
        m1 = ndimage.binary_erosion(m0, structure=kernel, border_value=0)
        m2 = ndimage.binary_erosion(m1, structure=kernel, border_value=0)
        m3 = ndimage.binary_erosion(m2, structure=kernel, border_value=0)
        l1 = m0 & ~m1
        l2 = m1 & ~m2
        l3 = m2 & ~m3
        semantic[m3] = 1
        semantic[l1 | l2 | l3] = 2
        layer_map[l1] = 1
        layer_map[l2] = 2
        layer_map[l3] = 3
    return semantic, layer_map


def test_unet_v2_model_dimensions_512x512():
    """UNetV2 maps (B, 512, 512) inputs to (B, 3, 512, 512) logits and (B, 512, 512) classes."""
    model = UNetV2(in_channels=1, channels=(4, 8, 16, 32, 64))
    model.eval()
    inputs_3d = torch.rand(2, 512, 512)
    inputs_4d = inputs_3d.unsqueeze(1)

    with torch.no_grad():
        logits_from_3d = model(inputs_3d)
        logits_from_4d = model(inputs_4d)
        probs = model.predict_probabilities(inputs_3d)
        preds = model.predict_classes(inputs_3d)

    assert logits_from_3d.shape == (2, 3, 512, 512)
    assert logits_from_4d.shape == (2, 3, 512, 512)
    assert torch.allclose(logits_from_3d, logits_from_4d)
    assert probs.shape == (2, 3, 512, 512)
    assert torch.allclose(probs.sum(dim=1), torch.ones(2, 512, 512), atol=1e-5)
    assert preds.shape == (2, 512, 512)
    assert set(torch.unique(preds).tolist()) <= {0, 1, 2}


def test_build_unet_v2_targets_matches_per_instance_erosion_reference():
    """Vectorized target builder matches per-instance 3x3 erosion on touching/small instances."""
    mask = np.zeros((32, 32), dtype=np.uint16)
    # Large instance with interior (11x11 -> M3 is 5x5).
    mask[2:13, 2:13] = 50000
    # Touching large instance (10x10 -> M3 is 4x4).
    mask[2:12, 13:23] = 65535
    # Small instance without interior after 2 erosions (4x4 -> M2 empty).
    mask[18:22, 4:8] = 3
    # Tiny 1x2 instance -> all outermost border layer.
    mask[25, 25:27] = 9

    semantic, layer_map = build_unet_v2_targets(mask, border_thickness=3)
    ref_semantic, ref_layer_map = _brute_force_eroded_targets(mask)

    assert np.array_equal(semantic, ref_semantic)
    assert np.array_equal(layer_map, ref_layer_map)
    assert set(np.unique(semantic).tolist()) == {0, 1, 2}
    # Touching interface columns 12 and 13 are outermost border layer 1.
    assert np.all(layer_map[2:12, 12] == 1)
    assert np.all(layer_map[2:12, 13] == 1)

    # Default border_thickness=2 produces layers {0, 1, 2} and no interior for 4x4.
    sem_2, lay_2 = build_unet_v2_targets(mask)
    assert set(np.unique(lay_2).tolist()) == {0, 1, 2}
    assert np.all(sem_2[18:22, 4:8] == 2)


def test_unet_v2_loss_spatial_weights_and_gradients():
    """UNetV2Loss applies 1.0/0.85/0.75 border weights to focal and class-2 Dice."""
    logits = torch.zeros((1, 3, 12, 12), dtype=torch.float32, requires_grad=True)
    mask = torch.zeros((1, 12, 12), dtype=torch.int32)
    mask[0, 1:11, 1:11] = 1

    loss_fn = UNetV2Loss(
        focal_weight=1.0,
        dice_weight=1.0,
        gamma=2.0,
        border_layer_weights=(1.0, 0.85),
    )
    loss = loss_fn(logits, mask)
    loss.backward()

    assert torch.isfinite(loss)
    assert logits.grad is not None
    assert torch.count_nonzero(logits.grad) > 0

    # Verify exact focal + weighted Dice value against manual calculation.
    semantic, layer_map = build_unet_v2_targets(mask, border_thickness=2)
    weights = torch.ones((1, 12, 12), dtype=torch.float32)
    weights[layer_map == 1] = 1.0
    weights[layer_map == 2] = 0.85

    p = 1.0 / 3.0
    expected_focal = (((1.0 - p) ** 2.0) * (-np.log(p)) * weights).mean().item()
    t1 = (semantic == 1).float()
    t2 = (semantic == 2).float()
    eps = 1e-6
    expected_dice_1 = 1.0 - (2.0 * (p * t1).sum() + eps) / ((p + t1).sum() + eps)
    expected_dice_2 = 1.0 - (2.0 * (weights * p * t2).sum() + eps) / (
        (weights * (p + t2)).sum() + eps
    )
    expected_dice = 0.5 * (expected_dice_1 + expected_dice_2).item()

    assert loss_fn.last_components["focal_loss"] == pytest.approx(expected_focal, rel=1e-5)
    assert loss_fn.last_components["dice_loss"] == pytest.approx(expected_dice, rel=1e-5)
    assert loss.item() == pytest.approx(expected_focal + expected_dice, rel=1e-5)


def test_unet_v2_dataset_and_dataloader_preprocess_and_augment():
    """Dataset grayscales, resizes to 512x512, normalizes to [0, 1], and outputs BxHxW batches."""
    rgb_image = np.random.randint(20, 230, size=(120, 160, 3), dtype=np.uint8)
    mask = np.zeros((120, 160), dtype=np.uint16)
    mask[20:70, 30:90] = 12345
    mask[20:70, 90:140] = 54321

    train_dataset = Segmentation_Dataset(
        [rgb_image, rgb_image],
        [mask, mask],
        size=(512, 512),
        dim_in=1,
        random_seed=42,
        mode="train",
        augmentation_type="minimal",
        channel_invariant=True,
        target_mode="unet_v2",
    )
    # Preprocessing happens when storing in RAM before __getitem__.
    assert train_dataset.X[0].shape == (512, 512)
    assert train_dataset.X[0].dtype == np.float32
    assert float(train_dataset.X[0].min()) >= 0.0
    assert float(train_dataset.X[0].max()) <= 1.0
    assert train_dataset.Y[0].shape == (2, 512, 512)
    assert set(np.unique(train_dataset.Y[0][0]).tolist()) == {0, 1, 2}
    assert set(np.unique(train_dataset.Y[0][1]).tolist()) == {0, 1, 2}

    loader = DataLoader(train_dataset, batch_size=2, collate_fn=collate_fn)
    batch_images, batch_labels, lengths = next(iter(loader))

    assert batch_images.shape == (2, 512, 512)
    assert batch_images.dtype == torch.float32
    assert float(batch_images.min()) >= 0.0
    assert float(batch_images.max()) <= 1.0
    assert batch_labels.shape == (2, 2, 512, 512)
    assert lengths.tolist() == [1, 1]


def test_unet_v2_config_and_end_to_end_facade(tmp_path, monkeypatch):
    """InstanSegModel trains, evaluates, reloads, and saves 1x2 visualizations for unet_v2."""
    import src.model.model as model_module

    cfg = load_config(overrides={"model_name": "unet_v2", "num_classes": 3})
    assert cfg["model"]["focal_weight"] == 1.0
    assert cfg["model"]["dice_weight"] == 1.0
    assert cfg["model"]["focal_gamma"] == 2.0
    assert cfg["model"]["focal_alpha"] is None
    assert cfg["model"]["border_thickness"] == 2
    assert cfg["model"]["border_layer_weights"] == [1.0, 0.85]
    assert cfg["model"]["loss_epsilon"] == pytest.approx(1e-6)

    alpha_cfg = load_config(
        overrides={
            "focal_alpha": [0.25, 1.0, 2.0],
            "loss_epsilon": 1e-5,
        }
    )
    assert alpha_cfg["model"]["focal_alpha"] == [0.25, 1.0, 2.0]
    assert alpha_cfg["model"]["loss_epsilon"] == pytest.approx(1e-5)

    data_dir = tmp_path / "data"
    for split in ("train", "val", "test"):
        img_dir = data_dir / split / "images"
        msk_dir = data_dir / split / "masks"
        img_dir.mkdir(parents=True)
        msk_dir.mkdir(parents=True)
        for index in range(2):
            image = np.full((48, 64, 3), 35 + index * 10, dtype=np.uint8)
            image[6:28, 6:30] = 190
            image[6:28, 30:56] = 210
            mask = np.zeros((48, 64), dtype=np.uint16)
            mask[6:28, 6:30] = 40001
            mask[6:28, 30:56] = 50002
            Image.fromarray(image).save(img_dir / f"{split}_{index}.png")
            Image.fromarray(mask).save(msk_dir / f"{split}_{index}.png")

    monkeypatch.setattr(model_module, "PROJECT_ROOT", tmp_path)

    facade = InstanSegModel(
        data_dir=str(data_dir),
        experiment_name="unet_v2_integration",
        model_name="unet_v2",
        num_classes=3,
        imgsz=64,
        batch_size=2,
        epochs=2,
        warmup_epochs=0,
        num_workers=0,
        input_channels=1,
        dim_in=1,
        unet_channels=[4, 8, 16],
        save_visualizations=True,
        visualization_samples=2,
    )
    history = facade.train()
    eval_metrics = facade.eval(subset="test")

    run_dir = tmp_path / "runs" / "unet_v2_integration"
    assert len(history) == 2
    assert isinstance(facade.model, UNetV2)
    assert (run_dir / "checkpoints" / "best.pt").is_file()
    assert (run_dir / "visualizations" / "test" / "metadata.json").is_file()
    vis_files = sorted((run_dir / "visualizations" / "test").glob("*.png"))
    assert len(vis_files) == 2
    with Image.open(vis_files[0]) as vis_img:
        assert vis_img.size == (3 * 64 + 8, 64 + 24)
    expected_eval_keys = {
        "loss",
        "focal_loss",
        "dice_loss",
        "class_1_precision",
        "class_1_recall",
        "class_1_f1",
        "class_1_accuracy",
        "class_1_iou",
        "class_2_precision",
        "class_2_recall",
        "class_2_f1",
        "class_2_accuracy",
        "class_2_iou",
    }
    assert set(eval_metrics.keys()) == expected_eval_keys
    assert (run_dir / "test_metrics.json").is_file()
    metrics_csv_header = (run_dir / "metrics.csv").read_text(encoding="utf-8").splitlines()[0]
    for column in (
        "train_loss",
        "train_focal_loss",
        "train_dice_loss",
        "val_loss",
        "val_focal_loss",
        "val_dice_loss",
        "class_1_precision",
        "class_1_recall",
        "class_1_f1",
        "class_1_accuracy",
        "class_1_iou",
        "class_2_precision",
        "class_2_recall",
        "class_2_f1",
        "class_2_accuracy",
        "class_2_iou",
    ):
        assert column in metrics_csv_header
    train_log_text = (run_dir / "train.log").read_text(encoding="utf-8")
    assert "focal=" in train_log_text and "dice=" in train_log_text
    assert "class_1(" in train_log_text and "class_2(" in train_log_text

    # Verify eval_unet_v2_epoch also works directly with raw (B, 1, H, W) instance masks.
    raw_metrics = eval_unet_v2_epoch(
        facade.model,
        torch.device("cpu"),
        [(torch.rand(1, 64, 64), torch.zeros((1, 1, 64, 64), dtype=torch.int32))],
        UNetV2Loss(),
    )
    assert set(raw_metrics.keys()) == expected_eval_keys

    reloaded = InstanSegModel(run_dir / "checkpoints" / "best.pt")
    reloaded_metrics = reloaded.eval(subset="test", data_dir=str(data_dir))
    assert reloaded_metrics["loss"] == pytest.approx(eval_metrics["loss"], abs=1e-5)


@pytest.mark.parametrize(
    "deprecated_name",
    [
        "affinity_guided_mlp",
        "dela_net",
        "affinity_guided_recurrent",
        "instanseg_unet",
        "semantic_unet",
        "distance_transform_watershed",
        "learned_distance_watershed",
        "unet_3class_cc",
    ],
)
def test_deprecated_model_types_are_rejected(deprecated_name):
    """Deprecated model types are rejected; only unet_v2 is supported."""
    with pytest.raises(ValueError, match="Unsupported or deprecated model_name"):
        load_config(overrides={"model_name": deprecated_name})
    with pytest.raises(ValueError, match="Unsupported or deprecated model_name"):
        InstanSegModel(model_name=deprecated_name)
