"""Focused tests for dataset preprocessing, training utilities, and Kaggle staging."""

import json
import numpy as np
import pytest
import torch

import kaggle_train
from src.dataset.augmentations import Augmentations
from src.dataset.dataset import Segmentation_Dataset, collate_fn
from src.dataset.utils import load_dataset_splits
from src.model.train import train_epoch
from src.model.utils import load_config


def test_configuration_rejects_unsupported_optimizer():
    """Unknown optimizer names fail configuration validation."""
    with pytest.raises(ValueError, match="optimizer.type"):
        load_config(overrides={"optimizer_type": "RMSprop"})


def test_training_accumulation_updates_final_partial_group():
    """A final incomplete accumulation group uses its actual group size."""
    model = torch.nn.Conv2d(1, 1, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    batches = [
        (torch.ones(1, 1, 1), torch.ones(1, 1, 1))
        for _ in range(5)
    ]
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)

    mean_loss, _ = train_epoch(
        model,
        torch.device("cpu"),
        torch.utils.data.DataLoader(batches, batch_size=1),
        lambda outputs, targets: ((outputs - targets) ** 2).mean(),
        optimizer,
        accumulation_steps=2,
    )

    assert mean_loss == pytest.approx(1.0)
    assert model.weight.item() == pytest.approx(2.0)


def test_dataset_preloads_and_collates_padded_instance_masks():
    """Dataset access returns normalized tensors and contiguous instance IDs."""
    image = np.arange(24 * 24, dtype=np.uint8).reshape(24, 24)
    mask = np.zeros((24, 24), dtype=np.int32)
    mask[5:12, 5:12] = 8
    dataset = Segmentation_Dataset(
        [image],
        [mask],
        metadata=[{"image_modality": "phase-contrast"}],
        size=(32, 32),
        dim_in=1,
        channel_invariant=True,
        random_seed=42,
        mode="test",
    )

    batch_images, batch_masks, lengths = collate_fn([dataset[0]])

    assert batch_images.shape == (1, 1, 32, 32)
    assert batch_masks.shape == (1, 1, 32, 32)
    assert batch_masks.dtype == torch.int32
    assert lengths.dtype == torch.int32
    assert set(torch.unique(batch_masks).tolist()) <= {0, 1}


def test_semantic_dataset_binarizes_every_nonzero_mask_value():
    """Semantic preprocessing maps all nonzero instance IDs to foreground."""
    image = np.zeros((16, 16), dtype=np.uint8)
    mask = np.zeros((16, 16), dtype=np.int32)
    mask[2:6, 2:6] = 8
    mask[8:12, 8:12] = -1
    dataset = Segmentation_Dataset(
        [image],
        [mask],
        common_transforms=False,
        size=(16, 16),
        dim_in=1,
        mode="test",
        binarize_masks=True,
    )

    _, binary_mask = dataset[0]

    assert set(torch.unique(binary_mask).tolist()) <= {0, 1}
    assert torch.all(binary_mask[0, 2:6, 2:6] == 1)
    assert torch.all(binary_mask[0, 8:12, 8:12] == 1)


def test_optional_paired_augmentations_preserve_label_geometry():
    """Perspective, Kornia, and stain processing preserve image tensor layout."""
    image = torch.rand(3, 32, 32)
    labels = torch.zeros(1, 32, 32, dtype=torch.int32)
    labels[:, 8:24, 8:24] = 4
    augmenter = Augmentations(shape=(32, 32), dim_in=3, random_seed=42)

    perspective_image, perspective_labels = augmenter.perspective(
        image, labels, amount=0.2
    )
    kornia_image, _ = augmenter.kornia_base_augmentations(image, labels)
    stain_image, _ = augmenter.normalize_HE_stains(
        image * 255,
        labels,
        amount=0,
        metadata={"image_modality": "Brightfield"},
    )

    assert perspective_image.shape == image.shape
    assert perspective_labels.shape == labels.shape
    assert set(torch.unique(perspective_labels).tolist()) <= {0, 4}
    assert kornia_image.shape == image.shape
    assert stain_image.shape == image.shape
    assert torch.isfinite(stain_image).all()


def test_pth_reader_requires_all_declared_splits(tmp_path, monkeypatch):
    """The serialized dataset reader preloads explicit train/val/test items."""
    image = np.zeros((8, 8), dtype=np.uint8)
    mask = np.zeros((8, 8), dtype=np.int32)
    sample = {
        "image": image,
        "cell_masks": mask,
        "image_modality": "phase-contrast",
    }
    dataset_path = tmp_path / "cells.pth"
    monkeypatch.setenv("INSTANSEG_DATASET_PATH", str(tmp_path))
    torch.save({"train": [sample], "val": [sample], "test": [sample]}, dataset_path)

    splits = load_dataset_splits(
        {
            "data_dir": str(dataset_path),
            "seed": 42,
            "train_data_ratio": 1.0,
            "source_dataset": ["all"],
        }
    )

    assert all(len(splits[split][0]) == 1 for split in ("train", "val", "test"))
    assert splits["train"][0][0].shape == (8, 8)


def test_kaggle_staging_copies_only_notebook_and_metadata(tmp_path):
    """Local staging validates notebook code and never copies credentials."""
    notebook_path = tmp_path / "training_kernel.ipynb"
    notebook_path.write_text(
        json.dumps(
            {
                "nbformat": 4,
                "cells": [
                    {
                        "cell_type": "code",
                        "source": ["print('training')"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    metadata_path = tmp_path / "source-metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "id": "sample-owner/sample-model",
                "dataset_sources": ["owner/dataset"],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "kaggle_token.txt").write_text("not copied", encoding="utf-8")
    upload_dir = tmp_path / "upload"

    staged_metadata = kaggle_train.stage_kernel(
        upload_dir, notebook_path, metadata_path
    )

    assert sorted(path.name for path in upload_dir.iterdir()) == [
        "kernel-metadata.json",
        "training_kernel.ipynb",
    ]
    assert json.loads(staged_metadata.read_text(encoding="utf-8"))["code_file"] == (
        "training_kernel.ipynb"
    )


def test_kaggle_staging_rejects_non_notebook_json(tmp_path):
    """Invalid nbformat inputs fail before any upload is attempted."""
    notebook_path = tmp_path / "training_kernel.ipynb"
    notebook_path.write_text("{}", encoding="utf-8")
    metadata_path = tmp_path / "kernel-metadata.json"
    metadata_path.write_text(
        json.dumps({"id": "owner/kernel", "dataset_sources": ["owner/data"]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="nbformat 4"):
        kaggle_train.stage_kernel(tmp_path / "stage", notebook_path, metadata_path)


def test_kaggle_refuses_existing_kernel(monkeypatch):
    """A configured kernel slug must not be pushed again as a new version."""
    csv_output = "ref,title\nowner/new-kernel,New kernel\n"
    monkeypatch.setattr(
        kaggle_train,
        "run_kaggle_command",
        lambda *_args, **_kwargs: type(
            "Result",
            (),
            {"stdout": csv_output},
        )(),
    )

    with pytest.raises(RuntimeError, match="Refusing to add a version"):
        kaggle_train.ensure_kernel_is_new({}, "owner/new-kernel")


def test_kaggle_allows_absent_kernel(monkeypatch):
    """An unused kernel slug passes the pre-push existence check."""
    monkeypatch.setattr(
        kaggle_train,
        "run_kaggle_command",
        lambda *_args, **_kwargs: type(
            "Result",
            (),
            {"stdout": "ref,title\n"},
        )(),
    )

    kaggle_train.ensure_kernel_is_new({}, "owner/new-kernel")


def test_kaggle_notebook_validation_rejects_invalid_python(tmp_path):
    """Notebook code cells are syntax-checked before staging."""
    notebook_path = tmp_path / "training_kernel.ipynb"
    notebook_path.write_text(
        json.dumps(
            {
                "nbformat": 4,
                "cells": [
                    {
                        "cell_type": "code",
                        "source": ["def broken(:\n", "    pass\n"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid Python in notebook cell"):
        kaggle_train.validate_notebook(notebook_path)


def test_kaggle_status_404_is_reported_as_missing_session(monkeypatch):
    """A missing session is distinguishable from other Kaggle CLI errors."""
    def raise_not_found(*_args, **_kwargs):
        raise RuntimeError(
            "Kaggle command failed with exit code 1: "
            "404 Client Error: Not Found for GetKernelSessionStatus"
        )

    monkeypatch.setattr(kaggle_train, "run_kaggle_command", raise_not_found)

    assert kaggle_train.get_kernel_status({}, "owner/kernel") is None


def test_kaggle_monitor_retries_404_after_push(monkeypatch):
    """A newly pushed kernel can start after initial status checks return 404."""
    statuses = iter([None, "RUNNING", "COMPLETE"])
    monkeypatch.setattr(
        kaggle_train,
        "get_kernel_status",
        lambda *_args: next(statuses),
    )
    monkeypatch.setattr(kaggle_train.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        kaggle_train, "fetch_and_display_logs", lambda *_args: None
    )

    assert kaggle_train.monitor_kernel(
        {},
        "owner/kernel",
        poll_interval=1,
        timeout=30,
        wait_for_startup=True,
    )


def test_kaggle_monitor_explains_404_without_waiting_for_a_push(capsys, monkeypatch):
    """Monitoring without a push reports absent sessions immediately."""
    monkeypatch.setattr(
        kaggle_train, "get_kernel_status", lambda *_args: None
    )

    assert not kaggle_train.monitor_kernel({}, "owner/kernel")
    assert "Check the owner/kernel slug or push a kernel version first" in (
        capsys.readouterr().err
    )
