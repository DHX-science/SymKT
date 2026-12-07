from __future__ import annotations

import copy
import hashlib
import importlib.metadata
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import backbone_choice
from .hesd import HESD_VARIANTS
from .hetr import HETR_VARIANTS
from .safer import SAFER_VARIANTS
from .randomness import seed_everything


DEEP_METHODS = ("eegnet", "eegnet_exact", "shallow_convnet", "deep_convnet", "fbcnet", "atcnet")
DEVELOPMENT_DEEP_METHODS = (
    "sst",
    "sst_single_kernel",
    "sst_no_spatial",
    "sst_whole_pool",
    "sst_drop_21",
    "sst_drop_31",
    "sst_drop_41",
    "sst_drop_61",
    "eegnet_feature",
    "eegnet_feature_matched",
    "eegnet_feature_k36",
    "eegnet_feature_mirror",
    "eegnet_feature_hetr_matched",
    "eegconformer",
    "msvtnet",
    # Dedicated source-pretraining aliases for the SACRE-Cal feature-boundary
    # experiments.  They intentionally do not replace the ordinary
    # ``deep_convnet`` baseline implementation.
    "deepconvnet_sacre",
    "lmda_net_sacre",
    *HESD_VARIANTS,
    *HETR_VARIANTS,
    *SAFER_VARIANTS,
)
ALL_DEEP_METHODS = DEEP_METHODS + DEVELOPMENT_DEEP_METHODS


@dataclass(frozen=True)
class ChannelStandardizer:
    """Channel statistics fitted only on an explicitly supplied training set."""

    mean_uv: np.ndarray
    std_uv: np.ndarray
    epsilon: float = 1e-6

    @classmethod
    def fit(cls, x: np.ndarray, epsilon: float = 1e-6) -> "ChannelStandardizer":
        values = np.asarray(x, dtype=np.float32)
        if values.ndim != 3 or len(values) == 0:
            raise ValueError(f"Standardizer fit input must be non-empty [trial, channel, time], got {values.shape}")
        values_uv = values.astype(np.float64) * 1e6
        mean_uv = values_uv.mean(axis=(0, 2))
        std_uv = values_uv.std(axis=(0, 2))
        return cls(
            mean_uv=mean_uv.astype(np.float32),
            std_uv=np.maximum(std_uv, float(epsilon)).astype(np.float32),
            epsilon=float(epsilon),
        )

    def transform(self, x: np.ndarray) -> np.ndarray:
        values = np.asarray(x, dtype=np.float32)
        if values.ndim != 3 or values.shape[1] != len(self.mean_uv):
            raise ValueError(
                f"Standardizer expected [trial, {len(self.mean_uv)} channels, time], got {values.shape}"
            )
        values_uv = values * np.float32(1e6)
        return (
            (values_uv - self.mean_uv[None, :, None])
            / np.maximum(self.std_uv[None, :, None], np.float32(self.epsilon))
        ).astype(np.float32, copy=False)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "mode": "train_channel_standardization",
            "unit_before": "volt",
            "unit_after_scaling": "microvolt",
            "fit_axes": ["trial", "time"],
            "epsilon": float(self.epsilon),
            "mean_uv": self.mean_uv.astype(float).tolist(),
            "std_uv": self.std_uv.astype(float).tolist(),
        }
        encoded = np.concatenate([self.mean_uv, self.std_uv]).astype("<f4", copy=False).tobytes()
        payload["statistics_sha256"] = hashlib.sha256(encoded).hexdigest()
        return payload

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ChannelStandardizer":
        if value.get("mode") != "train_channel_standardization":
            raise ValueError(f"Unsupported normalization metadata: {value.get('mode')!r}")
        return cls(
            mean_uv=np.asarray(value["mean_uv"], dtype=np.float32),
            std_uv=np.asarray(value["std_uv"], dtype=np.float32),
            epsilon=float(value["epsilon"]),
        )


def prepare_deep_inputs(
    method: str,
    x: np.ndarray,
    sfreq: float,
    standardizer: ChannelStandardizer,
) -> np.ndarray:
    standardized = standardizer.transform(x)
    if method == "fbcnet":
        from .modern_baselines import fbcnet_filterbank

        return fbcnet_filterbank(standardized, sfreq)
    return standardized


def build_model(method: str, n_chans: int, n_times: int, sfreq: float, n_outputs=2):
    if method=="eegnet" and backbone_choice.selected.get()!="eegnet":
        return backbone_choice.paper_model(n_chans,n_times,sfreq,n_outputs)
    if method in DEVELOPMENT_DEEP_METHODS:
        from .rgcpt import build_transfer_model

        return build_transfer_model(method, n_chans, n_times, sfreq)
    if method == "fbcnet":
        from .modern_baselines import FBCNet

        return FBCNet(n_chans=n_chans, n_times=n_times, n_outputs=2)
    if method == "atcnet":
        from .modern_baselines import ATCNet

        return ATCNet(n_chans=n_chans, n_times=n_times, n_outputs=2)
    if method in {"eegnet", "eegnet_exact"}:
        from .eegnet_compat import build_eegnet_v4

        return build_eegnet_v4(n_chans, n_times, sfreq, n_outputs)
    try:
        from braindecode.models import Deep4Net, ShallowFBCSPNet
    except ImportError as error:
        raise RuntimeError("Braindecode 0.8 is required for deep baselines") from error

    common = {"n_chans": n_chans, "n_outputs": 2, "n_times": n_times}
    if method == "shallow_convnet":
        return ShallowFBCSPNet(**common, final_conv_length="auto", add_log_softmax=False)
    if method == "deep_convnet":
        return Deep4Net(**common, final_conv_length="auto", add_log_softmax=False)
    raise ValueError(f"Unknown deep method {method!r}")


def architecture_metadata(method: str, n_chans: int, n_times: int, sfreq: float) -> dict[str, Any]:
    if method in DEVELOPMENT_DEEP_METHODS:
        from .rgcpt import transfer_architecture_metadata

        return transfer_architecture_metadata(method, n_chans, n_times, sfreq)
    model = build_model(method, n_chans, n_times, sfreq)
    metadata = {
        "method": method,
        "braindecode_version": importlib.metadata.version("braindecode"),
        "torch_version": importlib.metadata.version("torch"),
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "trainable_parameter_count": int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)),
        # Keep the architecture manifest contract uniform with transfer
        # encoders.  Ordinary EEGNet/deep baselines have no trainable
        # transfer-specific parameters, so the boundary is explicitly zero.
        "transfer_parameter_count": 0,
        "n_chans": n_chans,
        "n_times": n_times,
        "sfreq": sfreq,
    }
    if method in {"fbcnet", "atcnet"}:
        from .modern_baselines import modern_architecture_metadata

        metadata.update(modern_architecture_metadata(method, sfreq))
    return metadata


@dataclass
class TrainingOutcome:
    state_dict: dict[str, Any]
    epochs: int
    best_validation_loss: float | None
    history: list[dict[str, float]]


def _device(requested: str):
    import torch

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def _loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int, num_workers: int):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    generator = torch.Generator()
    generator.manual_seed(seed)
    from .torch_compat import tensor_from_array

    dataset = TensorDataset(
        tensor_from_array(x, dtype=torch.float32),
        tensor_from_array(np.asarray(y, dtype=np.int64), dtype=torch.long),
    )
    return DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
    )


def _freeze_batch_norm_running_stats(model) -> None:
    import torch

    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def _epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    freeze_batch_norm_stats: bool = False,
    mirror_label_augmentation: bool = False,
    auxiliary_loss_config: dict[str, Any] | None = None,
) -> tuple[float, float]:
    import torch

    training = optimizer is not None
    model.train(training)
    if training and freeze_batch_norm_stats:
        _freeze_batch_norm_running_stats(model)
    total_loss = 0.0
    total_correct = 0
    total = 0
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            if training and mirror_label_augmentation:
                from .hesd import reflect_eeg

                reflected = torch.rand(len(y_batch), device=device) < 0.5
                if bool(reflected.any()):
                    x_batch = x_batch.clone()
                    y_batch = y_batch.clone()
                    x_batch[reflected] = reflect_eeg(x_batch[reflected])
                    y_batch[reflected] = 1 - y_batch[reflected]
            if training:
                optimizer.zero_grad(set_to_none=True)
            if training and hasattr(model, "training_loss"):
                loss, logits, _ = model.training_loss(
                    x_batch,
                    y_batch,
                    criterion,
                    auxiliary_loss_config,
                )
            else:
                logits = model(x_batch)
            if logits.ndim > 2:
                logits = logits.squeeze()
            if logits.ndim == 1:
                logits = logits.unsqueeze(0)
            if not (training and hasattr(model, "training_loss")):
                loss = criterion(logits, y_batch)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.detach()) * len(y_batch)
            total_correct += int((logits.argmax(dim=1) == y_batch).sum())
            total += len(y_batch)
    return total_loss / total, total_correct / total


def train_with_validation(
    method: str,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    sfreq: float,
    training_config: dict[str, Any],
    seed: int,
    requested_device: str,
    initial_state: dict[str, Any] | None = None,
    learning_rate: float | None = None,
) -> TrainingOutcome:
    import torch

    seed_everything(seed)
    device = _device(requested_device)
    model = build_model(method, x_fit.shape[1], x_fit.shape[2], sfreq, int(max(y_fit))+1)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    model.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(learning_rate or training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    fit_loader = _loader(
        x_fit,
        y_fit,
        int(training_config["batch_size"]),
        True,
        seed,
        int(training_config["num_workers"]),
    )
    validation_loader = _loader(
        x_validation,
        y_validation,
        int(training_config["batch_size"]),
        False,
        seed,
        int(training_config["num_workers"]),
    )

    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")
    best_epoch = 1
    stale = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, int(training_config["max_epochs"]) + 1):
        fit_loss, fit_accuracy = _epoch(
            model,
            fit_loader,
            criterion,
            device,
            optimizer,
            freeze_batch_norm_stats=initial_state is not None,
            mirror_label_augmentation=method == "eegnet_feature_mirror",
            auxiliary_loss_config=training_config.get("hetr_auxiliary_losses"),
        )
        validation_loss, validation_accuracy = _epoch(model, validation_loader, criterion, device)
        history.append(
            {
                "epoch": float(epoch),
                "fit_loss": fit_loss,
                "fit_accuracy": fit_accuracy,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
            }
        )
        if validation_loss < best_loss - float(training_config["min_delta"]):
            best_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= int(training_config["patience"]):
            break
    return TrainingOutcome(best_state, best_epoch, best_loss, history)


def refit_fixed_epochs(
    method: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    sfreq: float,
    training_config: dict[str, Any],
    seed: int,
    requested_device: str,
    epochs: int,
    initial_state: dict[str, Any] | None = None,
    learning_rate: float | None = None,
) -> dict[str, Any]:
    import torch

    seed_everything(seed)
    device = _device(requested_device)
    model = build_model(method, x_train.shape[1], x_train.shape[2], sfreq, int(max(y_train))+1)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    model.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(learning_rate or training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    loader = _loader(
        x_train,
        y_train,
        int(training_config["batch_size"]),
        True,
        seed,
        int(training_config["num_workers"]),
    )
    for _ in range(max(1, int(epochs))):
        _epoch(
            model,
            loader,
            criterion,
            device,
            optimizer,
            freeze_batch_norm_stats=initial_state is not None,
            mirror_label_augmentation=method == "eegnet_feature_mirror",
            auxiliary_loss_config=training_config.get("hetr_auxiliary_losses"),
        )
    return copy.deepcopy(model.cpu().state_dict())


def refit_fixed_optimizer_steps(
    method: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    sfreq: float,
    training_config: dict[str, Any],
    seed: int,
    requested_device: str,
    optimizer_steps: int,
    initial_state: dict[str, Any] | None = None,
    learning_rate: float | None = None,
) -> dict[str, Any]:
    """Refit for an exact, preregistered number of Adam updates.

    The last pass through the shuffled loader may stop after a partial epoch.
    This avoids granting a step-matched control extra optimizer updates merely
    because its target-domain loader contains multiple batches.
    """

    import torch

    requested_steps = int(optimizer_steps)
    if requested_steps < 1:
        raise ValueError("optimizer_steps must be at least one")
    seed_everything(seed)
    device = _device(requested_device)
    model = build_model(method, x_train.shape[1], x_train.shape[2], sfreq, int(max(y_train))+1)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    model.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(learning_rate or training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    loader = _loader(
        x_train,
        y_train,
        int(training_config["batch_size"]),
        True,
        seed,
        int(training_config["num_workers"]),
    )

    completed_steps = 0
    while completed_steps < requested_steps:
        model.train()
        if initial_state is not None:
            _freeze_batch_norm_running_stats(model)
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_batch)
            if logits.ndim > 2:
                logits = logits.squeeze()
            if logits.ndim == 1:
                logits = logits.unsqueeze(0)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            completed_steps += 1
            if completed_steps == requested_steps:
                break

    if completed_steps != requested_steps:
        raise RuntimeError(
            f"Exact-step refit completed {completed_steps} updates, "
            f"expected {requested_steps}"
        )
    return copy.deepcopy(model.cpu().state_dict())


def predict_probabilities(
    method: str,
    state_dict: dict[str, Any],
    x: np.ndarray,
    sfreq: float,
    requested_device: str,
    batch_size: int,
) -> np.ndarray:
    import torch

    device = _device(requested_device)
    model = build_model(method, x.shape[1], x.shape[2], sfreq, backbone_choice.class_count(state_dict))
    model.load_state_dict(state_dict)
    model.to(device).eval()
    loader = _loader(x, np.zeros(len(x), dtype=np.int64), batch_size, False, 0, 0)
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for x_batch, _ in loader:
            logits = model(x_batch.to(device))
            if logits.ndim > 2:
                logits = logits.squeeze()
            if logits.ndim == 1:
                logits = logits.unsqueeze(0)
            from .torch_compat import tensor_to_numpy
            outputs.append(tensor_to_numpy(torch.softmax(logits, dim=1)))
    return np.concatenate(outputs, axis=0)


def fit_predict_deep(
    method: str,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    x_selected: np.ndarray,
    y_selected: np.ndarray,
    x_test: np.ndarray,
    sfreq: float,
    config: dict[str, Any],
    seed: int,
    requested_device: str,
    initial_state: dict[str, Any] | None = None,
    source_standardizer: ChannelStandardizer | None = None,
    learning_rate: float | None = None,
    epoch_selection_folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    if initial_state is not None and source_standardizer is None:
        raise ValueError("A pretrained state requires its source-fitted channel standardizer")
    training_config = config["deep_training"]
    normalization_config = config.get("normalization", {})
    epsilon = float(normalization_config.get("epsilon", 1e-6))
    selection_details: list[dict[str, Any]] = []
    if epoch_selection_folds:
        best_epochs: list[int] = []
        best_losses: list[float] = []
        observed_epochs: list[int] = []
        validation_total = 0
        for inner_index, (fit_local, validation_local) in enumerate(epoch_selection_folds):
            fit_local = np.asarray(fit_local, dtype=np.int64)
            validation_local = np.asarray(validation_local, dtype=np.int64)
            if len(fit_local) == 0 or len(validation_local) == 0:
                raise ValueError("Epoch-selection folds must have non-empty fit and validation sets")
            if set(fit_local.tolist()) & set(validation_local.tolist()):
                raise ValueError("Epoch-selection fit and validation indices overlap")
            if set(fit_local.tolist()) | set(validation_local.tolist()) != set(range(len(y_selected))):
                raise ValueError("Epoch-selection fold does not partition the selected MI trials")
            inner_standardizer = source_standardizer or ChannelStandardizer.fit(x_selected[fit_local], epsilon)
            inner_outcome = train_with_validation(
                method,
                prepare_deep_inputs(method, x_selected[fit_local], sfreq, inner_standardizer),
                y_selected[fit_local],
                prepare_deep_inputs(method, x_selected[validation_local], sfreq, inner_standardizer),
                y_selected[validation_local],
                sfreq,
                training_config,
                seed + 1009 * (inner_index + 1),
                requested_device,
                initial_state=initial_state,
                learning_rate=learning_rate,
            )
            best_epochs.append(int(inner_outcome.epochs))
            best_losses.append(float(inner_outcome.best_validation_loss))
            observed_epochs.append(len(inner_outcome.history))
            validation_total += len(validation_local)
            selection_details.append(
                {
                    "fold": inner_index,
                    "fit_trials": int(len(fit_local)),
                    "validation_trials": int(len(validation_local)),
                    "selected_epochs": int(inner_outcome.epochs),
                    "best_validation_loss": float(inner_outcome.best_validation_loss),
                    "normalization": inner_standardizer.to_dict(),
                }
            )
        selected_epochs = max(1, int(np.floor(float(np.median(best_epochs)) + 0.5)))
        best_validation_loss = float(np.mean(best_losses))
        epochs_observed: int | list[int] = observed_epochs
        selection_mode = "stratified_kfold"
        fit_trial_count = int(min(item["fit_trials"] for item in selection_details))
        validation_trial_count = int(validation_total)
        selection_normalization: dict[str, Any] | list[dict[str, Any]] = [
            item["normalization"] for item in selection_details
        ]
    else:
        selection_standardizer = source_standardizer or ChannelStandardizer.fit(x_fit, epsilon)
        outcome = train_with_validation(
            method,
            prepare_deep_inputs(method, x_fit, sfreq, selection_standardizer),
            y_fit,
            prepare_deep_inputs(method, x_validation, sfreq, selection_standardizer),
            y_validation,
            sfreq,
            training_config,
            seed,
            requested_device,
            initial_state=initial_state,
            learning_rate=learning_rate,
        )
        selected_epochs = int(outcome.epochs)
        best_validation_loss = float(outcome.best_validation_loss)
        epochs_observed = int(len(outcome.history))
        selection_mode = "holdout"
        fit_trial_count = int(len(y_fit))
        validation_trial_count = int(len(y_validation))
        selection_normalization = selection_standardizer.to_dict()
        selection_details.append(
            {
                "fold": 0,
                "fit_trials": fit_trial_count,
                "validation_trials": validation_trial_count,
                "selected_epochs": selected_epochs,
                "best_validation_loss": best_validation_loss,
                "normalization": selection_standardizer.to_dict(),
            }
        )
    final_standardizer = source_standardizer or ChannelStandardizer.fit(x_selected, epsilon)
    x_selected_std = prepare_deep_inputs(method, x_selected, sfreq, final_standardizer)
    x_test_std = prepare_deep_inputs(method, x_test, sfreq, final_standardizer)
    final_state = refit_fixed_epochs(
        method,
        x_selected_std,
        y_selected,
        sfreq,
        training_config,
        seed,
        requested_device,
        selected_epochs,
        initial_state=initial_state,
        learning_rate=learning_rate,
    )
    probabilities = predict_probabilities(
        method,
        final_state,
        x_test_std,
        sfreq,
        requested_device,
        int(training_config["batch_size"]),
    )
    metadata = {
        "fit_trials": fit_trial_count,
        "validation_trials": validation_trial_count,
        "selected_trials": int(len(y_selected)),
        "selected_epochs": selected_epochs,
        "best_validation_loss": best_validation_loss,
        "epochs_observed": epochs_observed,
        "epoch_selection": {
            "mode": selection_mode,
            "aggregation": "median_best_epoch" if epoch_selection_folds else "single_holdout_best_epoch",
            "folds": selection_details,
        },
        "normalization": {
            "selection_fit_scope": (
                "ME source"
                if source_standardizer is not None
                else ("MI stratified inner-fold fit trials" if epoch_selection_folds else "MI inner-fit trials")
            ),
            "final_fit_scope": "ME source" if source_standardizer is not None else "all selected MI trials",
            "selection": selection_normalization,
            "final": final_standardizer.to_dict(),
            "test_statistics_fitted": False,
        },
        "input_transform": (
            "training-fitted channel standardization followed by fixed author Chebyshev-II filter bank"
            if method == "fbcnet"
            else "training-fitted channel standardization"
        ),
    }
    if method in HETR_VARIANTS:
        metadata["hetr_training_objective"] = {
            "classification": "mean(original CE, reflected-label CE)",
            "mirror_labels_swapped": True,
            **training_config.get("hetr_auxiliary_losses", {}),
        }
    return probabilities, metadata
