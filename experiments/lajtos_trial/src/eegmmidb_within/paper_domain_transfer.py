from __future__ import annotations

import copy
import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np

from .deep import (
    ChannelStandardizer,
    _device,
)
from .randomness import seed_everything


DOMAIN_BASELINE_METHODS = (
    "eegnet_me_joint",
    "eegnet_me_joint_pretrained",
    "eegnet_deep_coral",
    "eegnet_dann",
    "eegnet_mmd",
    "eegnet_cdan",
    "eegnet_mcd",
    "eegnet_ea",
)
PRETRAINED_DOMAIN_METHODS = (
    "eegnet_me_joint_pretrained",
    "eegnet_deep_coral",
    "eegnet_dann",
    "eegnet_mmd",
    "eegnet_cdan",
    "eegnet_mcd",
)
RANDOM_INITIALIZED_DOMAIN_METHODS = ("eegnet_me_joint", "eegnet_ea")


def build_exact_eegnet_with_features(n_chans: int, n_times: int, sfreq: float):
    """Expose the frozen EEGNetv4 feature path without a Braindecode API dependency."""
    import torch
    from .eegnet_compat import build_eegnet_v4

    base = build_eegnet_v4(n_chans, n_times, sfreq)

    class ExactEEGNetWithFeatures(torch.nn.Module):
        feature_channels = 16
        feature_tokens = 20

        def __init__(self):
            super().__init__()
            for name, module in base.named_children():
                self.add_module(name, module)

        def forward_features(self, x):
            value = x
            for name, module in self.named_children():
                if name == "final_layer":
                    break
                value = module(value)
            if value.ndim != 4 or value.shape[1] != 16 or value.shape[2] != 1:
                raise RuntimeError(
                    f"Unexpected exact EEGNet feature shape {tuple(value.shape)}"
                )
            return value

        def flatten_features(self, features):
            return features.flatten(start_dim=1)

        def classify_features(self, features):
            logits = self.final_layer(features)
            if logits.ndim > 2:
                logits = logits.squeeze()
            if logits.ndim == 1:
                logits = logits.unsqueeze(0)
            return logits

        def forward(self, x):
            return self.classify_features(self.forward_features(x))

    return ExactEEGNetWithFeatures()


def coral_loss(source_features, target_features):
    """Standard Deep CORAL covariance loss, normalized by 4*d^2."""
    if source_features.ndim != 2 or target_features.ndim != 2:
        raise ValueError("CORAL inputs must be [batch, feature]")
    if source_features.shape[1] != target_features.shape[1]:
        raise ValueError("Source and target CORAL feature dimensions differ")
    if min(len(source_features), len(target_features)) < 2:
        return (source_features.sum() + target_features.sum()) * 0.0
    source_centered = source_features - source_features.mean(dim=0, keepdim=True)
    target_centered = target_features - target_features.mean(dim=0, keepdim=True)
    source_covariance = source_centered.T @ source_centered / (len(source_features) - 1)
    target_covariance = target_centered.T @ target_centered / (len(target_features) - 1)
    dimension = source_features.shape[1]
    return (source_covariance - target_covariance).square().sum() / (
        4.0 * float(dimension * dimension)
    )


def _multi_kernel_mmd(source_features, target_features):
    """Unbiased multi-kernel Gaussian MMD on a training-only mini-batch.

    The bandwidth is the detached median of the pooled pairwise squared
    distances, and the three kernels use the standard half/one/double
    bandwidth neighborhood.  The median is recomputed per mini-batch; it is
    never fitted from outer-test samples.
    """
    import torch

    if source_features.ndim != 2 or target_features.ndim != 2:
        raise ValueError("MMD inputs must be [batch, feature]")
    n_source = int(source_features.shape[0])
    n_target = int(target_features.shape[0])
    if min(n_source, n_target) < 2:
        return (source_features.sum() + target_features.sum()) * 0.0
    pooled = torch.cat([source_features, target_features], dim=0)
    distances = torch.cdist(pooled, pooled, p=2).square()
    nonzero = distances[distances > 0]
    if nonzero.numel() == 0:
        bandwidth = source_features.new_tensor(1.0)
    else:
        bandwidth = torch.median(nonzero.detach()).clamp_min(1e-6)
    kernels = []
    for multiplier in (0.5, 1.0, 2.0):
        scale = bandwidth * multiplier
        kernels.append(torch.exp(-distances / scale))
    kernel = sum(kernels) / float(len(kernels))
    ss = kernel[:n_source, :n_source]
    tt = kernel[n_source:, n_source:]
    st = kernel[:n_source, n_source:]
    ss_sum = (ss.sum() - torch.diagonal(ss).sum()) / float(n_source * (n_source - 1))
    tt_sum = (tt.sum() - torch.diagonal(tt).sum()) / float(n_target * (n_target - 1))
    return ss_sum + tt_sum - 2.0 * st.mean()


def _cdan_condition(features, probabilities):
    """The multilinear conditioning map used by CDAN."""
    import torch

    if features.ndim != 2 or probabilities.ndim != 2:
        raise ValueError("CDAN inputs must be two-dimensional")
    return torch.bmm(
        probabilities.unsqueeze(2), features.unsqueeze(1)
    ).flatten(start_dim=1)


def _classifier_discrepancy(logits_a, logits_b):
    import torch

    probabilities_a = torch.softmax(logits_a, dim=1)
    probabilities_b = torch.softmax(logits_b, dim=1)
    return torch.abs(probabilities_a - probabilities_b).sum(dim=1).mean()


def _fit_ea_whitener(x: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    """Fit a Euclidean-alignment reference on training trials only."""
    values = np.asarray(x, dtype=np.float32)
    if values.ndim != 3 or len(values) == 0:
        raise ValueError(f"EA fit input must be [trial, channel, time], got {values.shape}")
    centered = values - values.mean(axis=2, keepdims=True)
    covariances = np.einsum("nct,ndt->ncd", centered, centered) / float(values.shape[2])
    covariance = covariances.mean(axis=0).astype(np.float64)
    covariance = 0.5 * (covariance + covariance.T)
    dimension = covariance.shape[0]
    trace_scale = max(float(np.trace(covariance)) / float(dimension), 1e-12)
    covariance += float(epsilon) * trace_scale * np.eye(dimension)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, 1e-12)
    return (
        eigenvectors * (1.0 / np.sqrt(eigenvalues))[None, :]
    ).dot(eigenvectors.T).astype(np.float32)


def _apply_ea(x: np.ndarray, whitener: np.ndarray) -> np.ndarray:
    values = np.asarray(x, dtype=np.float32)
    return np.einsum("ij,njt->nit", whitener, values, optimize=True).astype(np.float32)


class _GradientReversal:
    @staticmethod
    def apply(value, scale: float):
        import torch

        class Function(torch.autograd.Function):
            @staticmethod
            def forward(ctx, input_value):
                ctx.scale = float(scale)
                return input_value.view_as(input_value)

            @staticmethod
            def backward(ctx, gradient):
                return -ctx.scale * gradient

        return Function.apply(value)


def gradient_reverse(value, scale: float):
    return _GradientReversal.apply(value, scale)


def _domain_head(input_features: int, hidden: list[int], dropout: float):
    import torch

    layers: list[tuple[str, Any]] = []
    previous = int(input_features)
    for index, width in enumerate(hidden):
        layers.extend(
            [
                (f"linear_{index}", torch.nn.Linear(previous, int(width))),
                (f"relu_{index}", torch.nn.ReLU()),
                (f"dropout_{index}", torch.nn.Dropout(float(dropout))),
            ]
        )
        previous = int(width)
    layers.append(("classifier", torch.nn.Linear(previous, 2)))
    return torch.nn.Sequential(OrderedDict(layers))


def _freeze_batch_norm_running_stats(model) -> None:
    import torch

    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def _as_tensor(value: np.ndarray, device, dtype):
    from .torch_compat import tensor_from_array

    return tensor_from_array(value, dtype=dtype, device=device)


def _to_numpy(value):
    from .torch_compat import tensor_to_numpy

    return tensor_to_numpy(value)


def _validation_loss(model, x, y, device, batch_size: int) -> tuple[float, float]:
    import torch

    model.eval()
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_correct = 0
    with torch.inference_mode():
        for start in range(0, len(y), max(1, int(batch_size))):
            x_batch = _as_tensor(x[start : start + batch_size], device, torch.float32)
            y_batch = _as_tensor(y[start : start + batch_size], device, torch.long)
            logits = model(x_batch)
            total_loss += float(criterion(logits, y_batch))
            total_correct += int((logits.argmax(dim=1) == y_batch).sum())
    return total_loss / len(y), total_correct / len(y)


def _candidate_values(method: str, config: dict[str, Any]) -> list[float]:
    adaptation = config["domain_adaptation"]
    modern = config.get("modern_domain_adaptation", {})
    if method == "eegnet_deep_coral":
        return [float(value) for value in adaptation["coral_weight_candidates"]]
    if method == "eegnet_dann":
        return [float(value) for value in adaptation["dann_weight_candidates"]]
    modern_keys = {
        "eegnet_mmd": "mmd_weight_candidates",
        "eegnet_cdan": "cdan_weight_candidates",
        "eegnet_mcd": "mcd_weight_candidates",
    }
    if method in modern_keys:
        values = modern.get(modern_keys[method], [0.1, 0.5, 1.0])
        return [float(value) for value in values]
    if method == "eegnet_ea":
        return [0.0]
    if method in {"eegnet_me_joint", "eegnet_me_joint_pretrained"}:
        return [0.0]
    raise ValueError(f"Unknown domain baseline {method!r}")


@dataclass
class _AdaptationOutcome:
    state_dict: dict[str, Any]
    best_epoch: int
    best_validation_loss: float
    history: list[dict[str, float]]
    train_only_parameter_count: int


def _train_adaptation(
    method: str,
    x_me: np.ndarray,
    y_me: np.ndarray,
    x_mi: np.ndarray,
    y_mi: np.ndarray,
    x_validation: np.ndarray | None,
    y_validation: np.ndarray | None,
    sfreq: float,
    config: dict[str, Any],
    seed: int,
    requested_device: str,
    adaptation_weight: float,
    initial_state: dict[str, Any] | None,
    epochs: int | None = None,
    model_factory=None,
) -> _AdaptationOutcome:
    import torch

    if torch.is_inference_mode_enabled():
        raise RuntimeError("Training must not be called inside inference_mode")

    seed_everything(seed)
    device = _device(requested_device)
    model = (model_factory or build_exact_eegnet_with_features)(
        x_me.shape[1], x_me.shape[2], sfreq
    )
    pretrained = initial_state is not None
    if pretrained:
        model.load_state_dict(initial_state)
    model.to(device)

    adaptation = config["domain_adaptation"]
    modern = config.get("modern_domain_adaptation", {})
    training = config["deep_training"]
    source_weight = float(
        modern.get("source_classification_weight", adaptation["source_classification_weight"])
    )
    domain_head = None
    train_only_parameter_count = 0
    parameters = list(model.parameters())
    if method in {"eegnet_dann", "eegnet_cdan"}:
        width = int(model.feature_channels) * int(model.feature_tokens)
        input_features = width if method == "eegnet_dann" else width * 2
        domain_head = _domain_head(
            input_features,
            [int(value) for value in modern.get(
                "domain_hidden_units", adaptation["dann_hidden_units"]
            )],
            float(modern.get("domain_dropout", adaptation["dann_dropout"])),
        ).to(device)
        train_only_parameter_count = int(
            sum(parameter.numel() for parameter in domain_head.parameters())
        )
        parameters.extend(domain_head.parameters())

    learning_rate = (
        float(training["finetune_learning_rate"])
        if pretrained
        else float(training["learning_rate"])
    )
    optimizer = torch.optim.Adam(
        parameters,
        lr=learning_rate,
        weight_decay=float(training["weight_decay"]),
    )
    criterion = torch.nn.CrossEntropyLoss()
    batch_size = max(1, int(training["batch_size"]))
    maximum_epochs = max(1, int(epochs or training["max_epochs"]))
    total_steps = maximum_epochs * max(1, math.ceil(len(y_mi) / batch_size))
    rng = np.random.default_rng(seed)
    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")
    best_epoch = 1
    stale = 0
    history: list[dict[str, float]] = []
    global_step = 0

    for epoch in range(1, maximum_epochs + 1):
        target_order = rng.permutation(len(y_mi))
        source_order = rng.permutation(len(y_me))
        source_cursor = 0
        sums = {"target": 0.0, "source": 0.0, "adaptation": 0.0}
        seen = 0
        for start in range(0, len(target_order), batch_size):
            target_indices = target_order[start : start + batch_size]
            count = len(target_indices)
            if source_cursor + count > len(source_order):
                source_order = rng.permutation(len(y_me))
                source_cursor = 0
            source_indices = source_order[source_cursor : source_cursor + count]
            source_cursor += count

            model.train()
            if domain_head is not None:
                domain_head.train()
            if pretrained:
                _freeze_batch_norm_running_stats(model)
            optimizer.zero_grad(set_to_none=True)
            source_x = _as_tensor(x_me[source_indices], device, torch.float32)
            source_y = _as_tensor(y_me[source_indices], device, torch.long)
            target_x = _as_tensor(x_mi[target_indices], device, torch.float32)
            target_y = _as_tensor(y_mi[target_indices], device, torch.long)

            combined = torch.cat([source_x, target_x], dim=0)
            from .paper_supervision import forward_supervised, classification_loss
            features,logits,branches=forward_supervised(model,combined)
            source_logits = logits[:count]
            target_logits = logits[count:]
            source_features = model.flatten_features(features[:count])
            target_features = model.flatten_features(features[count:])
            source_loss = classification_loss(source_logits,[v[:count] for v in branches],source_y,criterion)
            target_loss = classification_loss(target_logits,[v[count:] for v in branches],target_y,criterion)
            adaptation_loss = target_loss.new_zeros(())

            if method == "eegnet_deep_coral":
                adaptation_loss = coral_loss(source_features, target_features)
                loss = (
                    target_loss
                    + source_weight * source_loss
                    + float(adaptation_weight) * adaptation_loss
                )
            elif method == "eegnet_mmd":
                adaptation_loss = _multi_kernel_mmd(source_features, target_features)
                loss = (
                    target_loss
                    + source_weight * source_loss
                    + float(adaptation_weight) * adaptation_loss
                )
            elif method in {"eegnet_dann", "eegnet_cdan"}:
                progress = global_step / max(1, total_steps - 1)
                schedule = 2.0 / (
                    1.0
                    + math.exp(
                        -float(modern.get(
                            "schedule_gamma", adaptation["dann_schedule_gamma"]
                        )) * progress
                    )
                ) - 1.0
                if method == "eegnet_dann":
                    conditioned = torch.cat([source_features, target_features], dim=0)
                else:
                    conditioned = _cdan_condition(
                        torch.cat([source_features, target_features], dim=0),
                        torch.softmax(logits, dim=1),
                    )
                reversed_features = gradient_reverse(
                    conditioned, float(adaptation_weight) * schedule
                )
                domain_labels = torch.cat(
                    [
                        torch.zeros(count, dtype=torch.long, device=device),
                        torch.ones(count, dtype=torch.long, device=device),
                    ]
                )
                adaptation_loss = criterion(domain_head(reversed_features), domain_labels)
                loss = target_loss + source_weight * source_loss + adaptation_loss
            elif method in {"eegnet_ea", "eegnet_me_joint", "eegnet_me_joint_pretrained"}:
                loss = target_loss + source_weight * source_loss
            else:
                raise ValueError(f"Unknown domain baseline {method!r}")

            loss.backward()
            optimizer.step()
            sums["target"] += float(target_loss.detach()) * count
            sums["source"] += float(source_loss.detach()) * count
            sums["adaptation"] += float(adaptation_loss.detach()) * count
            seen += count
            global_step += 1

        row = {
            "epoch": float(epoch),
            "target_loss": sums["target"] / seen,
            "source_loss": sums["source"] / seen,
            "adaptation_loss": sums["adaptation"] / seen,
        }
        if x_validation is not None and y_validation is not None:
            validation_loss, validation_accuracy = _validation_loss(
                model, x_validation, y_validation, device, batch_size
            )
            row["validation_loss"] = validation_loss
            row["validation_accuracy"] = validation_accuracy
            if validation_loss < best_loss - float(training["min_delta"]):
                best_loss = validation_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
        history.append(row)
        if x_validation is not None and stale >= int(training["patience"]):
            break

    if x_validation is None:
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = maximum_epochs
        best_loss = float("nan")
    return _AdaptationOutcome(
        best_state,
        int(best_epoch),
        float(best_loss),
        history,
        train_only_parameter_count,
    )


def _predict(model_state, x, sfreq: float, requested_device: str, batch_size: int, model_factory=None):
    import torch

    device = _device(requested_device)
    model = (model_factory or build_exact_eegnet_with_features)(x.shape[1], x.shape[2], sfreq)
    model.load_state_dict(model_state)
    model.to(device).eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(x), max(1, int(batch_size))):
            batch = _as_tensor(x[start : start + batch_size], device, torch.float32)
            outputs.append(_to_numpy(torch.softmax(model(batch), dim=1)))
    return np.concatenate(outputs, axis=0)


class _MCDModel:
    """EEGNet feature extractor with the two classifier heads of MCD."""

    def __init__(self, base_model):
        import torch

        self._torch = torch
        self.feature_extractor = torch.nn.ModuleList(
            [module for name, module in base_model.named_children() if name != "final_layer"]
        )
        # The CUDA/NumPy compatibility path and some PyTorch 2.0 builds can
        # leave parameters created during the EEGNet shape probe backed by
        # inference storage. MCD alternates requires_grad, which PyTorch
        # forbids for inference tensors. Re-materialize every feature
        # parameter in ordinary storage. This preserves values and the
        # network graph while making the A/B/C optimization legal.
        for module in self.feature_extractor.modules():
            for name, parameter in list(module._parameters.items()):
                if parameter is not None:
                    module._parameters[name] = torch.nn.Parameter(
                        parameter.detach().clone(),
                        requires_grad=bool(parameter.requires_grad),
                    )
        final_layer = base_model.final_layer
        # Braindecode 0.8.1 exposes the final classifier as a Sequential
        # containing conv_classifier, permute_back and squeeze.
        classifier = final_layer.conv_classifier
        weight = classifier.weight.detach().flatten(start_dim=1)
        bias = classifier.bias.detach().flatten()
        width = int(weight.shape[1])
        self.head_a = torch.nn.Linear(width, 2)
        self.head_b = torch.nn.Linear(width, 2)
        with torch.no_grad():
            self.head_a.weight.copy_(weight)
            self.head_a.bias.copy_(bias)
            # Identical heads remain identical under the symmetric A/B/C
            # objective, making MCD discrepancy identically zero. Keep the
            # second independently initialized head to permit disagreement.

    def to(self, device):
        self.feature_extractor.to(device)
        self.head_a.to(device)
        self.head_b.to(device)
        return self

    def train(self, mode: bool = True):
        self.feature_extractor.train(mode)
        self.head_a.train(mode)
        self.head_b.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def parameters(self):
        return list(self.feature_extractor.parameters()) + list(self.head_a.parameters()) + list(self.head_b.parameters())

    def feature_parameters(self):
        # Re-check at the optimizer boundary.  PyTorch 2.0 may propagate an
        # inference-backed tensor through load_state_dict/to() even when the
        # constructor-side check saw ordinary storage.
        for module in self.feature_extractor.modules():
            for name, parameter in list(module._parameters.items()):
                if parameter is not None and getattr(parameter, "is_inference", lambda: False)():
                    module._parameters[name] = self._torch.nn.Parameter(
                        parameter.detach().clone(), requires_grad=True
                    )
        return list(self.feature_extractor.parameters())

    def classifier_parameters(self):
        return list(self.head_a.parameters()) + list(self.head_b.parameters())

    def features(self, x):
        value = x
        for module in self.feature_extractor:
            value = module(value)
        if value.ndim != 4 or tuple(value.shape[1:]) != (16, 1, 20):
            raise RuntimeError(f"Unexpected MCD EEGNet feature shape {tuple(value.shape)}")
        return value.flatten(start_dim=1)

    def logits(self, x):
        features = self.features(x)
        return self.head_a(features), self.head_b(features)


def _mcd_validation_loss(model, x, y, device, batch_size: int) -> tuple[float, float]:
    import torch

    model.eval()
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_correct = 0
    with torch.inference_mode():
        for start in range(0, len(y), max(1, int(batch_size))):
            batch = _as_tensor(x[start : start + batch_size], device, torch.float32)
            labels = _as_tensor(y[start : start + batch_size], device, torch.long)
            logits_a, logits_b = model.logits(batch)
            logits = 0.5 * (logits_a + logits_b)
            total_loss += float(criterion(logits, labels))
            total_correct += int((logits.argmax(dim=1) == labels).sum())
    return total_loss / len(y), total_correct / len(y)


def _train_mcd(
    x_me: np.ndarray,
    y_me: np.ndarray,
    x_mi: np.ndarray,
    y_mi: np.ndarray,
    x_validation: np.ndarray | None,
    y_validation: np.ndarray | None,
    sfreq: float,
    config: dict[str, Any],
    seed: int,
    requested_device: str,
    discrepancy_weight: float,
    initial_state: dict[str, Any],
    epochs: int | None = None,
) -> _AdaptationOutcome:
    import torch

    seed_everything(seed)
    device = _device(requested_device)
    base_model = build_exact_eegnet_with_features(x_me.shape[1], x_me.shape[2], sfreq)
    base_model.load_state_dict(initial_state)
    model = _MCDModel(base_model).to(device)
    model.train()
    modern = config.get("modern_domain_adaptation", {})
    adaptation = config["domain_adaptation"]
    training = config["deep_training"]
    source_weight = float(modern.get("source_classification_weight", adaptation["source_classification_weight"]))
    batch_size = max(1, int(training["batch_size"]))
    maximum_epochs = max(1, int(epochs or training["max_epochs"]))
    classifier_steps = max(1, int(modern.get("mcd_classifier_steps", 1)))
    feature_optimizer = torch.optim.Adam(
        model.feature_parameters(),
        lr=float(training["finetune_learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    classifier_optimizer = torch.optim.Adam(
        model.classifier_parameters(),
        lr=float(training["finetune_learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    criterion = torch.nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    best_state = copy.deepcopy(model_state_dict(model))
    best_loss = float("inf")
    best_epoch = 1
    stale = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, maximum_epochs + 1):
        target_order = rng.permutation(len(y_mi))
        source_order = rng.permutation(len(y_me))
        source_cursor = 0
        sums = {"target": 0.0, "source": 0.0, "discrepancy": 0.0}
        seen = 0
        for start in range(0, len(target_order), batch_size):
            target_indices = target_order[start : start + batch_size]
            count = len(target_indices)
            if source_cursor + count > len(source_order):
                source_order = rng.permutation(len(y_me))
                source_cursor = 0
            source_indices = source_order[source_cursor : source_cursor + count]
            source_cursor += count
            source_x = _as_tensor(x_me[source_indices], device, torch.float32)
            source_y = _as_tensor(y_me[source_indices], device, torch.long)
            target_x = _as_tensor(x_mi[target_indices], device, torch.float32)
            target_y = _as_tensor(y_mi[target_indices], device, torch.long)
            combined = torch.cat([source_x, target_x], dim=0)

            # Step A: learn discriminative source/target classifiers.
            model.train()
            for parameter in model.feature_parameters():
                parameter.requires_grad_(True)
            for parameter in model.classifier_parameters():
                parameter.requires_grad_(True)
            classifier_optimizer.zero_grad(set_to_none=True)
            feature_optimizer.zero_grad(set_to_none=True)
            logits_a, logits_b = model.logits(combined)
            source_a, target_a = logits_a[:count], logits_a[count:]
            source_b, target_b = logits_b[:count], logits_b[count:]
            source_loss = 0.5 * (
                criterion(source_a, source_y) + criterion(source_b, source_y)
            )
            target_loss = 0.5 * (
                criterion(target_a, target_y) + criterion(target_b, target_y)
            )
            classification_loss = target_loss + source_weight * source_loss
            classification_loss.backward()
            feature_optimizer.step()
            classifier_optimizer.step()

            # Step B: with features fixed, widen the two target decision
            # boundaries while retaining the supervised classification term.
            for parameter in model.feature_parameters():
                parameter.requires_grad_(False)
            for _ in range(classifier_steps):
                classifier_optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    fixed_features = model.features(combined)
                source_a = model.head_a(fixed_features[:count])
                target_a = model.head_a(fixed_features[count:])
                source_b = model.head_b(fixed_features[:count])
                target_b = model.head_b(fixed_features[count:])
                source_loss_b = 0.5 * (
                    criterion(source_a, source_y) + criterion(source_b, source_y)
                )
                target_loss_b = 0.5 * (
                    criterion(target_a, target_y) + criterion(target_b, target_y)
                )
                discrepancy_b = _classifier_discrepancy(target_a, target_b)
                loss_b = target_loss_b + source_weight * source_loss_b - float(discrepancy_weight) * discrepancy_b
                loss_b.backward()
                classifier_optimizer.step()

            # Step C: with classifiers fixed, close the target discrepancy.
            for parameter in model.feature_parameters():
                parameter.requires_grad_(True)
            for parameter in model.classifier_parameters():
                parameter.requires_grad_(False)
            feature_optimizer.zero_grad(set_to_none=True)
            features_c = model.features(combined)
            target_a = model.head_a(features_c[count:])
            target_b = model.head_b(features_c[count:])
            discrepancy = _classifier_discrepancy(target_a, target_b)
            discrepancy.backward()
            feature_optimizer.step()
            for parameter in model.classifier_parameters():
                parameter.requires_grad_(True)
            for parameter in model.feature_parameters():
                parameter.requires_grad_(True)

            sums["target"] += float(target_loss.detach()) * count
            sums["source"] += float(source_loss.detach()) * count
            sums["discrepancy"] += float(discrepancy.detach()) * count
            seen += count

        row = {
            "epoch": float(epoch),
            "target_loss": sums["target"] / seen,
            "source_loss": sums["source"] / seen,
            "adaptation_loss": sums["discrepancy"] / seen,
        }
        if x_validation is not None and y_validation is not None:
            validation_loss, validation_accuracy = _mcd_validation_loss(
                model, x_validation, y_validation, device, batch_size
            )
            row["validation_loss"] = validation_loss
            row["validation_accuracy"] = validation_accuracy
            if validation_loss < best_loss - float(training["min_delta"]):
                best_loss = validation_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model_state_dict(model))
                stale = 0
            else:
                stale += 1
        history.append(row)
        if x_validation is not None and stale >= int(training["patience"]):
            break
    if x_validation is None:
        best_state = copy.deepcopy(model_state_dict(model))
        best_epoch = maximum_epochs
        best_loss = float("nan")
    return _AdaptationOutcome(
        best_state, int(best_epoch), float(best_loss), history, 0
    )


def model_state_dict(model: _MCDModel) -> dict[str, Any]:
    state: dict[str, Any] = {}
    for name, module in (
        ("feature_extractor", model.feature_extractor),
        ("head_a", model.head_a),
        ("head_b", model.head_b),
    ):
        for key, value in module.state_dict().items():
            state[f"{name}.{key}"] = value.detach().cpu().clone()
    return state


def _load_mcd_state(model: _MCDModel, state: dict[str, Any]) -> None:
    feature_state = {key.removeprefix("feature_extractor."): value for key, value in state.items() if key.startswith("feature_extractor.")}
    head_a_state = {key.removeprefix("head_a."): value for key, value in state.items() if key.startswith("head_a.")}
    head_b_state = {key.removeprefix("head_b."): value for key, value in state.items() if key.startswith("head_b.")}
    model.feature_extractor.load_state_dict(feature_state)
    model.head_a.load_state_dict(head_a_state)
    model.head_b.load_state_dict(head_b_state)


def _predict_mcd(model_state, x, sfreq: float, requested_device: str, batch_size: int):
    import torch

    device = _device(requested_device)
    base_model = build_exact_eegnet_with_features(x.shape[1], x.shape[2], sfreq)
    with torch.no_grad():
        model = _MCDModel(base_model).to(device)
    _load_mcd_state(model, model_state)
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(x), max(1, int(batch_size))):
            batch = _as_tensor(x[start : start + batch_size], device, torch.float32)
            logits_a, logits_b = model.logits(batch)
            outputs.append(_to_numpy(torch.softmax(0.5 * (logits_a + logits_b), dim=1)))
    return np.concatenate(outputs, axis=0)


def fit_predict_domain_baseline(
    method: str,
    x_me: np.ndarray,
    y_me: np.ndarray,
    x_mi_fit: np.ndarray,
    y_mi_fit: np.ndarray,
    x_mi_validation: np.ndarray,
    y_mi_validation: np.ndarray,
    x_mi_selected: np.ndarray,
    y_mi_selected: np.ndarray,
    x_mi_test: np.ndarray,
    sfreq: float,
    config: dict[str, Any],
    seed: int,
    requested_device: str,
    initial_state: dict[str, Any] | None,
    source_standardizer: ChannelStandardizer,
    epoch_selection_folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
    model_factory=None,
) -> tuple[np.ndarray, dict[str, Any]]:
    if method not in ("eegnet_dann", "eegnet_cdan", "eegnet_ea"):
        raise ValueError(f"Unknown domain baseline {method!r}")
    if method in PRETRAINED_DOMAIN_METHODS and initial_state is None:
        raise ValueError(f"{method} requires the frozen ME-pretrained EEGNet state")
    if method in RANDOM_INITIALIZED_DOMAIN_METHODS and initial_state is not None:
        raise ValueError("Random-initialized ME+MI joint training received a pretrained state")

    x_me_std = source_standardizer.transform(x_me)
    x_fit_std = source_standardizer.transform(x_mi_fit)
    x_validation_std = source_standardizer.transform(x_mi_validation)
    x_selected_std = source_standardizer.transform(x_mi_selected)
    x_test_std = source_standardizer.transform(x_mi_test)
    ea_epsilon = float(config.get("normalization", {}).get("epsilon", 1e-6))
    candidates = _candidate_values(method, config)
    candidate_outcomes: list[dict[str, Any]] = []

    for candidate_index, weight in enumerate(candidates):
        selected_epochs: list[int] = []
        validation_losses: list[float] = []
        folds: list[dict[str, Any]] = []
        if epoch_selection_folds:
            selection_folds = [
                (np.asarray(fit, dtype=np.int64), np.asarray(validation, dtype=np.int64))
                for fit, validation in epoch_selection_folds
            ]
        else:
            selection_folds = [
                (
                    np.arange(len(y_mi_fit), dtype=np.int64),
                    np.arange(len(y_mi_validation), dtype=np.int64),
                )
            ]

        for fold_index, (fit_local, validation_local) in enumerate(selection_folds):
            if epoch_selection_folds:
                fit_x = x_selected_std[fit_local]
                fit_y = y_mi_selected[fit_local]
                validation_x = x_selected_std[validation_local]
                validation_y = y_mi_selected[validation_local]
            else:
                fit_x, fit_y = x_fit_std, y_mi_fit
                validation_x, validation_y = x_validation_std, y_mi_validation
            source_x = x_me_std
            if method == "eegnet_ea":
                reference_x = np.concatenate([x_me_std, fit_x], axis=0)
                whitener = _fit_ea_whitener(reference_x, ea_epsilon)
                source_x = _apply_ea(x_me_std, whitener)
                fit_x = _apply_ea(fit_x, whitener)
                validation_x = _apply_ea(validation_x, whitener)
            candidate_seed = seed + 100_003 * candidate_index + 1009 * (fold_index + 1)
            if method == "eegnet_mcd":
                outcome = _train_mcd(
                    x_me_std, y_me, fit_x, fit_y, validation_x, validation_y,
                    sfreq, config, candidate_seed, requested_device, weight,
                    initial_state, None,
                )
            else:
                outcome = _train_adaptation(
                    method, source_x, y_me, fit_x, fit_y, validation_x, validation_y,
                    sfreq, config, candidate_seed, requested_device, weight,
                    initial_state if method in PRETRAINED_DOMAIN_METHODS else None,
                    model_factory=model_factory,
                )
            selected_epochs.append(outcome.best_epoch)
            validation_losses.append(outcome.best_validation_loss)
            folds.append(
                {
                    "fold": fold_index,
                    "fit_trials": int(len(fit_y)),
                    "validation_trials": int(len(validation_y)),
                    "selected_epochs": int(outcome.best_epoch),
                    "best_validation_loss": float(outcome.best_validation_loss),
                    "epochs_observed": len(outcome.history),
                }
            )
        candidate_outcomes.append(
            {
                "weight": float(weight),
                "validation_loss": float(np.mean(validation_losses)),
                "selected_epochs": max(
                    1, int(np.floor(float(np.median(selected_epochs)) + 0.5))
                ),
                "folds": folds,
            }
        )

    selected = min(
        candidate_outcomes,
        key=lambda value: (value["validation_loss"], value["weight"]),
    )
    final_source_x = x_me_std
    final_target_x = x_selected_std
    final_test_x = x_test_std
    if method == "eegnet_ea":
        final_whitener = _fit_ea_whitener(
            np.concatenate([x_me_std, x_selected_std], axis=0), ea_epsilon
        )
        final_source_x = _apply_ea(x_me_std, final_whitener)
        final_target_x = _apply_ea(x_selected_std, final_whitener)
        final_test_x = _apply_ea(x_test_std, final_whitener)
    if method == "eegnet_mcd":
        final = _train_mcd(
            x_me_std, y_me, x_selected_std, y_mi_selected, None, None,
            sfreq, config, seed, requested_device, float(selected["weight"]),
            initial_state, epochs=int(selected["selected_epochs"]),
            model_factory=model_factory,
        )
        probabilities = _predict_mcd(
            final.state_dict, x_test_std, sfreq, requested_device,
            int(config["deep_training"]["batch_size"]),
        )
    else:
        final = _train_adaptation(
            method, final_source_x, y_me, final_target_x, y_mi_selected,
            None, None, sfreq, config, seed, requested_device,
            float(selected["weight"]),
            initial_state if method in PRETRAINED_DOMAIN_METHODS else None,
            epochs=int(selected["selected_epochs"]),
            model_factory=model_factory,
        )
        probabilities = _predict(
            final.state_dict, final_test_x, sfreq, requested_device,
            int(config["deep_training"]["batch_size"]), model_factory=model_factory,
        )
    adaptation = config["domain_adaptation"]
    metadata = {
        "fit_trials": int(
            min(len(value[0]) for value in epoch_selection_folds)
            if epoch_selection_folds
            else len(y_mi_fit)
        ),
        "validation_trials": int(
            sum(len(value[1]) for value in epoch_selection_folds)
            if epoch_selection_folds
            else len(y_mi_validation)
        ),
        "selected_trials": int(len(y_mi_selected)),
        "source_trials": int(len(y_me)),
        "selected_epochs": int(selected["selected_epochs"]),
        "best_validation_loss": float(selected["validation_loss"]),
        "initialization": (
            "ME-pretrained exact EEGNetv4"
            if method in PRETRAINED_DOMAIN_METHODS
            else "random exact EEGNetv4"
        ),
        "backbone": "Exact EEGNetv4-compatible graph with unchanged inference shape",
        "source_sampling": "one size-matched source batch per target batch, shuffled and cycled without replacement",
        "source_classification_weight": float(
            adaptation["source_classification_weight"]
        ),
        "hyperparameter_selection": {
            "mode": "inner_validation" if len(candidates) > 1 else "none",
            "metric": "target_MI_validation_cross_entropy",
            "selected_weight": float(selected["weight"]),
            "candidates": [
                {
                    "weight": float(value["weight"]),
                    "validation_loss": float(value["validation_loss"]),
                    "selected_epochs": int(value["selected_epochs"]),
                    "folds": value["folds"],
                }
                for value in candidate_outcomes
            ],
        },
        "epoch_selection": {
            "mode": "stratified_kfold" if epoch_selection_folds else "holdout",
            "aggregation": (
                "median_best_epoch"
                if epoch_selection_folds
                else "single_holdout_best_epoch"
            ),
        },
        "normalization": {
            "selection_fit_scope": "all ME source trials",
            "final_fit_scope": "all ME source trials",
            "selection": source_standardizer.to_dict(),
            "final": source_standardizer.to_dict(),
            "test_statistics_fitted": False,
        },
        "outer_test_used_for_selection": False,
        "train_only_parameter_count": int(final.train_only_parameter_count),
        "final_history": final.history,
    }
    if method == "eegnet_dann":
        metadata["objective"] = {
            "type": "supervised_DANN",
            "gradient_reversal_schedule": "2/(1+exp(-gamma*p))-1",
            "schedule_gamma": float(adaptation["dann_schedule_gamma"]),
            "domain_head_hidden_units": [
                int(value) for value in adaptation["dann_hidden_units"]
            ],
            "domain_head_dropout": float(adaptation["dann_dropout"]),
        }
    elif method == "eegnet_deep_coral":
        metadata["objective"] = {
            "type": "Deep_CORAL",
            "coral_definition": "squared covariance distance divided by 4*d^2",
        }
    elif method == "eegnet_me_joint_pretrained":
        metadata["objective"] = {
            "type": "balanced_ME_MI_joint_training",
            "pretraining": True,
            "alignment": "none",
        }
    elif method == "eegnet_mmd":
        metadata["objective"] = {
            "type": "supervised_multi_kernel_MMD",
            "kernel": "Gaussian bandwidths [0.5, 1, 2] times detached batch median",
        }
    elif method == "eegnet_cdan":
        metadata["objective"] = {
            "type": "conditional_adversarial_domain_adaptation",
            "conditioning": "multilinear feature-probability outer product",
        }
    elif method == "eegnet_mcd":
        metadata["objective"] = {
            "type": "supervised_maximum_classifier_discrepancy",
            "classifier_heads": 2,
            "head_initialization": "first ME-pretrained, second independently random",
            "training": "classification, maximize target discrepancy, minimize target discrepancy",
        }
    elif method == "eegnet_ea":
        metadata["objective"] = {
            "type": "train_only_global_euclidean_alignment_plus_joint_training",
            "covariance": "mean centered-trial covariance over ME plus target-training trials with trace-scaled ridge",
            "selection_reference_scope": "all ME source trials plus inner-fit selected MI trials",
            "final_reference_scope": "all ME source trials plus all selected MI trials",
            "outer_test_statistics_fitted": False,
            "alignment_label_free": True,
            "training_uses_selected_MI_labels": True,
        }
    else:
        metadata["objective"] = {
            "type": "balanced_ME_MI_joint_training",
            "pretraining": False,
        }
    return probabilities, metadata
