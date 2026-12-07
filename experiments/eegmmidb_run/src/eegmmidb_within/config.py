from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "experiment.json"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path).resolve() if path else DEFAULT_CONFIG
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    config["_config_path"] = str(config_path)
    config["_project_root"] = str(PROJECT_ROOT)

    data_root = Path(config["data_root"])
    artifact_root = Path(config["artifact_root"])
    if not artifact_root.is_absolute():
        artifact_root = PROJECT_ROOT / artifact_root
    config["data_root"] = str(data_root.resolve())
    config["artifact_root"] = str(artifact_root.resolve())
    if config.get("evaluation_role") not in {"development", "confirmatory"}:
        raise ValueError("evaluation_role must be 'development' or 'confirmatory'")
    exposure = config.get("outcome_exposure")
    if exposure is not None:
        if exposure.get("status") != "exposed":
            raise ValueError("outcome_exposure.status must be 'exposed' when declared")
        if exposure.get("confirmatory_claims_allowed") is not False:
            raise ValueError("Exposed-outcome configs must set confirmatory_claims_allowed=false")
        if config.get("evaluation_role") != "development":
            raise ValueError("An exposed-outcome protocol can only run as development")
    normalization = config.get("normalization", {})
    if normalization.get("mode") != "train_channel_standardization":
        raise ValueError("normalization.mode must be 'train_channel_standardization'")
    if normalization.get("transfer_reference") != "ME_source":
        raise ValueError("normalization.transfer_reference must be 'ME_source'")
    if float(normalization.get("epsilon", 0.0)) <= 0:
        raise ValueError("normalization.epsilon must be positive")
    information_gain = config.get("information_gain")
    if information_gain is not None:
        if int(config.get("input_channels", 0)) != 64:
            raise ValueError("Information-gain protocol requires 64 input channels")
        expected_information_methods = {
            "m0_mi_only",
            "m1_me_finetune",
            "m2_me_mi_joint",
            "m3_shuffled_me_finetune",
            "m4_phase_random_pretrain",
            "m5_mi_only_step_matched",
        }
        method_fractions = config.get("method_fractions", {})
        if set(method_fractions) != expected_information_methods:
            raise ValueError(
                "Information-gain method_fractions must register exactly M0--M5"
            )
        configured_positive = {float(value) for value in config["mi_fractions"]}
        if not configured_positive or min(configured_positive) <= 0:
            raise ValueError(
                "information-gain mi_fractions must contain positive support budgets"
            )
        zero_shot_methods = {
            "m1_me_finetune",
            "m3_shuffled_me_finetune",
            "m4_phase_random_pretrain",
        }
        for method, values in method_fractions.items():
            registered = {float(value) for value in values}
            expected = configured_positive | (
                {0.0} if method in zero_shot_methods else set()
            )
            if registered != expected or len(values) != len(registered):
                raise ValueError(
                    f"{method} fractions must exactly match the preregistered "
                    "positive budgets and its zero-shot eligibility"
                )
        required_information_keys = {
            "random_repeats",
            "inner_folds",
            "fixed_epochs_by_fraction",
            "joint_source_weight",
            "probe",
            "analysis",
        }
        if set(information_gain) != required_information_keys:
            raise ValueError(
                "information_gain must define exactly "
                + ", ".join(sorted(required_information_keys))
            )
        if int(information_gain["random_repeats"]) < 1:
            raise ValueError("information_gain.random_repeats must be positive")
        if int(information_gain["inner_folds"]) < 2:
            raise ValueError("information_gain.inner_folds must be at least 2")
        fixed = information_gain["fixed_epochs_by_fraction"]
        expected_fixed_keys = {"mi_005"} if 0.05 in configured_positive else set()
        if set(fixed) != expected_fixed_keys or any(
            int(value) < 1 for value in fixed.values()
        ):
            raise ValueError(
                "information_gain.fixed_epochs_by_fraction must define a positive "
                "mi_005 value exactly when the 5% support budget is registered"
            )
        if float(information_gain["joint_source_weight"]) < 0:
            raise ValueError("information_gain.joint_source_weight must be non-negative")
        expected_probe = {
            "type": "standardized_logistic_regression",
            "C": 1.0,
            "solver": "liblinear",
            "max_iter": 2000,
        }
        if information_gain["probe"] != expected_probe:
            raise ValueError(
                "information_gain.probe is frozen to StandardScaler + "
                "LogisticRegression(C=1, solver='liblinear')"
            )
        analysis = information_gain["analysis"]
        if set(analysis) != {"bootstrap_resamples", "alpha", "subject_unit"}:
            raise ValueError("information_gain.analysis has unexpected keys")
        if int(analysis["bootstrap_resamples"]) < 1000:
            raise ValueError("information_gain.analysis.bootstrap_resamples must be at least 1000")
        if not 0 < float(analysis["alpha"]) < 1:
            raise ValueError("information_gain.analysis.alpha must be in (0, 1)")
        if analysis["subject_unit"] != "average_repeats_then_subject_paired":
            raise ValueError("information_gain analysis must use the subject as statistical unit")
    hetr_losses = config.get("deep_training", {}).get("hetr_auxiliary_losses")
    if hetr_losses is not None:
        required_hetr_losses = {
            "mirror_classification_weight",
            "equivariance_weight",
            "orthogonality_weight",
        }
        if set(hetr_losses) != required_hetr_losses:
            raise ValueError(
                "deep_training.hetr_auxiliary_losses must define exactly "
                + ", ".join(sorted(required_hetr_losses))
            )
        if min(float(hetr_losses[key]) for key in required_hetr_losses) < 0:
            raise ValueError("HETR auxiliary loss weights must be non-negative")
    domain_adaptation = config.get("domain_adaptation")
    if domain_adaptation is not None:
        required_domain_keys = {
            "source_classification_weight",
            "coral_weight_candidates",
            "dann_weight_candidates",
            "dann_hidden_units",
            "dann_dropout",
            "dann_schedule_gamma",
            "selection_metric",
        }
        if set(domain_adaptation) != required_domain_keys:
            raise ValueError(
                "domain_adaptation must define exactly "
                + ", ".join(sorted(required_domain_keys))
            )
        if float(domain_adaptation["source_classification_weight"]) < 0:
            raise ValueError("domain_adaptation.source_classification_weight must be non-negative")
        coral_weights = [
            float(value) for value in domain_adaptation["coral_weight_candidates"]
        ]
        dann_weights = [
            float(value) for value in domain_adaptation["dann_weight_candidates"]
        ]
        if not coral_weights or min(coral_weights) < 0 or len(coral_weights) != len(set(coral_weights)):
            raise ValueError("CORAL candidates must be non-empty, unique, and non-negative")
        if not dann_weights or min(dann_weights) < 0 or len(dann_weights) != len(set(dann_weights)):
            raise ValueError("DANN candidates must be non-empty, unique, and non-negative")
        hidden = [int(value) for value in domain_adaptation["dann_hidden_units"]]
        if not hidden or min(hidden) <= 0:
            raise ValueError("domain_adaptation.dann_hidden_units must contain positive widths")
        if not 0 <= float(domain_adaptation["dann_dropout"]) < 1:
            raise ValueError("domain_adaptation.dann_dropout must be in [0, 1)")
        if float(domain_adaptation["dann_schedule_gamma"]) <= 0:
            raise ValueError("domain_adaptation.dann_schedule_gamma must be positive")
        if domain_adaptation["selection_metric"] != "target_MI_validation_cross_entropy":
            raise ValueError(
                "domain_adaptation.selection_metric must be target_MI_validation_cross_entropy"
            )
    target_guided = config.get("target_guided_transfer")
    if target_guided is not None:
        required_target_guided_keys = {
            "source_classification_weight",
            "selection_metric",
            "target_weighting_temperature_candidates",
            "target_weighting_power_candidates",
            "target_weighting_bounds",
            "prototype_weight_candidates",
            "prototype_temperature_candidates",
            "ot_weight_candidates",
            "ot_epsilon_candidates",
            "ot_sinkhorn_iterations",
            "ot_mixup_alpha",
        }
        if set(target_guided) != required_target_guided_keys:
            raise ValueError(
                "target_guided_transfer must define exactly "
                + ", ".join(sorted(required_target_guided_keys))
            )
        if float(target_guided["source_classification_weight"]) < 0:
            raise ValueError(
                "target_guided_transfer.source_classification_weight must be non-negative"
            )
        if target_guided["selection_metric"] != "target_MI_validation_cross_entropy":
            raise ValueError(
                "target_guided_transfer.selection_metric must be "
                "target_MI_validation_cross_entropy"
            )

        positive_candidate_keys = (
            "target_weighting_temperature_candidates",
            "target_weighting_power_candidates",
            "prototype_temperature_candidates",
            "ot_epsilon_candidates",
        )
        nonnegative_candidate_keys = (
            "prototype_weight_candidates",
            "ot_weight_candidates",
        )
        for key in positive_candidate_keys + nonnegative_candidate_keys:
            values = [float(value) for value in target_guided[key]]
            minimum = 0.0 if key in nonnegative_candidate_keys else float("inf")
            invalid_minimum = min(values, default=minimum) < 0
            if key in positive_candidate_keys:
                invalid_minimum = min(values, default=0.0) <= 0
            if not values or invalid_minimum or len(values) != len(set(values)):
                qualifier = "positive" if key in positive_candidate_keys else "non-negative"
                raise ValueError(
                    f"target_guided_transfer.{key} must contain unique {qualifier} values"
                )
        bounds = [float(value) for value in target_guided["target_weighting_bounds"]]
        if len(bounds) != 2 or not 0 < bounds[0] <= 1 <= bounds[1]:
            raise ValueError(
                "target_guided_transfer.target_weighting_bounds must satisfy "
                "0 < low <= 1 <= high"
            )
        if int(target_guided["ot_sinkhorn_iterations"]) < 1:
            raise ValueError(
                "target_guided_transfer.ot_sinkhorn_iterations must be positive"
            )
        if float(target_guided["ot_mixup_alpha"]) <= 0:
            raise ValueError("target_guided_transfer.ot_mixup_alpha must be positive")
    low_budget = config.get("low_budget_epoch_selection", {})
    if int(low_budget.get("inner_folds", 0)) < 2:
        raise ValueError("low_budget_epoch_selection.inner_folds must be at least 2")
    if low_budget.get("epoch_aggregation") != "median_best_epoch":
        raise ValueError("low_budget_epoch_selection.epoch_aggregation must be 'median_best_epoch'")
    if not 0 < float(low_budget.get("maximum_mi_fraction", 0.0)) <= 1:
        raise ValueError("low_budget_epoch_selection.maximum_mi_fraction must be in (0, 1]")
    per_fraction_folds = low_budget.get("inner_folds_by_fraction", {})
    if not isinstance(per_fraction_folds, dict):
        raise ValueError("low_budget_epoch_selection.inner_folds_by_fraction must be an object")
    if any(int(value) < 2 for value in per_fraction_folds.values()):
        raise ValueError(
            "low_budget_epoch_selection.inner_folds_by_fraction values must be at least 2"
        )
    low_fractions = [
        float(value)
        for value in config["mi_fractions"]
        if float(value) <= float(low_budget["maximum_mi_fraction"])
    ]
    if information_gain is not None:
        expected_low_keys = {
            f"mi_{int(round(value * 100)):03d}" for value in low_fractions
        }
        if set(per_fraction_folds) != expected_low_keys:
            raise ValueError(
                "Information-gain inner_folds_by_fraction must exactly cover "
                "the configured low-support budgets"
            )
    required_low_fractions = {0.2, 0.4} & {float(value) for value in config["mi_fractions"]}
    if not required_low_fractions <= set(low_fractions):
        raise ValueError(
            "The low-budget epoch-selection rule must cover configured MI fractions 0.2 and 0.4"
        )
    inference = config.get("inference", {})
    if inference.get("omnibus_test") != "friedman":
        raise ValueError("inference.omnibus_test must be 'friedman'")
    if inference.get("pairwise_test") != "wilcoxon":
        raise ValueError("inference.pairwise_test must be 'wilcoxon'")
    if inference.get("multiple_comparison_correction") != "holm":
        raise ValueError("inference.multiple_comparison_correction must be 'holm'")
    if not 0 < float(inference.get("alpha", 0.0)) < 1:
        raise ValueError("inference.alpha must be in (0, 1)")
    rgcpt = config.get("rgcpt")
    if rgcpt is not None:
        if config.get("evaluation_role") == "confirmatory":
            freeze = config.get("stage_e_freeze", {})
            if freeze.get("status") != "frozen" or not freeze.get("freeze_id"):
                raise ValueError("Confirmatory RGCPT requires a frozen Stage-E declaration")
        if float(rgcpt.get("tau_g", 0.0)) <= 0:
            raise ValueError("rgcpt.tau_g must be positive")
        if float(rgcpt.get("lambda_me", -1.0)) < 0:
            raise ValueError("rgcpt.lambda_me must be non-negative")
        selection_mode = rgcpt.get("hyperparameter_selection", "fixed")
        if selection_mode not in {"fixed", "inner_validation"}:
            raise ValueError("rgcpt.hyperparameter_selection must be 'fixed' or 'inner_validation'")
        if config.get("evaluation_role") == "confirmatory" and selection_mode != "fixed":
            raise ValueError("Confirmatory RGCPT hyperparameters must be fixed before sealing")
        tau_candidates = [float(value) for value in rgcpt.get("tau_g_candidates", [])]
        lambda_candidates = [float(value) for value in rgcpt.get("lambda_me_candidates", [])]
        if selection_mode == "inner_validation":
            if not tau_candidates or min(tau_candidates) <= 0:
                raise ValueError("rgcpt.tau_g_candidates must contain positive values")
            if not lambda_candidates or min(lambda_candidates) < 0:
                raise ValueError("rgcpt.lambda_me_candidates must contain non-negative values")
        if float(rgcpt.get("variance_epsilon", 0.0)) <= 0:
            raise ValueError("rgcpt.variance_epsilon must be positive")
        scale_bounds = rgcpt.get("scale_bounds", [])
        if len(scale_bounds) != 2 or not 0 < float(scale_bounds[0]) <= 1 <= float(scale_bounds[1]):
            raise ValueError("rgcpt.scale_bounds must satisfy 0 < low <= 1 <= high")
        if rgcpt.get("gate_mode") not in {
            "risk",
            "all_one",
            "all_zero",
            "global",
            "permuted_labels",
        }:
            raise ValueError("Unsupported rgcpt.gate_mode")
        if rgcpt.get("transport_components") not in {"both", "mean", "scale"}:
            raise ValueError("Unsupported rgcpt.transport_components")

    if config.get("evaluation_role") == "confirmatory":
        formal_methods = config.get("formal_methods")
        if not isinstance(formal_methods, list) or not formal_methods:
            raise ValueError("Confirmatory config requires a non-empty formal_methods list")
        if len(formal_methods) != len(set(map(str, formal_methods))):
            raise ValueError("formal_methods must be unique")
        schedule = config.get("method_fractions")
        if not isinstance(schedule, dict) or set(schedule) != set(formal_methods):
            raise ValueError("method_fractions must explicitly cover every formal method")
        allowed_fractions = {float(value) for value in config["mi_fractions"]} | {0.0}
        normalized_schedule: dict[str, set[float]] = {}
        for method in formal_methods:
            values = [float(value) for value in schedule[method]]
            if not values or len(values) != len(set(values)):
                raise ValueError(f"{method}: method_fractions must be non-empty and unique")
            if not set(values) <= allowed_fractions:
                raise ValueError(f"{method}: method_fractions contains an unregistered MI fraction")
            normalized_schedule[str(method)] = set(values)
        preregistration = config.get("stage_e_preregistration")
        if not isinstance(preregistration, str) or not preregistration:
            raise ValueError("Confirmatory config requires stage_e_preregistration")
        preregistration_path = PROJECT_ROOT / preregistration
        if not preregistration_path.is_file():
            raise FileNotFoundError(f"Missing Stage-E preregistration: {preregistration_path}")
        comparisons = config.get("inference", {}).get("registered_comparisons")
        if not isinstance(comparisons, list) or not comparisons:
            raise ValueError("Confirmatory inference requires registered_comparisons")
        comparison_names: set[str] = set()
        for comparison in comparisons:
            name = str(comparison.get("name", ""))
            method_a = str(comparison.get("method_a", ""))
            method_b = str(comparison.get("method_b", ""))
            fractions = {float(value) for value in comparison.get("fractions", [])}
            if not name or name in comparison_names:
                raise ValueError("Registered comparison names must be non-empty and unique")
            comparison_names.add(name)
            if method_a not in normalized_schedule or method_b not in normalized_schedule:
                raise ValueError(f"{name}: comparison methods must be formally registered")
            if not fractions or not fractions <= (
                normalized_schedule[method_a] & normalized_schedule[method_b]
            ):
                raise ValueError(f"{name}: comparison fractions must be available for both methods")
            if comparison.get("family") not in {"primary", "secondary"}:
                raise ValueError(f"{name}: family must be 'primary' or 'secondary'")

    registry_path = PROJECT_ROOT / config["exclusion_registry"]
    with registry_path.open(encoding="utf-8") as handle:
        registry = json.load(handle)
    config["exclusion_registry_sha256"] = hashlib.sha256(registry_path.read_bytes()).hexdigest()
    registry_subjects = [row["subject"] for row in registry["excluded_subjects"]]
    if registry_subjects != config["excluded_subjects"]:
        raise ValueError("excluded_subjects differs from the frozen exclusion registry")
    if registry["policy_version"] != config["exclusion_policy_version"]:
        raise ValueError("exclusion_policy_version differs from the frozen exclusion registry")
    primary_subjects = expected_subjects(config)
    if len(primary_subjects) != int(config["expected_subject_count"]):
        raise ValueError(
            "expected_subject_count differs from the configured primary subject list"
        )
    sensitivity = set(config.get("registered_sensitivity_exclusions", []))
    unknown_sensitivity = sensitivity - set(primary_subjects)
    if unknown_sensitivity:
        raise ValueError(f"Registered sensitivity exclusions are not primary subjects: {sorted(unknown_sensitivity)}")
    return config


def expected_subjects(config: dict[str, Any]) -> list[str]:
    excluded = set(config["excluded_subjects"])
    included_range = config.get("included_subject_range")
    included = config.get("included_subjects")
    if included is not None and included_range is not None:
        raise ValueError(
            "Configure only one of included_subjects and included_subject_range"
        )
    if included_range is not None:
        if (
            not isinstance(included_range, list)
            or len(included_range) != 2
        ):
            raise ValueError("included_subject_range must be [first, last]")
        first, last = map(int, included_range)
        if not 1 <= first <= last <= 109:
            raise ValueError(
                "included_subject_range must satisfy 1 <= first <= last <= 109"
            )
        included = [f"S{number:03d}" for number in range(first, last + 1)]
    if included is None:
        return [
            f"S{number:03d}"
            for number in range(1, 110)
            if f"S{number:03d}" not in excluded
        ]
    normalized = [
        f"S{int(str(value).upper().removeprefix('S')):03d}"
        for value in included
    ]
    if len(normalized) != len(set(normalized)):
        raise ValueError("included_subjects must be unique")
    invalid = [
        subject
        for subject in normalized
        if not 1 <= int(subject.removeprefix("S")) <= 109
    ]
    if invalid:
        raise ValueError(f"included_subjects contains invalid IDs: {invalid}")
    overlap = sorted(set(normalized) & excluded)
    if overlap:
        raise ValueError(
            f"included_subjects contains frozen exclusions: {overlap}"
        )
    if normalized != sorted(normalized):
        raise ValueError("included_subjects must be sorted")
    return normalized
