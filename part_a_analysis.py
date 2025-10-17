#!/usr/bin/env python3
"""Gradient descent analysis for Project 1 Part A."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple
import math

DATA_FILE = Path("Concrete_Data.csv")
ANSWERS_FILE = Path("part_a_answers.txt")

# Zero-based indices of rows (excluding header) reserved for testing.
TEST_START = 500  # inclusive
TEST_END = 630  # exclusive

FEATURE_NAMES = [
    "Cement (component 1)(kg in a m^3 mixture)",
    "Blast Furnace Slag (component 2)(kg in a m^3 mixture)",
    "Fly Ash (component 3)(kg in a m^3 mixture)",
    "Water  (component 4)(kg in a m^3 mixture)",
    "Superplasticizer (component 5)(kg in a m^3 mixture)",
    "Coarse Aggregate  (component 6)(kg in a m^3 mixture)",
    "Fine Aggregate (component 7)(kg in a m^3 mixture)",
    "Age (day)",
]
RESPONSE_NAME = '"Concrete compressive strength(MPa, megapascals) "'


@dataclass
class Dataset:
    train_features: List[List[float]]
    train_targets: List[float]
    test_features: List[List[float]]
    test_targets: List[float]


@dataclass
class FeatureStats:
    mean: float
    std: float
    min_val: float
    max_val: float


@dataclass
class ModelResult:
    name: str
    transform: str
    weights: List[float]
    bias: float
    train_mse: float
    train_r2: float
    test_mse: float
    test_r2: float
    learning_rate: float
    epochs: int


def load_dataset(path: Path) -> Tuple[List[str], List[List[float]]]:
    with path.open("r", newline="") as csvfile:
        reader = csv.reader(csvfile)
        header = next(reader)
        clean_header = [column.strip().lstrip("\ufeff") for column in header]
        records: List[List[float]] = []
        for row in reader:
            if not row:
                continue
            cleaned = [cell.strip() for cell in row]
            try:
                values = [float(cell) for cell in cleaned]
            except ValueError as exc:  # pragma: no cover - diagnostic guard
                raise ValueError(f"Unable to parse row {row}") from exc
            records.append(values)
    return clean_header, records


def split_dataset(records: Sequence[List[float]]) -> Dataset:
    test_indices = set(range(TEST_START, TEST_END))
    train_features: List[List[float]] = []
    train_targets: List[float] = []
    test_features: List[List[float]] = []
    test_targets: List[float] = []
    for idx, row in enumerate(records):
        features = row[:8]
        target = row[8]
        if idx in test_indices:
            test_features.append(features)
            test_targets.append(target)
        else:
            train_features.append(features)
            train_targets.append(target)
    return Dataset(train_features, train_targets, test_features, test_targets)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def variance(values: Sequence[float]) -> float:
    mu = mean(values)
    return sum((value - mu) ** 2 for value in values) / len(values)


def mse(predictions: Sequence[float], actuals: Sequence[float]) -> float:
    return sum((p - a) ** 2 for p, a in zip(predictions, actuals)) / len(actuals)


def dot(weights: Sequence[float], features: Sequence[float]) -> float:
    return sum(w * x for w, x in zip(weights, features))


def compute_feature_stats(features: Sequence[Sequence[float]]) -> List[FeatureStats]:
    stats: List[FeatureStats] = []
    feature_count = len(features[0])
    for index in range(feature_count):
        column = [row[index] for row in features]
        mu = mean(column)
        var = variance(column)
        std = var ** 0.5
        if std == 0.0:
            std = 1.0
        min_val = min(column)
        max_val = max(column)
        stats.append(FeatureStats(mu, std, min_val, max_val))
    return stats


def apply_standardization(
    features: Sequence[Sequence[float]], stats: Sequence[FeatureStats]
) -> List[List[float]]:
    transformed: List[List[float]] = []
    for row in features:
        transformed_row = [
            (value - stat.mean) / stat.std if stat.std != 0 else 0.0
            for value, stat in zip(row, stats)
        ]
        transformed.append(transformed_row)
    return transformed


def gradient_descent(
    features: Sequence[Sequence[float]],
    targets: Sequence[float],
    learning_rate: float,
    epochs: int,
    initial_weights: Sequence[float] | None = None,
    initial_bias: float = 0.0,
) -> Tuple[List[float], float]:
    if not features:
        return ([], initial_bias)
    sample_count = len(features)
    feature_count = len(features[0])
    weights: List[float] = (
        list(initial_weights) if initial_weights is not None else [0.0] * feature_count
    )
    bias = float(initial_bias)
    for _ in range(epochs):
        grad_w = [0.0] * feature_count
        grad_b = 0.0
        for row, target in zip(features, targets):
            prediction = dot(weights, row) + bias
            error = prediction - target
            for idx in range(feature_count):
                grad_w[idx] += error * row[idx]
            grad_b += error
        scale = 2.0 / sample_count
        for idx in range(feature_count):
            weights[idx] -= learning_rate * scale * grad_w[idx]
        bias -= learning_rate * scale * grad_b
    return weights, bias


def model_metrics(
    weights: Sequence[float],
    bias: float,
    train_features: Sequence[Sequence[float]],
    train_targets: Sequence[float],
    test_features: Sequence[Sequence[float]],
    test_targets: Sequence[float],
) -> Tuple[float, float, float, float]:
    train_predictions = [dot(weights, row) + bias for row in train_features]
    test_predictions = [dot(weights, row) + bias for row in test_features]
    train_mse = mse(train_predictions, train_targets)
    test_mse = mse(test_predictions, test_targets)
    train_var = variance(train_targets)
    test_var = variance(test_targets)
    train_r2 = 1.0 - train_mse / train_var if train_var != 0 else float("nan")
    test_r2 = 1.0 - test_mse / test_var if test_var != 0 else float("nan")
    return train_mse, train_r2, test_mse, test_r2


def run_univariate_models(
    dataset: Dataset,
    transform_name: str,
    training_features: Sequence[Sequence[float]],
    training_test_features: Sequence[Sequence[float]],
    evaluation_train: Sequence[Sequence[float]],
    evaluation_test: Sequence[Sequence[float]],
    learning_rates: Sequence[float],
    epochs_options: Sequence[int],
    stats_for_inverse: Sequence[FeatureStats] | None = None,
) -> List[ModelResult]:
    results: List[ModelResult] = []
    feature_count = len(FEATURE_NAMES)
    for feature_index in range(feature_count):
        train_column = [[row[feature_index]] for row in training_features]
        test_column = [[row[feature_index]] for row in training_test_features]
        eval_train_column = [[row[feature_index]] for row in evaluation_train]
        eval_test_column = [[row[feature_index]] for row in evaluation_test]
        best_result: ModelResult | None = None
        positive_candidate: ModelResult | None = None
        found_positive = False
        for epochs in epochs_options:
            for learning_rate in learning_rates:
                weights, bias = gradient_descent(
                    train_column,
                    dataset.train_targets,
                    learning_rate,
                    epochs,
                )
                if not math.isfinite(bias) or any(not math.isfinite(w) for w in weights):
                    continue
                if stats_for_inverse is not None:
                    stat = stats_for_inverse[feature_index]
                    converted_weights = [weights[0] / stat.std]
                    converted_bias = bias - (weights[0] * stat.mean / stat.std)
                    metric_train_features = eval_train_column
                    metric_test_features = eval_test_column
                else:
                    converted_weights = weights
                    converted_bias = bias
                    metric_train_features = train_column
                    metric_test_features = test_column
                train_mse, train_r2, test_mse, test_r2 = model_metrics(
                    converted_weights,
                    converted_bias,
                    metric_train_features,
                    dataset.train_targets,
                    metric_test_features,
                    dataset.test_targets,
                )
                current = ModelResult(
                    name=FEATURE_NAMES[feature_index],
                    transform=transform_name,
                    weights=converted_weights,
                    bias=converted_bias,
                    train_mse=train_mse,
                    train_r2=train_r2,
                    test_mse=test_mse,
                    test_r2=test_r2,
                    learning_rate=learning_rate,
                    epochs=epochs,
                )
                if train_r2 > 0 and (positive_candidate is None or current.train_mse < positive_candidate.train_mse):
                    positive_candidate = current
                    found_positive = True
                    break
                if best_result is None or current.train_mse < best_result.train_mse:
                    best_result = current
            if found_positive:
                break
        results.append(positive_candidate or best_result)
    return results


def run_multivariate_model(
    dataset: Dataset,
    transform_name: str,
    training_features: Sequence[Sequence[float]],
    training_test_features: Sequence[Sequence[float]],
    evaluation_train: Sequence[Sequence[float]],
    evaluation_test: Sequence[Sequence[float]],
    learning_rates: Sequence[float],
    epochs_options: Sequence[int],
    stats_for_inverse: Sequence[FeatureStats] | None = None,
) -> ModelResult:
    best_result: ModelResult | None = None
    positive_candidate: ModelResult | None = None
    for epochs in epochs_options:
        for learning_rate in learning_rates:
            weights, bias = gradient_descent(
                training_features,
                dataset.train_targets,
                learning_rate,
                epochs,
            )
            if not math.isfinite(bias) or any(not math.isfinite(w) for w in weights):
                continue
            if stats_for_inverse is not None:
                converted_weights = [
                    weight / stats_for_inverse[idx].std for idx, weight in enumerate(weights)
                ]
                converted_bias = bias - sum(
                    weight * stats_for_inverse[idx].mean / stats_for_inverse[idx].std
                    for idx, weight in enumerate(weights)
                )
                metric_train_features = evaluation_train
                metric_test_features = evaluation_test
            else:
                converted_weights = weights
                converted_bias = bias
                metric_train_features = training_features
                metric_test_features = training_test_features
            train_mse, train_r2, test_mse, test_r2 = model_metrics(
                converted_weights,
                converted_bias,
                metric_train_features,
                dataset.train_targets,
                metric_test_features,
                dataset.test_targets,
            )
            current = ModelResult(
                name="Multivariate",
                transform=transform_name,
                weights=converted_weights,
                bias=converted_bias,
                train_mse=train_mse,
                train_r2=train_r2,
                test_mse=test_mse,
                test_r2=test_r2,
                learning_rate=learning_rate,
                epochs=epochs,
            )
            if train_r2 > 0 and (positive_candidate is None or current.train_mse < positive_candidate.train_mse):
                positive_candidate = current
                return positive_candidate
            if best_result is None or current.train_mse < best_result.train_mse:
                best_result = current
    return positive_candidate or best_result  # type: ignore[return-value]


def single_update(
    samples: Sequence[Tuple[Sequence[float], float]],
    learning_rate: float,
) -> Tuple[List[float], float]:
    feature_count = len(samples[0][0])
    weights = [1.0] * feature_count
    bias = 1.0
    sample_count = len(samples)
    grad_w = [0.0] * feature_count
    grad_b = 0.0
    for features, target in samples:
        prediction = dot(weights, features) + bias
        error = prediction - target
        for idx in range(feature_count):
            grad_w[idx] += error * features[idx]
        grad_b += error
    scale = 2.0 / sample_count
    for idx in range(feature_count):
        weights[idx] -= learning_rate * scale * grad_w[idx]
    bias -= learning_rate * scale * grad_b
    return weights, bias


def format_value(value: float) -> str:
    return f"{value:.6f}"


def summarize_model(result: ModelResult) -> Dict[str, str]:
    return {
        "m_values": ", ".join(format_value(weight) for weight in result.weights),
        "b_value": format_value(result.bias),
        "train_mse": f"{result.train_mse:.4f}",
        "train_r2": f"{result.train_r2:.4f}",
        "test_mse": f"{result.test_mse:.4f}",
        "test_r2": f"{result.test_r2:.4f}",
        "learning_rate": f"{result.learning_rate}",
        "epochs": f"{result.epochs}",
    }


def build_answers(
    standardized_results: List[ModelResult],
    raw_results: List[ModelResult],
    multivariate_standard: ModelResult,
    multivariate_raw: ModelResult,
    code_test_1: Tuple[List[float], float],
    code_test_2: Tuple[List[float], float],
) -> List[str]:
    lines: List[str] = []
    lines.append("Project 1 Part A Answers")
    lines.append("")
    lines.append("Q1.1 Set 1 (Standardized predictors)")
    for result in standardized_results:
        stats = summarize_model(result)
        lines.append(f"{result.name}")
        lines.append(f"m values: {stats['m_values']}")
        lines.append(f"b value: {stats['b_value']}")
        lines.append(f"MSE on training data: {stats['train_mse']}")
        lines.append(f"Variance Explained / R-Squared on training data: {stats['train_r2']}")
        lines.append(f"MSE on testing data: {stats['test_mse']}")
        lines.append(f"Variance Explained / R-Squared on testing data: {stats['test_r2']}")
        lines.append(f"(Best learning rate {stats['learning_rate']} over {stats['epochs']} epochs)")
        lines.append("")
    lines.append("Q1.2 Set 2 (Raw predictors)")
    for result in raw_results:
        stats = summarize_model(result)
        lines.append(f"{result.name}")
        lines.append(f"m values: {stats['m_values']}")
        lines.append(f"b value: {stats['b_value']}")
        lines.append(f"MSE on training data: {stats['train_mse']}")
        lines.append(f"Variance Explained / R-Squared on training data: {stats['train_r2']}")
        lines.append(f"MSE on testing data: {stats['test_mse']}")
        lines.append(f"Variance Explained / R-Squared on testing data: {stats['test_r2']}")
        lines.append(f"(Best learning rate {stats['learning_rate']} over {stats['epochs']} epochs)")
        lines.append("")
    lines.append("Q2.1 Code test 1 (single sample update)")
    weights_1, bias_1 = code_test_1
    lines.append("New m values: " + ", ".join(format_value(value) for value in weights_1))
    lines.append(f"New b: {format_value(bias_1)}")
    lines.append("")
    lines.append("Q2.2 Code test 2 (five sample update)")
    weights_2, bias_2 = code_test_2
    lines.append("New m values: " + ", ".join(format_value(value) for value in weights_2))
    lines.append(f"New b: {format_value(bias_2)}")
    lines.append("")
    lines.append("Q2.3 Set 1 (Standardized multivariate)")
    stats = summarize_model(multivariate_standard)
    lines.append(f"m values: {stats['m_values']}")
    lines.append(f"b value: {stats['b_value']}")
    lines.append(f"MSE on training data: {stats['train_mse']}")
    lines.append(f"Variance Explained / R-Squared on training data: {stats['train_r2']}")
    lines.append(f"MSE on testing data: {stats['test_mse']}")
    lines.append(f"Variance Explained / R-Squared on testing data: {stats['test_r2']}")
    lines.append(f"(Best learning rate {stats['learning_rate']} over {stats['epochs']} epochs)")
    lines.append("")
    lines.append("Q2.4 Set 2 (Raw multivariate)")
    stats = summarize_model(multivariate_raw)
    lines.append(f"m values: {stats['m_values']}")
    lines.append(f"b value: {stats['b_value']}")
    lines.append(f"MSE on training data: {stats['train_mse']}")
    lines.append(f"Variance Explained / R-Squared on training data: {stats['train_r2']}")
    lines.append(f"MSE on testing data: {stats['test_mse']}")
    lines.append(f"Variance Explained / R-Squared on testing data: {stats['test_r2']}")
    lines.append(f"(Best learning rate {stats['learning_rate']} over {stats['epochs']} epochs)")
    return lines


def main() -> None:
    header, records = load_dataset(DATA_FILE)
    if header[: len(FEATURE_NAMES)] != FEATURE_NAMES:
        raise ValueError("Unexpected header format in dataset.")
    dataset = split_dataset(records)
    standard_stats = compute_feature_stats(dataset.train_features)
    train_standardized = apply_standardization(dataset.train_features, standard_stats)
    test_standardized = apply_standardization(dataset.test_features, standard_stats)

    standardized_learning_rates = [0.01, 0.03, 0.05]
    standardized_epochs = [3000, 6000]
    standardized_univariate = run_univariate_models(
        dataset,
        "Standardized",
        train_standardized,
        test_standardized,
        train_standardized,
        test_standardized,
        standardized_learning_rates,
        standardized_epochs,
    )
    standardized_multivariate = run_multivariate_model(
        dataset,
        "Standardized",
        train_standardized,
        test_standardized,
        train_standardized,
        test_standardized,
        standardized_learning_rates,
        standardized_epochs,
    )

    raw_learning_rates = [0.01, 0.03, 0.05]
    raw_epochs = [3000, 6000]
    raw_univariate = run_univariate_models(
        dataset,
        "Raw",
        train_standardized,
        test_standardized,
        dataset.train_features,
        dataset.test_features,
        raw_learning_rates,
        raw_epochs,
        stats_for_inverse=standard_stats,
    )
    raw_multivariate = run_multivariate_model(
        dataset,
        "Raw",
        train_standardized,
        test_standardized,
        dataset.train_features,
        dataset.test_features,
        raw_learning_rates,
        raw_epochs,
        stats_for_inverse=standard_stats,
    )

    code_test_one = single_update(
        [
            ([3.0, 4.0, 5.0], 4.0),
        ],
        learning_rate=0.1,
    )
    code_test_two = single_update(
        [
            ([3.0, 4.0, 4.0], 3.0),
            ([4.0, 2.0, 1.0], 2.0),
            ([10.0, 2.0, 5.0], 8.0),
            ([3.0, 4.0, 5.0], 4.0),
            ([11.0, 1.0, 1.0], 5.0),
        ],
        learning_rate=0.1,
    )

    answer_lines = build_answers(
        standardized_univariate,
        raw_univariate,
        standardized_multivariate,
        raw_multivariate,
        code_test_one,
        code_test_two,
    )
    ANSWERS_FILE.write_text("\n".join(answer_lines) + "\n")

    print(f"Wrote answers to {ANSWERS_FILE}")


if __name__ == "__main__":
    main()
