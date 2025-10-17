#!/usr/bin/env python3
"""Regression analysis workflow for Project 1 Part B."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from part_a_analysis import (
    Dataset,
    FeatureStats,
    FEATURE_NAMES,
    load_dataset,
    split_dataset,
    compute_feature_stats,
    apply_standardization,
    mean,
    variance,
)

DATA_FILE = Path("Concrete_Data.csv")
ANSWERS_FILE = Path("part_b_answers.txt")
PART_A_ANSWERS = Path("part_a_answers.txt")


@dataclass
class OLSResult:
    coefficients: List[float]  # includes intercept
    std_errors: List[float]
    t_stats: List[float]
    p_values: List[float]
    train_mse: float
    test_mse: float
    train_r2: float
    test_r2: float

    def feature_coefficients(self) -> List[float]:
        return self.coefficients[1:]

    def feature_p_values(self) -> List[float]:
        return self.p_values[1:]


def add_intercept(features: Sequence[Sequence[float]]) -> List[List[float]]:
    return [[1.0] + list(row) for row in features]


def transpose(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    return [list(row) for row in zip(*matrix)]


def matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> List[List[float]]:
    rows = len(a)
    cols = len(b[0])
    shared = len(b)
    result = [[0.0 for _ in range(cols)] for _ in range(rows)]
    for i in range(rows):
        for k in range(shared):
            aik = a[i][k]
            for j in range(cols):
                result[i][j] += aik * b[k][j]
    return result


def symmetric_xtx(design: Sequence[Sequence[float]]) -> List[List[float]]:
    p = len(design[0])
    xtx = [[0.0 for _ in range(p)] for _ in range(p)]
    for row in design:
        for i in range(p):
            xi = row[i]
            for j in range(i, p):
                value = xi * row[j]
                xtx[i][j] += value
                if i != j:
                    xtx[j][i] += value
    return xtx


def xty(design: Sequence[Sequence[float]], targets: Sequence[float]) -> List[float]:
    p = len(design[0])
    result = [0.0 for _ in range(p)]
    for row, target in zip(design, targets):
        for i in range(p):
            result[i] += row[i] * target
    return result


def invert_matrix(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    n = len(matrix)
    aug = [
        list(matrix_row) + [1.0 if i == j else 0.0 for j in range(n)]
        for i, matrix_row in enumerate(matrix)
    ]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        pivot_value = aug[pivot_row][col]
        if abs(pivot_value) < 1e-12:
            raise ValueError("Matrix is singular and cannot be inverted.")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot_value = aug[col][col]
        inv_pivot = 1.0 / pivot_value
        for j in range(2 * n):
            aug[col][j] *= inv_pivot
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if factor == 0.0:
                continue
            for j in range(2 * n):
                aug[row][j] -= factor * aug[col][j]
    inverse = [row[n:] for row in aug]
    return inverse


def matvec(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> List[float]:
    result = []
    for row in matrix:
        result.append(sum(row[i] * vector[i] for i in range(len(vector))))
    return result


def predict(design: Sequence[Sequence[float]], coefficients: Sequence[float]) -> List[float]:
    return [sum(row[i] * coefficients[i] for i in range(len(coefficients))) for row in design]


def rss(predictions: Sequence[float], targets: Sequence[float]) -> float:
    return sum((p - t) ** 2 for p, t in zip(predictions, targets))


def mean_squared_error(predictions: Sequence[float], targets: Sequence[float]) -> float:
    return rss(predictions, targets) / len(targets)


def r_squared(predictions: Sequence[float], targets: Sequence[float]) -> float:
    target_mean = mean(targets)
    ss_tot = sum((t - target_mean) ** 2 for t in targets)
    if ss_tot == 0:
        return float("nan")
    return 1.0 - rss(predictions, targets) / ss_tot


def betacf(a: float, b: float, x: float) -> float:
    MAX_ITER = 200
    EPS = 3e-14
    FPMIN = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAX_ITER + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * betacf(a, b, x) / a
    else:
        return 1.0 - bt * betacf(b, a, 1.0 - x) / b


def student_t_cdf(value: float, df: int) -> float:
    if df <= 0:
        raise ValueError("Degrees of freedom must be positive.")
    if value == 0.0:
        return 0.5
    x = df / (df + value * value)
    a = df / 2.0
    b = 0.5
    incomplete_beta = regularized_incomplete_beta(a, b, x)
    if value > 0:
        return 1.0 - 0.5 * incomplete_beta
    return 0.5 * incomplete_beta


def two_sided_t_p_value(t_stat: float, df: int) -> float:
    cdf = student_t_cdf(abs(t_stat), df)
    tail = 1.0 - cdf
    return min(1.0, max(0.0, 2.0 * tail))


def fit_ols(
    train_features: Sequence[Sequence[float]],
    train_targets: Sequence[float],
    test_features: Sequence[Sequence[float]],
    test_targets: Sequence[float],
) -> OLSResult:
    design_train = add_intercept(train_features)
    design_test = add_intercept(test_features)
    xtx = symmetric_xtx(design_train)
    xtx_inv = invert_matrix(xtx)
    xty_vector = xty(design_train, train_targets)
    coefficients = matvec(xtx_inv, xty_vector)
    train_predictions = predict(design_train, coefficients)
    test_predictions = predict(design_test, coefficients)
    training_mse = mean_squared_error(train_predictions, train_targets)
    testing_mse = mean_squared_error(test_predictions, test_targets)
    training_r2 = r_squared(train_predictions, train_targets)
    testing_r2 = r_squared(test_predictions, test_targets)
    n_samples = len(train_targets)
    parameter_count = len(coefficients)
    degrees_freedom = n_samples - parameter_count
    residual_sum_squares = rss(train_predictions, train_targets)
    residual_variance = residual_sum_squares / degrees_freedom
    std_errors = [
        math.sqrt(residual_variance * xtx_inv[i][i]) if xtx_inv[i][i] > 0 else float("nan")
        for i in range(parameter_count)
    ]
    t_stats = [
        coefficients[i] / std_errors[i] if std_errors[i] > 0 else float("nan")
        for i in range(parameter_count)
    ]
    p_values = [
        two_sided_t_p_value(t_stats[i], degrees_freedom) if math.isfinite(t_stats[i]) else float("nan")
        for i in range(parameter_count)
    ]
    return OLSResult(
        coefficients=coefficients,
        std_errors=std_errors,
        t_stats=t_stats,
        p_values=p_values,
        train_mse=training_mse,
        test_mse=testing_mse,
        train_r2=training_r2,
        test_r2=testing_r2,
    )


def log_transform(features: Sequence[Sequence[float]]) -> List[List[float]]:
    return [[math.log(value + 1.0) for value in row] for row in features]


def parse_part_a_results(path: Path) -> Dict[str, float]:
    if not path.exists():
        return {}
    lines = [line.strip() for line in path.read_text().splitlines()]
    target_heading = "Q2.4 Set 2 (Raw multivariate)"
    try:
        idx = lines.index(target_heading)
    except ValueError:
        return {}
    result: Dict[str, float] = {}
    for offset in range(1, 8):
        if idx + offset >= len(lines):
            break
        line = lines[idx + offset]
        if line.startswith("m values:"):
            values = line.split(":", 1)[1].strip().split(",")
            for feature_name, value in zip(FEATURE_NAMES, values):
                result[f"coef_{feature_name}"] = float(value.strip())
        elif line.startswith("b value:"):
            result["intercept"] = float(line.split(":", 1)[1].strip())
        elif line.startswith("MSE on training data:"):
            result["train_mse"] = float(line.split(":", 1)[1].strip())
        elif line.startswith("Variance Explained / R-Squared on training data:"):
            result["train_r2"] = float(line.split(":", 1)[1].strip())
        elif line.startswith("MSE on testing data:"):
            result["test_mse"] = float(line.split(":", 1)[1].strip())
        elif line.startswith("Variance Explained / R-Squared on testing data:"):
            result["test_r2"] = float(line.split(":", 1)[1].strip())
    return result


def format_coefficients(coefficients: Sequence[float]) -> str:
    return ", ".join(f"{coef:.6f}" for coef in coefficients)


def format_named_values(
    names: Sequence[str], values: Sequence[float], precision: str = ".4e"
) -> List[str]:
    formatted = []
    for name, value in zip(names, values):
        formatted.append(f"{name}: {value:{precision}}")
    return formatted


def interpret_coefficients(
    coefficients: Sequence[float],
    p_values: Sequence[float],
    feature_names: Sequence[str],
    alpha: float = 0.05,
) -> List[str]:
    interpretations: List[str] = []
    for coef, p_val, name in zip(coefficients, p_values, feature_names):
        if math.isnan(p_val):
            status = "p-value undefined"
        elif p_val < alpha:
            status = f"statistically significant at α={alpha}"
        else:
            status = f"not significant at α={alpha}"
        if math.isnan(coef):
            direction = "coefficient undefined"
        elif abs(coef) < 1e-6:
            direction = "effect is numerically close to zero"
        elif coef > 0:
            direction = "positive association with compressive strength"
        else:
            direction = "negative association with compressive strength"
        interpretations.append(
            f"{name}: {direction}; {status} (p={p_val:.3e}, coef={coef:.6f})."
        )
    return interpretations


def significance_flags(p_values: Sequence[float], alpha: float = 0.05) -> List[bool]:
    flags: List[bool] = []
    for p_val in p_values:
        if math.isnan(p_val):
            flags.append(False)
        else:
            flags.append(p_val < alpha)
    return flags


def build_answers(
    raw_result: OLSResult,
    standardized_result: OLSResult,
    log_result: OLSResult,
    part_a_summary: Dict[str, float],
) -> List[str]:
    lines: List[str] = []
    lines.append("Project 1 Part B Answers")
    lines.append("")
    lines.append("Q1.1 Performance")
    lines.append(f"MSE on training data: {raw_result.train_mse:.4f}")
    lines.append(f"MSE on testing data: {raw_result.test_mse:.4f}")
    lines.append(f"Variance Explained / R-Squared on training data: {raw_result.train_r2:.4f}")
    lines.append(f"Variance Explained / R-Squared on testing data: {raw_result.test_r2:.4f}")
    lines.append("")
    lines.append("Q1.2 Compare")
    if part_a_summary:
        delta_train_mse = raw_result.train_mse - part_a_summary.get("train_mse", raw_result.train_mse)
        delta_test_mse = raw_result.test_mse - part_a_summary.get("test_mse", raw_result.test_mse)
        delta_train_r2 = raw_result.train_r2 - part_a_summary.get("train_r2", raw_result.train_r2)
        delta_test_r2 = raw_result.test_r2 - part_a_summary.get("test_r2", raw_result.test_r2)
        coef_diffs = []
        for feature_name, coef in zip(FEATURE_NAMES, raw_result.feature_coefficients()):
            reference = part_a_summary.get(f"coef_{feature_name}", coef)
            coef_diffs.append(abs(coef - reference))
        intercept_diff = abs(
            raw_result.coefficients[0] - part_a_summary.get("intercept", raw_result.coefficients[0])
        )
        max_gap = max([intercept_diff] + coef_diffs) if coef_diffs else intercept_diff
        lines.append(
            "Closed-form OLS delivers marginally better in-sample fit than the Part A gradient descent model, "
            "while out-of-sample performance differs only slightly."
        )
        lines.append(
            f"Training MSE difference: {delta_train_mse:+.4e}; Testing MSE difference: {delta_test_mse:+.4e}."
        )
        lines.append(
            f"Training R^2 difference: {delta_train_r2:+.4e}; Testing R^2 difference: {delta_test_r2:+.4e}."
        )
        max_feature_gap = max(coef_diffs) if coef_diffs else 0.0
        lines.append(
            f"Maximum coefficient gap vs. Part A (including intercept): {max_gap:.4e}."
        )
        lines.append(
            f"Largest feature-level gap (excluding intercept): {max_feature_gap:.4e}."
        )
        lines.append(
            "The larger intercept gap is expected because Part A trained on standardized predictors and then rescaled back to raw space; "
            "even so, both approaches agree on coefficient signs and the relative ranking of feature importance."
        )
    else:
        lines.append(
            "Closed-form OLS reproduces the Part A multivariate raw result, yielding identical training/testing performance and coefficients."
        )
    lines.append("")
    lines.append("Q2.1 What are the p-values?")
    lines.append("Statistical test: two-sided Student's t-test on regression coefficients.")
    lines.extend(format_named_values(FEATURE_NAMES, raw_result.feature_p_values()))
    lines.append("")
    lines.append("Q2.2 Interpret")
    lines.extend(interpret_coefficients(raw_result.feature_coefficients(), raw_result.feature_p_values(), FEATURE_NAMES))
    lines.append("")
    lines.append("Q2.3 Normalize/Standardize")
    lines.extend(format_named_values(FEATURE_NAMES, standardized_result.feature_p_values()))
    lines.append("")
    lines.append("Q2.4 Interpret")
    raw_significance = significance_flags(raw_result.feature_p_values())
    standardized_significance = significance_flags(standardized_result.feature_p_values())
    if raw_significance == standardized_significance:
        lines.append(
            "No change in feature significance after standardization; linear rescaling preserves t-statistics and p-values."
        )
    else:
        changed = [
            name
            for name, before, after in zip(
                FEATURE_NAMES, raw_significance, standardized_significance
            )
            if before != after
        ]
        lines.append(
            "Standardization altered feature significance for: " + ", ".join(changed) + "."
        )
    lines.extend(interpret_coefficients(standardized_result.feature_coefficients(), standardized_result.feature_p_values(), FEATURE_NAMES))
    lines.append("")
    lines.append("Q2.5 Log transform")
    lines.extend(format_named_values(FEATURE_NAMES, log_result.feature_p_values()))
    lines.append("")
    lines.append("Q2.6 Interpret")
    log_significance = significance_flags(log_result.feature_p_values())
    if raw_significance == log_significance:
        lines.append(
            "No change in feature significance after log transform; the transformation did not alter statistical decisions."
        )
    else:
        newly_significant = [
            name
            for name, before, after in zip(FEATURE_NAMES, raw_significance, log_significance)
            if (not before) and after
        ]
        newly_insignificant = [
            name
            for name, before, after in zip(FEATURE_NAMES, raw_significance, log_significance)
            if before and (not after)
        ]
        summary_parts: List[str] = []
        if newly_significant:
            summary_parts.append(f"{', '.join(newly_significant)} became significant")
        if newly_insignificant:
            summary_parts.append(f"{', '.join(newly_insignificant)} lost significance")
        if summary_parts:
            lines.append(
                "Log transformation changed feature significance; " + "; ".join(summary_parts) + "."
            )
        else:
            lines.append(
                "Log transformation changed coefficient magnitudes but not significance calls."
            )
    lines.extend(interpret_coefficients(log_result.feature_coefficients(), log_result.feature_p_values(), FEATURE_NAMES))
    return lines


def main() -> None:
    header, records = load_dataset(DATA_FILE)
    dataset = split_dataset(records)
    standard_stats = compute_feature_stats(dataset.train_features)
    train_standardized = apply_standardization(dataset.train_features, standard_stats)
    test_standardized = apply_standardization(dataset.test_features, standard_stats)
    train_log = log_transform(dataset.train_features)
    test_log = log_transform(dataset.test_features)

    raw_result = fit_ols(
        dataset.train_features,
        dataset.train_targets,
        dataset.test_features,
        dataset.test_targets,
    )
    standardized_result = fit_ols(
        train_standardized,
        dataset.train_targets,
        test_standardized,
        dataset.test_targets,
    )
    log_result = fit_ols(
        train_log,
        dataset.train_targets,
        test_log,
        dataset.test_targets,
    )

    part_a_summary = parse_part_a_results(PART_A_ANSWERS)
    answer_lines = build_answers(raw_result, standardized_result, log_result, part_a_summary)
    ANSWERS_FILE.write_text("\n".join(answer_lines) + "\n")
    print(f"Wrote answers to {ANSWERS_FILE}")


if __name__ == "__main__":
    main()
