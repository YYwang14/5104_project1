#!/usr/bin/env python3
"""Generate Part C supporting SVG figures."""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

from part_a_analysis import (
    FEATURE_NAMES,
    apply_standardization,
    compute_feature_stats,
    load_dataset,
    split_dataset,
)
from part_b_analysis import (
    DATA_FILE,
    add_intercept,
    fit_ols,
    predict,
)

FIGURE_BAR = Path("part_c_feature_effects.svg")
FIGURE_SCATTER = Path("part_c_pred_vs_actual.svg")


def create_bar_svg(
    filepath: Path,
    features: Sequence[str],
    coefficients: Sequence[float],
    title: str,
) -> None:
    width = 900
    height = 520
    margin_left = 80
    margin_right = 40
    margin_top = 80
    margin_bottom = 120
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    max_abs = max(abs(value) for value in coefficients)
    if max_abs == 0:
        max_abs = 1.0
    bar_spacing = plot_width / len(coefficients)
    bar_width = bar_spacing * 0.6
    y_scale = plot_height / (2 * max_abs)

    lines: List[str] = []
    lines.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
    )
    lines.append('<rect width="100%" height="100%" fill="#ffffff"/>')
    lines.append(
        f'<text x="{width / 2}" y="{margin_top / 2}" text-anchor="middle" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="26" fill="#222222">{title}</text>'
    )
    # Axes
    lines.append(
        f'<line x1="{margin_left}" y1="{height - margin_bottom}" '
        f'x2="{width - margin_right}" y2="{height - margin_bottom}" '
        f'stroke="#444444" stroke-width="2"/>'
    )
    zero_y = height - margin_bottom - plot_height / 2
    lines.append(
        f'<line x1="{margin_left}" y1="{zero_y}" '
        f'x2="{width - margin_right}" y2="{zero_y}" '
        f'stroke="#888888" stroke-width="1.5" stroke-dasharray="6 4"/>'
    )
    # Y-axis
    lines.append(
        f'<line x1="{margin_left}" y1="{margin_top}" '
        f'x2="{margin_left}" y2="{height - margin_bottom}" '
        f'stroke="#444444" stroke-width="2"/>'
    )
    tick_values = [-max_abs, -max_abs / 2, 0.0, max_abs / 2, max_abs]
    for value in tick_values:
        y = zero_y - value * y_scale
        lines.append(
            f'<line x1="{margin_left - 6}" y1="{y}" x2="{margin_left}" y2="{y}" '
            f'stroke="#444444" stroke-width="1.5"/>'
        )
        lines.append(
            f'<text x="{margin_left - 10}" y="{y + 6}" text-anchor="end" '
            f'font-family="Helvetica, Arial, sans-serif" font-size="14" fill="#333333">{value:.2f}</text>'
        )
    # Bars and labels
    for idx, (feature, value) in enumerate(zip(features, coefficients)):
        center_x = margin_left + (idx + 0.5) * bar_spacing
        bar_height = value * y_scale
        if value >= 0:
            y_top = zero_y - bar_height
            color = "#1f77b4"
        else:
            y_top = zero_y
            bar_height = abs(bar_height)
            color = "#d95f02"
        x_left = center_x - bar_width / 2
        lines.append(
            f'<rect x="{x_left:.2f}" y="{y_top:.2f}" width="{bar_width:.2f}" height="{bar_height:.2f}" '
            f'fill="{color}" opacity="0.85"/>'
        )
        lines.append(
            f'<text x="{center_x:.2f}" y="{height - margin_bottom + 40}" '
            f'text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14" fill="#222222">{feature}</text>'
        )
        lines.append(
            f'<text x="{center_x:.2f}" y="{y_top - 8 if value >= 0 else y_top + bar_height + 20}" '
            f'text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#333333">{value:.2f}</text>'
        )
    lines.append(
        f'<text x="{margin_left - 60}" y="{margin_top + plot_height / 2}" '
        f'text-anchor="middle" transform="rotate(-90 {margin_left - 60},{margin_top + plot_height / 2})" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="16" fill="#333333">'
        "Standardized Coefficient</text>"
    )
    lines.append("</svg>")
    filepath.write_text("\n".join(lines))


def create_scatter_svg(
    filepath: Path,
    actual: Sequence[float],
    predicted: Sequence[float],
    title: str,
) -> None:
    width = 900
    height = 520
    margin_left = 80
    margin_right = 40
    margin_top = 80
    margin_bottom = 80
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    combined_min = min(min(actual), min(predicted))
    combined_max = max(max(actual), max(predicted))
    # Add padding
    padding = 0.05 * (combined_max - combined_min)
    data_min = combined_min - padding
    data_max = combined_max + padding

    def scale(value: float) -> float:
        return (value - data_min) / (data_max - data_min)

    lines: List[str] = []
    lines.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
    )
    lines.append('<rect width="100%" height="100%" fill="#ffffff"/>')
    lines.append(
        f'<text x="{width / 2}" y="{margin_top / 2}" text-anchor="middle" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="26" fill="#222222">{title}</text>'
    )
    # Axes
    x_axis_y = height - margin_bottom
    y_axis_x = margin_left
    lines.append(
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{x_axis_y}" '
        f'stroke="#444444" stroke-width="2"/>'
    )
    lines.append(
        f'<line x1="{margin_left}" y1="{x_axis_y}" x2="{width - margin_right}" y2="{x_axis_y}" '
        f'stroke="#444444" stroke-width="2"/>'
    )
    # Diagonal reference line
    lines.append(
        f'<line x1="{margin_left}" y1="{margin_top + plot_height}" '
        f'x2="{margin_left + plot_width}" y2="{margin_top}" '
        f'stroke="#888888" stroke-width="1.5" stroke-dasharray="6 4"/>'
    )
    # Ticks and labels
    tick_count = 5
    for i in range(tick_count + 1):
        frac = i / tick_count
        value = data_min + frac * (data_max - data_min)
        x = margin_left + frac * plot_width
        y = margin_top + (1 - frac) * plot_height
        # X ticks
        lines.append(
            f'<line x1="{x}" y1="{x_axis_y}" x2="{x}" y2="{x_axis_y + 6}" stroke="#444444" stroke-width="1.5"/>'
        )
        lines.append(
            f'<text x="{x}" y="{x_axis_y + 24}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
            f'font-size="14" fill="#333333">{value:.1f}</text>'
        )
        # Y ticks
        lines.append(
            f'<line x1="{y_axis_x - 6}" y1="{margin_top + frac * plot_height}" '
            f'x2="{y_axis_x}" y2="{margin_top + frac * plot_height}" stroke="#444444" stroke-width="1.5"/>'
        )
        lines.append(
            f'<text x="{y_axis_x - 10}" y="{margin_top + frac * plot_height + 5}" text-anchor="end" '
            f'font-family="Helvetica, Arial, sans-serif" font-size="14" fill="#333333">{data_max - frac * (data_max - data_min):.1f}</text>'
        )
    # Points
    for act, pred in zip(actual, predicted):
        norm_x = scale(act)
        norm_y = scale(pred)
        x = margin_left + norm_x * plot_width
        y = margin_top + (1 - norm_y) * plot_height
        lines.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="#1f77b4" fill-opacity="0.7" stroke="#0f3d63" stroke-width="0.8"/>'
        )
    lines.append(
        f'<text x="{width / 2}" y="{height - 20}" text-anchor="middle" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="16" fill="#333333">'
        "Actual strength (MPa) vs Predicted strength (MPa)</text>"
    )
    lines.append("</svg>")
    filepath.write_text("\n".join(lines))


def main() -> None:
    _, records = load_dataset(DATA_FILE)
    dataset = split_dataset(records)
    stats = compute_feature_stats(dataset.train_features)
    train_standardized = apply_standardization(dataset.train_features, stats)
    test_standardized = apply_standardization(dataset.test_features, stats)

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
    train_design = add_intercept(dataset.train_features)
    test_design = add_intercept(dataset.test_features)
    predicted_test = predict(test_design, raw_result.coefficients)

    short_labels = [
        "Cement",
        "Slag",
        "Fly Ash",
        "Water",
        "Superplasticizer",
        "Coarse Agg.",
        "Fine Agg.",
        "Age",
    ]
    create_bar_svg(
        FIGURE_BAR,
        short_labels,
        standardized_result.feature_coefficients(),
        "Standardized Coefficient Profile",
    )
    create_scatter_svg(
        FIGURE_SCATTER,
        dataset.test_targets,
        predicted_test,
        "Test Set Actual vs Predicted Strength",
    )
    print(f"Wrote {FIGURE_BAR} and {FIGURE_SCATTER}")


if __name__ == "__main__":
    main()
