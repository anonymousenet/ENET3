"""Evaluate held-out nnU-Net v2 validation masks using the saved CV splits."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import fmean

METRICS = ("sensitivity", "precision", "accuracy", "dice", "iou")
COUNTS = ("tp", "fp", "fn", "tn")


def metric_values(tp, fp, fn, tn):
    ratios = (
        (tp, tp + fn),
        (tp, tp + fp),
        (tp + tn, tp + fp + fn + tn),
        (2 * tp, 2 * tp + fp + fn),
        (tp, tp + fp + fn),
    )
    return {
        metric: numerator / denominator if denominator else math.nan
        for metric, (numerator, denominator) in zip(METRICS, ratios)
    }


def get_validation_cases(splits, fold_arg):
    if not isinstance(splits, list) or not splits:
        raise ValueError("splits_final.json must contain a nonempty list of folds")
    if fold_arg == "all":
        selected = range(len(splits))
    else:
        fold = int(fold_arg)
        if not 0 <= fold < len(splits):
            raise ValueError(f"Fold must be between 0 and {len(splits) - 1}, or 'all'")
        selected = [fold]

    validation = {}
    seen = set()
    for fold in selected:
        cases = splits[fold]["val"]
        if not isinstance(cases, list) or not cases or any(
            not isinstance(case, str) or not case or Path(case).name != case for case in cases
        ):
            raise ValueError(f"Fold {fold} has empty or invalid validation case IDs")
        if len(cases) != len(set(cases)):
            raise ValueError(f"Fold {fold} repeats validation case IDs")
        if overlap := set(cases).intersection(splits[fold]["train"]):
            raise ValueError(f"Fold {fold} has validation cases in its training split: {sorted(overlap)}")
        if overlap := seen.intersection(cases):
            raise ValueError(f"Validation cases occur in multiple folds: {sorted(overlap)}")
        seen.update(cases)
        validation[fold] = cases
    return validation


def match_masks(validation, label_dir, prediction_dirs, file_ending):
    pairs = []
    for fold, cases in validation.items():
        prediction_dir = prediction_dirs[fold]
        expected = {case + file_ending for case in cases}
        present = {
            path.name for path in prediction_dir.glob(f"*{file_ending}") if path.is_file()
        }
        if missing := expected - present:
            raise ValueError(
                f"Fold {fold} is missing {len(missing)} validation predictions in "
                f"{prediction_dir}: {', '.join(sorted(missing)[:5])}"
            )
        if extra := present - expected:
            raise ValueError(
                f"Fold {fold} has {len(extra)} predictions outside its validation split in "
                f"{prediction_dir}: {', '.join(sorted(extra)[:5])}"
            )
        for case in cases:
            filename = case + file_ending
            reference = label_dir / filename
            if not reference.is_file():
                raise FileNotFoundError(f"Missing ground-truth mask for fold {fold}: {reference}")
            pairs.append((fold, case, reference, prediction_dir / filename))
    return pairs


def evaluate_pairs(pairs, reader, label_manager):
    import numpy as np
    from nnunetv2.evaluation.evaluate_predictions import compute_tp_fp_fn_tn, region_or_label_to_mask

    targets = (
        label_manager.foreground_regions if label_manager.has_regions else label_manager.foreground_labels
    )
    if not targets:
        raise ValueError("No foreground labels or regions are defined in dataset.json")

    labels = label_manager.all_labels
    ignore_label = label_manager.ignore_label
    reference_labels = labels if ignore_label is None else [*labels, ignore_label]
    rows = []
    for fold, case, reference_path, prediction_path in pairs:
        reference, ref_properties = reader.read_seg(str(reference_path))
        prediction, pred_properties = reader.read_seg(str(prediction_path))
        if reference.shape != prediction.shape or reference.shape[0] != 1:
            raise ValueError(
                f"Fold {fold}, case {case}: expected matching single-channel masks, "
                f"got {reference.shape} and {prediction.shape}"
            )
        if not np.allclose(ref_properties["spacing"], pred_properties["spacing"]):
            raise ValueError(f"Fold {fold}, case {case}: prediction spacing differs from ground truth")
        ignore_mask = None if ignore_label is None else reference == ignore_label
        scored_prediction = prediction if ignore_mask is None else prediction[~ignore_mask]
        for path, mask, allowed in (
            (reference_path, reference, reference_labels),
            (prediction_path, scored_prediction, labels),
        ):
            unknown = set(np.unique(mask)) - set(allowed)
            if unknown:
                raise ValueError(f"Unexpected segmentation values in {path}: {sorted(unknown)}")

        for target in targets:
            ref_mask = region_or_label_to_mask(reference, target)
            pred_mask = region_or_label_to_mask(prediction, target)
            counts = tuple(int(count) for count in compute_tp_fp_fn_tn(ref_mask, pred_mask, ignore_mask))
            rows.append({
                "fold": fold, "case": case, "label_or_region": str(target),
                **dict(zip(COUNTS, counts)), **metric_values(*counts),
            })
    return rows


def mean_metrics(rows):
    means = {}
    for metric in METRICS:
        defined = [row[metric] for row in rows if not math.isnan(row[metric])]
        means[metric] = fmean(defined) if defined else math.nan
    return means


def summarize(rows, include_overall):
    by_fold = {}
    by_target = {}
    for row in rows:
        target = row["label_or_region"]
        by_fold.setdefault((f"fold_{row['fold']}", target), []).append(row)
        by_target.setdefault(target, []).append(row)
    fold_rows = [
        {"scope": scope, "label_or_region": target, "cases": len(cases),
         "aggregation": "case_mean", **mean_metrics(cases)}
        for (scope, target), cases in by_fold.items()
    ]
    overall_rows = []
    if include_overall:
        for target, cases in by_target.items():
            group = {"scope": "overall", "label_or_region": target, "cases": len(cases)}
            folds = [row for row in fold_rows if row["label_or_region"] == target]
            counts = [sum(case[key] for case in cases) for key in COUNTS]
            overall_rows.extend([
                {**group, "aggregation": "fold_mean", **mean_metrics(folds)},
                {**group, "aggregation": "case_mean", **mean_metrics(cases)},
                {**group, "aggregation": "pooled", **metric_values(*counts)},
            ])
    return fold_rows + overall_rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="nnU-Net dataset folder name")
    parser.add_argument("--fold", required=True, help="Zero-based fold index or 'all'")
    parser.add_argument("--configuration", default="2d", help="Model configuration, e.g. 3d_fullres")
    parser.add_argument("--trainer", default="nnUNetTrainer")
    parser.add_argument("--plans", default="nnUNetPlans", help="Plans identifier in the model folder name")
    for option, root in (
        ("--raw-root", "nnUNet_raw"),
        ("--preprocessed-root", "nnUNet_preprocessed"),
        ("--results-root", "nnUNet_results"),
    ):
        parser.add_argument(option, type=Path, default=Path(os.environ.get(root) or root),
                            help=f"Defaults to the {root} environment variable or ./{root}")
    parser.add_argument("--predictions_dir", "--predictions-dir", type=Path,
                        help="Prediction root with <dataset>/fold_N/validation or fold_N masks")
    parser.add_argument("--output-dir", type=Path,
                        help="Defaults to evaluation/fold_N or evaluation/all_folds under the model")
    args = parser.parse_args()

    from nnunetv2.imageio.reader_writer_registry import determine_reader_writer_from_dataset_json
    from nnunetv2.utilities.label_handling.label_handling import LabelManager

    raw = args.raw_root / args.dataset
    split_file = args.preprocessed_root / args.dataset / "splits_final.json"
    model = args.results_root / args.dataset / f"{args.trainer}__{args.plans}__{args.configuration}"
    try:
        dataset = json.loads((raw / "dataset.json").read_text(encoding="utf-8"))
        validation = get_validation_cases(json.loads(split_file.read_text(encoding="utf-8")), args.fold)
        if args.predictions_dir is None:
            prediction_dirs = {fold: model / f"fold_{fold}" / "validation" for fold in validation}
        else:
            prediction_root = args.predictions_dir
            if (prediction_root / args.dataset).is_dir():
                prediction_root = prediction_root / args.dataset
            prediction_dirs = {}
            for fold in validation:
                fold_dir = prediction_root / f"fold_{fold}"
                validation_dir = fold_dir / "validation"
                prediction_dirs[fold] = validation_dir if validation_dir.is_dir() else fold_dir
        pairs = match_masks(validation, raw / "labelsTr", prediction_dirs, dataset["file_ending"])
        reader = determine_reader_writer_from_dataset_json(
            dataset, example_file=str(pairs[0][2]), verbose=False
        )()
        labels = LabelManager(dataset["labels"], dataset.get("regions_class_order"))
        rows = evaluate_pairs(pairs, reader, labels)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")

    all_folds = args.fold == "all"
    summary = summarize(rows, include_overall=all_folds)
    run_name = "all_folds" if all_folds else f"fold_{next(iter(validation))}"
    output = args.output_dir or model / "evaluation" / run_name
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "detailed_metrics.csv", rows)
    write_csv(output / "summary_metrics.csv", summary)
    print(f"Evaluated {len(pairs)} validation cases from {args.dataset}")
    for row in summary:
        scores = ", ".join(f"{metric}={row[metric]:.6f}" for metric in METRICS)
        print(f"{row['scope']} | label/region {row['label_or_region']} | "
              f"{row['aggregation']} | {row['cases']} cases | {scores}")
    print(f"CSV reports saved to {output}")


if __name__ == "__main__":
    main()
