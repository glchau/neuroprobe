"""Fine-tune a tensor-only PopT backbone on Neuroprobe Lite.

    python -m examples.eval_popt --checkpoint ../popt-global-z.pt --smoke --device cpu

Omit --smoke for full training. The April recipe uses 646 features per electrode
and global statistics fitted on training windows. Use --preprocess.zscore per-window
to standardize each channel and feature over time before optional projection.
The April weights were pretrained on seven evaluation recordings. Use them for
historical reproduction only. New submissions require an eligible backbone.
"""

import argparse
import hashlib
import json
import time
from itertools import chain, repeat
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

import neuroprobe as npb
from . import popt

SPLITS = ("Within-Session", "Cross-Session", "Cross-Subject")
TRIALS = npb.config.NEUROPROBE_LITE_SUBJECT_TRIALS
ANCHOR = npb.config.DS_DM_TRAIN_SUBJECT_ID
SEED = npb.config.NEUROPROBE_GLOBAL_RANDOM_SEED


def native_folds(split, task, subject, trial):
    if split == "Cross-Subject" and subject == ANCHOR:
        raise ValueError("Cross-Subject reserves the training subject")
    if (subject, trial) not in TRIALS:
        raise ValueError(f"Select a Lite subject and trial from {TRIALS}")
    target = npb.BrainTreebankSubject(subject, coordinates_type="lpi")
    if split == "Within-Session":
        return npb.generate_splits_within_session(target, trial, task)
    if split == "Cross-Session":
        return npb.generate_splits_cross_session(target, trial, task)
    subjects = {subject: target, ANCHOR: npb.BrainTreebankSubject(ANCHOR, coordinates_type="lpi")}
    return npb.generate_splits_cross_subject(subjects, subject, trial, task)


def materialize(dataset, smoke, params=popt.DEFAULT_PREPROCESS):
    source = dataset
    while isinstance(source, torch.utils.data.Subset):
        source = source.dataset
    # The prepared recordings kept acquisition order, while Lite lists its
    # contacts in a different order. Apply the same permutation to LPI.
    names = source.electrode_labels
    order = sorted(range(len(names)), key=lambda i: source.subject.electrode_ids[names[i]])
    indices = None
    keep = order
    if "laplacian" in params["type"].split("-"):
        indices = popt.laplacian_indices([names[i] for i in order])
        keep = [order[i] for i in indices[0]]
    lip = source.electrode_coordinates[keep][:, [0, 2, 1]]
    if not torch.isfinite(lip).all():
        raise ValueError("Missing PopT electrode coordinates")
    count = min(8, len(dataset)) if smoke else len(dataset)
    if not count:
        raise ValueError("Cannot preprocess an empty split")
    y = torch.empty(count, dtype=torch.long)
    for i in range(count):
        item = dataset[i]
        window = popt.preprocess_window(item["data"].numpy()[order], indices, params)
        if i == 0:
            x = np.empty((count, *window.shape), dtype=np.float32)
        x[i] = window
        y[i] = item["label"]
    return x, y, lip


def fit_projection(train, config):
    """Fit one projection across training tokens so contact positions survive."""
    dim = config["dim"]
    if config["method"] == "pca":
        from sklearn.decomposition import PCA

        return PCA(n_components=dim, random_state=SEED).fit(train).transform
    weights = np.random.RandomState(SEED).randn(train.shape[1], dim).astype(np.float32)
    return lambda x: x @ weights


def prepare_fold(fold, fold_idx, cross_subject, smoke, params):
    loaders = {}
    for part in ("train", "val", "test"):
        training = part == "train"
        x, y, lip = materialize(fold[f"{part}_dataset"], smoke, params)
        if params["type"].endswith("projection"):
            tokens = x.reshape(len(x) * x.shape[1], -1)
            if training:
                project = fit_projection(tokens, params["projection"])
            x = project(tokens).reshape(*x.shape[:2], 1, -1)
            del tokens
        if not training and not cross_subject and not torch.equal(lip, loaders["train"][1]):
            raise ValueError("Expected a shared channel montage for this split")
        if params["zscore"] == "global":
            if training:
                mean, std = popt.fit_statistics(x, cross_subject)
            x -= mean
            x /= std
        loader = DataLoader(
            TensorDataset(torch.from_numpy(x), y),
            batch_size=4 if smoke else 128,
            shuffle=training,
            generator=torch.Generator().manual_seed(SEED + fold_idx) if training else None,
            num_workers=0 if smoke else 4,
            persistent_workers=not smoke,
            pin_memory=not smoke,
        )
        loaders[part] = (loader, lip)
    return loaders


@torch.no_grad()
def evaluate(model, data, device):
    model.eval()
    loader, lip = data
    lip = lip.to(device)
    probs, targets = [], []
    for features, labels in loader:
        logits = model(features.to(device), lip)
        probs.append(logits.softmax(dim=1).cpu())
        targets.append(labels)
    p, y = torch.cat(probs).numpy(), torch.cat(targets).numpy()
    if np.unique(y).size != 2:
        raise ValueError("Both labels are required for binary AUROC")
    return float((p.argmax(axis=1) == y).mean()), float(roc_auc_score(y, p[:, 1]))


def learning_rates():
    """Yield the original RampUp rates at the start of each optimizer step."""
    upstream, head = 5e-5, 5e-4
    for step in range(1000):
        if step < 25:
            yield upstream * (step / 25), head * (step / 25)
            continue
        # Warmup hands off at 26. StepLR decays every int((1000-25)/100)
        # updates after that, so optimizer step 36 uses the first decay.
        if step > 26 and (step - 26) % 9 == 0:
            upstream *= 0.99
            head *= 0.99
        yield upstream, head


def train_fold(loaders, weights, device, smoke):
    train, lip = loaders["train"]
    # Reproduce the old runner's class scan and input-shape probe. Both advance
    # the seeded shuffled sampler before the first optimization step.
    classes = torch.cat([labels for _, labels in train]).unique()
    probe, _ = next(iter(train))
    width = weights["input_encoding.in_proj.weight"].shape[1]
    if classes.tolist() != [0, 1] or probe.flatten(2).shape[-1] != width:
        raise ValueError(f"Expected binary labels and {width} features per electrode")
    del probe
    model = popt.PopT(weights).to(device)
    backbone = chain(model.input_encoding.parameters(), model.transformer_encoder.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": backbone}, {"params": model.classification_head.parameters()}],
        weight_decay=0.01,
    )
    best_auc, best = -1.0, None
    lip = lip.to(device)

    # Re-enter the shuffled loader each epoch without caching batches.
    batches = chain.from_iterable(repeat(train))
    interval = 2 if smoke else 100
    for step, rates in enumerate(learning_rates(), start=1):
        x, y = next(batches)
        model.train()
        for group, rate in zip(optimizer.param_groups, rates):
            group["lr"] = rate
        optimizer.zero_grad()
        logits = model(x.to(device), lip)
        loss = torch.nn.functional.cross_entropy(logits, y.to(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % interval == 0:
            _, auc = evaluate(model, loaders["val"], device)
            print(f"Step {step}   validation AUROC {auc:.5f}", flush=True)
            if auc > best_auc:
                best_auc = auc
                best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if smoke:
                break
    model.load_state_dict(best)
    metrics = {}
    for part, data in loaders.items():
        metrics[f"{part}_accuracy"], metrics[f"{part}_roc_auc"] = evaluate(model, data, device)
    return metrics


def run_case(args, subject, trial, weights, params):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    split, task = args.split, args.task
    folds = []
    for i, fold in enumerate(native_folds(split, task, subject, trial)):
        print(f"{split} {task} btbank{subject}_{trial} fold {i}", flush=True)
        loaders = prepare_fold(fold, i, split == "Cross-Subject", args.smoke, params)
        metrics = train_fold(loaders, weights, args.device, args.smoke)
        folds.append(dict(fold_idx=i, **metrics))
        del loaders
    result = {"time_bin_start": 0.0, "time_bin_end": 1.0, "folds": folds}
    return {"population": {"one_second_after_onset": result}}


def add_preprocess_arguments(parser):
    stages = (*popt.WAVEFORM_TYPES, "stft_abs", "projection")
    group = parser.add_argument_group(
        "Preprocessing", f"Join stages with hyphens ({', '.join(stages)})."
    )

    def option(key, default, choices=None):
        group.add_argument(
            f"--preprocess.{key}",
            type=str.lower if key == "type" else type(default),
            default=default,
            choices=choices,
            help="Default %(default)s.",
        )

    option("type", popt.DEFAULT_PREPROCESS["type"])
    option("zscore", popt.DEFAULT_PREPROCESS["zscore"], ("global", "per-window"))
    choices = {"window": ("hann", "boxcar"), "method": ("pca", "random")}
    for section in ("stft", "projection"):
        for key, default in popt.DEFAULT_PREPROCESS[section].items():
            option(f"{section}.{key}", default, choices.get(key))


def preprocess_parameters(args):
    params = {key: getattr(args, f"preprocess.{key}") for key in ("type", "zscore")}
    for section in ("stft", "projection"):
        params[section] = {
            key: getattr(args, f"preprocess.{section}.{key}")
            for key in popt.DEFAULT_PREPROCESS[section]
        }
    return params


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split", choices=SPLITS, default="Within-Session")
    parser.add_argument("--task", choices=npb.config.NEUROPROBE_TASKS, default="onset")
    parser.add_argument("--subject", type=int)
    parser.add_argument("--trial", type=int)
    parser.add_argument(
        "--smoke", action="store_true", help="Eight windows per partition, two steps, no files"
    )
    add_preprocess_arguments(parser)
    args = parser.parse_args()
    params = preprocess_parameters(args)
    if (args.subject is None) != (args.trial is None):
        parser.error("Specify --subject and --trial together")

    per_window = params["zscore"] == "per-window"
    root = "eval_results_popt_per_window" if per_window else "eval_results_popt"
    out = (args.output or Path(root)) / args.split
    trials = [pair for pair in TRIALS if args.split != "Cross-Subject" or pair[0] != ANCHOR]
    if args.subject is not None:
        trials = [(args.subject, args.trial)]
        out /= f"btbank{args.subject}_{args.trial}"
    result = out / f"population_{args.task}.json"
    if not args.smoke and result.exists():
        parser.error(f"{result} exists. Choose a new --output directory.")

    torch.set_num_threads(6)
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    projection = weights.get("input_encoding.in_proj.weight")
    if projection is None or projection.ndim != 2 or projection.shape[0] != 512:
        parser.error("Expected a tensor-only PopT backbone with hidden size 512")
    try:
        popt.validate_preprocess(params, projection.shape[1])
    except ValueError as error:
        parser.error(str(error))
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)
    print("Preprocessing", json.dumps(params), flush=True)
    results = {}
    for subject, trial in trials:
        results[f"btbank{subject}_{trial}"] = run_case(args, subject, trial, weights, params)
        if args.smoke:
            print("Smoke check passed. No benchmark results written.")
            return

    out.mkdir(parents=True, exist_ok=True)
    if per_window:
        normalization = "per_window"
    elif args.split == "Cross-Subject":
        normalization = "global_feature"
    else:
        normalization = "per_channel_samples_time_pooled"
    payload = dict(
        model_name=f"Population Transformer ({params['zscore']} z-scoring)",
        description="PopT evaluation. Check pretraining session eligibility before benchmark use.",
        config={"preprocess": params},
        normalization=normalization,
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        timestamp=int(time.time()),
        evaluation_results=results,
    )
    with result.open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
    print(result)


if __name__ == "__main__":
    main()
