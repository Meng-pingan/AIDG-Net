"""Train the decoder-conditioned adaptive-graph LMM unmixing network."""
import os
import random
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F

from model import AdaptiveGraphLMMNet
from utility import (
    abundance_sparsity_loss,
    derivative_loss,
    hyperVCA,
    load_HSI,
    match_reference_subset,
    numpy_RMSE,
    order_endmembers,
    plot_abundances,
    plot_endmembers,
    reconstruction_SADloss,
)


PROJECT_DIR = Path(__file__).resolve().parent
PHASE1_EPOCHS = 70
PHASE2_EPOCHS = 150
AFFINE_INVARIANCE_WEIGHT = 0.1
AFFINE_GAIN_RANGE = (0.85, 1.15)
AFFINE_OFFSET_RANGE = (-0.03, 0.03)
AFFINE_ABUNDANCE_WEIGHT = 0.5

DATASET_PATHS = {
    "moffett": "moffett.mat",
    "houston": "houston.mat",
}

CONFIG = {
    "Jasper": {
        "epochs": 400, "lr": 0.01, "step_size": 40, "gamma": 0.6,
        "lambda_derivative": 0.08,
        "lambda_sparse": 0.06,
    },
    "houston": {
        "epochs": 300, "lr": 0.008, "step_size": 50, "gamma": 0.8,
        "lambda_derivative": 0.3,
        "lambda_sparse": 0.0006,
    },
}

HIDDEN_CHANNELS = 32
RADIANCE_DIM = 24
MATERIAL_DIM = 24


def parse_args():
    parser = ArgumentParser(description="Train the adaptive-graph LMM unmixing network.")
    parser.add_argument("--dataset", choices=DATASET_PATHS, default="houston",)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-endmembers", type=int, default=None,
                        help="Number of learned endmembers (needed for datasets without S_GT).")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--lambda-derivative", type=float, default=None)
    parser.add_argument("--lambda-sparse", type=float, default=None)
    parser.add_argument(
        "--lambda-affine", type=float, default=None,
        help="Weight of the radiometric affine-invariance consistency loss.",
    )
    parser.add_argument(
        "--affine-gain-range", type=float, nargs=2, default=None,
        metavar=("MIN", "MAX"),
        help="Random gain range used for affine augmentation.",
    )
    parser.add_argument(
        "--affine-offset-range", type=float, nargs=2, default=None,
        metavar=("MIN", "MAX"),
        help="Random offset range used for affine augmentation.",
    )
    parser.add_argument(
        "--affine-abundance-weight", type=float, default=None,
        help="Relative weight of initial-abundance consistency.",
    )
    parser.add_argument(
        "--refinement-step", "--physics-step", dest="refinement_step",
        type=float, default=None,
        help="Initial projected-LMM step scale.",
    )
    parser.add_argument(
        "--graph-weight", type=float, default=None,
        help="Initial adaptive graph regularization weight.",
    )
    parser.add_argument(
        "--anchor-weight", "--physics-prior-weight", dest="anchor_weight",
        type=float, default=None,
        help="Initial abundance-anchor weight.",
    )
    parser.add_argument(
        "--refinement-steps", "--physics-steps", dest="refinement_steps",
        type=int, default=2,
        help="Number of projected LMM refinement steps.",
    )
    parser.add_argument(
        "--eval-affine-gain", type=float, nargs="+", default=None,
        help="Optional deterministic gains for unclipped robustness evaluation.",
    )
    parser.add_argument(
        "--eval-affine-offset", type=float, nargs="+", default=None,
        help="Optional deterministic offsets paired with eval-affine-gain.",
    )
    return parser.parse_args()


def initialize_conv_weights(module):
    if isinstance(module, torch.nn.Conv2d):
        torch.nn.init.kaiming_normal_(module.weight)
        if module.bias is not None:
            torch.nn.init.zeros_(module.bias)


def evaluate_abundance(abundance_map, abundance_gt, endmember_order):
    per_endmember = np.asarray([
        numpy_RMSE(abundance_map[:, :, pred_idx], abundance_gt[:, :, gt_idx])
        for gt_idx, pred_idx in enumerate(endmember_order)
    ])
    return per_endmember, float(per_endmember.mean())


def random_affine_radiance(x, gain_range=AFFINE_GAIN_RANGE,
                           offset_range=AFFINE_OFFSET_RANGE, generator=None):
    """Apply an unclipped global gain and band-independent baseline shift."""
    gain = x.new_empty(x.shape[0], 1, 1, 1).uniform_(
        *gain_range, generator=generator
    )
    offset = x.new_empty(x.shape[0], 1, 1, 1).uniform_(
        *offset_range, generator=generator
    )
    return gain * x + offset


def affine_invariance_consistency_loss(reference_abundance, augmented_abundance,
                                       reference_refined_abundance,
                                       augmented_refined_abundance,
                                       abundance_weight=AFFINE_ABUNDANCE_WEIGHT):
    """Enforce initial- and final-abundance consistency across affine views."""
    initial_consistency = F.smooth_l1_loss(
        reference_abundance, augmented_abundance
    )
    refined_consistency = F.smooth_l1_loss(
        reference_refined_abundance, augmented_refined_abundance
    )
    abundance_consistency = 0.5 * (initial_consistency + refined_consistency)
    return float(abundance_weight) * abundance_consistency


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = CONFIG[args.dataset].copy()
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    for arg, key in (
        (args.lambda_derivative, "lambda_derivative"),
        (args.lambda_sparse, "lambda_sparse"),
    ):
        if arg is not None:
            cfg[key] = arg
    if any(
        value is not None and value < 0
        for value in (args.refinement_step, args.graph_weight, args.anchor_weight)
    ):
        raise ValueError("Refinement and regularization parameters must be nonnegative")
    lambda_affine = (
        cfg.get("lambda_affine", AFFINE_INVARIANCE_WEIGHT)
        if args.lambda_affine is None else args.lambda_affine
    )
    affine_gain_range = tuple(
        AFFINE_GAIN_RANGE if args.affine_gain_range is None
        else args.affine_gain_range
    )
    affine_offset_range = tuple(
        AFFINE_OFFSET_RANGE if args.affine_offset_range is None
        else args.affine_offset_range
    )
    affine_abundance_weight = (
        AFFINE_ABUNDANCE_WEIGHT
        if args.affine_abundance_weight is None else args.affine_abundance_weight
    )
    if lambda_affine < 0:
        raise ValueError("lambda_affine must be nonnegative")
    if affine_gain_range[0] <= 0 or affine_gain_range[1] < affine_gain_range[0]:
        raise ValueError("affine_gain_range must satisfy 0 < min <= max")
    if affine_offset_range[1] < affine_offset_range[0]:
        raise ValueError("affine_offset_range must satisfy min <= max")
    if args.refinement_steps < 1:
        raise ValueError("refinement_steps must be positive")
    if args.eval_affine_gain is not None or args.eval_affine_offset is not None:
        if args.eval_affine_gain is None or args.eval_affine_offset is None:
            raise ValueError("eval-affine-gain and eval-affine-offset must be provided together")
        if len(args.eval_affine_gain) != len(args.eval_affine_offset):
            raise ValueError("eval-affine-gain and eval-affine-offset must have equal length")
        if any(gain <= 0 or not np.isfinite(gain) for gain in args.eval_affine_gain):
            raise ValueError("Evaluation gains must be finite and positive")
        if any(not np.isfinite(offset) for offset in args.eval_affine_offset):
            raise ValueError("Evaluation offsets must be finite")

    dataset_path = PROJECT_DIR / "Datasets" / DATASET_PATHS[args.dataset]
    hsi = load_HSI(dataset_path)
    data = hsi.array()
    rows, cols = hsi.rows, hsi.cols
    num_bands = data.shape[1]
    configured_count = cfg.get("num_endmembers")
    num_endmembers = (
        configured_count if args.num_endmembers is None else args.num_endmembers
    )
    if num_endmembers is None:
        if hsi.gt is None:
            raise ValueError("Dataset has no GT endmembers; specify --num-endmembers")
        num_endmembers = hsi.gt.shape[0]
    if num_endmembers < 1:
        raise ValueError("num_endmembers must be positive")
    reference_indices = None
    reference_endmembers = None
    reference_names = None
    if hsi.gt is not None:
        if hsi.gt.shape[0] == num_endmembers:
            reference_endmembers = hsi.gt
            reference_indices = np.arange(num_endmembers, dtype=int)
        if hsi.endmember_names is not None and reference_indices is not None:
            reference_names = hsi.endmember_names[reference_indices]
    has_abundance_reference = (
        hsi.abundance_gt is not None
        and hsi.abundance_gt.ndim == 3
        and hsi.abundance_gt.shape[2] == num_endmembers
    )
    print(f"Using device: {device}")
    print(f"Dataset: {args.dataset} | image: {rows}x{cols} | bands: {num_bands} | endmembers: {num_endmembers}")
    print(
        f"Refinement steps={args.refinement_steps}, "
        f"affine consistency weight={lambda_affine:.4g}, "
        f"abundance consistency weight={affine_abundance_weight:.4g}, "
        f"gain range={affine_gain_range}, offset range={affine_offset_range}"
    )

    hsi_tensor = torch.from_numpy(
        data.T.reshape(num_bands, rows, cols, order="F")
    ).float().unsqueeze(0).to(device)
    print("Initializing decoder with VCA endmembers...")
    vca_endmembers, _ = hyperVCA(data.T, num_endmembers)
    vca_endmembers = torch.from_numpy(vca_endmembers).float()

    model_kwargs = {"refinement_steps": args.refinement_steps}
    if args.refinement_step is not None:
        model_kwargs["initial_step"] = args.refinement_step
    if args.graph_weight is not None:
        model_kwargs["initial_graph_weight"] = args.graph_weight
    if args.anchor_weight is not None:
        model_kwargs["initial_anchor_weight"] = args.anchor_weight
    model = AdaptiveGraphLMMNet(
        num_bands=num_bands,
        num_endmembers=num_endmembers,
        hidden_channels=HIDDEN_CHANNELS,
        radiance_dim=RADIANCE_DIM,
        material_dim=MATERIAL_DIM,
        dropout=0.2,
        **model_kwargs,
    ).to(device)
    model.initialize_decoder(vca_endmembers.unsqueeze(2).unsqueeze(3).to(device))
    if reference_endmembers is not None and tuple(model.get_endmembers().shape) != tuple(reference_endmembers.shape):
        raise ValueError(
            f"Endmember shape mismatch: model {tuple(model.get_endmembers().shape)}, "
            f"reference {tuple(reference_endmembers.shape)}"
        )
    model.radiance_encoder.apply(initialize_conv_weights)
    model.material_encoder.apply(initialize_conv_weights)
    model.abundance_head.apply(initialize_conv_weights)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["lr"], weight_decay=1e-4
    )
    affine_generator = torch.Generator(device=device)
    affine_generator.manual_seed(args.seed + 104729)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=cfg["step_size"], gamma=cfg["gamma"]
    )

    model.eval()
    with torch.no_grad():
        _, calibration_reconstruction = model(
            hsi_tensor,
            refinement_steps=0,
        )
        initial_reconstruction_loss = reconstruction_SADloss(
            calibration_reconstruction, hsi_tensor
        ).item()
        initial_derivative_loss = derivative_loss(calibration_reconstruction, hsi_tensor).item()
    derivative_scale = initial_reconstruction_loss / (initial_derivative_loss + 1e-8)
    print(f"Derivative loss scale: {derivative_scale:.4f}")

    epochs = cfg["epochs"]
    for epoch in range(epochs):
        model.train()
        active_refinement_steps = args.refinement_steps if epoch >= PHASE2_EPOCHS else 0
        abundance, reconstruction, aux = model(
            hsi_tensor,
            refinement_steps=active_refinement_steps,
            return_aux=True,
        )
        loss_reconstruction = reconstruction_SADloss(reconstruction, hsi_tensor)

        if epoch < PHASE1_EPOCHS:
            total_loss = loss_reconstruction
            loss_derivative = reconstruction.new_zeros(())
            loss_sparse = reconstruction.new_zeros(())
            loss_affine = reconstruction.new_zeros(())
        elif epoch < PHASE2_EPOCHS:
            loss_derivative = derivative_loss(reconstruction, hsi_tensor)
            loss_sparse = reconstruction.new_zeros(())
            if lambda_affine > 0:
                augmented_input = random_affine_radiance(
                    hsi_tensor, affine_gain_range, affine_offset_range,
                    generator=affine_generator,
                )
                (reference_abundance, reference_aux,
                 augmented_abundance, augmented_aux) = model.affine_consistency_views(
                     hsi_tensor, augmented_input, active_refinement_steps
                 )
                loss_affine = affine_invariance_consistency_loss(
                    reference_aux["initial_abundance"],
                    augmented_aux["initial_abundance"],
                    reference_abundance,
                    augmented_abundance,
                    affine_abundance_weight,
                )
            else:
                loss_affine = reconstruction.new_zeros(())
            total_loss = (
                loss_reconstruction
                + cfg["lambda_derivative"] * derivative_scale * loss_derivative
                + lambda_affine * loss_affine
            )
        else:
            loss_derivative = derivative_loss(reconstruction, hsi_tensor)
            loss_sparse = abundance_sparsity_loss(abundance)
            if lambda_affine > 0:
                augmented_input = random_affine_radiance(
                    hsi_tensor, affine_gain_range, affine_offset_range,
                    generator=affine_generator,
                )
                (reference_abundance, reference_aux,
                 augmented_abundance, augmented_aux) = model.affine_consistency_views(
                     hsi_tensor, augmented_input, active_refinement_steps
                 )
                loss_affine = affine_invariance_consistency_loss(
                    reference_aux["initial_abundance"],
                    augmented_aux["initial_abundance"],
                    reference_abundance,
                    augmented_abundance,
                    affine_abundance_weight,
                )
            else:
                loss_affine = reconstruction.new_zeros(())
            total_loss = (
                loss_reconstruction
                + cfg["lambda_derivative"] * derivative_scale * loss_derivative
                + cfg["lambda_sparse"] * loss_sparse
                + lambda_affine * loss_affine
            )

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        optimizer.step()
        with torch.no_grad():
            model.decoder.weight.clamp_(min=0.0)
        scheduler.step()

        if (epoch + 1) % 50 == 0 or epoch + 1 in (PHASE1_EPOCHS, PHASE2_EPOCHS, epochs):
            print(
                f"Epoch {epoch + 1:03d}/{epochs}: total={total_loss.item():.6f}, "
                f"reconstruction={loss_reconstruction.item():.6f}, "
                f"derivative={loss_derivative.item():.6f}, sparsity={loss_sparse.item():.6f}, "
                f"affine={loss_affine.item():.6f}, "
                f"refinement_steps={active_refinement_steps}"
            )

    model.eval()
    with torch.no_grad():
        abundance, reconstruction, aux = model(
            hsi_tensor,
            refinement_steps=args.refinement_steps,
            return_aux=True,
        )
    abundance_map = abundance.squeeze(0).cpu().numpy().transpose(1, 2, 0)
    initial_abundance_map = (
        aux["initial_abundance"].squeeze(0).cpu().numpy().transpose(1, 2, 0)
    )
    endmembers = model.get_endmembers().cpu().numpy()
    # VCA returns (bands, components), while plots/results use (components, bands).
    initial_endmembers = vca_endmembers.cpu().numpy().T
    reference_aligned = False
    if hsi.gt is not None and hsi.gt.shape[0] > num_endmembers:
        # Match the final learned spectra against all available references.
        reference_endmembers, reference_indices, sad_values = match_reference_subset(
            hsi.gt, endmembers
        )
        reference_aligned = True
        if hsi.endmember_names is not None:
            reference_names = hsi.endmember_names[reference_indices]
        endmember_order = np.arange(num_endmembers, dtype=int)
    elif reference_endmembers is not None:
        endmember_order, sad_values = order_endmembers(reference_endmembers.copy(), endmembers.copy())
    else:
        endmember_order = np.arange(num_endmembers, dtype=int)
        sad_values = np.full(num_endmembers, np.nan, dtype=np.float64)
    eval_affine_rmse = np.empty(0, dtype=np.float64)
    if args.eval_affine_gain is not None and has_abundance_reference:
        final_values = []
        for gain, offset in zip(args.eval_affine_gain, args.eval_affine_offset):
            with torch.no_grad():
                eval_input = float(gain) * hsi_tensor + float(offset)
                eval_abundance, _ = model(
                    eval_input, refinement_steps=args.refinement_steps
                )
            eval_map = eval_abundance.squeeze(0).cpu().numpy().transpose(1, 2, 0)
            eval_map = eval_map[:, :, endmember_order]
            final_values.append(float(np.mean([
                numpy_RMSE(eval_map[:, :, index], hsi.abundance_gt[:, :, index])
                for index in range(num_endmembers)
            ])))
        eval_affine_rmse = np.asarray(final_values, dtype=np.float64)
    mean_sad = float(sad_values.mean())
    if has_abundance_reference:
        rmse_values, mean_rmse = evaluate_abundance(
            abundance_map, hsi.abundance_gt, endmember_order
        )
    else:
        rmse_values = np.full(num_endmembers, np.nan, dtype=np.float64)
        mean_rmse = float("nan")

    print(f"Results ({args.dataset})")
    print(f"  mSAD: {mean_sad:.6f}")
    if reference_indices is not None and hsi.gt is not None and hsi.gt.shape[0] > num_endmembers:
        matched_labels = [
            str(name).strip("[] '") for name in hsi.endmember_names[reference_indices]
        ] if hsi.endmember_names is not None else []
        print(
            "  matched reference spectra (1-based): "
            f"{(reference_indices + 1).tolist()}"
        )
        if matched_labels:
            print(f"  matched reference names: {matched_labels}")
    print(f"  mRMSE: {mean_rmse:.6f}")
    if not has_abundance_reference:
        print("  No abundance ground truth: RMSE is skipped.")

    output_dir = PROJECT_DIR / "Results" / args.dataset
    if args.run_name:
        output_dir = output_dir / args.run_name
    mat_dir = output_dir / "mat"
    mat_dir.mkdir(parents=True, exist_ok=True)
    sio.savemat(mat_dir / "result.mat", {
        "A": abundance_map,
        "E": endmembers.T,
        "mSAD": mean_sad,
        "mRMSE": mean_rmse,
        "endmember_order": endmember_order,
        "SAD_values": sad_values,
        "RMSE_values": rmse_values,
        "num_endmembers": np.asarray(num_endmembers, dtype=np.int32),
        "reference_endmember_indices": (
            np.asarray(reference_indices + 1, dtype=np.int32)
            if reference_indices is not None else np.empty((0,), dtype=np.int32)
        ),
        "wavelength": np.asarray(hsi.wavelength) if hsi.wavelength is not None else np.empty((0,)),
        "selected_bands": np.asarray(hsi.selected_bands) if hsi.selected_bands is not None else np.empty((0,)),
    })
    print(f"Saved: {mat_dir / 'result.mat'}")

    if args.no_figures:
        return
    plot_dir = output_dir / "figures"
    plot_dir.mkdir(parents=True, exist_ok=True)
    names = reference_names
    plot_endmembers(
        endmembers, reference_endmembers, plot_dir / f"{args.dataset}_endmembers.png",
        initial_endmembers=initial_endmembers, wavelength=hsi.wavelength,
        endmember_names=names, reference_aligned=reference_aligned,
    )
    plot_abundances(
        abundance_map,
        hsi.abundance_gt if has_abundance_reference else None,
        endmember_order,
        plot_dir / f"{args.dataset}_abundances.png",
        endmember_names=names,
    )


if __name__ == "__main__":
    main()
