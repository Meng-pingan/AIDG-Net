from pathlib import Path

import h5py
import matplotlib
import numpy as np
import scipy.io as sio
from scipy.optimize import linear_sum_assignment
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rc("font", family="Microsoft YaHei")


class HSI:
    def __init__(self, spectra, rows, cols, endmembers=None, abundances=None,
                 wavelength=None, endmember_names=None, selected_bands=None):
        spectra = np.asarray(spectra, dtype=np.float32)
        if spectra.shape[0] < spectra.shape[1]:
            spectra = spectra.T
        self.rows = int(rows)
        self.cols = int(cols)
        self.bands = int(spectra.shape[1])
        self.image = spectra.reshape(self.rows, self.cols, self.bands, order="F")
        self.gt = None if endmembers is None else np.asarray(endmembers, dtype=np.float32)
        self.abundance_gt = (
            None if abundances is None else np.asarray(abundances, dtype=np.float32)
        )
        self.wavelength = None if wavelength is None else np.asarray(wavelength).reshape(-1)
        self.endmember_names = None if endmember_names is None else np.asarray(
            endmember_names, dtype=object
        ).reshape(-1)
        self.selected_bands = None if selected_bands is None else np.asarray(
            selected_bands
        ).reshape(-1)

    def array(self):
        return self.image.reshape(self.rows * self.cols, self.bands, order="F")


def load_HSI(path, clip_nonnegative=False):
    path = Path(path)
    try:
        contents = sio.loadmat(path)
    except NotImplementedError:
        contents = h5py.File(path, "r")
    spectra = np.asarray(contents["Y"], dtype=np.float32)
    if clip_nonnegative:
        # Cuprite's original training script used this preprocessing path.
        spectra = np.nan_to_num(spectra, nan=0.0, posinf=0.0, neginf=0.0)
        spectra = np.maximum(spectra, 0.0)
        spectra = spectra / (np.max(spectra) + 1e-8)
    else:
        # The original shared AIDG-Net training script preserved signed data.
        spectra = spectra / np.max(spectra)
    endmembers = np.asarray(contents["GT"], dtype=np.float32) if "GT" in contents else None
    abundances = np.asarray(contents["S_GT"], dtype=np.float32) if "S_GT" in contents else None
    rows = int(contents["lines"].item()) if "lines" in contents else None
    cols = int(contents["cols"].item()) if "cols" in contents else None
    if rows is None or cols is None:
        pixels = spectra.shape[1] if spectra.shape[0] <= spectra.shape[1] else spectra.shape[0]
        side = int(np.sqrt(pixels))
        if side * side != pixels:
            raise ValueError("Dataset must provide lines/cols for non-square imagery")
        rows = cols = side
    wavelength = contents.get("wavelength")
    endmember_names = contents.get("endmember_names")
    selected_bands = contents.get("selected_bands")
    return HSI(
        spectra, rows, cols, endmembers, abundances,
        wavelength=wavelength, endmember_names=endmember_names,
        selected_bands=selected_bands,
    )


def numpy_SAD(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.ndim != 1 or y_true.shape != y_pred.shape:
        raise ValueError("SAD requires two spectra with the same one-dimensional shape")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("SAD spectra must contain finite values")
    denominator = np.linalg.norm(y_true) * np.linalg.norm(y_pred)
    if denominator < 1e-12:
        return np.pi / 2
    cosine = np.clip(np.dot(y_true, y_pred) / denominator, -1.0, 1.0)
    return float(np.arccos(cosine))


def numpy_RMSE(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def reconstruction_SADloss(output, target):
    _, bands, height, width = output.shape
    output = output.reshape(bands, height * width)
    target = target.reshape(bands, height * width)
    cosine = torch.cosine_similarity(output, target, dim=0).clamp(-1 + 1e-7, 1 - 1e-7)
    return torch.acos(cosine).mean()


def derivative_loss(reconstruction, target):
    return torch.mean((torch.diff(reconstruction, dim=1) - torch.diff(target, dim=1)) ** 2)


def abundance_sparsity_loss(abundance):
    entropy = -torch.sum(abundance * torch.log(abundance + 1e-10), dim=1)
    return entropy.mean()


def hungarian_match_endmembers(reference, estimated):
    """Return (reference indices, prediction indices, SAD), in reference order.

    Rows are reference spectra and columns are predictions. The assignment
    globally minimizes total SAD (radians), without altering either input.
    Rectangular matching selects distinct references when fewer are predicted.
    """
    reference = np.asarray(reference, dtype=np.float64)
    estimated = np.asarray(estimated, dtype=np.float64)
    if reference.ndim != 2 or estimated.ndim != 2:
        raise ValueError("Reference and estimated spectra must be two-dimensional")
    if (reference.shape[1] != estimated.shape[1]
            or not 0 < estimated.shape[0] <= reference.shape[0]):
        raise ValueError("Spectra must share bands and 0 < predictions <= references")
    costs = np.asarray([
        [numpy_SAD(ref, pred) for pred in estimated] for ref in reference
    ])
    ref_indices, pred_indices = linear_sum_assignment(costs)
    return ref_indices, pred_indices, costs[ref_indices, pred_indices]


def order_endmembers(endmembers_gt, endmembers):
    """Return prediction indices and SAD values in the fixed GT order."""
    if np.shape(endmembers_gt) != np.shape(endmembers):
        raise ValueError("order_endmembers requires equal reference/prediction shapes")
    _, order, values = hungarian_match_endmembers(endmembers_gt, endmembers)
    return order, values


def match_reference_subset(reference, estimated):
    """Compatibility helper returning references in prediction order."""
    ref_indices, pred_indices, values = hungarian_match_endmembers(reference, estimated)
    order = np.argsort(pred_indices)
    ref_indices = ref_indices[order]
    return np.asarray(reference)[ref_indices], ref_indices, values[order]


def hyperVCA(matrix, num_endmembers):
    bands, pixels = matrix.shape
    mean = np.mean(matrix, axis=1, keepdims=True)
    zero_mean = matrix - mean
    eigenvectors, _, _ = np.linalg.svd(zero_mean @ zero_mean.T / pixels)
    basis = eigenvectors[:, :num_endmembers]
    projected = basis.T @ zero_mean
    power = np.sum(matrix ** 2) / pixels
    projected_power = np.sum(projected ** 2) / pixels + mean.T @ mean
    snr = np.abs(10 * np.log10(
        (projected_power - (num_endmembers / bands) * power)
        / (power - projected_power + 1e-8)
    ))
    snr_threshold = 18 + 10 * np.log(num_endmembers)

    if snr > snr_threshold:
        basis = np.linalg.svd(matrix @ matrix.T / pixels)[0][:, :num_endmembers]
        projected = basis.T @ matrix
        direction = np.mean(projected, axis=1, keepdims=True)
        candidates = projected / (np.sum(projected * direction, axis=0, keepdims=True) + 1e-8)
    else:
        basis = eigenvectors[:, :num_endmembers - 1]
        projected = basis.T @ zero_mean
        radius = max(np.linalg.norm(projected[:, index]) for index in range(pixels))
        candidates = np.vstack([projected, radius * np.ones((1, pixels))])

    count = num_endmembers
    selected = np.zeros((count, count))
    selected[:, 0] = np.eye(count)[:, -1]
    identity = np.eye(count)
    indices = np.zeros(count, dtype=int)
    for index in range(count):
        direction = np.random.random((count, 1))
        direction = (identity - selected @ np.linalg.pinv(selected)) @ direction
        direction /= np.linalg.norm(direction) + 1e-8
        projection = direction.T @ candidates
        pixel_index = int(np.argmax(np.abs(projection)))
        selected[:, index] = candidates[:, pixel_index]
        indices[index] = pixel_index

    endmembers = basis @ projected[:, indices]
    if snr <= snr_threshold:
        endmembers += mean
    return endmembers, indices


def _clean_name(name, fallback):
    if name is None:
        return fallback
    if isinstance(name, np.ndarray):
        values = name.reshape(-1)
        name = values[0] if values.size else None
    text = str(name).strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip(" '\"")
    return text if text else fallback


def _align_spectrum_amplitude(spectrum, reference):
    """Fit gain and baseline for display only; never used for SAD metrics."""
    spectrum = np.asarray(spectrum, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    design = np.column_stack((spectrum, np.ones_like(spectrum)))
    gain, offset = np.linalg.lstsq(design, reference, rcond=None)[0]
    return (max(float(gain), 0.0) * spectrum + float(offset)).astype(np.float32)


def plot_endmembers(endmembers, endmembers_gt, save_path, initial_endmembers=None,
                    wavelength=None, endmember_names=None, reference_aligned=False,
                    endmember_order=None):
    """Plot learned spectra, optionally against reference spectra."""
    endmembers = np.asarray(endmembers)
    reference = None if endmembers_gt is None else np.asarray(endmembers_gt)
    if endmember_order is not None:
        order = np.asarray(endmember_order, dtype=int).reshape(-1)
        if order.size != endmembers.shape[0]:
            raise ValueError("endmember_order length must match the predicted endmember count")
        if reference is None:
            sad_values = np.full(endmembers.shape[0], np.nan)
        else:
            sad_values = np.asarray([
                numpy_SAD(reference[index], endmembers[order[index]])
                for index in range(endmembers.shape[0])
            ])
    elif reference is not None and reference.shape[0] == endmembers.shape[0] and not reference_aligned:
        order, sad_values = order_endmembers(reference.copy(), endmembers.copy())
    elif reference is not None and reference.shape[0] == endmembers.shape[0]:
        order = np.arange(endmembers.shape[0])
        sad_values = np.asarray([
            numpy_SAD(reference[index], endmembers[index])
            for index in range(endmembers.shape[0])
        ])
    else:
        order = np.arange(endmembers.shape[0])
        sad_values = np.full(endmembers.shape[0], np.nan)
        reference = None
    count = endmembers.shape[0]
    columns = min(3, count)
    rows = int(np.ceil(count / columns))
    x = np.arange(endmembers.shape[1]) if wavelength is None else np.asarray(wavelength)
    fig, axes = plt.subplots(
        rows, columns, figsize=(5.2 * columns, 3.0 * rows), squeeze=False
    )
    for index, pred_index in enumerate(order):
        row, column = divmod(index, columns)
        axis = axes[row, column]
        trained_curve = endmembers[pred_index]
        if reference is not None:
            trained_curve = _align_spectrum_amplitude(
                trained_curve, reference[index]
            )
        axis.plot(x, trained_curve, color="tab:red", linewidth=1.2,
                  label="Trained")
        title = _clean_name(
            endmember_names[index] if endmember_names is not None and index < len(endmember_names) else None,
            f"Endmember {index + 1}",
        )
        if reference is not None:
            axis.plot(x, reference[index], color="black", linewidth=1.0, label="Reference")
            title += f", SAD={sad_values[index]:.4f}"
        axis.set_title(title)
        axis.set_xlabel("Wavelength" if wavelength is not None else "Band index")
        axis.grid(alpha=0.2)
        if index == 0:
            axis.legend(ncol=2, fontsize=8)
    for index in range(count, rows * columns):
        axes.flat[index].axis("off")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_abundances(abundances, abundance_gt=None, endmember_order=None, save_path=None,
                    endmember_names=None):
    """Plot abundance maps with or without reference abundance maps."""
    abundances = np.asarray(abundances)
    count = abundances.shape[2]
    if save_path is None:
        raise ValueError("save_path is required")
    has_reference = abundance_gt is not None
    columns = 2 if has_reference else min(3, count)
    rows = count if has_reference else int(np.ceil(count / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 3.0 * rows), squeeze=False)
    order = np.arange(count) if endmember_order is None else np.asarray(endmember_order)
    for index in range(count):
        panel = index if not has_reference else index * 2
        row, col = divmod(panel, columns)
        axis = axes[row, col]
        pred_index = int(order[index])
        image = axis.imshow(abundances[:, :, pred_index], cmap="jet", vmin=0, vmax=1)
        title = _clean_name(
            endmember_names[index] if endmember_names is not None and index < len(endmember_names) else None,
            f"Endmember {index + 1}",
        )
        axis.set_title(f"Estimated {title}")
        axis.axis("off")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.02)
        if has_reference:
            ref_axis = axes[row, col + 1]
            ref_axis.imshow(abundance_gt[:, :, index], cmap="jet", vmin=0, vmax=1)
            ref_axis.set_title(f"Reference {title}")
            ref_axis.axis("off")
    for index in range(count, rows * columns):
        axes.flat[index].axis("off")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
