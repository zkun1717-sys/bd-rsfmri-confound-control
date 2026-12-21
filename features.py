"""Optional AAL extraction from explicitly supplied in-memory NIfTI images."""

import numpy as np


def region_means(data, aal, label_values):
    """The mask determines eligible labels. Each mean uses its entire label."""
    def mean_by_aal(data):
        vals = []
        for lab in label_values:
            mask = aal == lab
            if mask.sum() == 0:
                vals.append(np.nan)
            else:
                vals.append(float(np.nanmean(data[mask])))
        return vals
    return mean_by_aal(data)


def extract_pair(atlas, reference_mask, zfalff, zkccreho):
    """Return sorted AAL label values and a single two-modality feature vector."""
    from nilearn.image import resample_to_img

    if any(len(img.shape) != 3 for img in (atlas, reference_mask, zfalff, zkccreho)):
        raise ValueError("Expected four 3D images")
    for img in (zfalff, zkccreho):
        if img.shape != reference_mask.shape or not np.allclose(
                img.affine, reference_mask.affine, rtol=0, atol=1e-5):
            raise ValueError("Supply aligned maps on the reference grid")
    mask = reference_mask.get_fdata()
    if not np.isfinite(mask).all() or not np.isfinite(atlas.get_fdata()).all():
        raise ValueError("Invalid atlas or reference mask")
    resampled = resample_to_img(atlas, reference_mask, interpolation="nearest")
    aal = resampled.get_fdata().astype(int)
    labels = sorted(int(x) for x in np.unique(aal[mask.astype(bool)]) if x != 0)
    if len(labels) != 116:
        raise ValueError("Expected 116 eligible atlas labels")
    values = []
    for image in (zfalff, zkccreho):
        data = image.get_fdata(dtype=np.float32)
        values.extend(region_means(data, aal, labels))
    features = np.asarray(values, dtype=np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite region mean")
    return labels, features
