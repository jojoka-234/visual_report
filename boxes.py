"""Per-lesion geometry and a bounding-box overlay, derived from a saved instance map.

Two viewer features build on this:
- multi-lesion cycling: a finding like "multiple nodules" is one object but several connected
  components; we split it so clicking a sentence can jump between the individual lesions.
- seg <-> bbox toggle: a second overlay volume where each lesion is drawn as a hollow box shell
  (the 6 faces, one voxel thick), so the interior stays transparent and you see the anatomy under it.

Everything is computed from instances.nii.gz on demand, so it works for any run (including ones
segmented before this feature existed).
"""

from __future__ import annotations

import numpy as np
import nibabel as nib
from scipy import ndimage

MIN_VOX = 16        # hard floor: components below this are segmentation speckle
MIN_SIG = 40        # a lesion must have at least this many voxels to count
REL_FRAC = 0.05     # ...and be at least this fraction of the object's largest component


def _geom(coords: np.ndarray) -> dict:
    mins = coords.min(0)
    maxs = coords.max(0)
    c = coords.mean(0)
    # The centroid is the mean voxel, which for a concave or multi-part shape can fall OUTSIDE the
    # mask (e.g. between the two sides of a bilateral finding). For jumping the viewer we instead want
    # a voxel guaranteed inside and visually central: the point of maximum distance to the boundary
    # (the "pole of inaccessibility"). Computed on the component's bbox crop, so it's cheap.
    sub = np.zeros(maxs - mins + 1, dtype=bool)
    sub[tuple((coords - mins).T)] = True
    dt = ndimage.distance_transform_edt(sub)
    loc = np.unravel_index(int(np.argmax(dt)), dt.shape)
    seed = [int(mins[0] + loc[0]), int(mins[1] + loc[1]), int(mins[2] + loc[2])]
    return {
        "bbox": [int(mins[0]), int(mins[1]), int(mins[2]), int(maxs[0]), int(maxs[1]), int(maxs[2])],
        "centroid": [float(c[0]), float(c[1]), float(c[2])],
        "seed": seed,            # a voxel guaranteed inside this component (viewer jump target)
        "voxels": int(coords.shape[0]),
    }


def lesion_components(instances: np.ndarray) -> dict[int, list[dict]]:
    """For each label, the geometry of its connected components (largest first)."""
    out: dict[int, list[dict]] = {}
    for lab in np.unique(instances):
        if lab == 0:
            continue
        labeled, n = ndimage.label(instances == lab)
        comps: list[dict] = []
        largest = None
        largest_sz = -1
        for i in range(1, n + 1):
            coords = np.argwhere(labeled == i)
            if coords.shape[0] > largest_sz:
                largest_sz, largest = coords.shape[0], coords
            if coords.shape[0] >= MIN_VOX:
                comps.append(_geom(coords))
        if not comps:
            if largest is None:
                continue
            comps = [_geom(largest)]  # label present but all speckle -> still give it one component
        comps.sort(key=lambda g: -g["voxels"])  # biggest lesion first
        # Keep only lesions that are significant vs the largest, so a single mass with scattered
        # speckle stays one lesion while genuinely multifocal findings keep their components. Never
        # return empty for a present label: the viewer relies on a seed existing to jump to it.
        thresh = max(MIN_SIG, REL_FRAC * comps[0]["voxels"])
        kept = [g for g in comps if g["voxels"] >= thresh]
        out[int(lab)] = kept or comps[:1]
    return out


def bbox_shell_volume(instances: np.ndarray, comps: dict[int, list[dict]], thick: int = 0) -> np.ndarray:
    """A label volume holding the 6 thin FACES (a hollow box) of every component's bounding box.

    Why faces, not a 12-edge wireframe: whatever plane you scroll, the four box faces *parallel* to the
    view axis cut that slice as a rectangle OUTLINE on every interior slice, in every orientation — so
    the box always reads as a box. (A 12-edge wireframe instead shows only four corner posts on interior
    slices, which is what "only the corners show" was.) The two faces perpendicular to the view fill the
    two end-cap slices, a minor cost. ``thick`` is the half-width of each face wall (wall ≈ 2*thick+1
    voxels); 0 = a crisp one-voxel outline, which is what we want at full resolution.
    """
    out = np.zeros_like(instances)
    nx, ny, nz = instances.shape
    t = max(0, int(thick))

    def band(c: int, hi: int) -> slice:  # a ±t band around coordinate c, clamped to [0, hi]
        return slice(max(0, c - t), min(hi, c + t) + 1)

    for lab, cs in comps.items():
        for g in cs:
            a0, a1, a2, b0, b1, b2 = g["bbox"]
            for x in (a0, b0):                          # 2 faces perpendicular to axis 0
                out[band(x, nx - 1), a1:b1 + 1, a2:b2 + 1] = lab
            for y in (a1, b1):                          # 2 faces perpendicular to axis 1
                out[a0:b0 + 1, band(y, ny - 1), a2:b2 + 1] = lab
            for z in (a2, b2):                          # 2 faces perpendicular to axis 2
                out[a0:b0 + 1, a1:b1 + 1, band(z, nz - 1)] = lab
    return out


def compute_lesions(instances_path: str) -> dict[int, list[dict]]:
    img = nib.load(instances_path)
    data = np.asanyarray(img.dataobj).astype(np.int32)
    return lesion_components(data)


def write_bbox_volume(instances_path: str, out_path: str, comps: dict[int, list[dict]] | None = None) -> None:
    img = nib.load(instances_path)
    data = np.asanyarray(img.dataobj).astype(np.int32)
    if comps is None:
        comps = lesion_components(data)
    shell = bbox_shell_volume(data, comps)
    nib.save(nib.Nifti1Image(shell.astype(np.int16), img.affine, img.header), out_path)
