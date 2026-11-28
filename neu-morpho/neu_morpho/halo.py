"""Reading a block with a halo of its neighbours' voxels.

Block-first stages mesh or trace one block at a time, and anything they compute near a
block face depends on voxels across it. Without them each fragment is made as if the
block were the whole volume, and the fragments disagree at the seam: a mesh grows a cap
on each face, a skeleton's seam point is found on one block's face slice and its
neighbour's on the next slice. Reading ``halo`` extra voxels on every side gives the
stage the real context; what it keeps is decided by **ownership**, so the fragments
partition the body exactly and weld without a seam.

The halo stops at the volume's edge, where there is nothing to read; the stage treats a
side with no halo as the volume boundary (a mesh closes its surface there, a skeleton
has no seam to meet).
"""

from __future__ import annotations

from typing import Sequence


def halo_region(region: Sequence[slice], shape: Sequence[int], halo: int
                ) -> tuple[tuple[slice, ...], tuple[int, ...], tuple[int, ...]]:
    """Widen a block ``region`` by ``halo`` voxels per side, clipped to ``shape``.

    Returns ``(read_region, halo_lo, halo_hi)``: the region to read and the halo
    actually available on each side, per axis — ``halo`` inside the volume, less at
    its edge, ``0`` on a side the block's face shares with the volume boundary.
    """
    if halo < 0:
        raise ValueError(f"halo must be >= 0, got {halo}")
    lo = tuple(min(int(halo), s.start) for s in region)
    hi = tuple(min(int(halo), int(n) - s.stop) for s, n in zip(region, shape))
    read = tuple(slice(s.start - a, s.stop + b) for s, a, b in zip(region, lo, hi))
    return read, lo, hi
