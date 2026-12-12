"""Tiles of HANCOCK's UNI embedding files, and patients with two primary-tumor slides.

Paper: Note S15, "Tiles and slides" (tiles of 2,048 by 2,048 pixels taken with a
step of 2,048 pixels; embeddings of 1,024 numbers per tile; 369 lymph-node and
701 primary-tumor patients; eight patients with two primary-tumor slides, seven
in the training set and one in the test set).

For every .h5 file under the folder (searched recursively): the number of tiles,
the width and type of the embeddings ("features"), the usual step between
neighbouring tiles in a row (the most common positive x difference between tiles
with the same y), whether all positions lie on one grid of TILE pixels counted
from the file's smallest x and y, and the tiles that overlap another tile. A
tile covers TILE by TILE pixels from its stored position (HANCOCK's download
page: "a patch size of 2048x2048 pixels and a stride of 2048 pixels"), so two
tiles overlap when both |dx| and |dy| are below TILE. Reads the files; changes
nothing.

usage: python analyses/supplement/S15_tiles.py [FOLDER [TILE]]
FOLDER is data/WSI_UNI/WSI_UNI_encodings by default; TILE is 2048.
Output: results/tiles/tiles.txt (the printed counts)
"""
from __future__ import annotations

import collections
import contextlib
import io
import json
import pathlib
import re
import sys

import h5py
import numpy as np
from scipy.spatial import cKDTree

from hancock_prognosis.paths import DATA_DIR, results_dir

DEFAULT_FOLDER = DATA_DIR / "WSI_UNI" / "WSI_UNI_encodings"
OUT_DIR = results_dir("tiles")


def tile_geometry():
    folder = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_FOLDER
    TILE = float(sys.argv[2]) if len(sys.argv) > 2 else 2048.0
    files = sorted(folder.rglob("*.h5"))
    per_dir = collections.Counter(f.relative_to(folder).parts[0] for f in files)
    widths, dtypes, steps = collections.Counter(), collections.Counter(), collections.Counter()
    on_grid = files_overlap = pairs_total = tiles_overlap = tiles_total = 0
    for f in files:
        with h5py.File(f, "r") as h:
            xy = np.asarray(h["coords"][()], dtype=float).reshape(-1, 2)
            feats = h["features"]
            widths[feats.shape[-1]] += 1
            dtypes[str(feats.dtype)] += 1
            if feats.shape[0] != xy.shape[0]:
                sys.exit(f"STOP: {f.name} has {feats.shape[0]} feature rows and {xy.shape[0]} positions")
        n = len(xy)
        tiles_total += n
        # the usual step between neighbours in a row
        order = np.lexsort((xy[:, 0], xy[:, 1]))
        s = xy[order]
        same_row = s[1:, 1] == s[:-1, 1]
        dx = (s[1:, 0] - s[:-1, 0])[same_row]
        dx = dx[dx > 0]
        if len(dx):
            vals, counts = np.unique(dx, return_counts=True)
            steps[float(vals[np.argmax(counts)])] += 1
        else:
            steps["no two tiles in one row"] += 1
        # one grid from the file's smallest position
        rel = xy - xy.min(axis=0)
        on_grid += int(np.all(np.mod(rel, TILE) == 0))
        # overlapping tiles: Chebyshev distance below TILE
        pairs = cKDTree(xy).query_pairs(r=np.nextafter(TILE, 0), p=np.inf, output_type="ndarray")
        if len(pairs):
            files_overlap += 1
            pairs_total += len(pairs)
            tiles_overlap += len(np.unique(pairs))
    print(f"files: {len(files)} ({', '.join(f'{k} {v}' for k, v in sorted(per_dir.items()))})")
    print(f"feature widths: {dict(widths)}; types: {dict(dtypes)}")
    print(f"usual step between row neighbours: {dict(steps)}")
    print(f"files whose positions all lie on one {TILE:g}-pixel grid from their smallest position: {on_grid}")
    print(f"files with overlapping tiles: {files_overlap}; overlapping pairs: {pairs_total}")
    print(f"tiles that overlap another tile: {tiles_overlap} of {tiles_total} ({100 * tiles_overlap / tiles_total:.2f}%)")


def patients_with_two_primary_tumor_slides():
    """Patients with two primary-tumor slide files (the second one's name ends in
    "_a"), and how many of them are in the training and test sets of the
    in-distribution split. This count is separate from the tile check."""
    files = sorted((DEFAULT_FOLDER / "WSI_PrimaryTumor").glob("*/h5_files/*.h5"))
    ids = collections.Counter(re.match(r"PrimaryTumor_HE_(\d+)", f.name).group(1) for f in files)
    two = sorted(p for p, n in ids.items() if n == 2)
    assert all(n <= 2 for n in ids.values())
    split = {r["patient_id"]: r["dataset"] for r in json.load(
        open(DATA_DIR / "DataSplits_DataDictionaries" / "dataset_split_in.json"))}
    by_set = collections.Counter(split[p] for p in two)
    print(f"primary-tumor slides: {len(files)}; patients with a primary-tumor slide: {len(ids)}")
    print(f"patients with two primary-tumor slides: {len(two)} of {len(ids)} "
          f"({by_set['training']} training, {by_set['test']} test)")


def main():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        tile_geometry()
        patients_with_two_primary_tumor_slides()
    text = buf.getvalue()
    print(text, end="")
    (OUT_DIR / "tiles.txt").write_text(text)


if __name__ == "__main__":
    main()
