"""Image reading/writing, listing the dataset, shooting groups and the fixed train/test split.

Images are read as BGR with OpenCV. Folder names are mapped to project classes through
``config.CLASS_MAP``; folders mapped to ``None`` and files in ``config.EXCLUDED_FILES`` are
skipped. The extension check is case-insensitive (``.jpg``, ``.JPG``, ``.jpeg``).

Groups (protection against data leakage, history.txt [38]):

- ``dup_group``: near duplicates whose downscaled-image RMSE is below ``NEAR_DUP_RMSE_MAX``.
  For information and checks only.
- ``group_id`` (S1) and ``group_s2`` (S2): from the hand-marked shooting ranges in
  ``splits/sessions.csv``. The dataset contains *day sets* (``set``), where the same banana was
  photographed from 4–6 sides on the same day, and *shooting runs* (``run``), where several
  bananas were photographed in turn on the same background and light. In S1 every set and
  every run is a group; in S2, ``S2_MERGE_SETS`` consecutive sets are merged. The split and the
  CV use these groups; a ``dup_group`` always stays inside one S1 group (checked).

The train/test split is produced once and fixed in ``splits/split.csv`` (``make_split``,
``load_split``). The test set is built from whole S2 groups, so neither S1 nor S2 groups are
split.

Dataset summary and ``dataset_index.csv``: ``python -m src.io_utils``
To produce the split (only once): ``python -m src.io_utils --make-split``
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

from src import config


def read_image(path: str | Path) -> np.ndarray:
    """Read an image as a BGR, uint8 (height, width, 3) array.

    ``cv2.imread`` cannot open paths with non-ASCII characters on Windows and returns ``None``
    instead of raising; the bytes are therefore read separately and the problem is reported
    with a clear error.
    """
    data = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Could not read image (corrupt or unsupported file): {path}")
    return image


def write_image(path: str | Path, image: np.ndarray) -> None:
    """Encode an image according to its extension and write it; creates missing folders."""
    path = Path(path)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"Could not write image: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def list_images(raw_dir: Path = config.RAW_DIR) -> pd.DataFrame:
    """List the images to use: ``path`` (relative to raw_dir) and ``label``.

    The order is the same on every run (class order, then file name), so the same seed gives
    the same train/test split.
    """
    rows = []
    for folder, label in config.CLASS_MAP.items():
        if label is None:
            continue
        if not (raw_dir / folder).is_dir():
            raise FileNotFoundError(f"Class folder missing: {raw_dir / folder} (see data/README.md)")
        for file in sorted((raw_dir / folder).iterdir(), key=lambda p: p.name):
            name = f"{folder}/{file.name}"
            if file.suffix.lower() in config.IMAGE_EXTENSIONS and name not in config.EXCLUDED_FILES:
                rows.append((name, label))
    if not rows:
        raise FileNotFoundError(f"No images under {raw_dir} (see data/README.md)")
    return pd.DataFrame(rows, columns=["path", "label"])


def near_duplicate_groups(images: list[np.ndarray]) -> np.ndarray:
    """Give every image a group number; near duplicates get the same number.

    Images are downscaled and compared pixel by pixel (RMSE): downscaling removes fine
    differences such as JPEG noise. Pairs below the threshold count as links and the connected
    components become groups (if A~B and B~C, all three are in the same group).
    """
    size = (config.NEAR_DUP_THUMB_SIZE, config.NEAR_DUP_THUMB_SIZE)
    thumbs = np.stack([
        cv2.resize(image, size, interpolation=cv2.INTER_AREA).ravel() for image in images
    ]).astype(np.float64)
    # ||a-b||² = ||a||² + ||b||² - 2a·b : all pairs with a single matrix product
    norms = (thumbs ** 2).sum(axis=1)
    squared = norms[:, None] + norms[None, :] - 2 * thumbs @ thumbs.T
    rmse = np.sqrt(np.maximum(squared, 0) / thumbs.shape[1])
    return connected_components(rmse < config.NEAR_DUP_RMSE_MAX, directed=False)[1]


def file_number(path: str) -> int:
    """Sequence number in the file name (e.g. ``Ripe/Ripe_157.JPG`` → 157)."""
    stem = Path(path).stem
    number = stem.rsplit("_", 1)[-1]
    if not number.isdigit():
        raise ValueError(f"No sequence number in the file name: {path}")
    return int(number)


def load_sessions(path: Path = config.SESSIONS_CSV) -> pd.DataFrame:
    """Hand-marked shooting ranges: ``label``, ``start``, ``end``, ``kind`` (set/run).

    Ranges must not overlap within a class and must have ``start <= end``; otherwise an error
    is raised.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Shooting ranges file missing: {path}")
    sessions = pd.read_csv(path)
    if not set(sessions["kind"]) <= {"set", "run"}:
        raise ValueError(f"Unknown kind: {set(sessions['kind']) - {'set', 'run'}}")
    if (sessions["start"] > sessions["end"]).any():
        raise ValueError("There is a range with start > end")
    for label, rows in sessions.sort_values("start").groupby("label"):
        if (rows["start"].to_numpy()[1:] <= rows["end"].to_numpy()[:-1]).any():
            raise ValueError(f"{label}: overlapping ranges")
    return sessions


def session_groups(index: pd.DataFrame, sessions: pd.DataFrame,
                   merge_sets: int = 1) -> pd.Series:
    """Shooting group name of each image (e.g. ``ripe_run15``, ``unripe_set11``).

    An image is assigned to the range of its own class that contains its file number. If
    ``merge_sets > 1``, ``merge_sets`` consecutive sets of the same class form one group (S2);
    runs are always a single group. Raises an error if any image falls into no range (so the
    marking cannot be incomplete).
    """
    names: dict[tuple[str, int], str] = {}
    for label, rows in sessions.sort_values("start").groupby("label"):
        set_rank = 0
        for start, end, kind in rows[["start", "end", "kind"]].itertuples(index=False):
            if kind == "run":
                name = f"{label}_run{start}"
            else:
                name = f"{label}_set{start}" if merge_sets == 1 else \
                    f"{label}_block{set_rank // merge_sets}"
                set_rank += 1
            for number in range(start, end + 1):
                names[(label, number)] = name
    keys = [(label, file_number(p)) for p, label in zip(index["path"], index["label"])]
    missing = [p for p, k in zip(index["path"], keys) if k not in names]
    if missing:
        raise ValueError(f"{len(missing)} images are not in any shooting range: {missing[:5]}")
    return pd.Series([names[k] for k in keys], index=index.index)


def _as_ids(names: pd.Series) -> pd.Series:
    """Turn group names into ordered integers (same name → same number, stable order)."""
    return pd.Series(pd.factorize(names, sort=True)[0], index=names.index)


def merge_linked_groups(groups: pd.Series, dup_group: pd.Series) -> pd.Series:
    """Merge shooting groups that are linked by a near duplicate.

    If two shooting groups each contain a frame that is almost identical pixel by pixel, the
    groups contain the same bananas (some photos in the dataset were retouched and reused in
    another run, e.g. Ripe_140 / Ripe_196). Links are chained (connected components); the
    merged group's name is the ``+``-joined names of the groups it contains.
    """
    names = sorted(groups.unique())
    position = {name: i for i, name in enumerate(names)}
    links = np.eye(len(names), dtype=bool)
    for members in groups.groupby(dup_group).unique():
        ids = [position[m] for m in members]
        links[np.ix_(ids, ids)] = True
    _, component = connected_components(links, directed=False)
    merged = {name: "+".join(n for n, c in zip(names, component) if c == component[position[name]])
              for name in names}
    return groups.map(merged)


def load_dataset_index(raw_dir: Path = config.RAW_DIR,
                       sessions_csv: Path = config.SESSIONS_CSV) -> pd.DataFrame:
    """Full list of the dataset: ``path``, ``label``, ``dup_group``, ``group_id``, ``group_s2``.

    ``group_id`` (S1) and ``group_s2`` (S2) are computed from the shooting ranges; shooting
    groups linked by a near duplicate are merged (``merge_linked_groups``). A near-duplicate
    group is therefore never split across two shooting groups.
    """
    index = list_images(raw_dir)
    index["dup_group"] = near_duplicate_groups([read_image(raw_dir / p) for p in index["path"]])
    sessions = load_sessions(sessions_csv)
    s1 = merge_linked_groups(session_groups(index, sessions), index["dup_group"])
    s2 = merge_linked_groups(session_groups(index, sessions, merge_sets=config.S2_MERGE_SETS),
                             index["dup_group"])
    index["group_name"], index["group_id"], index["group_s2"] = s1, _as_ids(s1), _as_ids(s2)
    return index


def make_split(index: pd.DataFrame) -> pd.Series:
    """Train/test split by shooting groups (``train`` / ``test``).

    For each class the test set is built from whole ``group_s2`` groups (S2 is coarser than S1,
    so neither is split). Rule: combinations of groups whose total is within
    ``±TEST_TOLERANCE`` images of the class's ``TEST_SIZE`` fraction and that contain at least
    ``TEST_MIN_GROUPS`` groups are searched through prefixes of random orderings; one candidate
    is chosen at random with ``SEED``. The rule looks only at group sizes, never at a score. A
    plain ``StratifiedGroupKFold`` left the test set of a class to a single run when groups
    were large.
    """
    rng = np.random.default_rng(config.SEED)
    test_groups: list[int] = []
    for label in config.CLASSES:
        sizes = index.loc[index["label"] == label, "group_s2"].value_counts().sort_index()
        target = config.TEST_SIZE * sizes.sum()
        candidates: set[tuple[int, ...]] = set()
        for _ in range(config.TEST_SEARCH_ITER):
            total, chosen = 0, []
            for group in rng.permutation(sizes.index.to_numpy()):
                chosen.append(int(group))
                total += int(sizes[group])
                if total > target + config.TEST_TOLERANCE:
                    break
                if abs(total - target) <= config.TEST_TOLERANCE and len(chosen) >= config.TEST_MIN_GROUPS:
                    candidates.add(tuple(sorted(chosen)))
        if not candidates:
            raise RuntimeError(f"{label}: no group combination satisfies the test rule")
        ordered = sorted(candidates)
        test_groups += list(ordered[rng.integers(len(ordered))])
    return pd.Series(np.where(index["group_s2"].isin(test_groups), "test", "train"),
                     index=index.index, name="split")


def group_kfold() -> StratifiedGroupKFold:
    """Fold generator for cross-validation inside the training set (the same for all methods).

    Grouped and stratified, ``CV_FOLDS`` folds, shuffled with ``SEED``. The baseline, the ML
    models and the colour space experiment use this function; it produces the same folds on
    the same training table, so the CV scores are directly comparable.
    """
    return StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)


def load_split(path: Path = config.SPLIT_CSV) -> pd.DataFrame:
    """Read the fixed split: ``config.META_COLUMNS`` (path, label, group_id, group_s2, split).

    The split was produced once and committed to git; the code does not recompute it but uses
    this file. All threshold tuning, model selection and cross-validation use only the
    ``train`` rows.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Split file missing: {path} (python -m src.io_utils --make-split)")
    return pd.read_csv(path)


def main() -> None:
    """Write the list to ``data/processed/dataset_index.csv`` and print a summary.

    With ``--make-split``, ``splits/split.csv`` is also produced. This file is in git, so it is
    not overwritten if it exists (``--force`` is required): if the split changes, earlier
    results are no longer comparable.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--make-split", action="store_true", help="produce splits/split.csv")
    parser.add_argument("--force", action="store_true", help="overwrite the existing split")
    args = parser.parse_args()

    index = load_dataset_index()
    out = config.PROCESSED_DIR / "dataset_index.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(out, index=False)

    dups = index.groupby("dup_group").size()
    print(index["label"].value_counts(sort=False).to_string())
    print(f"Total: {len(index)} images; near duplicates: {(dups > 1).sum()} groups, "
          f"{dups[dups > 1].sum()} images")
    print("Shooting groups per class (S1 / S2):")
    print(index.groupby("label")[["group_id", "group_s2"]].nunique().to_string())
    print(f"Written: {out}")

    if args.make_split:
        if config.SPLIT_CSV.exists() and not args.force:
            raise SystemExit(f"{config.SPLIT_CSV} already exists; use --force to change it")
        index["split"] = make_split(index)
        config.SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
        index[list(config.META_COLUMNS)].to_csv(config.SPLIT_CSV, index=False)
        print(pd.crosstab(index["label"], index["split"], margins=True).to_string())
        print("Number of S2 groups in test:",
              index[index["split"] == "test"].groupby("label")["group_s2"].nunique().to_dict())
        print(f"Written: {config.SPLIT_CSV}")


if __name__ == "__main__":
    main()
