"""All project-wide constants.

Thresholds, kernel sizes, bin counts, paths and the seed live only here; the other modules
read these values from here (no numbers are hard-coded in the code).

Notes:
- OpenCV reads images as BGR; BGR is used internally.
- In OpenCV, hue is in 0–179; every hue threshold uses this scale.
- OpenCV 8-bit Lab: L is scaled to 0–255, a* and b* are centred on 128.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
FEATURES_DIR: Path = DATA_DIR / "features"
FEATURES_CSV: Path = FEATURES_DIR / "features.csv"
# Features extracted with background-referenced exposure normalization (experiment,
# USE_EXPOSURE_NORM)
FEATURES_EXPNORM_CSV: Path = FEATURES_DIR / "features_expnorm.csv"
MODELS_DIR: Path = ROOT_DIR / "models"
RESULTS_DIR: Path = ROOT_DIR / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
MASKS_DIR: Path = RESULTS_DIR / "masks"
METRICS_DIR: Path = RESULTS_DIR / "metrics"
TEST_DIR: Path = RESULTS_DIR / "test"            # final test outputs (evaluate.py, run once)
# Fixed train/test split. data/ is not in git, so it is kept in a separate folder that is in
# git: everyone uses the same test set, and the split does not change with the scikit-learn
# version (history [27]).
SPLIT_CSV: Path = ROOT_DIR / "splits" / "split.csv"
SESSIONS_CSV: Path = ROOT_DIR / "splits" / "sessions.csv"   # hand-marked shooting ranges

# Compared in lower case (the dataset mixes .jpg, .JPG and .jpeg)
IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png")

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED: int = 42

# ---------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------
# In ripeness order (used in confusion matrices and plots)
CLASSES: tuple[str, ...] = ("unripe", "semi_ripe", "ripe", "overripe")

# Folder name under data/raw (original name in the dataset) → project class.
# None = drop the class from the dataset.
CLASS_MAP: dict[str, str | None] = {
    "Green": "unripe",
    "Semi-ripe": "semi_ripe",
    "Ripe": "ripe",
    "Overripe": "overripe",
}

# ---------------------------------------------------------------------------
# Data cleaning
# ---------------------------------------------------------------------------
# A byte-identical image in two different classes: the true label is unknown, so both are
# removed.
EXCLUDED_FILES: frozenset[str] = frozenset({
    "Semi-ripe/Semi_ripe_81.jpg",
    "Ripe/Ripe_6.jpg",
})

# 11 frames with light blue paper instead of a white background (all unripe, all in the test
# set). There is no white balance reference and this background never appears in training.
# They are not removed from the dataset; test scores are reported both for the whole test set
# and without these frames (history [42]; decided before the test results were seen).
BLUE_BACKGROUND_FILES: frozenset[str] = frozenset(
    f"Green/Green_{n}.jpg" for n in range(176, 187))

# Near duplicates (frames that are almost identical pixel by pixel; dup_group). Measure: RMSE
# between downscaled BGR images (0–255). For information and checks only: it is not enough to
# prevent leakage; the split uses shooting groups (below, history [38]).
NEAR_DUP_THUMB_SIZE: int = 32
NEAR_DUP_RMSE_MAX: float = 10.0      # from 12 on, different bananas also merge

# Shooting groups (splits/sessions.csv, marked by eye, history [38]):
# - set: frames of the same banana photographed from 4–6 sides on the same day (regular runs)
# - run: a run where several bananas were photographed in turn on the same background and
#   light; the bananas cannot be told apart, so the whole run is one group
# S1 (group_id): every set and every run is a group. S2 (group_s2): S2_MERGE_SETS consecutive
# sets of the same class are merged (so that the same banana's following days do not leak
# either; more conservative).
S2_MERGE_SETS: int = 3

# ---------------------------------------------------------------------------
# Stage 1 — Preprocessing
# ---------------------------------------------------------------------------
RESIZE_LONG_SIDE: int = 256          # long side (px); the dataset's own resolution
MEDIAN_KSIZE: int = 3                # median blur kernel (odd)
CLAHE_CLIP_LIMIT: float = 2.0        # applied to the Lab L channel only
CLAHE_TILE_GRID: tuple[int, int] = (8, 8)
USE_GRAY_WORLD: bool = True
# The gray-world gain is computed only from background pixels (S < WB_BG_S_MAX: white paper).
# Computed from the whole image, the banana's yellow/green pixels tinted the background blue
# (history [16]).
WB_BG_S_MAX: int = 40
WB_BG_MIN_RATIO: float = 0.05        # below this background fraction no white balance
# CLAHE off: it darkened shadows and pulled them into the mask through V < DARK_V_MAX
# (ripe images with shadow leaking at V<60: 2 → 13). No benefit for segmentation was seen
# (history [18]).
USE_CLAHE: bool = False
# Background-referenced exposure normalization: after white balance the image is scaled so
# that the background (S < WB_BG_S_MAX) median V is EXPOSURE_TARGET_V. Experiment only
# (ablation 6): off in the main pipeline because it lowers the score slightly under normal
# light (history [50]). The target is the background median V of the training images (after
# white balance; range 155–245). In the dataset the background is never clipped at 255; after
# multiplying by k = 1.4 it is clipped in 87% of the images.
USE_EXPOSURE_NORM: bool = False
EXPOSURE_TARGET_V: int = 196

# ---------------------------------------------------------------------------
# Stage 2 — Segmentation (in HSV with the same parameters in every experiment)
# ---------------------------------------------------------------------------
# Green–yellow–brown hue range of the banana (OpenCV 0–179)
BANANA_HUE_RANGE: tuple[int, int] = (5, 90)
USE_HUE_RANGE: bool = True
# Floor of the Otsu threshold on S. Otsu always assumes two groups: without a banana it splits
# the plain paper in two and counts background as banana. In the dataset the lowest Otsu
# threshold is 28 and the white background's S median is at most 13; 20 changes no image's
# mask (history [18], notebook 02).
SEG_S_MIN: int = 20
# Below this V a pixel counts as banana regardless of saturation: blackened bananas have low S
# and Otsu misses them. If raised (e.g. 80), shadows enter the mask.
DARK_V_MAX: int = 60
MORPH_OPEN_KSIZE: int = 3
MORPH_CLOSE_KSIZE: int = 7           # larger than open: brown spots must not drop out of the mask
MIN_COMPONENT_AREA_RATIO: float = 0.01  # lower area threshold for cluster mode

# ---------------------------------------------------------------------------
# Stage 3 — Features
# ---------------------------------------------------------------------------
COLOR_SPACES: tuple[str, ...] = ("rgb", "hsv", "lab")
HIST_BINS: int = 16                  # per channel; 3 × (3 statistics + 16) = 57
# Histogram ranges come from the values banana pixels take in the training set instead of the
# channel's theoretical range: the HIST_RANGE_PERCENTILES percentiles, width rounded to a
# multiple of HIST_BINS (every bin covers the same number of integer values). Out-of-range
# values are clipped into the end bins.
# Why: with histograms spread over 0–255, only 3–5 of the Lab a*/b* bins were filled
# (history [28]).
# Computed with color_spaces.hist_range, notebooks/03 section 10. Three channels per space,
# [low, high). Recomputed with the new training set built from shooting groups (history [40]);
# compared with the old training set, V, L and a* shifted by 1 unit.
HIST_RANGE_PERCENTILES: tuple[float, float] = (1.0, 99.0)
HIST_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "rgb": ((0, 240), (0, 208), (0, 96)),
    "hsv": ((5, 85), (16, 256), (0, 240)),
    "lab": ((3, 211), (97, 145), (127, 207)),
}
# H is circular: hues at or above this value (red end, seen in blackened regions) are shifted
# below 0 by subtracting 180 before the histogram, towards their physical neighbours red and
# brown. Banana hues are in 0–90; 150–179 holds 0.2% of the training pixels.
HUE_WRAP: int = 150

# Brown spot (HSV, OpenCV scale) — checked against the data in notebook 03
# Upper limit 25: real spot pixels are mostly H 11–22, healthy yellow peel 22–28. At 30 the
# yellow peel of the dimly lit semi_ripe .jpeg group was counted as spot (median 0.50 → 0.15;
# measured on the training set, history [25], [32]).
SPOT_HUE_RANGE: tuple[int, int] = (5, 25)
SPOT_V_MAX: int = 120                # low to medium brightness
# Shadow does not change colour, it only lowers V: yellow peel in shadow keeps S ≈ 230–240,
# a brown spot is paler (S ≈ 140–160). Without this limit the shaded side of the banana was
# counted as spot (history [23], notebook 03).
SPOT_S_MAX: int = 210
SPOT_DARK_V_MAX: int = 60            # very dark spot
# A dark pixel whose hue is green (H >= SPOT_DARK_GREEN_H_MIN) and that is saturated is green
# peel in shadow, not a spot. Blackened regions have low saturation (overripe S median 78 at
# V < 60). This hue limit is separate from SPOT_HUE_RANGE: tied to 25, dark olive-black spots
# with H 25–29 would also be lost (a third of the spot area in Overripe_128; history [32]).
SPOT_DARK_GREEN_H_MIN: int = 30
SPOT_DARK_GREEN_S_MIN: int = 120
SPOT_MIN_AREA: int = 3               # px; smaller components are noise

# Colour ratios (HSV)
GREEN_HUE_RANGE: tuple[int, int] = (35, 85)
YELLOW_HUE_RANGE: tuple[int, int] = (20, 35)
COLOR_RATIO_S_MIN: int = 50          # low-saturation pixels are not counted
# The hue of very dark pixels is meaningless: pixels with V ≈ 7–8 on black bananas were counted
# as green (60 overripe images with a green ratio > 0.2). 40 removes all of them; 60–80 starts
# to cut real dark green as well (unripe green ratio median 0.88 → 0.78 / 0.59) (history [22]).
COLOR_RATIO_V_MIN: int = 40

# GLCM
GLCM_DISTANCES: tuple[int, ...] = (1, 3)
GLCM_ANGLES_DEG: tuple[int, ...] = (0, 45, 90, 135)
GLCM_LEVELS: int = 32
GLCM_PROPS: tuple[str, ...] = (
    "contrast", "homogeneity", "energy", "correlation", "dissimilarity",
)

# LBP (uniform, P=8, R=1 → P+2 = 10 bins)
LBP_P: int = 8
LBP_R: int = 1
LBP_METHOD: str = "uniform"

# ---------------------------------------------------------------------------
# Stage 4 — Classification
# ---------------------------------------------------------------------------
TEST_SIZE: float = 0.2
# For each class the test set is built from whole S2 groups: one combination is chosen at
# random with SEED among those whose total is within ±TEST_TOLERANCE images of the class's
# TEST_SIZE fraction and that contain at least TEST_MIN_GROUPS groups (no score is looked at;
# history [38]). The search uses prefixes of random orderings (TEST_SEARCH_ITER orderings).
TEST_TOLERANCE: int = 2
TEST_MIN_GROUPS: int = 2
TEST_SEARCH_ITER: int = 50_000
# 3 folds: in the training set overripe consists of only 3 shooting runs; with 5 folds some
# folds have no overripe at all and F1 drops artificially (history [38]).
CV_FOLDS: int = 3
# Columns of features.csv that come before the features and are not given to the model
META_COLUMNS: tuple[str, ...] = ("path", "label", "group_id", "group_s2", "split")

# Rule-based baseline: (class, feature) rules tried in order; the class if
# "feature >= threshold". If no rule fires, BASELINE_DEFAULT. Order and direction are fixed
# by physical reasoning: in overripe bananas the hue is unreliable (black regions) but spots
# are clear, so the spot rule comes first; the green ratio separates unripe, and the hue
# separates semi-ripe from ripe. Thresholds are chosen from the training set only.
BASELINE_RULES: tuple[tuple[str, str], ...] = (
    ("overripe", "spot_ratio"),
    ("unripe", "ratio_green"),
    ("semi_ripe", "hsv_h_mean"),
)
BASELINE_DEFAULT: str = "ripe"

# ML models (StandardScaler + classifier). Hyperparameters are chosen inside the training set
# with grouped 3-fold CV and pooled out-of-fold macro-F1 (cross_val.search). Grids are kept
# small: on 651 images a large grid makes the CV score optimistic (selection bias). Keys are
# prefixed with "clf__" after the Pipeline step.
# Regularization (history [51]): the old grid often selected boundary values (SVM gamma 0.001
# and C 100, LogReg C 0.01 and 10, RF min_samples_leaf 3, kNN 3 and 15 neighbours). Each was
# extended by one or two steps in the boundary direction. LogReg uses alpha = 1/C instead of C
# (C is deprecated in scikit-learn 1.10; same result): regularization grows with alpha.
CV_SCORING: tuple[str, ...] = ("accuracy", "f1_macro")
CV_REFIT: str = "f1_macro"
MODEL_PARAM_GRIDS: dict[str, dict[str, list]] = {
    "svm": {"clf__C": [0.1, 1, 10, 100, 1000], "clf__gamma": ["scale", 0.0001, 0.001, 0.01]},
    "knn": {"clf__n_neighbors": [3, 5, 9, 15, 25], "clf__weights": ["uniform", "distance"]},
    "rf": {"clf__max_depth": [None, 10], "clf__max_features": ["sqrt", 0.3],
           "clf__min_samples_leaf": [1, 3, 5, 10]},
    "logreg": {"clf__alpha": [0.01, 0.1, 1, 10, 100, 1000]},       # C = 100 … 0.001
}
RF_N_ESTIMATORS: int = 300
LOGREG_MAX_ITER: int = 5000
FEATURE_PREFIXES: dict[str, tuple[str, ...]] = {
    "rgb": ("rgb_",),
    "hsv": ("hsv_",),
    "lab": ("lab_",),
    "hsv+lab": ("hsv_", "lab_"),
    "fixed": ("spot_", "ratio_", "glcm_", "lbp_", "shape_"),
    # Subgroups of "fixed" (ablation)
    "spot": ("spot_",),
    "ratio": ("ratio_",),
    "texture": ("glcm_", "lbp_"),
    "shape": ("shape_",),
    # Colour without the brightness channel (no V or L; ablation, brightness channel experiment)
    "hsv_hs": ("hsv_h_", "hsv_s_"),
    "lab_ab": ("lab_a_", "lab_b_"),
}

# ---------------------------------------------------------------------------
# Stage 5 — Colour space comparison and illumination robustness test
# ---------------------------------------------------------------------------
# Experiment name → feature set (train.feature_columns syntax). E1–E4 are colour features only
# (the same template in every space, 57 dimensions); E5 is each space + the colour space
# independent fixed features. "fixed" and "all" are references for comparison.
COLOR_SPACE_EXPERIMENTS: dict[str, str] = {
    "E1": "rgb", "E2": "hsv", "E3": "lab", "E4": "hsv+lab",
    "E5-rgb": "rgb+fixed", "E5-hsv": "hsv+fixed", "E5-lab": "lab+fixed",
    "fixed": "fixed", "all": "all",
}
# Single channel analysis: the 19 features of each channel (mean, std, median, 16 bins) alone
SINGLE_CHANNELS: tuple[tuple[str, str], ...] = (
    ("rgb", "r"), ("rgb", "g"), ("rgb", "b"), ("hsv", "h"), ("hsv", "s"), ("hsv", "v"),
    ("lab", "l"), ("lab", "a"), ("lab", "b"),
)
# The image as read is multiplied by these factors (clipped to 0–255). While the test set is
# locked, robustness is measured in the training CV: the model is trained on the original
# images and predicts the validation fold's images with changed brightness.
BRIGHTNESS_FACTORS: tuple[float, ...] = (0.6, 0.8, 1.2, 1.4)

# ---------------------------------------------------------------------------
# Ablation — contribution of the fixed feature groups
# ---------------------------------------------------------------------------
# Two designs in each colour space: (1) cumulative, the groups are added one by one in this
# order (order from CLAUDE.md Stage 4: colour -> spots -> colour ratios -> texture -> shape);
# (2) leave one out, one group at a time is removed from colour + all groups (independent of
# the order of addition).
ABLATION_SPACES: tuple[str, ...] = ("rgb", "hsv", "lab")
ABLATION_GROUPS: tuple[str, ...] = ("spot", "ratio", "texture", "shape")
# Brightness channel experiment: does the collapse of the colour models in the illumination
# test come from the V/L channels? When light intensity is scaled, H and S do not change
# (notebook 01); V and L shift with the scale.
# Experiment name → feature set; each pair with / without the brightness channel. The names
# ("+ sabit" = "+ fixed") are identifiers written to ablation_luminance.csv and read by
# notebook 04, so they are kept unchanged; figures show English labels.
LUMINANCE_EXPERIMENTS: dict[str, str] = {
    "hsv": "hsv", "hsv-V": "hsv_hs", "lab": "lab", "lab-L": "lab_ab",
    "hsv + sabit": "hsv+fixed", "hsv-V + sabit": "hsv_hs+fixed",
    "lab + sabit": "lab+fixed", "lab-L + sabit": "lab_ab+fixed",
}
# Background-referenced exposure normalization experiment (ablation 6): the same sets, with the
# current and the normalized feature tables (USE_EXPOSURE_NORM).
EXPOSURE_EXPERIMENTS: tuple[str, ...] = (
    "rgb", "hsv", "lab", "rgb+fixed", "hsv+fixed", "lab+fixed", "all",
)

# ---------------------------------------------------------------------------
# Final test (evaluate.py) — history [53] FREEZE; fixed before the test was seen, NOT TO BE
# CHANGED
# ---------------------------------------------------------------------------
# The best model of each experiment (COLOR_SPACE_EXPERIMENTS) in the training CV. evaluate.py
# repeats the search on the training set; if the selected model does not match this list it
# stops without using the test set (something has changed).
TEST_BEST_MODELS: dict[str, str] = {
    "E1": "rf", "E2": "logreg", "E3": "knn", "E4": "logreg", "E5-rgb": "rf",
    "E5-hsv": "svm", "E5-lab": "rf", "fixed": "rf", "all": "rf",
}
# Main model: highest pooled F1 in the training CV (used by predict.py)
TEST_MAIN_MODEL: tuple[str, str] = ("all", "rf")
# McNemar (two-sided, exact binomial, whole test set; Holm correction). Experiment name = the
# best model of that experiment; "main" = TEST_MAIN_MODEL, "baseline" = rule-based model.
TEST_MCNEMAR_PAIRS: tuple[tuple[str, str], ...] = (
    ("E3", "E1"), ("E3", "E2"), ("E2", "E1"), ("main", "baseline"),
)
# Illumination on the test images (BRIGHTNESS_FACTORS, mask from the changed image): the best
# models of these experiments + baseline. With the normalized tables ([50]): the best models of
# TEST_EXPOSURE_EXPERIMENTS + baseline, searched again and trained on the normalized training
# set.
TEST_ROBUSTNESS_EXPERIMENTS: tuple[str, ...] = ("E1", "E2", "E3", "E5-lab", "all")
TEST_EXPOSURE_EXPERIMENTS: tuple[str, ...] = ("E5-lab",)

# ---------------------------------------------------------------------------
# Report figures (visualize.py --report)
# ---------------------------------------------------------------------------
# results/ is not in git, so the report's figures are copied to report/figures/ (in git).
# The figures visualize.py produces itself (pipeline_*.png, spot_maps.png) are written there
# directly.
REPORT_FIGURES_DIR: Path = ROOT_DIR / "report" / "figures"
# Error analysis figure (misclassified_examples.png): a few representative examples per error
# type from the frozen test predictions (results/test/test_predictions.csv); main model.
# (true, predicted, number of examples); examples are chosen at equal steps in file number
# order.
MISCLASSIFIED_EXAMPLE_TYPES: tuple[tuple[str, str, int], ...] = (
    ("overripe", "semi_ripe", 4), ("semi_ripe", "ripe", 2), ("ripe", "semi_ripe", 2),
)
REPORT_FIGURES: tuple[str, ...] = (
    "results/figures/channel_boxplots_rgb.png", "results/figures/channel_boxplots_hsv.png",
    "results/figures/channel_boxplots_lab.png", "results/figures/baseline_confusion_cv.png",
    "results/figures/color_space_bar.png", "results/figures/color_space_channels.png",
    "results/figures/color_space_robustness.png", "results/figures/ablation_cumulative.png",
    "results/figures/ablation_leave_one_out.png", "results/figures/ablation_robustness.png",
    "results/figures/feature_importance.png", "results/figures/ablation_luminance.png",
    "results/figures/ablation_exposure.png",
)
# Test figures (confusion_main/baseline.png, test_robustness.png, misclassified_main.png) are
# not copied: visualize.py redraws them with English text from the saved files in
# results/test/ (the test is not run again).
