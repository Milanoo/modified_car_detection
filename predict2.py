"""
Car / Not-Car classifier GUI  (HOG + SVM)

- Webcam live feed OR browse an image
- Real-time CAR / NOT A CAR feedback
- Step-by-step view of the HOG pipeline, updated in real time:
    1. Resize + grayscale (with the 8x8 cell grid)
    2. Gradient magnitude      (edge strength)
    3. Gradient direction      (hue = angle)
    4. HOG field               (9 orientation bins per cell)
    5. Contribution map        (which cells push the SVM toward car / not car;
                                exact for linear models, occlusion test for RBF)
    6. Cell inspector          (click any cell: its pixels + 9-bin histogram)
    7. Feature vector (8100)   and   score = sum(w*x) + b

Requirements:
    pip install opencv-python scikit-image scikit-learn joblib pillow numpy
"""

import threading
import tkinter as tk
from collections import deque
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import joblib
import numpy as np
from PIL import Image, ImageTk
from skimage import exposure
from skimage.feature import hog


MODEL_PATH = "models/car_classifier.pkl"

# Must match the settings used during training
IMG_SIZE = (128, 128)
HOG_PARAMS = dict(
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
)

# Derived geometry (16x16 cells, 15x15 blocks, 9 bins for the settings above)
CELL = HOG_PARAMS["pixels_per_cell"][0]
N_BINS = HOG_PARAMS["orientations"]
BLOCK = HOG_PARAMS["cells_per_block"][0]
N_CELLS = IMG_SIZE[0] // CELL
N_BLOCKS = N_CELLS - BLOCK + 1

# Layout sizes. TILE is chosen automatically from the screen height (see set_layout)
CAM_W, CAM_H = 420, 315          # live input panel
PAD = 4
TILE = 256                       # each pipeline tile (256 / 224 / 192)
STRIP_W = 3 * (TILE + 2 * PAD)   # feature-vector strip
STRIP_H = 110


def set_layout(tile):
    """Resize the pipeline tiles (call before creating the window)."""
    global TILE, STRIP_W
    TILE = tile
    STRIP_W = 3 * (TILE + 2 * PAD)

LOOP_DELAY_MS = 40               # webcam refresh
SMOOTHING_FRAMES = 5             # average SVM score over N frames (webcam)

BG = "#111827"
GREEN = "#1faa59"
RED = "#d63a3a"
GREY = "#6b7280"

RGB_GREEN = (31, 170, 89)
RGB_RED = (214, 58, 58)
RGB_PANEL = (17, 24, 39)
RGB_ORANGE = (255, 159, 28)
RGB_YELLOW = (255, 215, 0)
RGB_TEXT = (209, 213, 219)
RGB_DIM = (156, 163, 175)
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ----------------------------------------------------------------------
# Model helpers
# ----------------------------------------------------------------------
def get_linear_parts(model):
    """
    If the model is linear (LinearSVC, SVC(kernel='linear'), LogisticRegression...,
    optionally after ONE StandardScaler), return (w, b, mean, scale).
    Otherwise return None (the contribution map is then not available).
    """
    est, mean, scale = model, 0.0, 1.0
    if hasattr(model, "steps"):
        pre, est = model.steps[:-1], model.steps[-1][1]
        if len(pre) > 1:
            return None
        if len(pre) == 1:
            sc = pre[0][1]
            if type(sc).__name__ != "StandardScaler":
                return None
            mean = sc.mean_ if sc.with_mean else 0.0
            scale = sc.scale_ if sc.with_std else 1.0
    try:
        coef = est.coef_
        bias = float(np.ravel(est.intercept_)[0])
    except Exception:
        return None
    if hasattr(coef, "toarray"):
        coef = coef.toarray()
    coef = np.asarray(coef)
    if coef.ndim != 2 or coef.shape[0] != 1:
        return None
    return coef[0], bias, mean, scale


# ----------------------------------------------------------------------
# Core computation: every intermediate step of the HOG pipeline
# ----------------------------------------------------------------------
def compute_pipeline(bgr, linear):
    """Run HOG and keep every intermediate result for display."""
    image = cv2.resize(bgr, IMG_SIZE)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # What the model really uses (+ skimage's own HOG drawing)
    features, hog_image = hog(gray, visualize=True, **HOG_PARAMS)

    # Step 2/3: gradients with the same [-1, 0, 1] kernel skimage uses
    g = gray.astype(np.float64)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.hypot(gx, gy)
    ori = np.degrees(np.arctan2(gy, gx)) % 180.0

    # Step 4: per-cell orientation histograms (magnitude-weighted votes)
    bin_idx = np.minimum((ori // (180.0 / N_BINS)).astype(int), N_BINS - 1)
    cell_hist = np.zeros((N_CELLS, N_CELLS, N_BINS))
    for b in range(N_BINS):
        votes = np.where(bin_idx == b, mag, 0.0)
        cell_hist[:, :, b] = votes.reshape(N_CELLS, CELL, N_CELLS, CELL).sum(axis=(1, 3))

    # Step 5: split the linear SVM score  sum(w*x) + b  over the image cells
    contrib = cell_contrib = None
    bias = 0.0
    if linear is not None:
        w, bias, mean, scale = linear
        if w.shape[0] == features.shape[0]:
            contrib = w * ((features - mean) / scale)
            blocks = contrib.reshape(N_BLOCKS, N_BLOCKS, BLOCK, BLOCK, N_BINS).sum(axis=-1)
            cell_contrib = np.zeros((N_CELLS, N_CELLS))
            for i in range(BLOCK):
                for j in range(BLOCK):
                    cell_contrib[i:i + N_BLOCKS, j:j + N_BLOCKS] += blocks[:, :, i, j]

    return dict(gray=gray, mag=mag, ori=ori, hog_image=hog_image, cell_hist=cell_hist,
                features=features, contrib=contrib, cell_contrib=cell_contrib,
                bias=bias, raw_score=0.0)


def _l2hys(block, eps=1e-5):
    """Same block normalisation skimage uses for block_norm='L2-Hys'."""
    v = block / np.sqrt(np.sum(block ** 2) + eps ** 2)
    v = np.minimum(v, 0.2)
    return v / np.sqrt(np.sum(v ** 2) + eps ** 2)


class CellExplainer:
    """
    Occlusion map for models that have no weight vector (e.g. your RBF SVM).

    For every cell: blank its edge histogram, rebuild the (up to 4) HOG blocks that
    contain it, re-score the image and report
        importance = score_with_cell - score_without_cell
            > 0  the cell's edges support CAR
            < 0  the cell's edges support NOT CAR
    """

    def __init__(self, model):
        self.model = model
        self.fast = self._build_fast_scorer(model)
        self.checked = False

    @staticmethod
    def _build_fast_scorer(model):
        """Exact batch scoring of StandardScaler + SVC(rbf) with BLAS (libsvm is far too slow
        for 256 images at once). Returns None when the model is of another type."""
        try:
            from sklearn.metrics.pairwise import rbf_kernel
            steps = model.steps if hasattr(model, "steps") else [("m", model)]
            pre, est = steps[:-1], steps[-1][1]
            mean, scale = 0.0, 1.0
            if len(pre) > 1:
                return None
            if len(pre) == 1:
                sc = pre[0][1]
                if type(sc).__name__ != "StandardScaler":
                    return None
                mean = sc.mean_ if sc.with_mean else 0.0
                scale = sc.scale_ if sc.with_std else 1.0
            if type(est).__name__ != "SVC" or est.kernel != "rbf" or len(est.classes_) != 2:
                return None
            gamma = getattr(est, "_gamma", None)
            if gamma is None:
                return None
            sv = np.asarray(est.support_vectors_, dtype=np.float64)
            coef = est.dual_coef_
            coef = np.asarray(coef.toarray() if hasattr(coef, "toarray") else coef)[0]
            bias = float(np.ravel(est.intercept_)[0])

            def fast(X):
                return rbf_kernel((X - mean) / scale, sv, gamma=gamma) @ coef + bias

            return fast
        except Exception:
            return None

    def score(self, X):
        if self.fast is not None:
            return self.fast(X)
        return np.asarray(self.model.decision_function(X), dtype=np.float64)  # slow, any model

    def cell_importance(self, st):
        hist = st["cell_hist"] / float(CELL * CELL)
        feats = st["features"]
        n = N_CELLS * N_CELLS

        # safety net: the fast scorer must reproduce the model's own score
        if self.fast is not None and not self.checked:
            self.checked = True
            if abs(float(self.fast(feats[None, :])[0]) - st["raw_score"]) > 1e-3:
                print("Fast scorer disagrees with the model; using the slow path.")
                self.fast = None

        # one feature vector per cell, with that cell's edges removed
        X = np.tile(feats, (n, 1))
        blocks = X.reshape(n, N_BLOCKS, N_BLOCKS, BLOCK, BLOCK, N_BINS)
        for r in range(N_CELLS):
            for c in range(N_CELLS):
                k = r * N_CELLS + c
                for br in range(max(0, r - BLOCK + 1), min(r, N_BLOCKS - 1) + 1):
                    for bc in range(max(0, c - BLOCK + 1), min(c, N_BLOCKS - 1) + 1):
                        b = hist[br:br + BLOCK, bc:bc + BLOCK, :].copy()
                        b[r - br, c - bc, :] = 0.0
                        blocks[k, br, bc] = _l2hys(b)

        return (st["raw_score"] - self.score(X)).reshape(N_CELLS, N_CELLS)


# ----------------------------------------------------------------------
# Drawing helpers (all return RGB uint8 arrays of TILE x TILE x 3)
# ----------------------------------------------------------------------
def _to_tile(arr, interp=cv2.INTER_NEAREST):
    t = cv2.resize(arr, (TILE, TILE), interpolation=interp)
    if t.ndim == 2:
        t = cv2.cvtColor(t, cv2.COLOR_GRAY2RGB)
    return t


def _decorate(tile, sel, grid=True):
    """Faint 8x8-cell grid + yellow box around the selected cell."""
    t = tile.copy()
    if grid:
        overlay = t.copy()
        for k in range(1, N_CELLS):
            p = int(round(k * TILE / N_CELLS))
            cv2.line(overlay, (p, 0), (p, TILE - 1), (255, 255, 255), 1)
            cv2.line(overlay, (0, p), (TILE - 1, p), (255, 255, 255), 1)
        t = cv2.addWeighted(overlay, 0.22, t, 0.78, 0)
    r, c = sel
    x0 = int(round(c * TILE / N_CELLS))
    x1 = int(round((c + 1) * TILE / N_CELLS)) - 1
    y0 = int(round(r * TILE / N_CELLS))
    y1 = int(round((r + 1) * TILE / N_CELLS)) - 1
    cv2.rectangle(t, (x0, y0), (x1, y1), RGB_YELLOW, 2)
    return t


def _norm_mag(mag):
    return np.clip(mag / (np.percentile(mag, 99) + 1e-6), 0, 1)


def tile_gray(st, sel):
    return _decorate(_to_tile(st["gray"]), sel)


def tile_mag(st, sel):
    m = (_norm_mag(st["mag"]) * 255).astype(np.uint8)
    return _decorate(_to_tile(m), sel)


def tile_ori(st, sel):
    hue = (st["ori"] / 180.0 * 179).astype(np.uint8)
    val = (_norm_mag(st["mag"]) ** 0.6 * 255).astype(np.uint8)
    hsv = np.dstack([hue, np.full_like(hue, 255), val])
    t = _decorate(_to_tile(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)), sel)

    # colour legend: hue <-> angle
    s = TILE / 256.0
    bar_w = TILE - int(12 * s)
    bar_h = int(10 * s)
    bar_hue = np.linspace(0, 179, bar_w).astype(np.uint8)[None, :].repeat(bar_h, axis=0)
    bar = cv2.cvtColor(np.dstack([bar_hue, np.full_like(bar_hue, 255),
                                  np.full_like(bar_hue, 255)]), cv2.COLOR_HSV2RGB)
    y = TILE - int(14 * s)
    t[y:y + bar_h, int(6 * s):int(6 * s) + bar_w] = bar
    cv2.putText(t, "0", (int(6 * s), y - 3), FONT, max(0.35 * s, 0.34), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(t, "180 deg", (TILE - int(60 * s), y - 3), FONT, max(0.35 * s, 0.34),
                (255, 255, 255), 1, cv2.LINE_AA)
    return t


def hog_to_display(hog_image):
    """Raw skimage HOG drawing -> colourised RGB image of size TILE."""
    upper = np.percentile(hog_image, 99.5) + 1e-6
    scaled = exposure.rescale_intensity(hog_image, in_range=(0, upper))
    scaled = (scaled * 255).astype(np.uint8)
    scaled = cv2.resize(scaled, (TILE, TILE), interpolation=cv2.INTER_CUBIC)
    coloured = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(coloured, cv2.COLOR_BGR2RGB)


def tile_hog(st, sel):
    return _decorate(hog_to_display(st["hog_image"]), sel)


def tile_contrib(st, sel):
    cc = st["cell_contrib"]
    if cc is None:
        t = np.zeros((TILE, TILE, 3), np.uint8)
        t[:] = RGB_PANEL
        s = TILE / 256.0
        for i, line in enumerate(["Computing cell", "importance..."]):
            cv2.putText(t, line, (int(20 * s), int((110 + 22 * i) * s)), FONT, max(0.5 * s, 0.4),
                        RGB_TEXT, 1, cv2.LINE_AA)
        return t

    m = (cc / (np.abs(cc).max() + 1e-9)).astype(np.float32)
    m_up = cv2.resize(m, (TILE, TILE), interpolation=cv2.INTER_NEAREST)[..., None]
    base = _to_tile(st.get("map_gray", st["gray"])).astype(np.float32) * 0.45
    colour = np.where(m_up >= 0, np.array(RGB_GREEN, np.float32), np.array(RGB_RED, np.float32))
    alpha = np.abs(m_up) * 0.9
    t = (base * (1 - alpha) + colour * alpha).astype(np.uint8)
    return _decorate(t, sel)


def tile_cell(st, sel):
    """Inspector for the selected cell: its 8x8 pixels and 9-bin histogram."""
    s = TILE / 256.0

    def f(v):
        return int(round(v * s))

    def fs(v):  # font scale, never too small to read
        return max(v * s, 0.34)

    r, c = sel
    t = np.zeros((TILE, TILE, 3), np.uint8)
    t[:] = RGB_PANEL
    cv2.putText(t, f"cell (row {r}, col {c})", (f(10), f(20)), FONT, fs(0.5),
                RGB_YELLOW, 1, cv2.LINE_AA)

    patch = st["gray"][r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]
    size = f(96)
    big = cv2.resize(patch, (size, size), interpolation=cv2.INTER_NEAREST)
    t[f(30):f(30) + size, f(10):f(10) + size] = cv2.cvtColor(big, cv2.COLOR_GRAY2RGB)

    hist = st["cell_hist"][r, c]
    top = float(hist.max())
    peak = int(np.argmax(hist))
    x = f(118)
    cv2.putText(t, f"{CELL}x{CELL} pixels", (x, f(50)), FONT, fs(0.42), RGB_TEXT, 1, cv2.LINE_AA)
    if top > 1e-6:
        step = 180 // N_BINS
        cv2.putText(t, "peak direction:", (x, f(74)), FONT, fs(0.42), RGB_TEXT, 1, cv2.LINE_AA)
        cv2.putText(t, f"{peak * step}-{peak * step + step} deg", (x, f(94)), FONT, fs(0.5),
                    RGB_ORANGE, 1, cv2.LINE_AA)
        cv2.putText(t, f"edge sum: {hist.sum():.0f}", (x, f(114)), FONT, fs(0.42),
                    RGB_TEXT, 1, cv2.LINE_AA)
    else:
        cv2.putText(t, "flat area:", (x, f(74)), FONT, fs(0.42), RGB_TEXT, 1, cv2.LINE_AA)
        cv2.putText(t, "no edges", (x, f(94)), FONT, fs(0.5), RGB_ORANGE, 1, cv2.LINE_AA)

    # 9-bin histogram bars, coloured like the direction tile
    x0, x1 = f(12), TILE - f(12)
    base, hmax = TILE - f(34), f(90)
    bw = (x1 - x0) / N_BINS
    for b in range(N_BINS):
        h = int(hist[b] / top * hmax) if top > 1e-6 else 0
        hue = int((b + 0.5) / N_BINS * 179)
        col = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2RGB)[0, 0]
        col = tuple(int(v) for v in col)
        xa, xb = int(x0 + b * bw) + 1, int(x0 + (b + 1) * bw) - 1
        if h > 0:
            cv2.rectangle(t, (xa, base - h), (xb, base), col, -1)
            if b == peak:
                cv2.rectangle(t, (xa, base - h), (xb, base), (255, 255, 255), 1)
        cv2.putText(t, str(b * (180 // N_BINS)), (xa, base + f(14)), FONT, fs(0.32),
                    RGB_TEXT, 1, cv2.LINE_AA)
    cv2.line(t, (x0, base), (x1, base), (107, 114, 128), 1)
    cv2.putText(t, "edge direction (deg)", (x0, TILE - f(6)), FONT, fs(0.38),
                RGB_DIM, 1, cv2.LINE_AA)
    return t


def make_strip(st):
    """Top: the HOG feature vector.  Bottom: per-feature contribution w*x."""
    W, H = STRIP_W, STRIP_H
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = RGB_PANEL

    # --- feature vector -------------------------------------------------
    feat = st["features"].astype(np.float32).reshape(1, -1)
    cols = cv2.resize(feat, (W, 1), interpolation=cv2.INTER_AREA).ravel()
    hr = 38
    heights = (cols / (cols.max() + 1e-9) * hr).astype(int)
    y1 = 52
    ys = np.arange(hr)[:, None]
    region = img[y1 - hr:y1]
    region[ys >= (hr - heights)[None, :]] = RGB_ORANGE
    cv2.putText(img, f"HOG feature vector: {feat.shape[1]} values  (1 bar ~ {feat.shape[1] // W + 1} values)",
                (4, 11), FONT, 0.4, RGB_TEXT, 1, cv2.LINE_AA)

    # --- second row: per-feature (linear) or per-cell (occlusion) contribution
    yc, hu = 90, 18
    cv2.line(img, (0, yc), (W - 1, yc), (75, 85, 99), 1)
    values, interp = None, cv2.INTER_AREA
    if st["contrib"] is not None:
        label = "w * x per feature  (green up = pushes to CAR, red down = NOT CAR)"
        values = st["contrib"]
    elif st["cell_contrib"] is not None:
        label = "score change per cell, 256 cells row by row  (green = CAR, red = NOT CAR)"
        values, interp = st["cell_contrib"].ravel(), cv2.INTER_NEAREST
    else:
        label = "(computing cell importance...)"
    cv2.putText(img, label, (4, 66), FONT, 0.4, RGB_TEXT, 1, cv2.LINE_AA)
    if values is not None:
        c = cv2.resize(values.astype(np.float32).reshape(1, -1), (W, 1),
                       interpolation=interp).ravel()
        c = c / (np.abs(c).max() + 1e-9)
        up = (np.clip(c, 0, None) * hu).astype(int)
        dn = (np.clip(-c, 0, None) * hu).astype(int)
        up_region = img[yc - hu:yc]
        up_region[np.arange(hu)[:, None] >= (hu - up)[None, :]] = RGB_GREEN
        dn_region = img[yc:yc + hu]
        dn_region[np.arange(hu)[:, None] < dn[None, :]] = RGB_RED
    return img


def equation_text(st):
    raw = st["raw_score"]
    if st["contrib"] is not None:
        total = float(st["contrib"].sum())
        bias = st["bias"]
        if abs(total + bias - raw) < 1e-3:
            return (f"This frame:   \u03a3(w\u00b7x) = {total:+.3f}   +   b = {bias:+.3f}"
                    f"   =   score {raw:+.3f}")
        return (f"This frame:  \u03a3(w\u00b7x) + b = {total + bias:+.3f} but model score = "
                f"{raw:+.3f}  (check scaler / labels)")
    if st["cell_contrib"] is not None:
        return (f"This frame:   model score = {raw:+.3f}    "
                "(map = score drop when a cell is blanked)")
    return f"This frame:   model score = {raw:+.3f}    (computing cell importance...)"


def predict_image(image_path):
    """Command-line prediction (kept for backward compatibility)."""
    model = joblib.load(MODEL_PATH)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Cannot read image.")

    gray = cv2.cvtColor(cv2.resize(image, IMG_SIZE), cv2.COLOR_BGR2GRAY)
    features = hog(gray, **HOG_PARAMS).reshape(1, -1)
    prediction = model.predict(features)[0]
    score = model.decision_function(features)[0]

    print("\nPREDICTION RESULT")
    print("----------------------")
    print("CAR DETECTED" if prediction == 1 else "NOT A CAR")
    print("SVM decision score:", round(float(score), 4))


# ----------------------------------------------------------------------
# GUI
# ----------------------------------------------------------------------
TILE_CAPTIONS = [
    "1. Resize 128x128 + grayscale\ngrid = 8x8 cells (click a cell)",
    "2. Gradient magnitude\nedge strength at each pixel",
    "3. Gradient direction\nhue = angle, brightness = strength",
    "4. HOG field (cell histograms)\n9 orientation bins per 8x8 cell",
    "5. Contribution to SVM score\ngreen = car, red = not car",
    "6. Cell inspector\n9-bin histogram of selected cell",
]


OCCLUSION_CAPTION = "5. Cell importance (occlusion)\ngreen = supports car, red = not car"


class CarDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Car Classifier  |  HOG + SVM pipeline")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)

        self.cap = None
        self.running = False
        self.paused = False
        self.scores = deque(maxlen=SMOOTHING_FRAMES)
        self.state = None
        self.sel = (N_CELLS // 2, N_CELLS // 2)
        self.photo_cam = None

        try:
            self.model = joblib.load(MODEL_PATH)
        except Exception as exc:
            messagebox.showerror("Model error", f"Cannot load model:\n{MODEL_PATH}\n\n{exc}")
            root.destroy()
            raise SystemExit(1)

        self.linear = get_linear_parts(self.model)
        print("Model classes_:", getattr(self.model, "classes_", "n/a"),
              "| car is expected to be label 1")
        self.explainer = CellExplainer(self.model)
        print("Step 5 map:", "exact w*x split (linear model)" if self.linear is not None else
              "occlusion (non-linear model), fast scorer: %s" % (self.explainer.fast is not None))

        # background computation of the occlusion map (never touches Tk)
        self.token = 0
        self.map_lock = threading.Lock()
        self.map_pending = None
        self.map_busy = False
        self.map_result = None

        self.threshold = tk.DoubleVar(value=0.0)
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(120, self._poll_map)

    # ---------------- UI ----------------
    def _build_ui(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Conf.Horizontal.TProgressbar", troughcolor="#1f2937",
                        background=GREY, thickness=14)

        def button_style(name, bg, hover):
            style.configure(name, background=bg, foreground="white",
                            font=("Helvetica", 12, "bold"), padding=(10, 8),
                            borderwidth=0, focusthickness=0, focuscolor=bg)
            style.map(name,
                      background=[("pressed", hover), ("active", hover)],
                      foreground=[("pressed", "white"), ("active", "white")])

        button_style("Blue.TButton", "#2563eb", "#1d4ed8")
        button_style("Red.TButton", "#dc2626", "#b91c1c")
        button_style("Grey.TButton", "#4b5563", "#374151")

        tk.Label(self.root, text="Car / Not-Car Detector  |  HOG + SVM, step by step",
                 font=("Helvetica", 16, "bold"), fg="white", bg=BG
                 ).grid(row=0, column=0, columnspan=2, pady=(10, 2))

        left = tk.Frame(self.root, bg=BG)
        left.grid(row=1, column=0, sticky="n", padx=(10, 4), pady=4)
        right = tk.Frame(self.root, bg=BG)
        right.grid(row=1, column=1, sticky="n", padx=(4, 10), pady=4)

        # ---------- left column: live input + decision ----------
        tk.Label(left, text="Input (camera / image)", font=("Helvetica", 11),
                 fg="#9ca3af", bg=BG).pack()
        self.cam_label = tk.Label(left, bg="black", bd=0, padx=0, pady=0, highlightthickness=0)
        self.cam_label.pack(pady=4)
        self.photo_cam = ImageTk.PhotoImage(Image.new("RGB", (CAM_W, CAM_H), "black"))
        self.cam_label.configure(image=self.photo_cam)

        self.result_label = tk.Label(left, text="WAITING FOR INPUT",
                                     font=("Helvetica", 20, "bold"),
                                     fg="white", bg=GREY, pady=10)
        self.result_label.pack(fill="x", pady=(6, 4))

        self.score_label = tk.Label(left, text="SVM decision score: --",
                                    font=("Menlo", 12), fg="#d1d5db", bg=BG)
        self.score_label.pack()

        self.conf_bar = ttk.Progressbar(left, length=CAM_W, maximum=100,
                                        style="Conf.Horizontal.TProgressbar")
        self.conf_bar.pack(pady=(4, 8))

        thr = tk.Frame(left, bg=BG)
        thr.pack(pady=(0, 6))
        tk.Label(thr, text="Car threshold", font=("Helvetica", 11),
                 fg="#d1d5db", bg=BG).pack(side="left", padx=(0, 8))
        self.thr_value = tk.Label(thr, text="+0.00", width=6, font=("Menlo", 11),
                                  fg="white", bg=BG)
        ttk.Scale(thr, from_=-2.0, to=2.0, length=220, variable=self.threshold,
                  command=lambda v: self.thr_value.configure(text=f"{float(v):+.2f}")
                  ).pack(side="left")
        self.thr_value.pack(side="left", padx=8)

        row1 = tk.Frame(left, bg=BG)
        row1.pack(pady=3)
        self.btn_cam = ttk.Button(row1, text="Start Webcam", width=15,
                                  style="Blue.TButton", command=self.toggle_camera)
        self.btn_cam.pack(side="left", padx=5)
        self.btn_browse = ttk.Button(row1, text="Browse Image", width=15,
                                     style="Grey.TButton", command=self.browse_image)
        self.btn_browse.pack(side="left", padx=5)

        row2 = tk.Frame(left, bg=BG)
        row2.pack(pady=3)
        self.btn_freeze = ttk.Button(row2, text="Freeze Frame", width=15,
                                     style="Grey.TButton", command=self.toggle_freeze)
        self.btn_freeze.pack(side="left", padx=5)
        ttk.Button(row2, text="Quit", width=15, style="Grey.TButton",
                   command=self.on_close).pack(side="left", padx=5)

        # ---------- right area: pipeline tiles ----------
        blank = ImageTk.PhotoImage(Image.new("RGB", (TILE, TILE), "black"))
        self.tile_labels = []
        captions = list(TILE_CAPTIONS)
        if self.linear is None:
            captions[4] = OCCLUSION_CAPTION
        for i, caption in enumerate(captions):
            cell = tk.Frame(right, bg=BG)
            cell.grid(row=i // 3, column=i % 3, padx=PAD, pady=PAD)
            lbl = tk.Label(cell, image=blank, bg="black", bd=0, padx=0, pady=0,
                           highlightthickness=0)
            lbl.photo = blank
            lbl.pack()
            if i < 5:  # click / drag on tiles 1-5 selects a cell
                lbl.bind("<Button-1>", self.on_tile_click)
                lbl.bind("<B1-Motion>", self.on_tile_click)
                lbl.configure(cursor="crosshair")
            tk.Label(cell, text=caption, font=("Helvetica", 10), fg="#9ca3af", bg=BG,
                     justify="left", anchor="w", height=2).pack(anchor="w")
            self.tile_labels.append(lbl)

        tk.Label(right, text=("7. HOG feature vector  \u2192  linear SVM:   score = \u03a3(w\u00b7x) + b"
                              if self.linear is not None else
                              "7. HOG feature vector  \u2192  SVM (non-linear kernel)  \u2192  score"),
                 font=("Helvetica", 10), fg="#9ca3af", bg=BG, anchor="w"
                 ).grid(row=2, column=0, columnspan=3, sticky="w", padx=PAD, pady=(6, 0))
        self.strip_label = tk.Label(right, bg="black", bd=0, padx=0, pady=0,
                                    highlightthickness=0)
        self.strip_label.grid(row=3, column=0, columnspan=3, sticky="w", padx=PAD, pady=2)
        self.strip_photo = ImageTk.PhotoImage(Image.new("RGB", (STRIP_W, STRIP_H), "black"))
        self.strip_label.configure(image=self.strip_photo)
        self.eq_label = tk.Label(right, text="Start the webcam or browse an image",
                                 font=("Menlo", 12, "bold"), fg="white", bg=BG,
                                 anchor="w", justify="left")
        self.eq_label.grid(row=4, column=0, columnspan=3, sticky="w", padx=PAD, pady=(2, 6))

    # ---------------- Camera ----------------
    def toggle_camera(self):
        if self.running:
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.cap = None
            messagebox.showerror("Camera error", "Cannot open webcam.")
            return
        self.scores.clear()
        self.paused = False
        self.btn_freeze.configure(text="Freeze Frame")
        self.running = True
        self.btn_cam.configure(text="Stop Webcam", style="Red.TButton")
        self._camera_loop()

    def stop_camera(self):
        self.running = False
        self.paused = False
        self.btn_freeze.configure(text="Freeze Frame")
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.btn_cam.configure(text="Start Webcam", style="Blue.TButton")

    def toggle_freeze(self):
        if not self.running:
            return  # a browsed image is already a still frame
        self.paused = not self.paused
        self.btn_freeze.configure(text="Resume" if self.paused else "Freeze Frame")

    def _camera_loop(self):
        if not self.running or self.cap is None:
            return
        ok, frame = self.cap.read()      # keep reading even when frozen (no stale buffer)
        if ok and not self.paused:
            frame = cv2.flip(frame, 1)   # mirror view
            self.process(frame, smooth=True)
        self.root.after(LOOP_DELAY_MS, self._camera_loop)

    # ---------------- Browse ----------------
    def browse_image(self):
        path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
                       ("All files", "*.*")],
        )
        if not path:
            return
        image = cv2.imread(str(Path(path)))
        if image is None:
            messagebox.showerror("Image error", "Cannot read image.")
            return
        self.stop_camera()
        self.scores.clear()
        self.map_result = None          # a still image only accepts its own map
        self.process(image, smooth=False)

    # ---------------- Processing ----------------
    def process(self, bgr, smooth):
        st = compute_pipeline(bgr, self.linear)
        raw = float(self.model.decision_function(st["features"].reshape(1, -1))[0])
        st["raw_score"] = raw

        self.token += 1
        st["token"], st["live"], st["map_token"] = self.token, smooth, None
        if st["cell_contrib"] is None:      # non-linear model -> occlusion map
            self.request_map(st)
            self._apply_map(st)

        score = raw
        if smooth:
            self.scores.append(raw)
            score = float(np.mean(self.scores))
        is_car = score > self.threshold.get()   # threshold 0 == model.predict() for a linear SVM

        self._show_input(bgr, is_car)
        self._update_result(is_car, score)
        self.state = st
        self.render_pipeline()

    # ---------------- Occlusion map (background thread) ----------------
    def request_map(self, st):
        """Ask for the occlusion map of this frame; only the newest request is kept."""
        with self.map_lock:
            self.map_pending = st
            if self.map_busy:
                return
            self.map_busy = True
        threading.Thread(target=self._map_worker, daemon=True).start()

    def _map_worker(self):
        while True:
            with self.map_lock:
                st, self.map_pending = self.map_pending, None
                if st is None:
                    self.map_busy = False
                    return
            try:
                cc = self.explainer.cell_importance(st)
            except Exception as exc:
                print("Cell importance failed:", exc)
                cc = None
            self.map_result = dict(cc=cc, gray=st["gray"], token=st["token"])

    def _apply_map(self, st):
        """Attach the newest finished map to a state. Live frames take the latest map
        (it lags the frame slightly); a still image only takes its own."""
        res = self.map_result
        if res is None or res["cc"] is None or st.get("map_token") == res["token"]:
            return False
        if not (st["live"] or res["token"] == st["token"]):
            return False
        st["cell_contrib"], st["map_gray"], st["map_token"] = res["cc"], res["gray"], res["token"]
        return True

    def _poll_map(self):
        if self.state is not None and self._apply_map(self.state):
            self.render_pipeline()
        self.root.after(120, self._poll_map)

    def on_tile_click(self, event):
        c = int(np.clip(event.x * N_CELLS // TILE, 0, N_CELLS - 1))
        r = int(np.clip(event.y * N_CELLS // TILE, 0, N_CELLS - 1))
        if (r, c) != self.sel:
            self.sel = (r, c)
            self.render_pipeline()

    # ---------------- Rendering ----------------
    def render_pipeline(self):
        st = self.state
        if st is None:
            return
        sel = self.sel
        tiles = [tile_gray(st, sel), tile_mag(st, sel), tile_ori(st, sel),
                 tile_hog(st, sel), tile_contrib(st, sel), tile_cell(st, sel)]
        for lbl, arr in zip(self.tile_labels, tiles):
            photo = ImageTk.PhotoImage(Image.fromarray(arr))
            lbl.configure(image=photo)
            lbl.photo = photo
        self.strip_photo = ImageTk.PhotoImage(Image.fromarray(make_strip(st)))
        self.strip_label.configure(image=self.strip_photo)
        self.eq_label.configure(text=equation_text(st))

    def _show_input(self, bgr, is_car):
        h, w = bgr.shape[:2]
        scale = min(CAM_W / w, CAM_H / h)
        resized = cv2.resize(bgr, (int(w * scale), int(h * scale)))

        color = (89, 170, 31) if is_car else (58, 58, 214)  # BGR
        cv2.rectangle(resized, (0, 0), (resized.shape[1] - 1, resized.shape[0] - 1), color, 6)
        label = "CAR" if is_car else "NOT A CAR"
        cv2.putText(resized, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3, cv2.LINE_AA)

        canvas = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
        y0 = (CAM_H - resized.shape[0]) // 2
        x0 = (CAM_W - resized.shape[1]) // 2
        canvas[y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        self.photo_cam = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.cam_label.configure(image=self.photo_cam)

    def _update_result(self, is_car, score):
        if is_car:
            self.result_label.configure(text="CAR DETECTED", bg=GREEN)
        else:
            self.result_label.configure(text="NOT A CAR", bg=RED)

        self.score_label.configure(text=f"SVM decision score: {score:+.4f}")

        value = (np.clip(score, -3, 3) + 3) / 6 * 100
        self.conf_bar["value"] = value
        ttk.Style().configure("Conf.Horizontal.TProgressbar",
                              background=GREEN if is_car else RED)

    # ---------------- Shutdown ----------------
    def on_close(self):
        self.stop_camera()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    screen_h = root.winfo_screenheight()
    set_layout(256 if screen_h >= 1000 else 224 if screen_h >= 850 else 192)
    CarDetectorApp(root)
    root.mainloop()