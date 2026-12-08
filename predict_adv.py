"""
Car / Not-Car classifier GUI
- Webcam live feed OR browse an image
- Real-time CAR / NOT A CAR feedback
- Real-time HOG feature visualization

Requirements:
    pip install opencv-python scikit-image joblib pillow numpy
"""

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

PANEL_W, PANEL_H = 420, 420     # size of each display panel
LOOP_DELAY_MS = 30              # webcam refresh (~30 fps max)
SMOOTHING_FRAMES = 5            # average SVM score over N frames (webcam)

GREEN = "#1faa59"
RED = "#d63a3a"
GREY = "#6b7280"


# ----------------------------------------------------------------------
# Core prediction logic
# ----------------------------------------------------------------------
def extract_features(bgr_image):
    """Resize -> grayscale -> HOG. Returns (feature_vector, hog_image)."""
    image = cv2.resize(bgr_image, IMG_SIZE)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    features, hog_image = hog(gray, visualize=True, **HOG_PARAMS)
    return features, hog_image


def hog_to_display(hog_image):
    """Turn the raw HOG image into a colourised RGB image for display."""
    upper = np.percentile(hog_image, 99.5) + 1e-6
    scaled = exposure.rescale_intensity(hog_image, in_range=(0, upper))
    scaled = (scaled * 255).astype(np.uint8)
    scaled = cv2.resize(scaled, (PANEL_W, PANEL_H), interpolation=cv2.INTER_CUBIC)
    coloured = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(coloured, cv2.COLOR_BGR2RGB)


def predict_image(image_path):
    """Command-line prediction (kept for backward compatibility)."""
    model = joblib.load(MODEL_PATH)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Cannot read image.")

    features, _ = extract_features(image)
    features = features.reshape(1, -1)
    prediction = model.predict(features)[0]
    score = model.decision_function(features)[0]

    print("\nPREDICTION RESULT")
    print("----------------------")
    print("CAR DETECTED" if prediction == 1 else "NOT A CAR")
    print("SVM decision score:", round(float(score), 4))


# ----------------------------------------------------------------------
# GUI
# ----------------------------------------------------------------------
class CarDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Car Classifier  |  HOG + SVM")
        self.root.configure(bg="#111827")
        self.root.resizable(False, False)

        self.cap = None
        self.running = False
        self.scores = deque(maxlen=SMOOTHING_FRAMES)
        self.photo_input = None
        self.photo_hog = None

        # Load model once
        try:
            self.model = joblib.load(MODEL_PATH)
        except Exception as exc:
            messagebox.showerror("Model error", f"Cannot load model:\n{MODEL_PATH}\n\n{exc}")
            root.destroy()
            raise SystemExit(1)

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ---------------- UI ----------------
    def _build_ui(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Conf.Horizontal.TProgressbar", troughcolor="#1f2937",
                        background=GREY, thickness=14)

        def button_style(name, bg, hover):
            style.configure(name, background=bg, foreground="white",
                            font=("Helvetica", 12, "bold"), padding=(12, 8),
                            borderwidth=0, focusthickness=0, focuscolor=bg)
            style.map(name,
                      background=[("pressed", hover), ("active", hover)],
                      foreground=[("pressed", "white"), ("active", "white")])

        button_style("Blue.TButton", "#2563eb", "#1d4ed8")
        button_style("Red.TButton", "#dc2626", "#b91c1c")
        button_style("Grey.TButton", "#4b5563", "#374151")

        title = tk.Label(self.root, text="Car / Not-Car Detector",
                         font=("Segoe UI", 16, "bold"), fg="white", bg="#111827")
        title.grid(row=0, column=0, columnspan=2, pady=(12, 4))

        # Panel captions
        for col, text in enumerate(["Input (camera / image)", "Real-time HOG field"]):
            tk.Label(self.root, text=text, font=("Segoe UI", 10),
                     fg="#9ca3af", bg="#111827").grid(row=1, column=col)

        # Display panels
        self.input_label = tk.Label(self.root, bg="black", width=PANEL_W, height=PANEL_H)
        self.hog_label = tk.Label(self.root, bg="black", width=PANEL_W, height=PANEL_H)
        self.input_label.grid(row=2, column=0, padx=10, pady=4)
        self.hog_label.grid(row=2, column=1, padx=10, pady=4)
        self._blank_panels()

        # Result banner
        self.result_label = tk.Label(self.root, text="WAITING FOR INPUT",
                                     font=("Segoe UI", 22, "bold"),
                                     fg="white", bg=GREY, pady=10)
        self.result_label.grid(row=3, column=0, columnspan=2, sticky="ew", padx=10, pady=(8, 4))

        # Score + confidence bar
        self.score_label = tk.Label(self.root, text="SVM decision score: --",
                                    font=("Consolas", 11), fg="#d1d5db", bg="#111827")
        self.score_label.grid(row=4, column=0, columnspan=2)

        self.conf_bar = ttk.Progressbar(self.root, length=860, maximum=100,
                                        style="Conf.Horizontal.TProgressbar")
        self.conf_bar.grid(row=5, column=0, columnspan=2, padx=10, pady=(4, 8))

        # Buttons
        btns = tk.Frame(self.root, bg="#111827")
        btns.grid(row=6, column=0, columnspan=2, pady=(0, 12))

        self.btn_cam = ttk.Button(btns, text="Start Webcam", width=16,
                                  style="Blue.TButton", command=self.toggle_camera)
        self.btn_cam.pack(side="left", padx=6)

        self.btn_browse = ttk.Button(btns, text="Browse Image", width=16,
                                     style="Grey.TButton", command=self.browse_image)
        self.btn_browse.pack(side="left", padx=6)

        ttk.Button(btns, text="Quit", width=10, style="Grey.TButton",
                   command=self.on_close).pack(side="left", padx=6)

    def _blank_panels(self):
        blank = ImageTk.PhotoImage(Image.new("RGB", (PANEL_W, PANEL_H), "black"))
        self.photo_input = blank
        self.photo_hog = blank
        self.input_label.configure(image=blank)
        self.hog_label.configure(image=blank)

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
        self.running = True
        self.btn_cam.configure(text="Stop Webcam", style="Red.TButton")
        self._camera_loop()

    def stop_camera(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.btn_cam.configure(text="Start Webcam", style="Blue.TButton")

    def _camera_loop(self):
        if not self.running or self.cap is None:
            return
        ok, frame = self.cap.read()
        if ok:
            frame = cv2.flip(frame, 1)  # mirror view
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
        self.process(image, smooth=False)

    # ---------------- Processing ----------------
    def process(self, bgr, smooth):
        features, hog_image = extract_features(bgr)
        features = features.reshape(1, -1)

        score = float(self.model.decision_function(features)[0])
        if smooth:
            self.scores.append(score)
            score = float(np.mean(self.scores))
        is_car = score > 0  # same as model.predict() == 1 for a linear SVM

        self._show_input(bgr, is_car)
        self._show_hog(hog_image)
        self._update_result(is_car, score)

    def _show_input(self, bgr, is_car):
        h, w = bgr.shape[:2]
        scale = min(PANEL_W / w, PANEL_H / h)
        resized = cv2.resize(bgr, (int(w * scale), int(h * scale)))

        # coloured border for instant visual feedback
        color = (89, 170, 31) if is_car else (58, 58, 214)  # BGR
        cv2.rectangle(resized, (0, 0), (resized.shape[1] - 1, resized.shape[0] - 1), color, 6)
        label = "CAR" if is_car else "NOT A CAR"
        cv2.putText(resized, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3, cv2.LINE_AA)

        # centre on a black canvas
        canvas = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
        y0 = (PANEL_H - resized.shape[0]) // 2
        x0 = (PANEL_W - resized.shape[1]) // 2
        canvas[y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        self.photo_input = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.input_label.configure(image=self.photo_input)

    def _show_hog(self, hog_image):
        rgb = hog_to_display(hog_image)
        self.photo_hog = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.hog_label.configure(image=self.photo_hog)

    def _update_result(self, is_car, score):
        if is_car:
            self.result_label.configure(text="CAR DETECTED", bg=GREEN)
        else:
            self.result_label.configure(text="NOT A CAR", bg=RED)

        self.score_label.configure(text=f"SVM decision score: {score:+.4f}")

        # map score in [-3, 3] to [0, 100] for the confidence bar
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
    CarDetectorApp(root)
    root.mainloop()