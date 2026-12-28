import threading
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
from PIL import Image, ImageTk
from detection.analyzer import NationalityAnalyzer


class NationalityApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Nationality Detection Model")
        self.root.geometry("900x620")

        self.analyzer = NationalityAnalyzer()
        self._build_ui()

    def _build_ui(self):
        tk.Label(
            self.root,
            text="Nationality, Emotion, Age & Dress Colour Detector",
            font=("Helvetica", 16, "bold"),
        ).pack(pady=10)

        self.upload_btn = tk.Button(
            self.root,
            text="Upload Image",
            width=18,
            font=("Helvetica", 12),
            command=self.upload_image,
        )
        self.upload_btn.pack(pady=6)

        self.status_label = tk.Label(
            self.root,
            text="Ready. Upload a photo to analyze.",
            fg="gray",
            font=("Helvetica", 11),
        )
        self.status_label.pack(pady=4)

        main_frame = tk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=16, pady=10)

        self.image_label = tk.Label(main_frame, bg="#1e1e1e", width=520, height=420)
        self.image_label.pack(side=tk.LEFT, padx=10)

        right_frame = tk.Frame(main_frame, width=300)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10)

        tk.Label(
            right_frame, text="Predictions", font=("Helvetica", 14, "bold")
        ).pack(anchor="w", pady=(0, 10))

        self.result_text = tk.Label(
            right_frame,
            text="Upload an image to see results.",
            justify=tk.LEFT,
            anchor="nw",
            font=("Helvetica", 13),
        )
        self.result_text.pack(fill=tk.BOTH, expand=True)

    def _show_image(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        img.thumbnail((520, 420))
        photo = ImageTk.PhotoImage(image=img)
        self.image_label.configure(image=photo)
        self.image_label.image = photo

    def upload_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")]
        )
        if not file_path:
            return

        frame = cv2.imread(file_path)
        if frame is None:
            messagebox.showerror("Error", "Could not read the selected image.")
            return

        self._show_image(frame)
        self.upload_btn.config(state=tk.DISABLED)
        self.status_label.config(
            text="Analyzing... (First run downloads models, please wait)", fg="blue"
        )

        threading.Thread(target=self._run_analysis, args=(frame,), daemon=True).start()

    def _run_analysis(self, frame):
        try:
            annotated, results = self.analyzer.analyze(frame)
            self.root.after(0, self._display_results, annotated, results)
        except Exception as exc:
            self.root.after(0, self._display_error, str(exc))

    def _display_results(self, annotated, results):
        self._show_image(annotated)
        lines = [f"{k}:  {v}" for k, v in results.items()]
        self.result_text.config(text="\n\n".join(lines))
        self.status_label.config(text="Analysis complete.", fg="green")
        self.upload_btn.config(state=tk.NORMAL)

    def _display_error(self, msg):
        messagebox.showerror("Analysis Error", msg)
        self.status_label.config(text="Error occurred.", fg="red")
        self.upload_btn.config(state=tk.NORMAL)
