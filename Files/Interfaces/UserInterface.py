import os
import torch
import tkinter as tk
from skimage import color
import numpy as np
from tkinter import filedialog, ttk
from PIL import Image, ImageTk
from torchvision import transforms
from Files.Model import ColorPredictor


class ColorApp:
    def __init__(self, root, model_dir=".", img_size=(420, 420), max_colors=5):
        self.root = root
        self.root.title("🎨 Color Predictor")

        self.img_size = img_size
        self.model_dir = model_dir
        self.max_colors = max_colors
        self.selected_colors = 1
        self.selected_version = 0
        self.image_path = None
        self.model = None

        self.transform = transforms.Compose([
            transforms.Resize(self.img_size),
            transforms.ToTensor()
        ])

        self.build_gui()

    def build_gui(self):
        style = ttk.Style()
        style.configure("TButton", font=("Segoe UI", 10), padding=6)
        style.configure("TLabel", font=("Segoe UI", 10))
        style.configure("TCombobox", padding=4)

        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Lewy panel - przyciski i selecty
        left_frame = ttk.Frame(main_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 20))

        self.btn_choose = ttk.Button(left_frame, text="📁 Choose Image", command=self.choose_image)
        self.btn_choose.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(left_frame, text="Liczba kolorów:").pack(anchor="w")
        self.combo_colors = ttk.Combobox(left_frame, values=[str(i) for i in range(1, self.max_colors + 1)],
                                         width=5, state="readonly")
        self.combo_colors.current(0)
        self.combo_colors.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(left_frame, text="Wersja modelu:").pack(anchor="w")
        self.combo_model_version = ttk.Combobox(left_frame, values=[str(i) for i in range(5)],
                                                width=5, state="readonly")
        self.combo_model_version.current(0)
        self.combo_model_version.pack(fill=tk.X, pady=(0, 10))

        self.btn_predict = ttk.Button(left_frame, text="🎯 Predict Colors", command=self.run_prediction)
        self.btn_predict.pack(fill=tk.X, pady=(0, 20))

        # Prawy panel – obraz + kolory obok
        right_frame = ttk.Frame(main_frame)
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.display_frame = ttk.Frame(right_frame)
        self.display_frame.pack(fill=tk.BOTH, expand=True)

        self.image_canvas = tk.Canvas(self.display_frame, width=1280, height=720, bg="#f0f0f0", highlightthickness=1)
        self.image_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.color_frame = ttk.Frame(self.display_frame)
        self.color_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 0))

    def choose_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg;*.jpeg;*.png")])
        if file_path:
            self.image_path = file_path
            image = Image.open(file_path).convert("RGB")
            resized = self.resize_to_fit(image, max_width=1280, max_height=720)
            self.tk_image = ImageTk.PhotoImage(resized)

            self.image_canvas.config(width=resized.width, height=resized.height)
            self.image_canvas.delete("all")
            self.image_canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_image)

            for widget in self.color_frame.winfo_children():
                widget.destroy()

    def run_prediction(self):
        if not self.image_path:
            return

        try:
            self.selected_colors = int(self.combo_colors.get())
            self.selected_version = int(self.combo_model_version.get())
        except ValueError:
            self.selected_colors = 1
            self.selected_version = 0

        model_path = os.path.join(
            self.model_dir,
            f"best_model_colors_{self.selected_colors}_weights_{self.selected_version}.pth"
        )

        if not os.path.exists(model_path):
            print("Model not found:", model_path)
            return

        self.model = ColorPredictor(num_colors=self.selected_colors)
        self.model.load_state_dict(torch.load(model_path, map_location="cpu"))
        self.model.eval()

        image = Image.open(self.image_path).convert("RGB")
        input_tensor = self.transform(image).unsqueeze(0)
        with torch.no_grad():
            output = self.model(input_tensor)[0]

        for widget in self.color_frame.winfo_children():
            widget.destroy()

        for i, lab in enumerate(output):
            L = lab[0].item() * 100.0
            a = lab[1].item() * 255.0 - 128.0
            b = lab[2].item() * 255.0 - 128.0

            lab_color = np.array([[[L, a, b]]], dtype=np.float32)
            rgb = color.lab2rgb(lab_color)[0][0]
            rgb = np.clip(rgb, 0, 1)
            r, g, b_rgb = [int(c * 255) for c in rgb]
            hex_color = '#%02x%02x%02x' % (r, g, b_rgb)

            color_container = ttk.Frame(self.color_frame)
            color_container.pack(fill=tk.X, pady=4)

            block = tk.Canvas(color_container, width=100, height=50, bg=hex_color, bd=0, highlightthickness=1)
            block.create_rectangle(2, 2, 98, 48, fill=hex_color, outline="#999", width=1)
            block.pack()

            lab_text = f"Lab({L:.1f}, {a:.1f}, {b:.1f})"
            label = ttk.Label(color_container, text=lab_text, background="white", anchor="center")
            label.pack(pady=(2, 0))

    def resize_to_fit(self, image, max_width, max_height):
        img_w, img_h = image.size
        ratio_w = max_width / img_w
        ratio_h = max_height / img_h
        ratio = min(ratio_w, ratio_h, 1)
        new_size = (int(img_w * ratio), int(img_h * ratio))
        return image.resize(new_size, Image.Resampling.LANCZOS)
