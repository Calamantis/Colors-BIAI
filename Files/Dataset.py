import os
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageOps
import numpy as np
from sklearn.cluster import KMeans
from skimage import color

class ColorDataset(Dataset):
    def __init__(self, photos_dir, results_dir, transform=None, num_colors=3):
        self.photos_dir = photos_dir
        self.results_dir = results_dir
        self.transform = transform
        self.num_colors = num_colors

        self.samples = self._load_samples()
        self.grouped = self._group_by_image()
        self.image_names = list(self.grouped.keys())

        self.color_cache = self._compute_clusters()

    def _load_samples(self):
        samples = []
        for fname in os.listdir(self.results_dir):
            if fname.endswith('.txt') and "Time" not in fname:
                path = os.path.join(self.results_dir, fname)
                with open(path, encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split()
                        image_name = parts[0]
                        raw_colors = " ".join(parts[1:]).replace(',', ' ')
                        colors = [c.strip() for c in raw_colors.split() if c.strip()]
                        samples.append({'image': image_name, 'colors': colors})
        return samples

    def _group_by_image(self):
        from collections import defaultdict
        grouped = defaultdict(list)
        for sample in self.samples:
            grouped[sample['image']].append(sample['colors'])
        return dict(grouped)

    def _compute_clusters(self):
        cache = {}
        for img_name, annotations in self.grouped.items():
            points = []
            for ann in annotations:
                for hx in ann:
                    rgb = self.hex_to_rgb_tensor(hx)
                    lab = self.rgb_to_lab_tensor(rgb)
                    points.append(lab.numpy())

            if len(points) < self.num_colors:
                continue

            arr = np.stack(points)
            k = min(len(arr), self.num_colors + 1)
            try:
                kmeans = KMeans(n_clusters=k, n_init=10)
                kmeans.fit(arr)
                counts = np.bincount(kmeans.labels_)
                idx_sort = np.argsort(-counts)
                centers = kmeans.cluster_centers_[idx_sort][:self.num_colors]
            except Exception:
                centers = arr[:self.num_colors]

            if centers.shape[0] == self.num_colors:
                cache[img_name] = torch.tensor(centers, dtype=torch.float32)

        return cache

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        img_name = self.image_names[idx]
        img_path = os.path.join(self.photos_dir, img_name)
        img = Image.open(img_path).convert("RGB")
        img = ImageOps.exif_transpose(img)
        if self.transform:
            img = self.transform(img)

        target = self.color_cache.get(img_name)
        if target is None:
            # Zwróć zero jeśli nie ma klastrów
            target = torch.zeros(self.num_colors, 3)

        return img, target

    @staticmethod
    def hex_to_rgb_tensor(hex_color):
        hex_color = hex_color.lstrip('#')
        r = int(hex_color[0:2], 16) / 255.0
        g = int(hex_color[2:4], 16) / 255.0
        b = int(hex_color[4:6], 16) / 255.0
        return torch.tensor([r, g, b])

    @staticmethod
    def rgb_to_lab_tensor(rgb_tensor):
        rgb = rgb_tensor.numpy().reshape(1, 1, 3)
        lab = color.rgb2lab(rgb)
        l, a, b = lab.flatten()
        # Normalizacja na 0..1
        return torch.tensor([l / 100, (a + 128) / 255, (b + 128) / 255], dtype=torch.float32)
