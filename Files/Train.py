import torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms

from Files.Model import ColorPredictor
from Files.Dataset import ColorDataset

augmentations = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(degrees=25),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomHorizontalFlip(p=0.4),
    transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
    transforms.RandomAffine(degrees=15, scale=(0.9, 1.1)),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
    transforms.ToTensor()
])

class WeightedMSELoss(nn.Module):
    def __init__(self, channel_weights):
        super().__init__()
        self.register_buffer('w', torch.tensor(channel_weights).view(1, 3))

    def forward(self, pred, target):
        diff2 = (pred - target) ** 2
        weighted = diff2 * self.w
        return weighted.mean()

def train_model_with_weights(photos_dir, results_dir, num_colors, weight_sets, epochs=50, batch_size=8, lr=0.0001, patience=10):
    device = torch.device("cpu")

    for idx, weights in enumerate(weight_sets):
        print(f"\n=== Trening z wagami kanałów LAB: {weights} (konf. {idx+1}/{len(weight_sets)}) ===")

        full_dataset = ColorDataset(
            photos_dir, results_dir,
            transform=augmentations,
            num_colors=num_colors,
        )

        train_n = int(0.8 * len(full_dataset))
        val_n = len(full_dataset) - train_n
        train_ds, val_ds = random_split(full_dataset, [train_n, val_n])
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size)

        model = ColorPredictor(num_colors=num_colors).to(device)
        criterion = WeightedMSELoss(weights).to(device)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
        best_val_loss = float('inf')
        patience_counter = 0

        for ep in range(1, epochs + 1):
            model.train()
            total_train_loss = 0.0
            for imgs, targets in train_loader:
                imgs, targets = imgs.to(device), targets.to(device)
                optimizer.zero_grad()
                outputs = model(imgs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                total_train_loss += loss.item()

            model.eval()
            total_val_loss = 0.0
            with torch.no_grad():
                for imgs, targets in val_loader:
                    imgs, targets = imgs.to(device), targets.to(device)
                    outputs = model(imgs)
                    total_val_loss += criterion(outputs, targets).item()

            avg_train_loss = total_train_loss / len(train_loader)
            avg_val_loss = total_val_loss / len(val_loader)
            print(f"Ep {ep}/{epochs} | train={avg_train_loss:.4f} | val={avg_val_loss:.4f}")

            scheduler.step(avg_val_loss)

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                torch.save(model.state_dict(), f"best_model_colors_{num_colors}_weights_{idx}.pth")
                print("Zapisano najlepszy model.")
            else:
                patience_counter += 1
                # print(f"⏳ patience: {patience_counter}/{patience}")
                if patience_counter >= patience:
                    print("Early stopping.")
                    break

        print(f"Najlepsza strata walidacji dla wag {weights}: {best_val_loss:.4f}")

    print("✅ Wszystkie eksperymenty zakończone.")
