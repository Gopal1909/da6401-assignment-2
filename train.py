import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import wandb

from data.pets_dataset import OxfordIIITPetDataset
from models.classification import VGG11Classifier
from models.localization import VGG11Localizer
from models.segmentation import VGG11UNet
from losses.iou_loss import IoULoss

def get_dataloaders(batch_size):
    dataset = OxfordIIITPetDataset(root="oxford-iiit-pet")

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader


# CLASSIFICATION TRAINING

def train_classification(device, epochs, dropout_p):
    wandb.init(
        project="da6401-assignment2",
        name=f"classification_dp_{dropout_p}",
        tags=["classification"],
        config={"dropout_p": dropout_p, "epochs": epochs}
        )

    train_loader, val_loader = get_dataloaders(batch_size=32)

    model = VGG11Classifier(dropout_p=dropout_p).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    wandb.watch(model)

    best_acc = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0

        for images, labels, _, _ in train_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        val_loss, correct, total = 0, 0, 0

        with torch.no_grad():
            for images, labels, _, _ in val_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()

                preds = torch.argmax(outputs, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_loss /= len(val_loader)
        val_acc = correct / total

        print(f"[CLS] Epoch {epoch+1} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | Acc: {val_acc:.4f}")

        wandb.log({"train_loss": train_loss, "val_loss": val_loss, "val_accuracy": val_acc})

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "classifier.pth")



# LOCALIZATION TRAINING

def train_localization(device, epochs):
    wandb.init(
        project="da6401-assignment2",
        name="localization",
        tags=["localization"],
        config={"epochs": epochs}
        )

    train_loader, val_loader = get_dataloaders(batch_size=32)

    model = VGG11Localizer().to(device)
    criterion = IoULoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    wandb.watch(model)

    best_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        train_loss = 0

        for images, _, bboxes, _ in train_loader:
            images, bboxes = images.to(device), bboxes.to(device)

            outputs = model(images)
            loss = criterion(outputs, bboxes)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0

        with torch.no_grad():
            for images, _, bboxes, _ in val_loader:
                images, bboxes = images.to(device), bboxes.to(device)

                outputs = model(images)
                loss = criterion(outputs, bboxes)
                val_loss += loss.item()

        val_loss /= len(val_loader)

        print(f"[LOC] Epoch {epoch+1} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

        wandb.log({"train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({"state_dict": model.state_dict()}, "localizer.pth")



# SEGMENTATION TRAINING

def train_segmentation(device, epochs, strategy):
    wandb.init(
        project="da6401-assignment2",
        name=f"segmentation_{strategy}",
        tags=["segmentation"],
        config={"strategy": strategy, "epochs": epochs}
        )

    train_loader, val_loader = get_dataloaders(batch_size=16)

    model = VGG11UNet().to(device)

    # FREEZING STRATEGIES
    if strategy == "strict":
        for param in model.encoder.parameters():
            param.requires_grad = False

    elif strategy == "partial":
        for name, param in model.encoder.named_parameters():
            if "block1" in name or "block2" in name:
                param.requires_grad = False

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    wandb.watch(model)

    best_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        train_loss = 0

        for images, _, _, masks in train_loader:
            images, masks = images.to(device), masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0

        with torch.no_grad():
            for images, _, _, masks in val_loader:
                images, masks = images.to(device), masks.to(device)

                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()

        val_loss /= len(val_loader)

        print(f"[SEG] Epoch {epoch+1} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

        wandb.log({"train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({"state_dict": model.state_dict()}, "unet.pth")



# MAIN ENTRY

def main():
    parser = argparse.ArgumentParser()


    parser.add_argument("--task", required=True, choices=["classification", "localization", "segmentation"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--strategy", type=str, default="full")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    if args.task == "classification":
        train_classification(device, args.epochs, args.dropout)

    elif args.task == "localization":
        train_localization(device, args.epochs)

    elif args.task == "segmentation":
        train_segmentation(device, args.epochs, args.strategy)


if __name__ == "__main__":
    main()
