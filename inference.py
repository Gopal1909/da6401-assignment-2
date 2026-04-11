import torch
import torchvision.transforms as transforms
from PIL import Image
import argparse
import matplotlib.pyplot as plt

from models.multitask import MultiTaskPerceptionModel

import wandb

def load_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0), image


def visualize_feature_maps(feat, title):
    feat = feat.detach().cpu()

    fig, axes = plt.subplots(2, 3, figsize=(10, 5))

    for i, ax in enumerate(axes.flat):
        ax.imshow(feat[i], cmap="gray")
        ax.axis("off")

    plt.suptitle(title)

    # 🔥 LOG TO WANDB
    wandb.log({title: wandb.Image(fig)})

    plt.close(fig)


def visualize_segmentation(seg):
    seg = torch.argmax(seg, dim=1)[0].cpu()

    plt.figure(figsize=(5, 5))
    plt.imshow(seg)
    plt.axis("off")

    wandb.log({"Segmentation Output": wandb.Image(plt)})

    plt.close()


def visualize(image, bbox, seg):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    # Image
    img = image.permute(1, 2, 0).cpu().numpy()

    # Bounding box
    axes[0].imshow(img)
    x, y, w, h = bbox
    axes[0].add_patch(
        plt.Rectangle((x, y), w, h, fill=False, color='red', linewidth=2)
    )
    axes[0].set_title("Detection")
    axes[0].axis("off")

    # Segmentation
    seg = torch.argmax(seg, dim=1)[0].cpu()
    axes[1].imshow(seg)
    axes[1].set_title("Segmentation")
    axes[1].axis("off")

    return fig


def main():
    wandb.init(project="da6401-assignment2", name="final_pipeline")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MultiTaskPerceptionModel().to(device)
    model.eval()

    image_paths = [
        "dog1.png",
        "dog2.png",
        "dog3.png"
    ]

    table = wandb.Table(columns=["Image", "Output"])

    for path in image_paths:
        input_tensor = load_image(path)

        # If tuple, extract first element
        if isinstance(input_tensor, tuple):
            input_tensor = input_tensor[0]

        input_tensor = input_tensor.to(device)

        with torch.no_grad():
            outputs = model(input_tensor)

        bbox = outputs["localization"][0].cpu().numpy()
        seg = outputs["segmentation"]

        fig = visualize(input_tensor[0], bbox, seg)

        table.add_data(path, wandb.Image(fig))

        plt.close(fig)

    wandb.log({"Final Pipeline Results": table})

if __name__ == "__main__":
    main()