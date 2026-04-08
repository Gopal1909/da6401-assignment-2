import torch
import torchvision.transforms as transforms
from PIL import Image
import argparse

from models.multitask import MultiTaskPerceptionModel


def load_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0)


def main():
    # ------------------------
    # Argument parser
    # ------------------------
    parser = argparse.ArgumentParser(description="Multi-task Inference")
    parser.add_argument(
        "--image",
        type=str,
        default="sample.jpg",
        help="Path to input image"
    )
    args = parser.parse_args()

    # ------------------------
    # Device
    # ------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ------------------------
    # Load model
    # ------------------------
    model = MultiTaskPerceptionModel().to(device)
    model.eval()

    # ------------------------
    # Load image
    # ------------------------
    input_tensor = load_image(args.image).to(device)

    # ------------------------
    # Inference
    # ------------------------
    with torch.no_grad():
        outputs = model(input_tensor)

    # ------------------------
    # Outputs
    # ------------------------
    cls = outputs["classification"]
    loc = outputs["localization"]
    seg = outputs["segmentation"]

    print("\n=== OUTPUTS ===")
    print("Classification logits shape:", cls.shape)
    print("Bounding box (pixel space):", loc)
    print("Segmentation shape:", seg.shape)


if __name__ == "__main__":
    main()