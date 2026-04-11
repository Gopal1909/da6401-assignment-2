# DA6401 Assignment 2 – Multi-Task Visual Perception

## 👨‍💻 Overview

This project implements a complete **multi-task visual perception system** on the Oxford-IIIT Pet Dataset.

The model performs three computer vision tasks:

* 🐶 **Classification** – Predicts the breed of the pet (37 classes)
* 📍 **Localization** – Predicts bounding box *(x_center, y_center, width, height)*
* 🎯 **Segmentation** – Pixel-wise classification *(foreground, background, boundary)*

---

## 🧠 Model Architecture

A **shared VGG11 encoder** is used as the backbone with task-specific heads.

```
Input Image (224×224)
        ↓
Shared Encoder (VGG11)
        ↓
 ┌───────────────┬───────────────┬────────────────────┐
 │ Classification│ Localization  │ Segmentation       │
 │ Head          │ Head          │ (U-Net Decoder)    │
 └───────────────┴───────────────┴────────────────────┘
```

---

## ⚙️ Key Components

* ✅ Custom **VGG11 Encoder**
* ✅ **Batch Normalization** for stable training
* ✅ Custom **Dropout Layer** for regularization
* ✅ **IoU Loss** for localization
* ✅ **U-Net style decoder** with skip connections
* ✅ **Multi-task learning framework**

---

## 📊 Training Details

| Task           | Loss Function    |
| -------------- | ---------------- |
| Classification | CrossEntropyLoss |
| Localization   | IoU Loss         |
| Segmentation   | CrossEntropyLoss |

* Optimizer: Adam
* Learning Rate: 1e-4
* Epochs: 5
* Input Size: 224 × 224

---

## 📈 Results

| Task           | Performance                                      |
| -------------- | ------------------------------------------------ |
| Classification | Significantly above random baseline (~2.7%)      |
| Localization   | IoU ≈ 0.30 – 0.65                                |
| Segmentation   | Dice ≈ 0.70 – 0.82, Pixel Accuracy ≈ 0.80 – 0.90 |

---

## 🧠 Observations

* Classification learns meaningful features beyond random guessing (1/37 ≈ 2.7%)
* Localization produces reasonable bounding boxes but struggles in complex scenes
* Segmentation benefits from skip connections and captures object shapes well
* Pixel Accuracy is high due to background dominance, while Dice reflects true overlap quality

---

## 📌 Key Insights

* Batch Normalization improves convergence stability and training speed
* Moderate Dropout (p = 0.2) gives best generalization
* Full fine-tuning outperforms frozen encoders in segmentation
* Dice Score is more reliable than Pixel Accuracy for imbalanced data
* Multi-task learning introduces slight task interference but improves efficiency

---

## 🔗 WandB Report

All experiments, plots, and tables are logged here:

👉 https://wandb.ai/ce23b124-indian-institute-of-technology-madras/da6401-assignment2/reports/Assignment-2-DA6401-CE23B124--VmlldzoxNjQ3MDczMA?accessToken=e60wkivprq5ydsijvg49m9ftthr629loikos1fza8vuipt41nfng45tegjtik3e0

---

## 📂 GitHub Repository

👉 https://github.com/Gopal1909/da6401-assignment-2

---

## 📦 Checkpoints

The following checkpoints are used:

* `classifier.pth`
* `localizer.pth`
* `unet.pth`

❗ These are **not included in the repo**
They are automatically downloaded using `gdown` inside `multitask.py`.

---

## ▶️ How to Run

### Install dependencies

```
pip install -r requirements.txt
```

### Train Models

#### Classification

```
python train.py --task classification --dropout 0.2
```

#### Localization

```
python train.py --task localization
```

#### Segmentation

```
python train.py --task segmentation --strategy full
```

### Run Final Pipeline

```
python inference.py
```

---

## 🧩 Multi-Task Learning

The model uses a shared encoder:

* Improves efficiency by reusing features
* Reduces redundancy
* Enables joint learning across tasks

Each task has its own head to maintain specialization.

---

## 🚧 Challenges Faced

* Implementing stable IoU loss
* Handling tensor shape mismatches in U-Net
* Designing correct skip connections
* Managing checkpoint formats
* Integrating multi-task outputs

---

## 🏁 Conclusion

This project demonstrates an end-to-end deep learning pipeline for multi-task visual perception.

The model successfully learns shared representations and performs classification, localization, and segmentation effectively.

### Future Improvements

* Use pretrained backbones
* Train for more epochs
* Apply advanced data augmentation

---





# DA6401 Assignment-2 Skeleton Guide

This repository is an instructional skeleton for building the complete visual perception pipeline on Oxford-IIIT Pet.


### ADDITIONAL INSTRUCTIONS FOR ASSIGNMENT2:
- Ensure VGG11 is implemented according to the official paper(https://arxiv.org/abs/1409.1556). The only difference being injecting BatchNorm and CustomDropout layers is your design choice.
- Train all the networks on normalized images as input (as the test set given by autograder will be normalized images).
- The output of Localization model = [x_center, y_center, width, height] all these numbers are with respect to image coordinates, in pixel space (not normalized)
- Train the object localization network with the following loss function: MSE + custom_IOU_loss.
- Make sure the custom_IOU loss is in range: [0,1]
- In the custom IOU loss, you have to implement all the two reduction types: ["mean", "sum"] and the default reduction type should be "mean". You may include any other reduction type as well, which will help your network learn better.
- multitask.py shd load the saved checkpoints (classifier.pth, localizer.pth, unet.pth), initialize the shared backbone and heads with these trained weights and do prediction.
- Keep paths as relative paths for loading in multitask.py
- Assume input image size is fixed according to vgg11 paper(can be hardcoded need not pass as args)
- Stick to the arguments of the functions and classes given in the github repo, if you include any additional arguments make sure they always have some default value.
- Do not import any other python packages apart from the ones mentioned in assignment pdf, if you do so the autograder will instantly crash and your submission will not be evaluated.
- The following classes will be used by autograder: 
    ```
        from models.vgg11 import VGG11
        from models.layers import CustomDropout
        from losses.iou_loss import IoULoss
        from multitask import MultiTaskPerceptionModel
    ```
- The submission link for this assignment will be available by Saturday(04/04/2026) on gradescope





### GENERAL INSTRUCTIONS:
- From this assignment onwards, if we find any wandb report which is private/inaccessible while grading, there wont be any second chance, that submission will be marked 0 for wandb marks.
- The entireity of plots presented in the wandb report should be interactive and logged in the wandb project. Any screenshot or images of plots will straightly be marked 0 for that question.
- Gradescope offers an option to activate whichever submission you want to, and that submission will be used for evaluation. Under any circumstances, no requests to be raised to TAs to activate any of your prior submissions. It is the student's responsibility to do so(if required) before submission deadline.
- Assignment2 discussion forum has been opened on moodle for any doubt clarification/discussion.   



# Assignment 2 – Submission Guidelines

Follow the steps below carefully:

---

## Step 1 – Google Drive Setup

Create a new folder in your Google Drive and upload all 3 model checkpoints to it:

- `classifier.pth`
- `localizer.pth`
- `unet.pth`

---

## Step 2 – Get Drive IDs

For each `.pth` file:

1. Click the three dots (**More actions**) next to the file
2. Click **Share → Share**
3. Set access to **Anyone with the link**
4. Copy the link and extract the ID

**Example:**
Link → https://drive.google.com/file/d/1t2EgeJ3TaYFSBQoC9o0ojd8Nn52XzV0i/view?usp=sharing
ID   → 1t2EgeJ3TaYFSBQoC9o0ojd8Nn52XzV0i

---

## Step 3 – Update Your Code

Paste these 4 lines at the **start** of the `init()` function inside `MultiTaskPerceptionModel`:
```python
import gdown
gdown.download(id="<classifier.pth drive id>", output=classifier_path, quiet=False)
gdown.download(id="<localizer.pth drive id>", output=localizer_path, quiet=False)
gdown.download(id="<unet.pth drive id>", output=unet_path, quiet=False)
```

Replace each `<...drive id>` with the actual IDs from Step 2.

---

## Step 4 – Clean Up Locally

Delete all 3 `.pth` files from your local `/checkpoints` folder.

---

## Step 5 – Push to GitHub

Push the current project to GitHub. Make sure **no `.pth` files** are included.

---

## Step 6 – Verify Project Structure

Your final project should look like this:

```
.
├── checkpoints
│   └── checkpoints.md
├── data
│   └── pets_dataset.py
├── inference.py
├── losses
│   ├── __init__.py
│   └── iou_loss.py
├── models
│   ├── classification.py
│   ├── __init__.py
│   ├── layers.py
│   ├── localization.py
│   ├── multitask.py
│   ├── segmentation.py
│   └── vgg11.py
├── README.md
├── requirements.txt
└── train.py
```
---

## Step 7 – README

Make sure your README includes:

- Public **WandB report** link
- **GitHub repo** link

---

## Step 8 – Submit

Zip the project and submit on **Gradescope**.

> ⚠️ **Do NOT delete** the above created Drive folder till Assignment 2 marks are released.


# Contact

For questions or issues, please contact the teaching staff or post on the course forum.

---

Good luck with your implementation!
