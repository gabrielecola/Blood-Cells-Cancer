# Blood Cell Cancer Classification with CNNs

Classifies peripheral blood smear images into four classes, one benign and three stages of Acute Lymphoblastic Leukemia (ALL), with two convolutional architectures written in PyTorch: AlexNet and VGG-16.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
[![Hugging Face Space](https://img.shields.io/badge/Try%20the%20app-Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/spaces/statgabriele/bloodcancer)

---

## Why it matters

A definitive ALL diagnosis needs invasive, expensive and slow tests. Screening blood smear images is a much cheaper first step to separate cancer from non-cancer cases, and a model that does it reliably can help prioritise who needs further testing.

---

## Results

Test set of 486 images.

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| **VGG-16** | **0.98** | **0.98** | **0.98** |
| AlexNet | 0.92 | 0.89 | 0.92 |

VGG-16 separates all four classes almost perfectly. AlexNet's weak spot is the earliest malignant stage (`early Pre-B`, recall 0.60), which it confuses with benign cells; VGG-16 raises that recall to 0.94.

<p float="left">
  <img src="https://user-images.githubusercontent.com/103529789/210671268-710cc54b-27bc-4ce1-a0db-2615484b1e47.png" width="380"/>
  <img src="https://user-images.githubusercontent.com/103529789/210671318-f4c36f5e-28d1-48f5-8418-42524e1189c5.png" width="380"/>
</p>

---

## Data

[Blood Cell Cancer (ALL) 4-class dataset](https://www.kaggle.com/datasets/mohammadamireshraghi/blood-cell-cancer-all-4class) on Kaggle.

| | |
|---|---|
| Images | 3,242 |
| Classes | Benign, Malignant early Pre-B, Malignant Pre-B, Malignant Pro-B |

<p float="left">
  <img src="https://user-images.githubusercontent.com/103529789/210671064-c1f3278f-1fc5-4d55-9f35-c4d2df4a1fc5.png" width="350"/>
  <img src="https://user-images.githubusercontent.com/103529789/210671106-75de3e10-b60d-4b9d-b1e8-0f54ddd5d38d.png" height="315" width="450"/>
</p>

---

## Approach

1. Load image paths and labels, check class balance and look at sample images.
2. Resize images to the input size AlexNet and VGG-16 expect and normalise them.
3. Implement both networks from scratch in PyTorch and train them on the same split.
4. Compare training and validation accuracy and loss, then evaluate on the test set with a classification report and confusion matrix.

---

## Try it

The trained model runs in a web app on [Hugging Face Spaces](https://huggingface.co/spaces/statgabriele/bloodcancer):

1. Download a few images from the [Kaggle dataset](https://www.kaggle.com/datasets/mohammadamireshraghi/blood-cell-cancer-all-4class).
2. Upload them to the app.
3. Click **Predict**.

---

## Run the notebook

The analysis is in `Blood_Cancer_Project__GabrieleCola.ipynb`, written for Google Colab with the dataset on Google Drive.

```bash
pip install torch torchvision scikit-learn pandas matplotlib seaborn
```

Update the dataset path in the first cells to where you saved the Kaggle images.
