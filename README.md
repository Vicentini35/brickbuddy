# BrickVision: Counting LEGO Bricks in a Photo

Capstone project for **INFO-6147 Deep Learning with PyTorch** (Fanshawe College).

Upload a photo of LEGO bricks on white paper → the app finds each brick, classifies it, counts the inventory and asks Claude what you can build with only those bricks.

## How it works

1. **Classifier:** ResNet18 with transfer learning (fine-tuning all layers) trained on 50 LEGO brick types.
2. **Domain adaptation:** the training renders (gray bricks on black) are converted to look like real photos — white background, rescaled brick, grayscale input so the model learns shape, not color.
3. **Detection:** OpenCV thresholding + contours cut the photo into one image per brick.
4. **Counting:** each crop is classified; predictions below 50% confidence are marked `unknown`.
5. **AI build ideas:** the inventory is sent to Claude, which suggests 3 builds using only those bricks.
6. **UI:** Gradio app (photo in → annotated bricks, count and build ideas out).

## Dataset

[Images of LEGO Bricks (Kaggle)](https://www.kaggle.com/datasets/joosthazelzet/lego-brick-images): 50 classes, 800 images each (400x400). Downloaded automatically with `kagglehub`. Split 70% train / 15% validation / 15% test.

## How to run

```bash
pip install -r requirements.txt
```

Set your Anthropic API key (used only in section 13):

```bash
# Linux / macOS
export ANTHROPIC_API_KEY="your-key"
# Windows PowerShell
$env:ANTHROPIC_API_KEY="your-key"
```

Open `BrickVision.ipynb` and run all cells.

### Trained model

The trained model is saved in `BrickVision_checkpoint.pth` (weights + training history). It is not in the repo (`*.pth` is in `.gitignore`) and is delivered together with the notebook.

- `TRAIN = False` (default, section 8): if `BrickVision_checkpoint.pth` is next to the notebook, it is loaded and training is skipped, so every run gives the same results.
- `TRAIN = True`, or no checkpoint file: the notebook trains from zero (8 to 12 min on a GPU) and saves a new checkpoint. Seeds are fixed and cuDNN runs in deterministic mode, so a new training run repeats its results on the same machine, but the numbers can differ on another GPU or library version.

To test with your own photo, replace `my_bricks.jpg` with a photo of separated bricks on white paper.

## Limitations

- Trained on computer renders, not real photos.
- Bricks must not touch each other.
- Strong shadows and white bricks break the simple threshold.
- Only 50 brick types.
