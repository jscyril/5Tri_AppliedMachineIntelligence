# Lab 08 — Transfer Learning on a Pre-trained CNN (MobileNetV2)

A detailed walkthrough of `lab08.ipynb`: what every section does, what each line of code means, why it was done that way, what the results mean, and the questions you are likely to get in the viva.

---

## Contents

1. [The assignment in one paragraph](#1-the-assignment-in-one-paragraph)
2. [Files and how to run](#2-files-and-how-to-run)
3. [Background concepts](#3-background-concepts)
4. [Core walkthrough (§1 – §7)](#4-core-walkthrough-1--7)
5. [Complexity elements (C1 – C3)](#5-complexity-elements-c1--c3)
6. [Learning components (L1 – L2)](#6-learning-components-l1--l2)
7. [Results summary](#7-results-summary)
8. [Design decisions and alternatives](#8-design-decisions-and-alternatives)
9. [Limitations](#9-limitations)
10. [Glossary](#10-glossary)
11. [Likely viva questions](#11-likely-viva-questions)
12. [References](#12-references)

---

## 1. The assignment in one paragraph

Instead of training a CNN from scratch (which needs a lot of data), we take **MobileNetV2**, a CNN already trained on the 1.2 million images of **ImageNet**, keep its convolutional layers (the "feature extractor"), throw away its 1000-class output layer, and attach a new small output layer for **our** 2 classes (ants and bees). Only that new layer is trained. This is **transfer learning**: knowledge learned on one task (ImageNet) is reused on another (ants vs bees) that has only ~400 images.

| Task from the sheet | Where in notebook |
|---|---|
| Download / load dataset, count images & classes | §1 |
| Sample images per class, class distribution plot | §1 |
| Resize to 96×96, MobileNetV2 pre-processing | §2 |
| 70:15:15 stratified split | §2 |
| Load MobileNetV2 (ImageNet), remove head, freeze, show architecture | §3 |
| GAP + new classification layer, activation/loss, parameter counts | §4 |
| Adam, 5 epochs, training time, train/val accuracy | §5 |
| Test accuracy, precision, recall, F1, confusion matrix, curves | §6 |
| Predict 5 unseen test images with confidence | §7 |
| **Complexity 1** – pre-trained vs random weights | C1 |
| **Complexity 2** – selective layer unfreezing | C2 |
| **Complexity 3** – different classification heads | C3 |
| **Learning component 1** – data augmentation | L1 |
| **Learning component 2** – accuracy vs training-set size (transfer vs scratch) | L2 |

**Dataset chosen:** option 3, [Hymenoptera (ants vs bees)](https://download.pytorch.org/tutorial/hymenoptera_data.zip) — the same one used in the [PyTorch transfer learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) that the notebook is based on.

---

## 2. Files and how to run

```
lab08/
├── lab08.ipynb            # the notebook (already executed, outputs saved)
├── lab08_explanation.md   # this file
└── data/
    ├── hymenoptera_data.zip   # downloaded by the notebook
    ├── hymenoptera_data/      # extracted original (train/ and val/ folders)
    └── all/                   # merged copy: all/ants, all/bees
```

**Environment:** the repo's `.venv` (Python 3.13, `torch 2.14`, `torchvision 0.29`, `scikit-learn`, `pandas`, `matplotlib`). Nothing new had to be installed.

**Run:** open in Jupyter with the *Python (.venv)* kernel and *Run All*, or headless:

```bash
cd lab08
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace lab08.ipynb
```

The first run downloads the dataset (~45 MB) and the MobileNetV2 weights (13.6 MB, into `~/.cache/torch/hub/checkpoints/`). The whole notebook takes **about 6.5 minutes on CPU** (it ran on CPU; a GPU would be much faster). Every model is built after `set_seed(42)`, so results are reproducible on the same machine.

---

## 3. Background concepts

### 3.1 Transfer learning

A CNN trained on a big dataset learns a hierarchy of features:
- **early layers** → edges, colours, simple textures (useful for *any* image),
- **middle layers** → shapes, patterns, parts (legs, eyes, wings),
- **last layers** → very task-specific combinations (the 1000 ImageNet classes).

Transfer learning reuses the general layers and replaces only the task-specific part. Two common styles (both used here):

| Style | What is trained | When to use |
|---|---|---|
| **Feature extraction** (Model A, §3–§7) | only the new head; the whole base is frozen | very small dataset, similar images |
| **Fine-tuning** (C2) | the new head + some of the last base layers, with a small learning rate | a bit more data, or images that differ more from ImageNet |

Read: [CS231n — Transfer Learning](https://cs231n.github.io/transfer-learning/), [PyTorch tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).

### 3.2 ImageNet

[ImageNet](https://www.image-net.org/) (ILSVRC-2012) has ~1.28 M training images in 1000 classes. It contains many insects, including *ant* and *bee* classes, so its features fit our task very well — one reason the frozen model already does well.

### 3.3 MobileNetV2

[MobileNetV2 (Sandler et al., 2018)](https://arxiv.org/abs/1801.04381) is a small, fast CNN designed for phones (≈3.5 M parameters, vs 138 M for VGG-16). Its building blocks:

- **Depthwise separable convolution** — a normal 3×3 conv is split into (1) a *depthwise* 3×3 conv that filters each channel separately (`groups = channels`) and (2) a *pointwise* 1×1 conv that mixes channels. This needs ~8–9× fewer computations. You can see it in the printout: `Conv2d(32, 32, kernel_size=3, groups=32)` followed by `Conv2d(32, 16, kernel_size=1)`.
- **Inverted residual block** (`InvertedResidual` in the printout) — 1×1 conv *expands* the channels (×6), the depthwise 3×3 conv filters, a 1×1 conv *projects* back down. A skip connection adds the input to the output when shapes match. "Inverted" because a normal ResNet block goes wide → narrow → wide, this goes narrow → wide → narrow.
- **Linear bottleneck** — the last 1×1 projection has **no** ReLU, because ReLU on a narrow layer destroys information.
- **ReLU6** — `min(max(0, x), 6)`; a ReLU capped at 6, robust for low-precision mobile hardware.
- **BatchNorm** after every conv (see 3.5).

In torchvision, `mobilenet_v2()` has two parts:
- `model.features` — 19 blocks (0–18): one stem conv, 17 inverted residual blocks, one final 1×1 conv to **1280** channels.
- `model.classifier` — `Dropout(0.2)` + `Linear(1280 → 1000)`: the ImageNet head that we remove.

The whole network shrinks the image by **32×**. With a 96×96 input the final feature map is **1280 × 3 × 3** (see the architecture table in §3).

Docs: [torchvision MobileNetV2](https://docs.pytorch.org/vision/stable/models/mobilenetv2.html).

### 3.4 Global Average Pooling (GAP)

Takes each of the 1280 feature maps (3×3) and replaces it with its average → a vector of 1280 numbers. Compared with flattening (1280·3·3 = 11,520 values) it has **no parameters**, many fewer inputs to the next layer (less overfitting), and works for any input size. Paper: [Network in Network (Lin et al., 2013)](https://arxiv.org/abs/1312.4400). In PyTorch: [`nn.AdaptiveAvgPool2d(1)`](https://docs.pytorch.org/docs/stable/generated/torch.nn.AdaptiveAvgPool2d.html).

### 3.5 Batch Normalization and why it stays frozen

[BatchNorm](https://arxiv.org/abs/1502.03167) normalises each channel using a mean and variance, then scales/shifts with learned γ, β. During training it uses the *current batch's* statistics and updates **running averages**; in `eval()` mode it uses the stored running averages.

When fine-tuning on a tiny dataset, letting BN update its running statistics from batches of 32 ants/bees photos would overwrite the good ImageNet statistics with noisy ones and hurt accuracy. So the notebook (as the sheet asks):
1. sets `requires_grad=False` on BN's γ, β (no gradient updates), and
2. keeps BN modules in `eval()` mode even while training (running stats not updated).

This is also what the [Keras fine-tuning guide](https://keras.io/guides/transfer_learning/#an-important-note-about-batchnormalization-layer) recommends.

### 3.6 Softmax and cross-entropy

- The last layer outputs **logits** (raw scores) `z = [z_ants, z_bees]`.
- **Softmax** turns them into probabilities: `p_i = exp(z_i) / Σ_j exp(z_j)`.
- **Cross-entropy loss**: `L = −log(p_true_class)`. If the model gives the true class probability 0.9 the loss is 0.105; if 0.1, the loss is 2.30.

[`nn.CrossEntropyLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) in PyTorch = `LogSoftmax` + `NLLLoss` in one step (numerically more stable). So **the model must output raw logits**; we do *not* put a softmax layer in the model, and only call `torch.softmax` when we want to display probabilities (§6, §7).

*Why softmax and not sigmoid?* With 2 classes both are fine: sigmoid + `BCEWithLogitsLoss` with 1 output is mathematically equivalent to softmax with 2 outputs. Softmax + 2 outputs was chosen because it works unchanged for any number of classes ("according to the number of classes in the dataset").

A loss of **0.693 = ln 2** means the model gives 50/50 for every image — it has learned nothing. You will see this number in Model B.

### 3.7 Adam optimizer

[Adam (Kingma & Ba, 2014)](https://arxiv.org/abs/1412.6980) = SGD with momentum + a per-parameter adaptive learning rate (based on running averages of the gradient and the squared gradient). It works well with little tuning; `lr=1e-3` is its standard default. Docs: [`torch.optim.Adam`](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html).

### 3.8 Evaluation metrics

For one class (say *bees*), with TP/FP/FN = true positives / false positives / false negatives:

| Metric | Formula | Meaning |
|---|---|---|
| Accuracy | correct / total | fraction of all images right |
| Precision | TP / (TP + FP) | "of the images I called bees, how many were bees?" |
| Recall | TP / (TP + FN) | "of the real bees, how many did I find?" |
| F1 | 2·P·R / (P + R) | harmonic mean of precision and recall |

`average="macro"` = compute the metric for each class, then take the plain average (both classes count equally). Docs: [scikit-learn classification metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics).

**Confusion matrix:** rows = actual class, columns = predicted class. The diagonal is correct predictions; off-diagonal cells are mistakes.

### 3.9 Overfitting

The model fits the training images (high train accuracy) but does worse on new images (lower val/test accuracy). Signs: big **train − val gap**, validation loss going **up** while training loss goes down. Small datasets + many trainable parameters → more overfitting.

---

## 4. Core walkthrough (§1 – §7)

### Setup cell

```python
import copy, os, random, shutil, time, urllib.request, zipfile
...
from sklearn.metrics import (accuracy_score, precision_score, ...)

SEED = 42
def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
set_seed()
device = "cuda" if torch.cuda.is_available() else "cpu"
```

- `copy` → `deepcopy` the best model weights; `time` → training time; `urllib`/`zipfile`/`shutil` → download, unzip, copy files.
- `set_seed` fixes the random generators of Python, NumPy and PyTorch so weight initialisation, shuffling and augmentation are the same every run. It is called again inside `build_model`, so **every experiment starts from the same random state** — a fair comparison.
- `device` uses the GPU if there is one, otherwise CPU (this run: CPU).

### §1 Load and explore the dataset

**Download & merge cell**

```python
if not os.path.isdir(ALL):
    urllib.request.urlretrieve(URL, zpath)          # download the zip
    zipfile.ZipFile(zpath).extractall(DATA)         # unzip
    for split in ["train", "val"]:
        for cls in os.listdir(...):
            ...
                shutil.copy(src, os.path.join(ALL, cls, f"{split}_{f}"))
```

- Only runs if `data/all` doesn't exist yet (so re-running the notebook doesn't download again).
- The zip comes already split into `train/` (244 images) and `val/` (153). The sheet wants **our own 70:15:15** split, so all images are copied into one folder per class: `data/all/ants`, `data/all/bees`.
- The `train_`/`val_` prefix on the filename avoids clashes if two files had the same name.

**ImageFolder cell**

```python
raw = datasets.ImageFolder(ALL)
classes = raw.classes          # ['ants', 'bees']
counts = Counter(raw.targets)  # {0: 193, 1: 204}
```

[`ImageFolder`](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.ImageFolder.html) treats each sub-folder as a class, sorted alphabetically → `ants = 0`, `bees = 1`. `raw.targets` is the list of labels; `Counter` counts them.

**Output:** 397 images, 2 classes: **ants 193, bees 204** — nearly balanced (48.6 % / 51.4 %).

**Sample images cell** — for each class, takes the first 5 image indices with that label, `raw[i][0]` is the PIL image (no transform yet), shows it in a 2×5 grid.

**Class distribution cell** — bar chart of the two counts; `plt.bar_label` writes the number on each bar.

*Why care about balance?* If one class were 90 % of the data, a model could get 90 % accuracy by always predicting it. Here the classes are balanced, so accuracy is a fair metric, and we still report macro precision/recall/F1.

### §2 Pre-processing and stratified split

**Transform cell**

```python
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
eval_tf = transforms.Compose([
    transforms.Resize((IMG, IMG)),     # 96×96
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
```

- `Resize((96, 96))` — squashes every image to exactly 96×96 (the sheet's requirement). Giving a tuple means both sides are set (aspect ratio not kept); a single int would only fix the shorter side.
- `ToTensor()` — PIL image (H×W×3, values 0–255) → tensor (3×H×W, values 0–1).
- `Normalize(MEAN, STD)` — for each channel: `(x − mean) / std`. These are the **ImageNet** mean/std per RGB channel. The pre-trained weights were learned on images normalised this way, so our images must look the same to the network. **This is the "MobileNetV2 pre-processing".** (Note: Keras's MobileNetV2 instead scales pixels to [−1, 1]; torchvision's weights use ImageNet mean/std — always use the pre-processing that matches the weights.)

Docs: [torchvision transforms](https://docs.pytorch.org/vision/stable/transforms.html).

*Why 96×96 if ImageNet used 224×224?* The sheet asks for it; it is ~5× cheaper. CNNs work on any size because conv layers slide over the image and GAP averages whatever spatial size is left (3×3 here instead of 7×7). The cost: small details are lost, so accuracy may be a bit lower than at 224.

**Split cell**

```python
train_idx, temp_idx = train_test_split(idx, test_size=0.30, stratify=labels, random_state=SEED)
val_idx, test_idx  = train_test_split(temp_idx, test_size=0.50, stratify=labels[temp_idx], random_state=SEED)
```

- We split **indices** (0…396), not the images themselves.
- Step 1: 70 % train, 30 % temp. Step 2: temp split 50/50 → 15 % val, 15 % test.
- `stratify=labels` → each split keeps the same ants:bees ratio as the full dataset ([stratified sampling](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html)). Without it, a small split could by chance get e.g. 70 % ants.
- The `pd.DataFrame` builds the table of counts per split.

**Output:**

| | bees | ants | total |
|---|---|---|---|
| train | 142 | 135 | 277 |
| val | 31 | 29 | 60 |
| test | 31 | 29 | 60 |

**Roles of the three sets:** train → update weights; validation → choose the best epoch / compare settings; test → touched only for the final score (unseen data).

**DataLoader cell**

```python
ds_eval = datasets.ImageFolder(ALL, transform=eval_tf)
def make_loader(indices, ds=ds_eval, shuffle=False):
    return DataLoader(Subset(ds, indices), batch_size=BATCH, shuffle=shuffle, num_workers=2)
```

- `ImageFolder(..., transform=eval_tf)` — same files, but now every image is returned already transformed.
- [`Subset`](https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.Subset) picks only the given indices → a train/val/test view of the same dataset.
- [`DataLoader`](https://docs.pytorch.org/docs/stable/data.html) groups images into batches of 32, `shuffle=True` only for training (new order every epoch so the model doesn't learn the order), `num_workers=2` loads images in 2 background processes.
- The `ds` argument lets L1 pass an augmented dataset instead.
- Output batch shape `(32, 3, 96, 96)` = 32 images, 3 colour channels, 96×96.

### §3 Load MobileNetV2, remove head, freeze

```python
weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
full = models.mobilenet_v2(weights=weights)
print(full.classifier)          # Dropout(0.2) + Linear(1280 → 1000)
base = full.features            # keep conv layers only = remove the head
base.requires_grad_(False)      # freeze
```

- `IMAGENET1K_V1` = official weights trained on ImageNet-1k (71.9 % top-1 accuracy).
- Taking `full.features` and ignoring `full.classifier` **removes the classification head**.
- `requires_grad_(False)` sets `requires_grad=False` on every parameter: autograd computes no gradients for them, so the optimizer can't change them → **frozen**. Printed check: trainable params in base = **0**.

**Architecture cell** — passes a dummy `1×3×96×96` tensor through the 19 blocks one by one and records each block's output shape and parameter count. It shows how the spatial size halves (48 → 24 → 12 → 6 → 3) while the channels grow (32 → … → 1280). Then `print(base[:2])` shows the first two blocks in full so you can see the Conv2d → BatchNorm2d → ReLU6 pattern and the depthwise conv (`groups=32`).

### §4 GAP + new classification layer

```python
def build_model(pretrained=True, unfreeze_last=0, hidden=(), freeze_bn=True):
    set_seed()
    w = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    base = models.mobilenet_v2(weights=w).features
    base.requires_grad_(False)                      # freeze all
    if unfreeze_last:
        base[-unfreeze_last:].requires_grad_(True)  # unfreeze last N blocks
    if freeze_bn:
        for m in base.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.requires_grad_(False)             # BN params never trained
    layers, in_f = [nn.AdaptiveAvgPool2d(1), nn.Flatten()], 1280
    for h in hidden:
        layers += [nn.Linear(in_f, h), nn.ReLU()]
        in_f = h
    layers.append(nn.Linear(in_f, num_classes))
    model = nn.Sequential()
    model.add_module("base", base)
    model.add_module("head", nn.Sequential(*layers))
    model.freeze_bn = freeze_bn
    return model.to(device)
```

One function builds **every** model in the notebook; the arguments select the experiment:

| Argument | Meaning | Used in |
|---|---|---|
| `pretrained` | ImageNet weights (True) or random (False) | C1, L2 |
| `unfreeze_last` | how many of the last blocks to make trainable | C2, L2 |
| `hidden` | sizes of extra dense layers in the head | C3 |
| `freeze_bn` | keep BatchNorm frozen (default) | L2 scratch model uses False |

Line by line:
- `set_seed()` — same random init for every model → fair comparisons.
- `weights=None` → random (Kaiming) initialisation instead of ImageNet.
- `base[-unfreeze_last:]` — slicing a `Sequential` gives the last N blocks; `requires_grad_(True)` makes them trainable again.
- `base.modules()` walks **all** sub-layers recursively (blocks contain BN layers deep inside); BN layers are re-frozen.
- The head: `AdaptiveAvgPool2d(1)` = **GAP** (1280×3×3 → 1280×1×1), `Flatten()` → 1280-vector, optional `Linear + ReLU` hidden layers, final `Linear(in_f, num_classes)` → 2 logits. `num_classes` comes from the dataset, so the code adapts to any number of classes.
- The model is a `Sequential` with two named children, `base` and `head`, so later code can write `model.head.parameters()`.
- `model.freeze_bn` is a plain attribute that the training loop reads.

```python
def param_counts(model):
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, train, total - train
```

`p.numel()` = number of values in a tensor. Trainable = those with `requires_grad=True`.

**Output for Model A:**

| | Count |
|---|---|
| Total | 2,226,434 |
| Trainable | **2,562** (= 1280 × 2 weights + 2 biases) |
| Non-trainable | 2,223,872 |

Only **0.1 %** of the model is trained. That is why it trains in seconds and can't easily overfit.

### §5 Compile with Adam and train for 5 epochs

PyTorch has no `compile()` like Keras — "compiling" = choosing the loss (`criterion`) and optimizer (`torch.optim.Adam`).

**`run_epoch`** — one pass over a loader, either training or evaluating:

```python
train = optimizer is not None
model.train(train)                 # train mode (or eval mode for validation)
if model.freeze_bn:
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()               # BN uses stored ImageNet stats, doesn't update them
with torch.set_grad_enabled(train):    # no gradient tracking during validation (faster)
    for x, y in loader:
        out = model(x)                 # forward pass → logits (batch × 2)
        loss = criterion(out, y)       # cross-entropy
        if train:
            optimizer.zero_grad()      # clear old gradients
            loss.backward()            # backprop: compute gradients
            optimizer.step()           # update trainable weights
        loss_sum += loss.item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
```

- `model.train()` / `model.eval()` switch layers like Dropout and BatchNorm between their training and inference behaviour. **It has nothing to do with freezing** — freezing is `requires_grad`. Both are needed: `requires_grad=False` stops γ/β being trained, `m.eval()` stops the running mean/var being updated.
- `zero_grad()` is needed because PyTorch **adds** new gradients to old ones by default.
- `loss.item() * len(y)` — the loss is the batch average; multiplying by batch size and dividing by total `n` gives the correct epoch average even if the last batch is smaller.
- `out.argmax(1)` — index of the largest logit = predicted class.

**`train_model`** — follows the tutorial's `train_model`:

```python
groups = [{"params": model.head.parameters(), "lr": lr}]
base_params = [p for p in model.base.parameters() if p.requires_grad]
if base_params:
    groups.append({"params": base_params, "lr": lr_base})
optimizer = torch.optim.Adam(groups)
```

- **Parameter groups**: one Adam optimizer, two learning rates — `lr=1e-3` for the new head, `lr_base=1e-4` for any unfrozen base layers (used in C2). The head starts random and must learn fast; the base is already good and should only be nudged. For Model A `base_params` is empty, so only the head is optimised.
- The loop runs `epochs` times: one training epoch, one validation epoch, store the 4 numbers in `hist`.
- `if va > best_acc: best_w = copy.deepcopy(model.state_dict())` — remember the weights of the epoch with the best validation accuracy, and load them at the end (`model.load_state_dict(best_w)`), exactly like the tutorial. `deepcopy` is needed because `state_dict()` returns references that would keep changing.
- `hist["time"]` = wall-clock seconds for all epochs.

**Output (Model A):**

| Epoch | Train loss | Train acc | Val loss | Val acc |
|---|---|---|---|---|
| 1 | 0.6255 | 0.6462 | 0.4405 | 0.8167 |
| 2 | 0.3526 | 0.8592 | 0.3038 | 0.8667 |
| 3 | 0.2737 | 0.8809 | 0.2561 | 0.8667 |
| 4 | 0.2226 | 0.9170 | 0.2468 | 0.8833 |
| 5 | 0.2013 | 0.9170 | 0.2458 | 0.8833 |

**Training time 12.2 s (CPU), final train accuracy 91.7 %, validation accuracy 88.3 %.**

*Why is validation accuracy higher than training in epoch 1?* Training accuracy is averaged *during* the epoch while the weights are still improving (early batches were predicted by a worse model); validation is measured *after* the epoch with the improved weights.

### §6 Evaluate on the test set

```python
@torch.no_grad()
def predict(model, loader):
    model.eval()
    for x, y in loader:
        probs.append(torch.softmax(model(x), 1))
    return y_true, probs.argmax(1), probs
```

- `@torch.no_grad()` — no gradients needed at inference (saves memory/time).
- `torch.softmax(..., 1)` — logits → probabilities along the class dimension.
- `metrics()` wraps the four scikit-learn functions with `average="macro"`.
- `classification_report` prints per-class precision/recall/F1 and support (number of test images per class).

**Output:**

| Metric | Value |
|---|---|
| Accuracy | **0.8833** |
| Precision (macro) | 0.8880 |
| Recall (macro) | 0.8815 |
| F1 (macro) | 0.8825 |

Per class: ants P 0.92 / R 0.83, bees P 0.85 / R 0.94.

**Confusion matrix** ([`ConfusionMatrixDisplay`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ConfusionMatrixDisplay.html)): 24 of 29 ants correct (5 ants called bees), 29 of 31 bees correct (2 bees called ants) → 53/60 = 88.3 %. The model leans slightly towards "bees": high bee recall, lower ant recall.

**`plot_history`** — plots train (solid) and val (dashed) accuracy and loss per epoch for one or several runs; reused in C1 and L1. For Model A both losses fall together and the curves stay close → no overfitting.

### §7 Predict five unseen test images

```python
def denorm(t):
    return (t.permute(1, 2, 0).numpy() * STD + MEAN).clip(0, 1)
pick = rng.choice(len(test_idx), 5, replace=False)
```

- `denorm` undoes `Normalize` (`x·std + mean`) and moves channels last (3×H×W → H×W×3) so matplotlib can draw it.
- `rng.choice(..., replace=False)` picks 5 different random test images (fixed seed).
- For each: actual = `classes[y_test[j]]`, predicted = `classes[p_test[j]]`, confidence = the highest softmax probability `prob_test[j].max()`. Title is green if correct, red if wrong.

**Output:** all 5 correct — bees 94.6 %, bees 99.5 %, ants 65.2 %, ants 86.6 %, ants 97.5 %. The 65 % one (a group of red ants on green leaves) is the least sure: small, many objects, unusual colour.

*Confidence ≠ correctness:* a softmax probability is how sure the model *is*, not how often it is right. Neural networks are often over-confident ([Guo et al., 2017, "On Calibration of Modern Neural Networks"](https://arxiv.org/abs/1706.04599)).

---

## 5. Complexity elements (C1 – C3)

### C1. Effect of pre-trained weights

```python
model_b = build_model(pretrained=False)     # random weights, frozen base
hist_b = train_model(model_b, ...)
```

Same architecture, same frozen base, same 2,562 trainable parameters — **only the weights differ**.

| Model | Trainable | Time | Train acc | Val acc | Test acc | Test F1 |
|---|---|---|---|---|---|---|
| A: ImageNet, frozen | 2,562 | 12.2 s | 0.917 | 0.883 | **0.883** | 0.883 |
| B: Random, frozen | 2,562 | 11.6 s | 0.513 | 0.517 | 0.517 | 0.341 |

**Why does Model B learn nothing?** Its loss stays at 0.693 (= ln 2, a 50/50 guess) and it predicts "bees" for every image (31/60 = 51.7 %). A quick check showed the GAP features of the random frozen base are ≈ 1×10⁻⁹ for any input — practically **zero and identical for every image**. Reason: random weights + BatchNorm that has never seen data (running mean 0, variance 1, so it normalises nothing) → the signal shrinks through 19 blocks and vanishes. The head gets the same input for an ant and a bee, so it can only learn the class prior. Even if the signal didn't vanish, random features are not *meaningful* features.

Its F1 is 0.34 because ant precision/recall are 0 (never predicted); macro F1 averages 0 and 0.68.

**Conclusion:** the useful knowledge is in the **weights**, not in the architecture. Freezing only makes sense with pre-trained weights.

### C2. Selective layer unfreezing

```python
for n in [0, 2, 5, 10, 19]:
    m = build_model(pretrained=True, unfreeze_last=n)
    h = train_model(m, ..., lr=1e-3, lr_base=1e-4)
```

- Unfreeze the last *n* of the 19 blocks. `n = 0` is Model A, `n = 19` is the whole base.
- BN stays frozen (both `requires_grad` and `eval()`), as the sheet requires.
- Unfrozen layers use **lr 1e-4** (10× smaller than the head). A large learning rate on pre-trained layers can destroy what they learned in a few steps ("catastrophic forgetting").

| Unfrozen blocks | Trainable params | Time (s) | Train acc | Val acc | Test acc | Test F1 |
|---|---|---|---|---|---|---|
| 0 | 2,562 | 11.7 | 0.917 | 0.883 | 0.883 | 0.883 |
| 2 | 881,602 | 12.2 | 0.975 | 0.900 | 0.900 | 0.900 |
| 5 | 1,665,922 | 13.3 | 1.000 | 0.917 | 0.900 | 0.900 |
| 10 | 2,067,586 | 15.4 | 0.996 | 0.917 | **0.950** | 0.950 |
| 19 (all) | 2,192,322 | 24.6 | 1.000 | 0.917 | 0.867 | 0.864 |

**Reading the table:**
- Trainable parameters grow fast because the last blocks are the biggest (blocks 15–18 have 320 K – 474 K params each).
- Time grows because gradients must flow back through more layers (backprop has to reach the first unfrozen layer). Frozen early layers need no backward pass at all.
- Accuracy improves at first: the last layers become adapted to ants/bees.
- Training accuracy reaches 100 % from n = 5 on → the model is memorising 277 images.
- Unfreezing **everything** is worse than unfreezing 10: the early layers (edges/colours) were already general, changing them on tiny data only adds noise and overfitting.

**Does more trainable layers always improve performance? No.** There is a sweet spot (here ~the last 10 blocks); beyond it, more parameters on a small dataset → overfitting and slower training. Caveat: with 60 test images, 1 image = 1.7 %, so 0.90 vs 0.95 is 3 images — the trend matters more than the exact numbers.

*Why are BN parameters not counted?* In the n = 19 row the trainable count (2,192,322) is a bit lower than the total base (2,223,872) because the BN γ/β (31,550 values) stay frozen.

### C3. Modifying the classification head

```python
heads = {"GAP → 2": (), "GAP → 128 → 2": (128,), "GAP → 512 → 2": (512,),
         "GAP → 512 → 256 → 2": (512, 256), "GAP → 1024 → 512 → 256 → 2": (1024, 512, 256)}
```

Base frozen (ImageNet), only the head changes. Hidden layers are `Linear + ReLU` (no dropout, so any overfitting is visible).

| Head | Head params | Train acc | Val acc | Final val loss | Test acc | Train − test gap |
|---|---|---|---|---|---|---|
| GAP → 2 | 2,562 | 0.917 | 0.883 | 0.246 | 0.883 | 0.034 |
| GAP → 128 → 2 | 164,226 | 0.931 | 0.933 | 0.233 | 0.900 | 0.031 |
| GAP → 512 → 2 | 656,898 | 0.953 | 0.900 | 0.268 | **0.933** | 0.020 |
| GAP → 512 → 256 → 2 | 787,714 | 0.942 | 0.933 | 0.315 | 0.883 | 0.059 |
| GAP → 1024 → 512 → 256 → 2 | 1,968,386 | 0.953 | 0.917 | 0.281 | 0.900 | 0.053 |

**Reading the table:**
- One hidden layer gives a small gain (+2–5 %): a non-linear head can combine features a bit better than a straight line.
- Deeper heads: training accuracy keeps rising, but validation loss rises (0.23 → 0.31) and the train–test gap roughly doubles → **beginning of overfitting**, with up to 770× more parameters.
- The pre-trained 1280 features are already almost linearly separable for ants vs bees, so a complex head has little left to add.

**Conclusion:** head complexity gives at most a small improvement; beyond one hidden layer it adds parameters and overfitting risk, not accuracy. If you do use a big head, add Dropout / weight decay.

*Why use validation loss and not only accuracy?* Accuracy only checks if the top class is right; loss also measures how confident. Rising val loss with flat accuracy means the model is becoming over-confident on its mistakes — an early overfitting warning.

---

## 6. Learning components (L1 – L2)

These are extra experiments beyond the sheet.

### L1. Data augmentation

```python
aug_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
```

**Data augmentation** = random, label-preserving changes to training images, re-drawn every time an image is loaded. The model never sees exactly the same picture twice, so it must learn the object, not the exact pixels. ([Shorten & Khoshgoftaar, 2019 — survey](https://journalofbigdata.springeropen.com/articles/10.1186/s40537-019-0197-0))

| Transform | What it does |
|---|---|
| `RandomResizedCrop(96, scale=(0.7, 1))` | crop a random 70–100 % area, resize to 96×96 (zoom/shift) |
| `RandomHorizontalFlip()` | mirror left-right with 50 % chance (a bee facing left is still a bee) |
| `RandomRotation(15)` | rotate by −15° … +15° |
| `ColorJitter(0.2, 0.2, 0.2)` | change brightness, contrast, saturation by up to ±20 % |

- Applied **only to the training set**. Validation/test keep `eval_tf` so they are a fixed, honest measurement.
- `ds_aug = ImageFolder(ALL, transform=aug_tf)` + `make_loader(train_idx, ds=ds_aug)` — same training indices, different transform.
- The figure shows one image + 5 random augmented versions.
- Trained for **10 epochs** (not 5): overfitting needs time to appear, and augmentation needs more epochs to pay off.

| Setup | Train acc | Val acc | Test acc | Test F1 | Train − val gap |
|---|---|---|---|---|---|
| No augmentation | 0.971 | 0.883 | 0.883 | 0.883 | **0.105** |
| With augmentation | 0.910 | 0.900 | **0.900** | 0.900 | **0.010** |

Without augmentation, 10 epochs push train accuracy to 97 % while validation stays at 88 % → a 10 % gap (overfitting). With augmentation the training task is harder (lower train acc) but the gap almost disappears and test accuracy improves. **Augmentation is a regulariser.**

### L2. How much data does transfer learning need?

```python
for frac in [0.10, 0.25, 0.50, 1.00]:
    sub = train_test_split(train_idx, train_size=frac, stratify=labels[train_idx], ...)[0]
    for name, kw in [("transfer", dict(pretrained=True)),
                     ("from scratch", dict(pretrained=False, unfreeze_last=19, freeze_bn=False))]:
```

- Takes a **stratified** 10/25/50/100 % subset of the training set (27, 69, 138, 277 images). Val and test sets are unchanged.
- **Transfer** = Model A setup.
- **From scratch** = random weights, *all* layers trainable, BN trainable too (`freeze_bn=False`, because BN has no useful pre-trained statistics to protect), lr 1e-3 everywhere. This is "normal" training without transfer learning.

| Train images | Transfer (frozen ImageNet) | From scratch |
|---|---|---|
| 27 | 0.650 | 0.483 |
| 69 | 0.883 | 0.483 |
| 138 | 0.900 | 0.483 |
| 277 | 0.883 | 0.483 |

- Transfer learning is already 65 % with 27 images and ~88–90 % from 69 images; more data barely helps after that (the frozen features are the limit, not the data).
- From scratch stays at 48.3 % = predicting "ants" for everything (29/60) at every size. Learning 2.2 M weights from a few hundred images in 5 epochs (≈ 9–45 optimizer steps) is hopeless; the BN running statistics have also barely been estimated, so the eval-mode output is poor.

This directly answers the aim's phrase "*limited training samples*": **transfer learning makes a tiny dataset usable; training from scratch does not.**

---

## 7. Results summary

| Experiment | Key result |
|---|---|
| Model A (frozen ImageNet + GAP + Linear) | 2,562 trainable params, 12 s, **test acc 88.3 %, F1 0.88** |
| C1: random frozen weights | 51.7 % (chance) — weights carry the knowledge |
| C2: unfreezing | best = last 10 blocks (95 %); all 19 = 86.7 % → more is not always better |
| C3: head complexity | 88–93 %, deeper heads overfit slightly, no clear gain |
| L1: augmentation | train–val gap 10.5 % → 1 %, test 88.3 → 90 % |
| L2: data size | transfer 65 % with 27 images; scratch at chance even with 277 |

---

## 8. Design decisions and alternatives

| Decision | Why | Alternative |
|---|---|---|
| PyTorch | The sheet links the PyTorch tutorial; previous labs used PyTorch | Keras `tf.keras.applications.MobileNetV2(include_top=False)` |
| Hymenoptera dataset | Same as the tutorial, simple zip, 2 balanced classes | `cat_dog_tiny`, `rokmr/pets` via Hugging Face `datasets` |
| Merge train/val then re-split | Sheet asks for our own 70:15:15 stratified split | Use the zip's own train/val split (no test set) |
| `Resize((96, 96))` (squash) | Exactly 96×96 as required | Resize shorter side + `CenterCrop(96)` (keeps aspect ratio, may cut the object) |
| `AdaptiveAvgPool2d(1)` | GAP, no parameters, any input size | `Flatten` (11,520 inputs → many more params, overfits) |
| 2 outputs + CrossEntropyLoss | Works for any number of classes | 1 output + sigmoid + `BCEWithLogitsLoss` |
| Keep best-val weights | Same as the tutorial | Keep last-epoch weights; early stopping |
| Two learning rates (param groups) | Head learns fast, base only nudged | One small LR for everything; gradual unfreezing |
| BN in `eval()` during training | Protect ImageNet statistics on tiny batches | Let BN update (usually worse on small data) |

---

## 9. Limitations

- **Small test set (60 images):** each image = 1.7 %. Differences of 1–3 images (e.g. 0.88 vs 0.90) are within noise. Better: repeat with several seeds or use k-fold cross-validation and report mean ± std.
- **One run per setting:** results depend on the seed.
- **5 epochs** is short; some settings (fine-tuning, scratch) would benefit from more.
- **96×96** loses detail; 224×224 (the size MobileNetV2 was trained at) would likely give higher accuracy.
- **CPU timing** — times are for this machine; on a GPU all would be much smaller, but the *relative* trend holds.

---

## 10. Glossary

| Term | Meaning |
|---|---|
| **CNN** | Convolutional Neural Network — learns filters that slide over the image. [CS231n notes](https://cs231n.github.io/convolutional-networks/) |
| **Transfer learning** | Reusing a model trained on one task for another task. [CS231n](https://cs231n.github.io/transfer-learning/) |
| **Feature extractor / backbone / base** | The convolutional part of the CNN that turns an image into a feature vector |
| **Classification head** | The last layer(s) that turn features into class scores |
| **Freezing** | `requires_grad=False` → those weights are not updated |
| **Fine-tuning** | Also training (some) pre-trained layers, with a small learning rate |
| **ImageNet** | 1.28 M-image, 1000-class dataset used to pre-train models. [image-net.org](https://www.image-net.org/) |
| **MobileNetV2** | Light CNN using inverted residuals and depthwise separable convs. [paper](https://arxiv.org/abs/1801.04381) |
| **Depthwise separable conv** | Per-channel 3×3 conv + 1×1 channel-mixing conv; far cheaper than a full conv. [MobileNet v1 paper](https://arxiv.org/abs/1704.04861) |
| **Inverted residual** | Expand (1×1) → depthwise (3×3) → project (1×1) block with skip connection |
| **ReLU6** | `min(max(0,x),6)` |
| **Batch Normalization** | Normalises activations per channel; stores running mean/var. [paper](https://arxiv.org/abs/1502.03167) |
| **GAP** | Global Average Pooling: average of each feature map → one number per channel |
| **Logit** | Raw, un-normalised output score before softmax |
| **Softmax** | Turns logits into probabilities that sum to 1 |
| **Cross-entropy** | Loss = −log(probability of the true class). [PyTorch docs](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) |
| **Adam** | Adaptive-learning-rate optimizer. [paper](https://arxiv.org/abs/1412.6980) |
| **Learning rate** | Step size of each weight update |
| **Epoch** | One pass over the whole training set |
| **Batch** | Group of images processed together (32 here) |
| **Parameter group** | Subset of parameters with its own optimizer settings (e.g. LR). [docs](https://docs.pytorch.org/docs/stable/optim.html#per-parameter-options) |
| **Stratified split** | Split that keeps class proportions the same in each part |
| **Overfitting** | Good on training data, worse on new data |
| **Regularisation** | Anything that reduces overfitting (augmentation, dropout, weight decay, freezing) |
| **Data augmentation** | Random label-preserving changes to training images |
| **Precision / Recall / F1** | See §3.8. [scikit-learn guide](https://scikit-learn.org/stable/modules/model_evaluation.html#precision-recall-and-f-measures) |
| **Macro average** | Average of per-class scores, each class weighted equally |
| **Confusion matrix** | Table of actual vs predicted classes |
| **`model.train()` / `model.eval()`** | Switch Dropout/BN behaviour; unrelated to freezing |
| **`torch.no_grad()`** | Disable gradient tracking for inference |
| **`state_dict`** | Dictionary of all weights of a model, used to save/restore |

---

## 11. Likely viva questions

**Q: What is transfer learning and why use it here?**
Reusing a model trained on a large dataset for a new task. We have only 397 images; training MobileNetV2's 2.2 M weights from scratch on that fails (L2: 48 %), while reusing ImageNet features gives 88 % with only 2,562 trained weights.

**Q: How did you remove the classification head?**
torchvision's MobileNetV2 has `features` (conv layers) and `classifier` (Dropout + Linear 1280→1000). I kept only `features` and added my own head.

**Q: How do you freeze layers in PyTorch?**
`requires_grad_(False)` on their parameters — no gradients are computed, so the optimizer can't change them. I also pass only trainable parameters to Adam.

**Q: Difference between `model.eval()` and freezing?**
`eval()` changes how Dropout/BatchNorm behave (BN uses stored statistics, Dropout off). Freezing (`requires_grad=False`) stops weights being updated. A frozen layer in train mode would still update BN running statistics — that's why I also keep BN in `eval()`.

**Q: Why keep BatchNorm frozen while fine-tuning?**
Its running mean/variance were estimated on ImageNet. Updating them from small, similar batches (32 ants/bees images) makes them noisy and shifts the feature distribution the later layers expect → worse accuracy.

**Q: Why a smaller learning rate for fine-tuning?**
The pre-trained weights are already good. A big step could destroy them (catastrophic forgetting). 1e-4 for the base vs 1e-3 for the new head.

**Q: Why GAP instead of Flatten?**
No parameters, 1280 inputs instead of 11,520 to the next layer → fewer weights, less overfitting, and it works for any image size.

**Q: Which activation and loss, and why?**
Softmax output with categorical cross-entropy (`nn.CrossEntropyLoss`), suited to single-label multi-class classification; works for any number of classes. In PyTorch the loss includes the log-softmax, so the model outputs logits.

**Q: How many trainable parameters and why that number?**
2,562 = 1280 inputs × 2 outputs + 2 biases. Total 2,226,434; non-trainable 2,223,872.

**Q: What pre-processing does MobileNetV2 need?**
For torchvision weights: RGB, scale to [0, 1] (`ToTensor`), normalise with ImageNet mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225]. The input must match what the weights were trained on.

**Q: Why stratified sampling?**
So train/val/test each keep the ~49/51 ants/bees ratio. With small splits, a random split could be unbalanced and give misleading metrics.

**Q: Why does Model B (random weights, frozen) fail?**
Random frozen layers give near-zero, identical features for every image (≈1e-9 here), so the head can only guess the majority class (loss stuck at ln 2 = 0.693). The knowledge is in the pre-trained weights, not the architecture.

**Q: Does unfreezing more layers always help?**
No. Unfreezing the last 10 blocks gave 95 %, unfreezing all 19 dropped to 86.7 % with 100 % train accuracy — overfitting. Also training time doubled.

**Q: Did a bigger head help?**
Not clearly. One hidden layer gave a small gain; deeper heads raised validation loss and the train–test gap (overfitting) with up to 2 M extra parameters.

**Q: Precision vs recall?**
Precision: of predicted bees, how many are bees. Recall: of actual bees, how many were found. Bees had high recall (0.94) and lower precision (0.85) — the model calls some ants bees.

**Q: Why is val accuracy higher than train accuracy in epoch 1?**
Train accuracy is averaged while the model is still learning during the epoch; val is measured at the end with better weights. (Augmentation/dropout can also cause it.)

**Q: What does data augmentation do?**
Random flips/crops/rotations/colour changes on training images only. More variety → less memorisation. Train–val gap fell from 10.5 % to 1 %.

**Q: Why not augment the test set?**
The test set must be a fixed, realistic measurement of performance; random changes would make the score noisy and not comparable.

**Q: Why 96×96 works even though MobileNetV2 was trained on 224×224?**
Conv layers work on any size; GAP averages whatever spatial size remains (3×3 instead of 7×7). Some detail is lost.

**Q: What is a depthwise separable convolution?**
A depthwise 3×3 conv (one filter per channel) followed by a 1×1 pointwise conv (mix channels). Roughly 8–9× fewer multiplications than a normal 3×3 conv.

**Q: What does the confidence in §7 mean?**
The softmax probability of the predicted class. It shows how sure the model is, not a guarantee of correctness.

**Q: How could you improve the model?**
Use 224×224 input, more epochs with augmentation, fine-tune the last few blocks, add dropout/weight decay, learning-rate scheduler (the tutorial uses `StepLR`), and evaluate with cross-validation because the test set is small.

---

## 12. References

- PyTorch — [Transfer Learning for Computer Vision Tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
- torchvision — [MobileNetV2 model docs](https://docs.pytorch.org/vision/stable/models/mobilenetv2.html), [transforms](https://docs.pytorch.org/vision/stable/transforms.html), [ImageFolder](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.ImageFolder.html)
- PyTorch — [`nn.CrossEntropyLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html), [`torch.optim.Adam`](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html), [per-parameter options](https://docs.pytorch.org/docs/stable/optim.html#per-parameter-options), [DataLoader / Subset](https://docs.pytorch.org/docs/stable/data.html)
- Sandler et al., 2018 — [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381)
- Howard et al., 2017 — [MobileNets (depthwise separable convolutions)](https://arxiv.org/abs/1704.04861)
- Ioffe & Szegedy, 2015 — [Batch Normalization](https://arxiv.org/abs/1502.03167)
- Lin et al., 2013 — [Network in Network (Global Average Pooling)](https://arxiv.org/abs/1312.4400)
- Kingma & Ba, 2014 — [Adam](https://arxiv.org/abs/1412.6980)
- Yosinski et al., 2014 — [How transferable are features in deep neural networks?](https://arxiv.org/abs/1411.1792)
- Guo et al., 2017 — [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)
- Stanford CS231n — [Transfer Learning](https://cs231n.github.io/transfer-learning/), [CNNs](https://cs231n.github.io/convolutional-networks/)
- Keras — [Transfer learning & fine-tuning guide (BatchNorm note)](https://keras.io/guides/transfer_learning/)
- scikit-learn — [train_test_split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html), [classification metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics)
