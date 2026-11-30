# Lab 06b — Explaining a Breast Cancer Classifier with SHAP

A cell-by-cell walkthrough of `lab06b.ipynb`: what each cell does, why, and what the output means.

---

## Contents

1. [Aim](#1-aim)
2. [Files and how to run](#2-files-and-how-to-run)
3. [Background: what SHAP is](#3-background-what-shap-is)
4. [Cell-by-cell walkthrough](#4-cell-by-cell-walkthrough)
5. [Results summary](#5-results-summary)
6. [Local vs global explainability](#6-local-vs-global-explainability)
7. [SHAP vs LIME (Lab 06)](#7-shap-vs-lime-lab-06)
8. [Limitations](#8-limitations)
9. [Glossary](#9-glossary)
10. [Likely viva questions](#10-likely-viva-questions)

---

## 1. Aim

Implement a classification model for breast cancer prediction and interpret its predictions using **SHAP**, through local and global explainability visualizations: **Waterfall**, **Beeswarm** and **Feature Importance Bar** plots.

| Requirement | Where in notebook |
|---|---|
| Load Breast Cancer Wisconsin dataset | §1 |
| Train a classification model | §2 – §3 |
| Evaluate it | §4 |
| Compute SHAP values | §5 |
| Local explanation — Waterfall plot | §6 |
| Global explanation — Beeswarm plot | §7 |
| Global explanation — Feature Importance Bar plot | §8 |

---

## 2. Files and how to run

```
lab06b/
├── lab06b.ipynb            # the notebook (already executed, outputs saved)
└── lab06b_explanation.md   # this file
```

**Environment.** The repository's `.venv`, same as Lab 06. Only `shap` was missing; it was added with

```bash
uv pip install --python .venv/bin/python shap
```

(`shap 0.54.1`, `scikit-learn 1.9.1`.) `uv pip` rather than `uv add`, for the same reason as Lab 06: `uv add` re-syncs to `uv.lock` and would remove packages installed outside the lockfile.

**Run.** Open in Jupyter and *Run All*, or headless:

```bash
cd lab06b
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace lab06b.ipynb
```

Runs in a few seconds; no downloads (the dataset ships with scikit-learn).

---

## 3. Background: what SHAP is

**SHAP (SHapley Additive exPlanations)** explains a prediction by splitting it fairly among the input features. It comes from **Shapley values** in cooperative game theory: the features are "players", the prediction is the "payout", and each feature's share is its average marginal contribution over every possible order in which features could be added.

For a sample *x*:

```
f(x) = E[f(X)] + φ₁ + φ₂ + … + φ₃₀
```

- `E[f(X)]` — the **base value**: the model's average output over the background data (here ≈ 0.375, the average predicted probability of malignant).
- `φᵢ` — the **SHAP value** of feature *i* for this sample: how much that feature moved the prediction away from the base value. Positive = pushes up, negative = pushes down.

This "the pieces add up exactly to the prediction" rule is called **local accuracy / additivity**. Shapley values are the only attribution method that satisfies it together with *consistency* (if a model changes so a feature matters more, its attribution never drops) and *missingness* (a feature that is absent gets zero).

**Why `TreeExplainer`.** Computing Shapley values exactly is exponential in the number of features (2³⁰ subsets here). For tree models, the **TreeSHAP** algorithm computes them exactly in polynomial time by walking the trees. Model-agnostic alternatives (`KernelExplainer`, `PermutationExplainer`) work for any model but are approximate and far slower.

---

## 4. Cell-by-cell walkthrough

### Cell 0 — Title (markdown)
States the aim and describes the dataset: 569 samples, 30 numeric features computed from digitized images of fine-needle aspirates of breast masses. Each of 10 base measurements (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension) appears three times:

- `mean …` — average over all nuclei in the image
- `… error` — standard error
- `worst …` — mean of the three largest values

Target: `0 = malignant`, `1 = benign`.

### Cell 1 — Imports
- `numpy`, `pandas`, `matplotlib` — data handling and plotting.
- `shap` — the explainability library.
- `load_breast_cancer`, `train_test_split`, `RandomForestClassifier`, metrics — scikit-learn pieces.
- `warnings.filterwarnings("ignore")` keeps the output clean.
- `shap.initjs()` loads SHAP's JavaScript so interactive plots (e.g. `force` plots) can render in Jupyter. The three plots used here are matplotlib-based and don't strictly need it, but it is the standard first call.

**Output:** `shap 0.54.1`.

### Cell 2–3 — Load the dataset
Wraps the data in a `DataFrame` so feature names travel with the values (SHAP plots use them as labels).

**Output:**
- Shape `(569, 30)`.
- Classes `{0: malignant, 1: benign}`.
- Counts: **357 benign, 212 malignant** — mildly imbalanced (63 / 37 %).
- First five rows of the table.

### Cell 4–5 — Train / test split
`test_size=0.2` → 455 training, 114 test samples. `stratify=y` keeps the 63/37 class ratio in both parts so the test set is representative. `random_state=42` makes the split reproducible.

No feature scaling: Random Forests split on thresholds, so the units of a feature don't matter. (Scaling would also make the SHAP plots harder to read, since feature values would no longer be in their original units.)

### Cell 6–7 — Train the classifier
`RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)`:
- **Random Forest** = many decision trees, each trained on a bootstrap sample with a random subset of features at each split; predictions are averaged. Strong out-of-the-box on tabular data, no tuning needed, and supported exactly by `TreeExplainer`.
- 200 trees is enough for stable probabilities; `n_jobs=-1` uses all CPU cores.

### Cell 8–9 — Evaluate
Prints accuracy and a classification report, and draws a confusion matrix.

**Output:**

| | precision | recall | f1 | support |
|---|---|---|---|---|
| malignant | 0.95 | 0.93 | 0.94 | 42 |
| benign | 0.96 | 0.97 | 0.97 | 72 |
| **accuracy** | | | **0.956** | 114 |

From these: 39 of 42 malignant tumours caught (3 missed — false negatives), 70 of 72 benign correctly identified (2 false alarms). In a medical setting the 3 missed malignant cases are the costly error; recall on malignant is the metric to watch.

### Cell 10–11 — Compute SHAP values
```python
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)
sv = shap_values[:, :, 0]
```
- Calling the explainer returns a `shap.Explanation` object holding `.values`, `.base_values` and `.data` (the original feature values, used for colouring plots).
- For a binary classifier, TreeExplainer explains the predicted **probability of each class**, so the shape is `(114 samples, 30 features, 2 classes)`.
- `[:, :, 0]` selects **class 0 = malignant**. So throughout the notebook, **positive SHAP = pushes towards malignant**, negative = pushes towards benign. (The class-1 values are just the negatives of these, because the two probabilities sum to 1.)

**Output:** full shape `(114, 30, 2)`, malignant shape `(114, 30)`, base value **0.3751** — the average predicted P(malignant) over the training data, close to the 37 % malignant rate.

### Cell 12–13 — Additivity check
```python
recon = sv.base_values + sv.values.sum(axis=1)
assert np.allclose(recon, model.predict_proba(X_test)[:, 0])
```
Verifies the core SHAP property from §3: for every test sample, base value + sum of its 30 SHAP values equals the model's predicted probability. If this failed, the explanations wouldn't be trustworthy.

**Output:** `Additivity holds for all 114 test samples`.

### Cell 14–15 — Waterfall plot (malignant sample)
Picks the test sample with the highest P(malignant) and draws `shap.plots.waterfall(sv[i], max_display=10)`.

**How to read a waterfall plot:**
- Bottom: `E[f(X)] = 0.375`, the starting point.
- Each row is one feature, labelled with its value for this patient (e.g. `1926 = worst area`).
- Red bars push the prediction up (towards malignant), blue bars push down. Bar length = SHAP value.
- Features are sorted by |SHAP|; the remaining 21 are collapsed into one "other features" row.
- Top: `f(x)`, the final prediction.

**Output:** sample 0, truly malignant, P(malignant) = 1.000. The biggest pushes:

| feature | value | SHAP |
|---|---|---|
| worst concave points | 0.194 | +0.081 |
| worst area | 1926 | +0.076 |
| worst perimeter | 178.6 | +0.074 |
| worst radius | 25.05 | +0.059 |
| mean concave points | 0.114 | +0.056 |

Every major feature agrees: this is a very large nucleus with deep concavities, so the model is certain it is malignant.

### Cell 16–17 — Waterfall plot (benign sample)
Same plot for the sample with the lowest P(malignant), for contrast.

**Output:** sample 1, truly benign, P(malignant) = 0.000. The same features appear, now with **negative** SHAP values because their values are small:

| feature | value | SHAP |
|---|---|---|
| worst perimeter | 74.35 | −0.051 |
| worst area | 421.1 | −0.050 |
| worst concave points | 0.040 | −0.038 |
| worst radius | 11.68 | −0.037 |
| mean concave points | 0.014 | −0.029 |

This shows SHAP is **local**: the same feature can push in opposite directions for different patients depending on its value.

(Several test samples tie at exactly 1.0 or 0.0 — every tree agreed — so `argmax`/`argmin` simply return the first of each; that they are indices 0 and 1 is a coincidence.)

### Cell 18–19 — Beeswarm plot
`shap.plots.beeswarm(sv, max_display=15)` — the main **global** view.

**How to read it:**
- One row per feature, sorted top-to-bottom by mean |SHAP| (overall importance).
- One dot per test sample (114 per row). Horizontal position = that sample's SHAP value for the feature.
- Colour = the feature's **value** for that sample: red = high, blue = low.
- Dots pile up vertically where many samples share a similar SHAP value, showing the distribution.

**What it shows here:** for the top features (worst perimeter, worst area, worst concave points, worst radius, mean concave points), red dots sit on the right (high value → towards malignant) and blue dots on the left (low value → towards benign). The relationship is monotonic and clean, which is why the model is so accurate. Features lower down cluster near zero — they rarely matter.

The beeswarm gives importance **and** direction **and** spread in one plot, which a plain importance ranking cannot.

### Cell 20–21 — Feature Importance Bar plot
`shap.plots.bar(sv, max_display=15)` — for each feature, the **mean absolute SHAP value** over the test set: on average, how far does this feature move the predicted probability (in either direction)?

Taking the absolute value is essential; without it positive and negative pushes would cancel and important features would look useless.

### Cell 22–23 — Importance table
Same numbers as the bar plot, as a table:

| rank | feature | mean \|SHAP\| |
|---|---|---|
| 1 | worst perimeter | 0.0652 |
| 2 | worst area | 0.0633 |
| 3 | worst concave points | 0.0533 |
| 4 | worst radius | 0.0487 |
| 5 | mean concave points | 0.0429 |
| 6 | mean area | 0.0252 |
| 7 | mean concavity | 0.0251 |
| 8 | worst concavity | 0.0237 |
| 9 | mean radius | 0.0234 |
| 10 | area error | 0.0217 |

Read the first row as: "on average, worst perimeter shifts a patient's predicted malignancy probability by about 6.5 percentage points."

### Cell 24 — Conclusion (markdown)
Summarises the findings — see §5.

---

## 5. Results summary

- **Model:** Random Forest, 95.6 % test accuracy, malignant recall 0.93.
- **Dominant features:** size (worst perimeter / area / radius) and shape irregularity (worst & mean concave points). The *worst* versions matter more than the *mean* versions — the most abnormal nuclei in a sample are the strongest signal.
- **Direction:** high values → malignant, low values → benign, consistent across samples. This matches medical knowledge: cancer cells tend to have larger, more irregular nuclei.
- **Redundancy:** radius, perimeter and area are almost perfectly correlated (perimeter ≈ 2πr, area ≈ πr²), so the forest spreads credit among them. Their combined importance is what really matters.

---

## 6. Local vs global explainability

| | Local | Global |
|---|---|---|
| Question | Why *this* prediction? | How does the model behave *overall*? |
| Plot here | Waterfall | Beeswarm, Bar |
| Audience | doctor reviewing one patient | model developer, auditor |
| SHAP view | one row of `sv.values` | all rows, aggregated |

A strength of SHAP is that the global plots are built directly from the local values — the bar plot is just the mean of |local SHAP values| — so the two views are always consistent with each other.

---

## 7. SHAP vs LIME (Lab 06)

| | LIME | SHAP (TreeExplainer) |
|---|---|---|
| Method | fit a local linear model on random perturbations | Shapley values from game theory |
| Exact? | approximate, changes run to run | exact for trees, deterministic |
| Additivity | not guaranteed | contributions sum exactly to prediction |
| Global view | not built-in | beeswarm / bar from the same values |
| Speed | moderate | very fast for trees; slow for KernelSHAP |
| Model types | any | any (Kernel/Permutation), fast path for trees, deep nets |

---

## 8. Limitations

- **Correlated features.** TreeSHAP's default ("tree path dependent") treats features somewhat independently; with radius/perimeter/area so correlated, how credit is split among them is partly arbitrary. Group them, or drop duplicates, for cleaner explanations.
- **Explains the model, not reality.** SHAP says what the *model* uses, not what causes cancer. A model that learned a spurious pattern would be faithfully explained too.
- **Probability scale.** Values are in probability units; near 0 or 1 contributions saturate. Using `model_output="raw"` / log-odds (for models that have it) gives more additive-looking effects.
- **Small test set.** Global plots use 114 samples; importances would shift slightly with a different split.

---

## 9. Glossary

- **SHAP value (φᵢ)** — contribution of feature *i* to one prediction, relative to the base value.
- **Base value / expected value** — average model output; the starting point of every explanation.
- **Additivity (local accuracy)** — base value + Σ SHAP values = prediction.
- **TreeExplainer / TreeSHAP** — exact, fast SHAP algorithm for tree models.
- **Explanation object** — SHAP's container for `.values`, `.base_values`, `.data`, `.feature_names`.
- **Waterfall plot** — local plot: base value → features → final prediction.
- **Beeswarm plot** — global plot: every sample's SHAP value per feature, coloured by feature value.
- **Bar plot** — global plot of mean |SHAP| per feature.
- **Stratified split** — split preserving class proportions.

---

## 10. Likely viva questions

**Q: What is a SHAP value?**
The amount one feature pushed one prediction away from the average prediction, computed as that feature's Shapley value — its average marginal contribution across all feature orderings.

**Q: Why use TreeExplainer and not KernelExplainer?**
The model is a tree ensemble, so TreeSHAP gives exact values in polynomial time. KernelSHAP is model-agnostic but approximate and orders of magnitude slower.

**Q: Why `shap_values[:, :, 0]`?**
The classifier outputs two probabilities; SHAP explains both. Index 0 is the malignant class, so positive values mean "towards malignant". Class 1's values are exactly the negatives.

**Q: What does the base value 0.375 mean?**
The average predicted probability of malignant over the background (training) data — the prediction you'd make knowing nothing about the patient. It matches the ~37 % malignant rate.

**Q: Difference between the beeswarm and the bar plot?**
Bar shows only *how much* each feature matters on average. Beeswarm also shows *direction* (via colour) and *distribution* across samples.

**Q: Why take the absolute value for the bar plot?**
So positive and negative contributions don't cancel; a feature that strongly pushes both ways would otherwise average to ~0.

**Q: How do you know the explanations are correct?**
The additivity assertion (cell 13) confirms base value + SHAP values reproduce the model's probability for all 114 test samples.

**Q: Could the same feature have positive SHAP for one patient and negative for another?**
Yes — compare the two waterfalls: worst area is +0.076 for the large malignant nucleus and −0.050 for the small benign one.

**Q: Does high importance mean the feature causes cancer?**
No. SHAP explains the model's behaviour, not causation.
