# CIA-3 MCQ Preparation

Covers everything in `CIA3_CMAPSS_Gap_Handling.ipynb` and `CIA3_Explanation.md`: concepts **and** this project's own numbers.
Try each question first; the answer and a one-line reason follow it.

---

## A. Dataset, labels and splitting

**1. What does C-MAPSS stand for?**
A) Combined Multi-Aircraft Prognostic Sensor System B) Commercial Modular Aero-Propulsion System Simulation C) Continuous Monitoring of Aircraft Propulsion Sensor Signals D) Commercial Maintenance And Prognostics Sensor Suite
> **B.** NASA's simulator for turbofan engine degradation.

**2. FD001 contains:**
A) 6 operating conditions, 2 fault modes B) 1 operating condition, 1 fault mode (HPC degradation) C) 1 operating condition, 2 fault modes D) 6 operating conditions, 1 fault mode
> **B.** FD001 is the simplest subset.

**3. How many engines are in `train_FD001.txt`?**
A) 60 B) 100 C) 120 D) 260
> **B.** 100 engines, 20,631 rows.

**4. Why were all splits built from `train_FD001.txt` instead of also using `test_FD001.txt`?**
A) The test file has different sensors B) Test trajectories stop before failure, so RUL is known only at their last cycle C) The test file is too large D) The brief forbids it
> **B.** Run-to-failure data gives the true RUL at every cycle, so every window can be labelled.

**5. RUL at a cycle in the training file is computed as:**
A) current cycle − first cycle B) last cycle of that engine − current cycle C) 30 − current cycle D) mean life − current cycle
> **B.**

**6. A window is labelled "Early warning" when:**
A) Any cycle in the window has RUL ≤ 30 B) RUL at the window's last cycle ≤ 30 C) Mean RUL in the window ≤ 30 D) RUL at the first cycle ≤ 30
> **B.** This follows the brief: "at the end of that window".

**7. Why split by engine ID before making windows?**
A) To make training faster B) To balance classes C) To prevent leakage, since overlapping windows of one engine would otherwise appear in both train and test D) The brief allows either
> **C.** Neighbouring windows share 29 of 30 cycles.

**8. Engine split used:**
A) 70/15/15 B) 60/20/20 engines C) 80/10/10 D) 50/25/25
> **B.**

**9. Window caps used:**
A) 300/150/150 B) 360/120/120 C) 400/100/100 D) 480/60/60
> **B.** 600 original windows in total.

**10. How many true early-warning windows are in the test set?**
A) 14 B) 27 C) 59 D) 31
> **A.** 14 of 120 (train 59, val 27).

**11. Why are "balanced class weights" used?**
A) The dataset has missing values B) Warnings are a minority (~16 %), so errors on them must cost more C) To speed up convergence D) To reduce overfitting to noise
> **B.** weight(warning) ≈ 3.05, weight(normal) ≈ 0.60.

**12. Balanced weight for class c is computed as:**
A) n_c / n B) n / (2 · n_c) C) 1 / n_c² D) log(n / n_c)
> **B.** 360 / (2 × 59) ≈ 3.05.

**13. How many sensors were kept, and why were the others dropped?**
A) 21, none dropped B) 14; seven were (near-)constant in FD001 C) 10; correlated sensors removed D) 17; noisy sensors removed
> **B.** s1, s5, s6, s10, s16, s18, s19 carry no degradation signal.

**14. Z-score statistics (mean, std) were computed from:**
A) All 100 engines B) Training engines only C) Each window separately D) Test engines
> **B.** Using test data would leak information.

**15. Window length used:**
A) 20 B) 25 C) 30 D) 50 cycles
> **C.**

---

## B. Gap simulation and filling (Q2)

**16. The simulated gap is:**
A) 8 random readings scattered across sensors B) 8 consecutive cycles of all 14 sensors C) 1 sensor missing for the whole window D) the last 8 cycles always
> **B.** A logger drop-out loses whole records.

**17. Why is the gap start ≥ 1?**
A) Index 0 is always noisy B) Carry-forward needs at least one observed value before the gap C) The DAE can't handle index 0 D) For speed
> **B.**

**18. "Apply both methods to the same held-out gaps" ensures:**
A) More training data B) A fair paired comparison: differences come from the method, not the gap position C) Better MAE D) Less compute
> **B.**

**19. Carry-forward (LOCF) fills a gap by:**
A) The mean of the window B) Repeating the last observed value C) A straight line between neighbours D) Zeros
> **B.** It produces a flat line.

**20. The main weakness of carry-forward:**
A) Too slow B) Ignores trend and future context, uses only the past C) Needs training D) Changes observed values
> **B.**

**21. A *denoising* autoencoder is trained to:**
A) Copy its input exactly B) Reconstruct the clean input from a corrupted version C) Classify inputs D) Generate random samples
> **B.**

**22. Corruptions used for DAE training here:**
A) Only masking B) Only Gaussian noise C) A random 8-cycle gap + Gaussian noise (σ = 0.1) on observed readings D) Dropout only
> **C.**

**23. Why add a mask channel to the DAE input?**
A) To double the data B) So the network can tell missing zeros from real values near 0 C) For colour D) For normalisation
> **B.** After z-scoring, 0 is a valid value (the mean).

**24. Purpose of the bottleneck in an autoencoder:**
A) Speed only B) Force a compressed representation so the model learns structure instead of copying C) Add noise D) Increase parameters
> **B.**

**25. Why a *bidirectional* GRU in the DAE?**
A) Fewer parameters B) Uses context before and after the gap C) Required by Keras D) Prevents overfitting
> **B.**

**26. The DAE loss was:**
A) Plain MSE B) MAE C) MSE weighted 1.0 on gap cells and 0.1 on observed cells D) Binary cross-entropy
> **C.** It focuses learning on the missing part.

**27. How was DAE training data enlarged without breaking the 360-window cap?**
A) Using test windows B) Copying each training window 10× with different random gaps (augmentation) C) Generating synthetic engines D) Using all 10,570 candidates
> **B.** Same original windows, different gaps.

**28. After the DAE predicts, the final reconstructed window:**
A) Uses DAE output everywhere B) Keeps observed readings and uses DAE output only in the gap C) Averages DAE and CF D) Uses CF at the edges
> **B.**

**29. Why compute MAE over masked readings only?**
A) It is faster B) Observed readings are unchanged by every method, so including them would dilute the comparison C) The brief allows any MAE D) To get a smaller number
> **B.**

**30. Masked MAE (z-units) results:**
A) CF 0.385, DAE 0.518 B) CF 0.518, DAE 0.385 C) Both 0.45 D) CF 0.472, DAE 0.518
> **B.** Linear interpolation (extra) gave 0.472.

**31. On how many sensors did the DAE beat carry-forward?**
A) 7 B) 10 C) 13 D) all 14
> **D.**

**32. The Wilcoxon signed-rank test is suitable here because:**
A) Errors are unpaired B) Per-window errors are paired (same gap) and not assumed normal C) It needs categorical data D) It tests correlation
> **B.** Result: p ≈ 2e-21, DAE better on 99 % of windows.

**33. In the reconstruction example (engine 13, s17), the DAE output:**
A) Matched the zig-zag exactly B) Was a smooth line near the right level but missed the cycle-to-cycle swings C) Was flat like CF D) Was worse than CF
> **B.** Noise can't be predicted; a reconstruction is an *expected value*.

**34. Linear interpolation, when the gap reaches the window's last cycle:**
A) Extrapolates B) Falls back to carry-forward (no right anchor) C) Uses zeros D) Fails
> **B.**

---

## C. RNN classifiers and metrics (Q3)

**35. SimpleRNN update rule:**
A) h_t = σ(W x_t) B) h_t = tanh(W x_t + U h_{t−1} + b) C) h_t = x_t + h_{t−1} D) h_t = ReLU(U h_{t−1})
> **B.**

**36. The main problem of SimpleRNN on long sequences:**
A) Exploding memory B) Vanishing gradients, so long-range dependencies are hard to learn C) Too few parameters D) Can't use GPUs
> **B.**

**37. LSTM gates are:**
A) Reset and update B) Forget, input, output C) Attention and value D) Read and write
> **B.** GRU has reset and update.

**38. What lets an LSTM keep information over many steps?**
A) Dropout B) A cell state with additive updates controlled by gates C) Larger learning rate D) Bidirectionality
> **B.**

**39. "Fit each once, then evaluate on clean, CF and reconstructed test windows" means:**
A) Retrain per input type B) One trained model, three test inputs, so differences come only from gap handling C) Train on gap-filled data D) Average three models
> **B.**

**40. A missed warning is a:**
A) False positive B) False negative C) True negative D) True positive
> **B.** Truth = warning, model = normal.

**41. A false alert is a:**
A) False positive B) False negative C) True negative D) True positive
> **A.**

**42. Recall =**
A) TP/(TP+FP) B) TP/(TP+FN) C) TN/(TN+FP) D) (TP+TN)/N
> **B.** Share of real warnings caught; recall = 1 − miss rate.

**43. Precision =**
A) TP/(TP+FP) B) TP/(TP+FN) C) TN/(TN+FN) D) FP/(FP+TN)
> **A.**

**44. For predictive maintenance, which error is usually costlier?**
A) False alert B) Missed warning C) Both equal D) True negative
> **B.** A missed warning lets a near-failure engine keep flying.

**45. LSTM missed warnings on clean / CF / DAE:**
A) 0 / 2 / 1 B) 0 / 0 / 0 C) 1 / 3 / 2 D) 2 / 4 / 2
> **B.** All 14 caught on every input.

**46. LSTM false alerts on clean / CF / DAE:**
A) 4 / 6 / 2 B) 6 / 7 / 5 C) 2 / 4 / 6 D) 0 / 0 / 0
> **A.** (SimpleRNN: 6 / 7 / 5.)

**47. Did the lower-MAE method miss fewer warnings with the RNNs?**
A) Yes, clearly B) No, a tie at 0; its benefit appeared as fewer false alerts C) No, it missed more D) Not measured
> **B.**

**48. Why did lower MAE not reduce misses for the RNNs?**
A) The DAE was broken B) True-warning scores were far above 0.5, so gap errors couldn't push them below the threshold C) MAE was computed wrongly D) The RNNs ignore input
> **B.** Decisions only flip near the threshold.

**49. The Spearman correlation between per-window MAE and score shift was:**
A) Strong (~0.9) B) Weak (0.04–0.16, not significant) C) Strongly negative D) Exactly 0
> **B.** Error size alone doesn't predict decision impact.

**50. Which mattered more for how much the score moved?**
A) Sensor count B) Gap position: gaps touching the window's end shifted scores ~1.5–3× more C) Engine ID D) Batch size
> **B.** The most recent cycles carry the most RUL information.

**51. In all 4 windows where CF and DAE gave different LSTM decisions:**
A) DAE warned, CF didn't, truth was warning B) CF warned, DAE didn't, truth was Normal (RUL 37–52) C) Both wrong D) Random pattern
> **B.** So carry-forward created false alerts.

**52. Why can carry-forward create false alerts?**
A) It deletes data B) Repeating one (possibly extreme) reading for 8 cycles can look like a sustained degradation shift C) It adds noise D) It changes labels
> **B.**

**53. Spearman correlation measures:**
A) Linear relation of raw values B) Monotonic relation using ranks C) Causation D) Mean difference
> **B.**

**54. AUC of 0.997 means:**
A) 99.7 % accuracy B) A random warning window is ranked above a random normal window 99.7 % of the time C) 0.3 % false alerts D) Recall 0.997
> **B.** AUC is threshold-free ranking quality.

**55. Early stopping with `restore_best_weights=True`:**
A) Stops at a fixed epoch B) Stops when validation loss stops improving and returns the best-epoch weights C) Restarts training D) Lowers the learning rate
> **B.**

---

## D. Heatmaps, MobileNetV2 and transfer learning (Q4)

**56. In the heatmaps, rows and columns are:**
A) Rows = time, cols = sensors B) Rows = 14 sensors (fixed order), cols = 30 cycles C) Both sensors D) Random
> **B.**

**57. The colour scale was:**
A) Per-image min-max B) Fixed from training data (1st–99th percentile, [−1.98, 2.14]) and reused for all splits C) From test data D) Per-sensor per-image
> **B.** Same colour = same value everywhere, no leakage.

**58. Why nearest-neighbour resizing to 160 × 160?**
A) Faster only B) Keeps each reading a solid block, with no blurring between sensors or cycles C) Required by MobileNetV2 D) Adds smoothness
> **B.**

**59. MobileNetV2's key building blocks:**
A) Dense blocks B) Inverted residuals with linear bottlenecks and depthwise-separable convolutions C) Inception modules D) Transformer layers
> **B.**

**60. A depthwise-separable convolution is:**
A) One big 3D convolution B) A per-channel (depthwise) spatial conv followed by a 1×1 (pointwise) conv C) Pooling + dense D) Dilated convolution
> **B.** Far fewer multiply-adds.

**61. "Frozen backbone" means:**
A) The backbone weights are not updated; only the head trains B) Everything trains C) The head is frozen D) Lower learning rate for all
> **A.** 2,257,984 frozen vs 1,281 trainable params.

**62. The binary head was:**
A) Flatten → Dense(1000) B) GlobalAveragePooling → Dropout → Dense(1) logit → sigmoid C) LSTM D) Two conv layers
> **B.**

**63. Why rescale pixels to [−1, 1]?**
A) Arbitrary B) MobileNetV2's ImageNet weights expect that input range C) To save memory D) For Grad-CAM
> **B.**

**64. This approach is an example of:**
A) Reinforcement learning B) Transfer learning C) Unsupervised clustering D) Federated learning
> **B.** ImageNet features reused for a new task.

**65. MobileNetV2 missed warnings on clean / CF / DAE:**
A) 0 / 0 / 0 B) 0 / 4 / 2 C) 2 / 4 / 0 D) 4 / 2 / 0
> **B.** The CNN is more gap-sensitive than the RNNs, and here lower MAE did mean fewer misses.

---

## E. Grad-CAM

**66. Grad-CAM channel weights α_k are:**
A) Random B) Global-average-pooled gradients of the target score w.r.t. feature map k C) Filter norms D) Activations only
> **B.**

**67. The Grad-CAM map is:**
A) Σ α_k A_k without ReLU B) ReLU(Σ_k α_k A_k) C) max_k A_k D) Gradient of input pixels
> **B.** ReLU keeps regions that increase the target.

**68. Why compute Grad-CAM on the logit instead of the sigmoid probability?**
A) Logits are smaller B) Sigmoid saturates near 0/1, so its gradients vanish C) Required by TF D) No reason
> **B.**

**69. Which layer was used for Grad-CAM?**
A) The first conv layer B) The last conv feature map `out_relu` (5 × 5 × 1280) C) The Dense layer D) The input
> **B.**

**70. Main limitation of Grad-CAM here:**
A) Too slow B) A 5 × 5 map gives ~6 cycles per cell, which is coarse in time C) Needs labels D) Only works on RGB photos
> **B.**

**71. Average Grad-CAM share inside the gap (all 120 test windows):**
A) CF 16.5 %, DAE 21.0 % (chance 26.7 %) B) CF 50 %, DAE 60 % C) Both 26.7 % D) CF 30 %, DAE 10 %
> **A.** Both below chance; the flat CF band is mostly ignored.

**72. "Same Early-warning target" for CF and DAE means:**
A) Different classes per image B) Gradients of the same Early-warning logit are used for both images C) Same image D) Same colour map
> **B.**

---

## F. LIME and SHAP

**73. The window chosen for LIME/SHAP was picked because:**
A) Random B) Its LSTM decision changed between CF and DAE (largest change of 4 such windows) C) Highest RUL D) First in the list
> **B.** If no decision had changed, the largest score change would be used.

**74. Facts about the selected window:**
A) Engine 7, RUL 10 B) Engine 12, cycles 104–133, gap 126–133, true RUL 37 (Normal) C) Engine 67, RUL 5 D) Engine 12, RUL 0
> **B.** LSTM: clean 0.549, CF 0.775 (warn), DAE 0.154 (no warn).

**75. The interpretable features for LIME/SHAP were:**
A) 14 sensors B) 6 time blocks of 5 cycles C) 160 pixel columns D) 30 cycles
> **B.**

**76. "Switching off" a block means:**
A) Deleting it B) Replacing it with the training mean (0 in z-units) for all sensors C) Random noise D) Repeating the previous block
> **B.** The same perturbation is used for both explainers.

**77. KernelSHAP with 6 features and 64 samples gives:**
A) Approximate values B) Exact Shapley values (all 2⁶ coalitions evaluated) C) Gradients D) LIME weights
> **B.**

**78. The Shapley "efficiency" property means:**
A) Fast to compute B) Attributions sum to f(x) − f(baseline) C) All features equal D) Only positive values
> **B.**

**79. LIME explains a prediction by:**
A) Exact game theory B) Fitting a weighted linear surrogate on perturbed samples near the instance C) Gradients D) Retraining the model
> **B.** The weights come from a kernel on distance to the original.

**80. Which blocks did LIME and SHAP rank top-2 for both CF and DAE?**
A) B0, B1 B) B2, B3 C) B4, B5, exactly the gap blocks D) B3, B5
> **C.**

**81. Share of |attribution| in the gap blocks (equal share = 33 %):**
A) CF ≈ 70 %, DAE ≈ 45 % B) CF 10 %, DAE 5 % C) Both 33 % D) CF 45 %, DAE 70 %
> **A.**

**82. If important blocks overlap the gap, confidence in the warning should be:**
A) Higher B) Lower: the decision rests on estimated, not measured, values C) Unchanged D) Exactly 50 %
> **B.** Route to manual review or wait for real readings.

**83. LIME vs SHAP — which is TRUE?**
A) LIME has Shapley guarantees B) SHAP has a game-theory basis (fair attribution); LIME is a local surrogate fit and can vary with sampling C) Both use gradients D) Neither is model-agnostic
> **B.** Both are model-agnostic.

---

## G. LLM handover note (Q5)

**84. The rule given to the LLM:**
A) Route all warnings to review B) If the two gap-handling methods disagree on the warning, route the engine for manual review C) Trust the DAE always D) Ignore gaps
> **B.**

**85. Which engines did the rule require for manual review?**
A) 9, 15, 36 B) 7, 12, 67 C) 13, 14 D) none
> **B.** The only engines with a CF/DAE disagreement.

**86. What was given to the LLM?**
A) Only the rule B) The missing (gap) intervals, the model results (scores, decisions, misses, false alerts, MAE) and the rule C) Raw sensor data D) Model weights
> **B.**

**87. Which LLM wrote the note?**
A) A local Ollama model B) Claude (Anthropic), from the saved `llm_prompt.txt` C) GPT D) No LLM
> **B.** The notebook then checks the note with code.

**88. How was rule compliance checked?**
A) By trusting the LLM B) Code finds each required engine in a sentence that also says "manual review" C) Word count D) Sentiment
> **B.**

**89. Why must reconstructed values be called "estimates"?**
A) Style B) They were never measured; presenting them as readings would overstate certainty in a safety decision C) Shorter text D) Required by Keras
> **B.**

**90. Purpose of the extra guardrail:**
A) Rewrite the note in style B) Guarantee the safety rule in code by appending missing routings or the estimate statement if the LLM leaves them out C) Translate the note D) Shorten it
> **B.**

**91. The quoted claim "Engine 7 … carry-forward warns (0.72) but reconstruction does not (0.12)" is supported by:**
A) CF 0.7168 warn, DAE 0.1157 no warn, disagree = True B) CF 0.12, DAE 0.72 C) Both warn D) Neither warns
> **A.**

**92. Why route disagreements to a human instead of picking the lower-MAE method?**
A) Humans are faster B) A disagreement shows the decision depends on unmeasured estimates; lower average MAE doesn't make a single window right C) The LLM said so D) MAE is unknown
> **B.**

---

## H. Quick-fire concept checks

**93.** Data leakage is → **using information from validation/test data (or the future) during training or preprocessing.**

**94.** Op determinism in TensorFlow (`enable_op_determinism`) → **makes GPU/CPU ops reproducible run-to-run.**

**95.** Dropout → **randomly zeroes units during training to reduce overfitting.**

**96.** Binary cross-entropy → **loss = −[y log p + (1−y) log(1−p)].**

**97.** Sigmoid output 0.549 at threshold 0.5 → **a warning, but barely: a borderline case.**

**98.** GRU vs LSTM → **GRU has 2 gates (reset, update) and no separate cell state; fewer parameters.**

**99.** Why the DAE is not "ground truth" → **it predicts the expected signal; real noise and short events in the gap are lost.**

**100.** One-line answer to the brief's question → **The DAE reconstructs better (MAE 0.385 vs 0.518), but with the RNN classifiers
both methods missed 0 warnings; the DAE's gain was fewer false alerts. Lower reconstruction error does not automatically mean fewer
missed warnings. It only matters for windows near the decision threshold, especially when the gap covers the most recent cycles.**
