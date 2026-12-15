# CIA-3 Explained Simply

This guide explains, in plain words, what the notebook `CIA3_CMAPSS_Gap_Handling.ipynb` does and what the results mean.
If a word looks technical, check the **Glossary** at the end.

---

## 1. The story in one minute

- Jet engines have sensors (temperature, pressure, speed…). As an engine wears out, the readings slowly change.
- The team wants a **warning** when an engine has **30 or fewer flights left** before it fails.
- Sometimes the recording device **loses a few readings in a row**. That leaves a hole in the data.
- Two ways to fill the hole:
  1. **Carry-forward**: copy the last reading we have into the hole. (Like assuming today's weather = yesterday's.)
  2. **Autoencoder**: a small neural network that has learned what sensor data usually looks like, and makes a smart guess
     using the readings **before and after** the hole.
- **The big question:** which method causes **fewer missed warnings**? (A missed warning = a nearly-broken engine labelled "fine".
  That's the dangerous mistake.)

**Short answer from our results:** the autoencoder makes better guesses, but with the RNN/LSTM models **both methods missed
zero warnings**. The autoencoder's real benefit was **fewer false alarms**.

---

## 2. The data (notebook sections 0–1)

### What the dataset is
- NASA's **C-MAPSS** data: computer-simulated jet engines run until they break.
- We used **FD001** only (the simplest part: one flight condition, one type of fault).
- 100 engines. Each row = one flight ("cycle") with 21 sensor readings.

### Remaining Useful Life (RUL)
RUL = **how many flights the engine has left**.
Example: an engine fails at flight 200. At flight 170 its RUL is 30.

We used the training file because every engine in it runs until it breaks, so we know the RUL at every flight.

### Splitting the engines (done first, on purpose)
- Engines were shuffled (seed 42 = a fixed random shuffle, so it's the same every run).
- **60 engines for training, 20 for validation (tuning), 20 for testing.**
- **Why split by engine first?** If one engine's data appears in both training and testing, the model is basically seeing the answers
  before the exam. That's called **data leakage**. Splitting by engine prevents it.

### Choosing sensors
- 7 sensors never really change, so they tell us nothing. We dropped them.
- **14 sensors kept**, always in the same order.
- Each sensor was **rescaled** so they're comparable. (Otherwise a sensor reading 9,000 would drown out one reading 8.)
  The rescaling numbers came from training engines only.

### Windows (small chunks of history)
- A **window** = 30 flights in a row × 14 sensors. Think of it as a 30-row table.
- **Label:** if the engine has **≤ 30 flights left at the end of the window** → "Early warning" (1), otherwise "Normal" (0).
- We picked at most **600 windows**: **360 train, 120 validation, 120 test.**

| | Windows | Warnings | Normal |
|---|---|---|---|
| Train | 360 | 59 | 301 |
| Validation | 120 | 27 | 93 |
| Test | 120 | 14 | 106 |

Warnings are rare (about 1 in 6), so during training we told the models that **warning mistakes count about 5× more**
(this is called **class weights**). Otherwise a model could just say "Normal" every time and still look good.

---

## 3. Q2: Filling the hole (carry-forward vs autoencoder)

### Making the hole
- In each window we deleted **8 flights in a row, for all 14 sensors** (like the recorder switching off for a while).
- The hole never starts at the very first flight, because carry-forward needs at least one earlier reading to copy.
- The hole can reach the **last** flight in the window (the hardest case).
- **Both methods filled exactly the same holes**, so the comparison is fair.

### Method 1: Carry-forward
Copy the last real reading into all 8 missing spots → a **flat line**. Simple, but it ignores trends and ignores what comes after the hole.

### Method 2: Denoising autoencoder (DAE)
- An **autoencoder** is a network that learns to rebuild its input. It squeezes the data through a narrow middle part, so it has to
  learn the *patterns* instead of memorising.
- **Denoising** means we deliberately **damage** the input (cut a hole + add a bit of random noise) and train it to give back the
  **clean original**. It's like practising by repairing broken pictures.
- We also gave it a **mask**: a yes/no flag for each flight saying "this one is missing". That way it knows which values are holes.
- It reads the window **forwards and backwards**, so it can use readings on **both sides** of the hole.
- Training data: only the 360 training windows, each copied 10 times with a different hole position (more practice, same data).
- At the end, **real readings are kept as they are**. Only the 8 missing spots get the autoencoder's guess.

### How we scored the guesses
**MAE (mean absolute error)** = on average, how far the guess is from the true value. **Lower is better.**
We only measured the **8 missing flights** (the real readings are identical for every method, so including them would hide the difference).

| Method | Error (lower = better) |
|---|---|
| Carry-forward | 0.518 |
| **Autoencoder** | **0.385** (about 26 % better) |
| Straight line between neighbours (extra) | 0.472 |

- The autoencoder was better on **all 14 sensors** and on **99 % of the 120 test windows**.
- A statistics test (Wilcoxon) says this difference is definitely not luck.

### The example plot
Engine 13, sensor s17:
- The real readings jump up and down (390 ↔ 395).
- Carry-forward draws a flat line at 395.
- The autoencoder draws a smooth line around 393. It gets the **general level** right but **can't recreate the random jumps**.

**Lesson:** a filled-in value is a **guess (estimate)**, not a real reading. It's always smoother than reality.

---

## 4. Q3: Warning models (SimpleRNN and LSTM)

### The two models
Both read the 30 flights one by one, in order, and output a number from 0 to 1 = "how likely this is a warning".
**0.5 or more → warning.**

- **SimpleRNN**: has a short memory. Things from many steps ago fade away.
- **LSTM**: a smarter version with "gates" that decide what to remember and what to forget, so it keeps important information longer.

Each model was **trained once** on clean (no-hole) windows. Then the **same model** was tested on three versions of the test windows:
1. clean (no hole),
2. hole filled by carry-forward,
3. hole filled by the autoencoder.

Only the input changes, so any difference comes from the filling method.

### Two kinds of mistakes
- **Missed warning**: engine really is close to failure, model says "fine". ❌ Dangerous.
- **False alert**: engine is fine, model says "warning". ⚠️ Annoying and costly, but safe.

### Results (14 real warnings in the test set)

| Model | Input | Missed warnings | False alerts |
|---|---|---|---|
| SimpleRNN | clean | 0 | 6 |
| SimpleRNN | carry-forward | 0 | 7 |
| SimpleRNN | autoencoder | 0 | **5** |
| LSTM | clean | 0 | 4 |
| LSTM | carry-forward | 0 | 6 |
| LSTM | autoencoder | 0 | **2** |

### So does the better filler miss fewer warnings?
**No. It's a tie: both missed 0.** The better filler gave **fewer false alerts** instead. Why?

1. **Real warning windows mostly score far above 0.5 (often 0.94–0.99).** A hole of 8 flights can't drag them all the way below 0.5.
   Only "borderline" windows near 0.5 can flip.
2. **Where the hole is matters more than how big the error is.** Holes covering the **most recent flights** moved the score
   about 1.5–3× more than holes in the middle. The latest flights say the most about how close the engine is to failing.
3. **Every disagreement looked the same.** In all 4 windows where the two methods gave different answers, **carry-forward said
   "warning", the autoencoder said "fine", and the truth was "fine"** (37–52 flights left). Repeating one reading 8 times can look
   like the engine is stuck in a bad state, which tips borderline windows into a false alarm.
4. **The image model (Q4) was more sensitive to holes.** There, carry-forward missed 4 warnings and the autoencoder missed 2.

**Simple takeaway:** "better guesses" (lower MAE) and "fewer missed warnings" are **not the same thing**. A better guess only
helps when the decision is close to the 0.5 line. You have to test the final decision, not just the guess.

---

## 5. Q4: Pictures, attention maps and explanations

### 5.1 Turning windows into pictures
- Each window became a **160 × 160 picture**: **rows = the 14 sensors** (same order always), **columns = the 30 flights** (time goes left → right).
- Colour = value (dark blue = low, yellow = high). The colour range was fixed using **training data only**, so the same colour
  always means the same value in every picture.
- Each reading stays a sharp rectangle (no blurring).

### 5.2 The picture model (MobileNetV2)
- **MobileNetV2** is a well-known image network already trained on millions of everyday photos.
- We **froze** it (didn't change it) and only trained a tiny last layer that answers "warning or not?".
  Reusing a trained model like this is called **transfer learning**. It's like hiring someone experienced and only teaching them the last step.
- Results: clean 0 missed, **carry-forward 4 missed**, **autoencoder 2 missed**.

### 5.3 Grad-CAM (where is the model looking?)
- **Grad-CAM** draws a heat overlay on the picture showing **which areas pushed the model towards "warning"**. Red = important.
- We used the same "warning" target for the carry-forward picture and the autoencoder picture of the same window, then compared them.
- We measured **how much of the red falls inside the hole**. If attention were spread evenly, about 27 % would land there.
  - Across all test windows: carry-forward 16.5 %, autoencoder 21 %. **Both below 27 %**, so the picture model mostly looked
    *outside* the hole. A flat carry-forward band gives it little to look at.
- Limitation: Grad-CAM's map is only 5 × 5 squares, so each square covers about 6 flights. It's blurry in time.

### 5.4 Which window did we explain?
The brief says: pick a window where the **LSTM changes its decision** between carry-forward and autoencoder.
4 windows changed; we took the one with the biggest change:

- **Window #24, engine 12, flights 104–133.** Truth: 37 flights left → **Normal**.
- The hole = **the last 8 flights** (126–133).
- LSTM score: clean 0.549, **carry-forward 0.775 → warning**, **autoencoder 0.154 → no warning**.

### 5.5 LIME and SHAP (which parts of time mattered?)
We cut the 30 flights into **6 blocks of 5 flights** (B0 … B5). The hole sits in **B4 and B5**.

Both tools answer: *"how much did each block push the LSTM's score up or down?"*
They test this by "switching off" blocks (replacing them with average values) and watching how the score changes.

- **SHAP**: tries **every possible combination** of blocks on/off (64 combinations) and shares out the credit fairly,
  like splitting a team prize based on how much each player helped.
- **LIME**: tries 1,000 random combinations and fits a simple straight-line model to see which blocks matter most.

**Results:**

| Filling method | Tool | Most important blocks | Inside the hole? | % of importance in hole blocks |
|---|---|---|---|---|
| Carry-forward | SHAP | B5, B4 | ✅ yes | 72 % |
| Carry-forward | LIME | B5, B4 | ✅ yes | 69 % |
| Autoencoder | SHAP | B5, B4 | ✅ yes | 45 % |
| Autoencoder | LIME | B5, B4 | ✅ yes | 46 % |

(The hole is 2 of 6 blocks = 33 %, so anything well above 33 % means "the hole mattered a lot".)

### The answer to "did the important blocks overlap the hole, and what does that mean?"
**Yes, completely.** Both tools, for both methods, say the **hole blocks were the most important**.

That means the warning was based mostly on **guessed values, not real readings**. Two reasonable guesses gave **opposite answers**,
and even the clean score (0.549) was right on the edge. So **we should not trust this warning much**. The right action is to
**send it for a human check** (manual review) or wait for real readings. (In truth this engine was fine, so the carry-forward warning
was a false alarm.)

---

## 6. Q5: The handover note (written by an LLM)

### What we gave the LLM
- **The rule:** *"If the two gap-handling methods disagree on the warning, route the engine for manual review."*
- **The missing intervals:** which flights were lost in each window.
- **The model results:** each engine's carry-forward and autoencoder scores, whether they agree, plus the overall missed/false-alert counts.
- The fact that filled-in values are **estimates**.

All of this is saved in `llm_prompt.txt`. Claude (an AI model by Anthropic) read it and wrote `handover_note.md`.

### The checks (done by code, not by opinion)
1. **Did it follow the rule?** The engines where the methods disagree are **7, 12 and 67**. The code checked that each one is
   mentioned in a sentence that says "manual review". **✅ Yes**, all three, and no extra engines.
2. **Did it call the filled values "estimates"?** **✅ Yes:** *"The values inside those gaps are estimates (carry-forward or
   autoencoder reconstruction), not measurements; readings outside the gaps are measured."*
3. **Safety net (extra):** if the LLM had forgotten something, the code would add the missing line automatically. The rule
   shouldn't depend only on an AI remembering it. Nothing needed adding.

### One claim checked against the results
> *"Engine 7 goes to manual review: carry-forward warns (0.72) but reconstruction does not (0.12) for cycles 182-211, gap at cycles 195-202."*

| Engine | Flights | Hole | Carry-forward score | Warns? | Autoencoder score | Warns? | Disagree? |
|---|---|---|---|---|---|---|---|
| 7 | 182–211 | 195–202 | 0.7168 | Yes | 0.1157 | No | **Yes** |

0.7168 ≈ 0.72 and 0.1157 ≈ 0.12, and the methods disagree, so manual review is correct. **The claim is supported.**

---

## 7. Extra things added (beyond what the brief asked)
- A plot of sensors drifting as an engine wears out.
- A third filling method (straight line) for comparison.
- Errors per sensor in real units, plus a statistics test.
- Extra scores (recall, precision, AUC) and bar charts.
- Analysis of *where* the hole was and how much scores moved.
- Picture-model results and Grad-CAM on more windows.
- The code safety net for the LLM note.
- Built-in checks (no engine in two splits, max 600 windows, real readings never changed).

## 8. Honest limitations
- Only **14 real warnings** in the test set, so "0 vs 0 missed" could change with more data.
- We only tested one hole size (8 flights).
- The warning models only learned from clean data (as the brief said).
- Grad-CAM is blurry in time (5 × 5 map).
- The LLM checks look for specific words; they're simple, not deep understanding.

## 9. Numbers to remember

| What | Value |
|---|---|
| Engines (train / val / test) | 60 / 20 / 20 |
| Windows (train / val / test) | 360 / 120 / 120 |
| Real warnings in test | 14 |
| Window / hole / block size | 30 / 8 / 5 flights |
| Sensors used | 14 (7 useless ones dropped) |
| Guess error: carry-forward vs autoencoder | 0.518 vs 0.385 |
| LSTM missed / false alerts (clean, CF, AE) | 0/4, 0/6, 0/2 |
| SimpleRNN missed / false alerts | 0/6, 0/7, 0/5 |
| Picture model missed (clean, CF, AE) | 0, 4, 2 |
| Windows where the methods disagree | 4 (all CF false alarms) |
| Explained window | #24, engine 12, hole at flights 126–133, 37 flights left |
| Importance inside the hole | CF ≈ 70 %, AE ≈ 45 % (even share = 33 %) |
| Engines sent to manual review | 7, 12, 67 |

---

## Glossary (simple meanings)

| Word | Simple meaning |
|---|---|
| **Cycle** | One flight of the engine |
| **RUL** | Remaining Useful Life: flights left before failure |
| **Window** | A chunk of 30 flights in a row |
| **Label** | The correct answer for a window (warning or normal) |
| **Train / validation / test** | Data to learn from / data to tune with / data for the final exam |
| **Data leakage** | The model accidentally seeing test information during training (cheating) |
| **Seed** | A fixed number that makes "random" choices the same every run |
| **Scaling (z-score)** | Rescaling sensors so they're comparable |
| **Gap / mask** | The missing readings / a flag marking which readings are missing |
| **Carry-forward** | Fill missing values by copying the last real one |
| **Autoencoder** | A network that learns to rebuild its input from a compressed version |
| **Denoising** | Training on damaged inputs so the model learns to repair them |
| **MAE** | Average size of the error; lower is better |
| **RNN / SimpleRNN** | A model that reads data step by step with a short memory |
| **LSTM** | An RNN with gates for longer memory |
| **Threshold (0.5)** | Score cut-off: at or above = warning |
| **Missed warning (false negative)** | Real warning the model missed |
| **False alert (false positive)** | Warning raised for a healthy engine |
| **Recall** | Share of real warnings caught |
| **Precision** | Share of raised warnings that were real |
| **AUC** | How well the model ranks warnings above normals (1.0 = perfect) |
| **Class weights** | Making mistakes on the rare class count more during training |
| **Transfer learning** | Reusing a model trained on another task |
| **Frozen** | Part of a model that isn't changed during training |
| **Grad-CAM** | Heat map of where an image model "looked" |
| **LIME** | Explains one prediction by testing small changes and fitting a simple model |
| **SHAP** | Explains one prediction by fairly sharing credit among parts (from game theory) |
| **LLM** | Large Language Model, an AI that writes text (here: Claude) |
| **Guardrail** | A code check that enforces a rule no matter what the AI writes |
