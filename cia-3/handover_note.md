**Shift handover — engine early-warning status**

A logger drop-out removed 8 consecutive cycles of all 14 sensors in each listed window. The values inside those gaps are estimates (carry-forward or autoencoder reconstruction), not measurements; readings outside the gaps are measured.

**Manual review required (gap methods disagree):**
- Engine 7 goes to manual review: carry-forward warns (0.72) but reconstruction does not (0.12) for cycles 182-211, gap at cycles 195-202.
- Engine 12 goes to manual review: the methods disagreed in two windows (gaps at cycles 108-115 and 126-133); its latest window (137-166) warns under both.
- Engine 67 goes to manual review: carry-forward warns (0.79) but reconstruction does not (0.34) for cycles 232-261; its latest window (249-278) warns under both.

**Warning under both methods (latest window):** Engines 9, 12, 15, 36, 50, 54, 65, 66, 67, 86 and 91.

**No warning under either method:** Engines 13, 14, 20, 23, 37, 42, 48 and 78. Engine 37 is close to the threshold (0.45 / 0.49) — keep an eye on it.

**Context:** on test data the LSTM missed 0 of 14 true warnings with either gap method. Carry-forward produced 6 false alerts against 2 for reconstruction, and reconstruction error was lower (MAE 0.385 vs 0.518), but those reconstructed values are still estimates.
