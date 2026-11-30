# Risk assessment (Low / Moderate / High)

Source of truth: `app/modules/risk/risk_rules_v1.json` (version `risk_rules_v1`). The rules file is loaded and validated at
startup; its SHA-256 is stored with every assessment, and the exact inputs are stored too, so any stored result can be
re-explained later. The pure function is `app/modules/risk/assess.py`.

**Status: heuristic, unvalidated prioritisation aid for clinician review. Not a diagnosis.** Only the two image-model
operating points are validated (on RFMiD, see `MODEL_CARD.md`). Everything else is a design choice of this prototype.

## How a tier is built

Each eye is assessed separately, then the patient takes the **worse assessed eye**.

1. **Image band** from the model's risk score and the two thresholds stored with that prediction:
   `I0` below the screening threshold, `I1` between the thresholds, `I2` at or above the max-F1 threshold.
2. **Clinical band** from points in four domains (each capped), then `C0` (fewer than 3 points), `C1` (3 to 5), `C2` (6 or more):

   | Domain | Cap | Items (points) |
   |---|---|---|
   | A. Ocular measurements | 4 | IOP > 21 mmHg (2), cup-to-disc ratio >= 0.6 (2), VA < 0.3 (2), VA < 0.5 (1), CDR difference between eyes > 0.2 (1) |
   | B. Systemic | 3 | diabetes (1), diabetes duration >= 10 years (1), hypertension (1) |
   | C. Symptoms | 3 | visual field loss (1), visual distortion (1), eye pain (1), blurred vision or floaters (1, counted once) |
   | D. Background | 3 | age >= 60 (1), family history of glaucoma / DR / AMD (1), previous glaucoma / AMD / DR (1) |

   Red flags force `C2`: IOP > 21 and CDR >= 0.6 in the same eye; VA < 0.3 in either eye; visual field loss together with
   IOP > 21 or CDR >= 0.6 in either eye.
3. **Combination matrix** (image band x clinical band):

   | | C0 | C1 | C2 |
   |---|---|---|---|
   | I0 | Low | Low | Moderate |
   | I1 | Moderate | Moderate | High |
   | I2 | High | High | High |

4. **Overrides:** an image the model flags as uncertain (`needs_review`) raises that eye to at least Moderate. An eye that
   could not be assessed but has a `C2` clinical band raises the patient to at least Moderate.

An eye with no usable image is "not assessed". If no eye is assessable the tier is `Incomplete`. Missing clinical data is
never imputed: it is listed as a data gap, and a Low result built on incomplete data carries a warning.

## Evidence labels

Every driver carries one label: `rfmid_validated`, `conventional_reference` (widely used clinical value, not validated as a
predictor here) or `heuristic` (design choice, not fitted to any data). The UI shows them as V / R / H.

## Relationship to trend analysis

The tier answers "how much attention now". Trend analysis (`TREND_ANALYSIS.md`) answers "is it changing between visits".
They are reported separately and trend analysis never changes a tier.
