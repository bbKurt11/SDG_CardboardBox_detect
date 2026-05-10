# Q1 / Q2 — Qualitative overlay references

These are not regenerated charts. They point to existing prediction overlays.

## Q1 — Five-panel apple-to-apple comparison
Source: `06_Raw_Output/predict_yolo2/_compare_intersection_40/`
Contents: 40 panels, each panel shows the same test image overlaid by 5 model predictions
side by side (realonly_fair / noaug / noultaug / hybrid_v1 / hybrid_v2).

Recommended picks for README / blog (one per category):
- one clean image showing hybrid_v1 false positives vs hybrid_v2 clean output
- one stain image where hybrid_v2 hits and noultaug misses
- one puncture image where most models agree
- one both-defect image where hybrid_v2 hits both classes

## Q2 — Hybrid_v1 false-positive failure cases
Source: `06_Raw_Output/predict_yolo2/production_v1_hybrid/`
Pick 3-4 clean images where hybrid_v1 fires multiple Stain/Puncture boxes
on plain cardboard texture, with the same image from hybrid_v2 prediction
(which fires nothing) for contrast.

## Q3 — Stain shader iteration (optional)
Three columns: smoke_v1 synthetic stain | production synthetic stain | real stain photo.
Sources:
- smoke_v1 synthetic: `06_Raw_Output/qa_visualization/yolo2/` (early run before 04-18 reshader)
  -- requires looking up commit history
- production synthetic: same folder, post-04-18
- real stain: `01_Assets/real_refs/0408/stain/`
