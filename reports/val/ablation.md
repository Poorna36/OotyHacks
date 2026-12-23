# Stage B Ablation Table (Validation Split Only)

| Upgrade | Before (Stage A) | After | Decision | Reason |
|---|---|---|---|---|
| `audio_pooling_mean` | F1=0.8816, AUROC=0.8941 | F1=0.8751, AUROC=0.8220 | **REVERTED** | Did not beat max-pooling baseline on val macro-F1 |
| `audio_pooling_attention` | F1=0.8816, AUROC=0.8941 | F1=0.8815, AUROC=0.8511 | **REVERTED** | Did not beat max-pooling baseline on val macro-F1 |
| `image_logitnorm_head` | F1=0.8529, AUROC=0.8730 | F1=0.8491, AUROC=0.8625 | **REVERTED** | Did not improve image val macro-F1 over Stage A |
| `audio_relative_mahalanobis` | AUROC=0.8941 | AUROC=0.8962 | **REVERTED** | Gain under 0.5 pt (within noise); Stage A energy score kept |
