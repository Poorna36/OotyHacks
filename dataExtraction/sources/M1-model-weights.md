# M1 — Model weights

| Owners | Step | Size (est.) | Key needed |
|---|---|---|---|
| B (audio models), C (vision models) | E10 — run **before the event** | ≈ 4 GB | HF token recommended |

All weights go under `models/` (`HF_HOME=models/hf`, `TORCH_HOME=models/torch`) so the laptop works offline. Each model gets a manifest row in `data/manifests/models.parquet`: `model_id, source, revision (commit SHA or release tag), files, bytes, sha256, licence, loaded_ok, vram_mb_fp16`.

| Model | Role | Source | Size (est.) | Runs on |
|---|---|---|---|---|
| **Perch 2.0** | Frozen audio encoder (1,536-d embeddings) + species logits (14,597 species incl. amphibians, mammals, insects); A/B against AnimalCLAP embeddings on frogs/mammals/insects | `bioacoustics-model-zoo`, which downloads on first use (source may be Kaggle Models; verify in E0) | ~0.1 GB | GPU or CPU |
| **BioCLIP 2** | Frozen image encoder + zero-shot taxonomy | Hugging Face `imageomics/bioclip-2` via `open_clip` (`hf-hub:imageomics/bioclip-2`) | ~1.7 GB | GPU fp16 |
| **MegaDetector** | Animal / person / vehicle boxes, empty-frame filter | Pytorch-Wildlife (MDv6) or the MDv5a release (verify which) | ~0.3 GB | GPU |
| **AnimalCLAP** | Taxonomy placement + traits for unfamiliar audio; also an A/B candidate as the main audio encoder (trained on the D10 data) | `risashinoda/animalclap` (`animalclap_epoch020.pth`, 619 MB, MIT) + code `github.com/dahlian00/AnimalCLAP` + base `laion/clap-htsat-unfused` | 0.62 GB + ~0.6 GB | GPU fp16 |
| **BioLingual** | A/B partner and fallback for AnimalCLAP | `davidrrobinson/BioLingual` via `transformers` | 0.62 GB | GPU fp16 |
| Traits table | Trait chips for AnimalCLAP | `species_traits.csv` from dataset `risashinoda/animalclap-dataset` | KB | — |
| SINR (stretch) | All-taxa species-range prior (replaces the bird-only BirdNET Geomodel; the main prior is GBIF density per class) | `github.com/elijahcole/sinr` (weights on Caltech Data) | small | CPU |

## Method
```bash
python -m ooty_data weights            # downloads all, records revisions
python -m ooty_data weights --smoke    # loads each on the RTX 5050 in fp16, one forward pass, records peak VRAM
```
- AnimalCLAP code is cloned at a pinned commit into `models/src/AnimalCLAP` (recorded in the manifest).
- Licences are read from each model card and recorded; nothing is redistributed.

## Checks
Every file present with matching size · revision recorded · `--smoke` passes for every model with peak VRAM < 7 GB (8 GB card, leave headroom for the API).
