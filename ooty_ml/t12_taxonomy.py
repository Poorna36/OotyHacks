"""T12 — Taxonomy placement (external vocabulary, hierarchical family->genus, BioCLIP 2 native prompts, nearest-prototype)."""

from __future__ import annotations

import json
import pickle
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from ooty_ml.config import MLConfig
from ooty_ml.encoders import l2_normalize, load_bioclip2, load_bioclip2_tokenizer, load_clap_model


def _build_external_vocab(cfg: MLConfig) -> tuple[dict[str, dict[str, str]], dict[str, list[str]]]:
    """Build split-independent taxonomy vocabulary from bronze/names/taxonomy_vocab.parquet (full iNat taxa)."""
    target_classes = {"Mammalia", "Amphibia", "Reptilia", "Squamata", "Testudines", "Insecta"}
    fam_lineage: dict[str, dict[str, str]] = {}
    fam_to_genera: dict[str, set[str]] = defaultdict(set)

    tv_p = cfg.data_cfg.bronze_dir / "names" / "taxonomy_vocab.parquet"
    if tv_p.exists():
        tdf = pd.read_parquet(tv_p).fillna("")
        for _, r in tdf.iterrows():
            cls = str(r["class"]).strip()
            fam = str(r["family"]).strip()
            gen = str(r["genus"]).strip()
            if not fam:
                continue
            if fam not in fam_lineage:
                fam_lineage[fam] = {
                    "kingdom": str(r.get("kingdom") or "Animalia"),
                    "phylum": str(r.get("phylum") or ("Arthropoda" if cls == "Insecta" else "Chordata")),
                    "class": cls,
                    "order": str(r.get("order") or "").strip(),
                    "family": fam,
                }
            if gen:
                fam_to_genera[fam].add(gen)
        return fam_lineage, {k: sorted(v) for k, v in fam_to_genera.items()}

    ac_p = cfg.data_cfg.bronze_dir / "animalclap" / "meta" / "all_metadata.csv"
    if ac_p.exists():
        df = pd.read_csv(ac_p, usecols=["class", "order", "family", "genus"], dtype=str, low_memory=False).fillna("")
        df = df[df["class"].isin(target_classes)]
        for _, r in df.drop_duplicates(["family", "genus"]).iterrows():
            fam = str(r["family"]).strip()
            gen = str(r["genus"]).strip()
            if fam:
                if fam not in fam_lineage:
                    fam_lineage[fam] = {
                        "kingdom": "Animalia",
                        "phylum": "Arthropoda" if r["class"] == "Insecta" else "Chordata",
                        "class": "Reptilia" if r["class"] in ("Squamata", "Testudines") else str(r["class"]),
                        "order": str(r["order"]).strip(),
                        "family": fam,
                    }
                if gen:
                    fam_to_genera[fam].add(gen)

    return fam_lineage, {k: sorted(v) for k, v in fam_to_genera.items()}


def _encode_clap_texts(mod: Any, proc: Any, texts: list[str], dev: str) -> np.ndarray:
    chunks = []
    for s in range(0, len(texts), 64):
        inp = proc(text=texts[s : s + 64], padding=True, truncation=True, return_tensors="pt")
        inp = {k: v.to(dev) for k, v in inp.items() if torch.is_tensor(v)}
        with torch.no_grad():
            tf = mod.get_text_features(**inp)
            if hasattr(tf, "pooler_output"):
                tf = tf.pooler_output
            chunks.append(l2_normalize(tf.float().cpu().numpy()))
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 512), dtype=np.float32)


def _encode_bioclip_prompts(b2: Any, tok: Any, prompts_per_taxon: list[list[str]], dev: str) -> np.ndarray:
    """Encode multiple prompt templates per taxon and L2-normalize their average."""
    n_t = len(prompts_per_taxon)
    if n_t == 0:
        return np.zeros((0, 768), dtype=np.float32)
    flat = [p for plist in prompts_per_taxon for p in plist]
    n_tpl = len(prompts_per_taxon[0])
    vecs = []
    for s in range(0, len(flat), 128):
        t_tok = tok(flat[s : s + 128]).to(dev)
        with torch.no_grad():
            e = b2.encode_text(t_tok).float().cpu().numpy()
        vecs.append(l2_normalize(e))
    all_v = np.concatenate(vecs, axis=0).reshape(n_t, n_tpl, -1).mean(axis=1)
    return l2_normalize(all_v)


def _hierarchical_eval(
    E_vu: np.ndarray,
    true_f: list[str],
    true_g: list[str],
    families: list[str],
    fam_emb: np.ndarray,
    genera: list[str],
    gen_emb: np.ndarray,
    fam_to_genera: dict[str, list[str]],
) -> dict[str, float]:
    """Evaluate hierarchical placement: family top-1/top-3, then genus within predicted family."""
    sim_f = E_vu @ fam_emb.T
    sim_g = E_vu @ gen_emb.T
    gen_to_i = {g: i for i, g in enumerate(genera)}

    t1_f, t3_f, t1_g = [], [], []
    for j in range(len(E_vu)):
        ord_f = np.argsort(-sim_f[j])
        pred_f1 = families[int(ord_f[0])]
        preds_f3 = [families[int(k)] for k in ord_f[:3]]
        if true_f[j]:
            t1_f.append(1.0 if pred_f1 == true_f[j] else 0.0)
            t3_f.append(1.0 if true_f[j] in preds_f3 else 0.0)
        if true_g[j]:
            cand_g = [g for g in fam_to_genera.get(pred_f1, []) if g in gen_to_i]
            if cand_g:
                best_g = max(cand_g, key=lambda g: float(sim_g[j, gen_to_i[g]]))
            else:
                best_g = genera[int(np.argmax(sim_g[j]))]
            t1_g.append(1.0 if best_g == true_g[j] else 0.0)
    return {
        "family_top1": round(float(np.mean(t1_f)) if t1_f else 0.0, 4),
        "family_top3": round(float(np.mean(t3_f)) if t3_f else 0.0, 4),
        "genus_top1": round(float(np.mean(t1_g)) if t1_g else 0.0, 4),
    }


def _train_family_prototypes(
    X: np.ndarray,
    df: pd.DataFrame,
    tr_mask: pd.Series,
    rank_col: str,
) -> tuple[list[str], np.ndarray]:
    """Compute L2-normalized class-mean prototypes from train known embeddings."""
    sub = df[tr_mask & (df[rank_col].astype(str) != "")]
    labels = sorted(sub[rank_col].astype(str).unique().tolist())
    vecs = []
    for lbl in labels:
        idx = sub.index[sub[rank_col].astype(str) == lbl].values
        v = X[idx].mean(axis=0)
        vecs.append(v / max(np.linalg.norm(v), 1e-12))
    return labels, np.stack(vecs) if vecs else np.zeros((0, X.shape[1]), dtype=np.float32)


def run_t12_taxonomy(cfg: MLConfig) -> dict[str, Any]:
    """T12: Split-independent external vocab, BioCLIP 2 native prompts, hierarchical family->genus, + nearest-proto."""
    tax_dir = cfg.ml_models_dir / "taxonomy"
    tax_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    fam_lineage, fam_to_genera = _build_external_vocab(cfg)
    ext_families = sorted(fam_lineage.keys())
    ext_genera = sorted({g for gs in fam_to_genera.values() for g in gs})

    # 1. Audio taxonomy placement on val_unknowns (BioLingual vs AnimalCLAP vs train Perch family-proto)
    clap_idx = pd.read_parquet(cfg.emb_dir / "audio_clap_index.parquet")
    aud_silver = pd.read_parquet(cfg.silver_dir / "media_audio.parquet")[["item_id", "family", "genus"]].drop_duplicates("item_id")
    clap_m = clap_idx.merge(aud_silver, on="item_id", how="left").fillna("")

    aud_fams = sorted([f for f in ext_families if fam_lineage[f]["class"] in ("Amphibia", "Mammalia", "Insecta")])

    vu_mask = (clap_m["role"] == "val_unknown") & (clap_m["split"] == "val")
    true_f_a = clap_m.loc[vu_mask, "family"].tolist()
    true_g_a = clap_m.loc[vu_mask, "genus"].tolist()
    aud_fam_set = set(aud_fams)
    aud_gen_set = {g for f in aud_fams for g in fam_to_genera.get(f, [])}
    aud_vu_cov = {
        "family_coverage": round(sum(1 for f in true_f_a if f in aud_fam_set) / max(1, len(true_f_a)), 4),
        "genus_coverage": round(sum(1 for g in true_g_a if g in aud_gen_set) / max(1, len(true_g_a)), 4),
    }

    ab_tax: dict[str, Any] = {}
    for name in ("biolingual", "animalclap"):
        emb = np.load(cfg.emb_dir / f"audio_{name}.f16.npy").astype(np.float32)
        mod, proc = load_clap_model(cfg.pretrained_dir, which=name, device=dev)
        f_tpls = [f"wildlife sound of family {f}" for f in aud_fams]
        f_tpls2 = [f"animal call of {fam_lineage[f]['class']} {f}" for f in aud_fams]
        fam_emb = l2_normalize(0.5 * _encode_clap_texts(mod, proc, f_tpls, dev) + 0.5 * _encode_clap_texts(mod, proc, f_tpls2, dev))
        E_vu_c = l2_normalize(emb[vu_mask.values])
        pred_fams = {aud_fams[int(np.argmax(E_vu_c[j] @ fam_emb.T))] for j in range(len(E_vu_c))}
        cand_gens = sorted({g for f in pred_fams for g in fam_to_genera.get(f, [])})
        gen_emb = _encode_clap_texts(mod, proc, [f"wildlife sound of genus {g}" for g in cand_gens], dev)
        del mod
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        ab_tax[name] = _hierarchical_eval(
            E_vu_c,
            true_f_a,
            true_g_a,
            aud_fams,
            fam_emb,
            cand_gens,
            gen_emb,
            fam_to_genera,
        )

    # Nearest-prototype baseline on train Perch embeddings
    aud_win = pd.read_parquet(cfg.gold_labels_dir / "audio_labels_clean.parquet")
    aud_win_m = aud_win.merge(aud_silver, on="item_id", how="left").fillna("")
    X_perch = np.load(cfg.emb_dir / "audio_perch.f16.npy").astype(np.float32)
    tr_p_m = (aud_win_m["role"] == "known") & (aud_win_m["split"] == "train") & aud_win_m["keep_chunk"]
    pf_labels, pf_vecs = _train_family_prototypes(X_perch, aud_win_m, tr_p_m, "family")
    pg_labels, pg_vecs = _train_family_prototypes(X_perch, aud_win_m, tr_p_m, "genus")
    vu_p = aud_win_m[(aud_win_m["role"] == "val_unknown") & (aud_win_m["split"] == "val")]
    vu_p_ids = vu_p["item_id"].unique().tolist()
    E_vu_p = np.stack([l2_normalize(X_perch[vu_p.index[vu_p["item_id"] == iid].values].mean(axis=0, keepdims=True))[0] for iid in vu_p_ids])
    tf_p = [vu_p[vu_p["item_id"] == iid]["family"].iloc[0] for iid in vu_p_ids]
    tg_p = [vu_p[vu_p["item_id"] == iid]["genus"].iloc[0] for iid in vu_p_ids]
    ab_tax["perch_train_proto"] = _hierarchical_eval(E_vu_p, tf_p, tg_p, pf_labels, pf_vecs, pg_labels, pg_vecs, fam_to_genera)

    # Pick BioLingual over AnimalCLAP for zero-shot (no pretrain leakage), or perch_train_proto if higher family_top3
    winner_a = max(("biolingual", "perch_train_proto"), key=lambda k: (ab_tax[k]["family_top3"], ab_tax[k]["family_top1"]))
    mod_w, proc_w = load_clap_model(cfg.pretrained_dir, which="biolingual", device=dev)
    w_fam_emb = l2_normalize(
        0.5 * _encode_clap_texts(mod_w, proc_w, [f"wildlife sound of family {f}" for f in aud_fams], dev)
        + 0.5 * _encode_clap_texts(mod_w, proc_w, [f"animal call of {fam_lineage[f]['class']} {f}" for f in aud_fams], dev)
    )
    del mod_w
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    torch.save(
        {"winner": winner_a, "families": aud_fams, "fam_emb": w_fam_emb, "fam_to_genera": fam_to_genera},
        tax_dir / "audio_taxonomy.pt",
    )

    # 2. Image BioCLIP 2 native prompts (Animalia Phylum Class Order Family) vs train BioCLIP2 family-proto
    img_idx = pd.read_parquet(cfg.gold_labels_dir / "image_labels_clean.parquet")
    img_silver = pd.read_parquet(cfg.silver_dir / "media_images.parquet")[["item_id", "family", "genus"]].drop_duplicates("item_id")
    img_m = img_idx.merge(img_silver, on="item_id", how="left").fillna("")
    X_img = np.load(cfg.emb_dir / "img_bioclip.f16.npy").astype(np.float32)

    img_fams = sorted([f for f in ext_families if fam_lineage[f]["class"] in ("Mammalia", "Amphibia", "Reptilia")])
    vu_i = (img_m["role"] == "val_unknown") & (img_m["split"] == "val") & (img_m["family"] != "")
    E_vu_i = l2_normalize(X_img[vu_i.values])
    tf_i = img_m.loc[vu_i, "family"].tolist()
    tg_i = img_m.loc[vu_i, "genus"].tolist()
    img_fam_set = set(img_fams)
    img_gen_set = {g for f in img_fams for g in fam_to_genera.get(f, [])}
    img_vu_cov = {
        "family_coverage": round(sum(1 for f in tf_i if f in img_fam_set) / max(1, len(tf_i)), 4),
        "genus_coverage": round(sum(1 for g in tg_i if g in img_gen_set) / max(1, len(tg_i)), 4),
    }

    b2, _ = load_bioclip2(cfg.pretrained_dir, device=dev)
    tok = load_bioclip2_tokenizer()
    fam_prompts = []
    for f in img_fams:
        lin = fam_lineage[f]
        rank_str = " ".join(x for x in (lin["kingdom"], lin["phylum"], lin["class"], lin["order"], f) if x)
        fam_prompts.append([f"a photo of {rank_str}", f"a photo of {f}", f"wildlife camera trap photo of {f}"])
    i_fam_emb = _encode_bioclip_prompts(b2, tok, fam_prompts, dev)
    pred_fams_i = {img_fams[int(np.argmax(E_vu_i[j] @ i_fam_emb.T))] for j in range(len(E_vu_i))}
    img_gens = sorted({g for f in pred_fams_i for g in fam_to_genera.get(f, [])})
    gen_prompts = [[f"a photo of {g}", f"wildlife photo of {g}"] for g in img_gens]
    i_gen_emb = _encode_bioclip_prompts(b2, tok, gen_prompts, dev)
    del b2
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    bioclip_zs = _hierarchical_eval(E_vu_i, tf_i, tg_i, img_fams, i_fam_emb, img_gens, i_gen_emb, fam_to_genera)

    # Nearest-prototype baseline on train BioCLIP 2 embeddings
    tr_i_m = (img_m["role"] == "known") & (img_m["split"] == "train") & (~img_m["reclassified_noise"])
    ipf_labels, ipf_vecs = _train_family_prototypes(X_img, img_m, tr_i_m, "family")
    ipg_labels, ipg_vecs = _train_family_prototypes(X_img, img_m, tr_i_m, "genus")
    bioclip_proto = _hierarchical_eval(E_vu_i, tf_i, tg_i, ipf_labels, ipf_vecs, ipg_labels, ipg_vecs, fam_to_genera)

    winner_i = "bioclip2_native_zs" if bioclip_zs["family_top3"] >= bioclip_proto["family_top3"] else "bioclip2_train_proto"
    torch.save(
        {
            "winner": winner_i,
            "families": img_fams,
            "fam_emb": i_fam_emb,
            "genera": img_gens,
            "gen_emb": i_gen_emb,
            "fam_to_genera": fam_to_genera,
        },
        tax_dir / "image_taxonomy.pt",
    )

    # 3. Traits linear probe on BioLingual embeddings
    traits_path = cfg.data_cfg.bronze_dir / "animalclap" / "meta" / "species_traits.csv"
    traits_acc = None
    if traits_path.exists():
        tdf = pd.read_csv(traits_path, dtype=str).fillna("")
        if "scientific_name" in tdf.columns:
            trait_col = next((c for c in ("activity_pattern", "habitat", "diet", "class") if c in tdf.columns), None)
            if trait_col:
                tmap = {str(r["scientific_name"]).lower(): str(r[trait_col]) for _, r in tdf.iterrows() if str(r[trait_col]).strip()}
                emb_w = np.load(cfg.emb_dir / "audio_biolingual.f16.npy").astype(np.float32)
                tr_m = (clap_m["role"] == "known") & (clap_m["split"] == "train")
                va_m = (clap_m["role"] == "known") & (clap_m["split"] == "val")
                y_tr_t = [tmap.get(str(s).lower(), "") for s in clap_m.loc[tr_m, "scientific_name"]]
                y_va_t = [tmap.get(str(s).lower(), "") for s in clap_m.loc[va_m, "scientific_name"]]
                keep_tr = [k for k, v in enumerate(y_tr_t) if v]
                keep_va = [k for k, v in enumerate(y_va_t) if v]
                if len(keep_tr) >= 20 and len(keep_va) >= 5 and len({y_tr_t[k] for k in keep_tr}) >= 2:
                    probe = LogisticRegression(max_iter=500, random_state=cfg.seed)
                    probe.fit(emb_w[tr_m.values][keep_tr], [y_tr_t[k] for k in keep_tr])
                    traits_acc = round(float(probe.score(emb_w[va_m.values][keep_va], [y_va_t[k] for k in keep_va])), 4)
                    with (tax_dir / "traits_probe.pkl").open("wb") as f:
                        pickle.dump({"probe": probe, "trait_col": trait_col}, f)

    res = {
        "external_vocab_families": len(ext_families),
        "external_vocab_genera": len(ext_genera),
        "audio_val_unknown_vocab_coverage": aud_vu_cov,
        "image_val_unknown_vocab_coverage": img_vu_cov,
        "audio_ab": ab_tax,
        "audio_winner": winner_a,
        "image_ab": {"bioclip2_native_zs": bioclip_zs, "bioclip2_train_proto": bioclip_proto},
        "image_winner": winner_i,
        "traits_probe_val_acc": traits_acc,
    }
    (cfg.val_reports_dir / "t12_taxonomy.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res
