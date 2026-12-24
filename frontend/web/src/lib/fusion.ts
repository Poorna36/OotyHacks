// Browser copy of frontendDocs/05-fusion-and-buckets.md. Change the doc first, then this and the Python side.
import type { Bucket, ModalityOpinion, Reason, Thresholds } from './types';

export interface Opinion { b: number[]; u: number }
export interface FusedResult {
  bucket: Bucket; reason: Reason; conflict: number; uncertainty: number; novelty: number; p_noise: number;
  weights: number[]; top: { key: string; p: number }[]; co_occurrence_hint: boolean;
}

export const clip01 = (x: number) => Math.min(1, Math.max(0, x));
export const reliability = (m: Pick<ModalityOpinion, 'present' | 'quality' | 'energy_norm'>, lambda: number) =>
  m.present ? clip01(m.quality * (1 - lambda * m.energy_norm)) : 0;

/** §3: subjective opinion from Dirichlet evidence over the union class space. */
export function opinion(evidence: number[], weight: number): Opinion {
  const scaled = evidence.map((e) => e * weight);
  const s = scaled.reduce((a, e) => a + e + 1, 0);
  return { b: scaled.map((e) => e / s), u: scaled.length / s };
}

/** §4: reduced Dempster rule. */
export function combine(x: Opinion, y: Opinion): { out: Opinion; conflict: number } {
  const sumY = y.b.reduce((a, v) => a + v, 0);
  const conflict = x.b.reduce((a, v, i) => a + v * (sumY - (y.b[i] ?? 0)), 0);
  const norm = Math.max(1 - conflict, 1e-6);
  return {
    conflict,
    out: { b: x.b.map((v, k) => (v * (y.b[k] ?? 0) + v * y.u + (y.b[k] ?? 0) * x.u) / norm), u: (x.u * y.u) / norm },
  };
}

/** §2–§6. `mods` must be in fixed order: audio, image, tabular (absent ones may be omitted). */
export function decide(mods: ModalityOpinion[], lambda: number, th: Thresholds): FusedResult {
  // §3: a modality with w_m = 0 "changes nothing when combined". Its classes must therefore stay
  // out of the union space too -- K feeds u/K into every class probability, so counting a species
  // only an absent modality mentions would shift them all. Present modalities only.
  const keys = [...new Set(mods.filter((m) => m.present).flatMap((m) => Object.keys(m.evidence)))].sort();
  const k = Math.max(keys.length, 1);
  const vec = (m: ModalityOpinion) => (keys.length ? keys.map((key) => m.evidence[key] ?? 0) : [0]);
  const present = mods.filter((m) => m.present);
  const weights = mods.map((m) => reliability(m, lambda));

  let fused: Opinion = { b: new Array<number>(k).fill(0), u: 1 };
  let conflict = 0;
  let degenerate = false;
  mods.forEach((m, i) => {
    const step = combine(fused, opinion(vec(m), weights[i] ?? 0));
    conflict = Math.max(conflict, step.conflict);
    if (1 - step.conflict < 1e-6) degenerate = true;
    fused = step.out;
  });

  const wSum = mods.reduce((a, m, i) => a + (m.present ? (weights[i] ?? 0) : 0), 0);
  const novelty = wSum > 0 ? mods.reduce((a, m, i) => a + (m.present ? (weights[i] ?? 0) * m.novelty : 0), 0) / wSum : 0;
  const pNoise = present.length ? Math.min(...present.map((m) => m.p_noise)) : 0;
  const ranked = keys.map((key, i) => ({ key, p: (fused.b[i] ?? 0) + fused.u / k })).sort((a, b) => b.p - a.p);

  // co-occurrence: each modality alone is sure, but about different species
  const sure = present.map((m) => {
    const o = opinion(vec(m), reliability(m, lambda));
    return o.u < th.tau_uncertainty ? keys[o.b.indexOf(Math.max(...o.b))] : undefined;
  });
  const coOccur = sure.length > 1 && sure.every(Boolean) && new Set(sure).size > 1;

  let bucket = 'known' as Bucket;
  let reason = 'confident' as Reason;
  const set = (b: Bucket, r: Reason) => { bucket = b; reason = r; };
  if (!present.length || present.every((m) => m.quality < 0.15)) set('ambiguous', 'low_quality');
  else if (pNoise >= th.tau_noise) set('noise', 'noise');
  else if (novelty >= th.tau_novel) set('unfamiliar', 'novel');
  else if (degenerate || conflict >= th.tau_conflict) set('ambiguous', 'conflict');
  else if (fused.u >= th.tau_uncertainty) set('ambiguous', 'high_uncertainty');
  else if ((ranked[0]?.p ?? 0) - (ranked[1]?.p ?? 0) < th.tau_margin) set('ambiguous', 'low_margin');

  return {
    bucket, reason, conflict, uncertainty: fused.u, novelty, p_noise: pNoise, weights,
    top: ranked.slice(0, 3), co_occurrence_hint: reason === 'conflict' && coOccur,
  };
}
