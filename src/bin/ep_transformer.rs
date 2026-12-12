use std::collections::HashMap;
use std::fs;
use std::time::Instant;

const L_LAYERS: usize = 4;
const D: usize = 96;
const HEADS: usize = 4;
const D_HEAD: usize = D / HEADS;
const FFN: usize = 384;
const K_WTA: usize = 96;
const SEQ_LEN: usize = 16;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407))
    }
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 33) as f64 / (u32::MAX as f64) - 0.5
    }
    fn mat(&mut self, rows: usize, cols: usize, scale: f64) -> Vec<f64> {
        (0..rows * cols).map(|_| self.next_f64() * scale).collect()
    }
}

#[derive(Clone)]
struct TransformerBlock {
    w_qk: Vec<f64>,
    w_v: Vec<f64>,
    w_ffn: Vec<f64>,
}

impl TransformerBlock {
    fn new(rng: &mut Rng) -> Self {
        let scale_attn = (2.0 / D as f64).sqrt() * 0.45;
        let scale_ffn = (2.0 / D as f64).sqrt() * 0.55;
        let w_qk = rng.mat(D, D, scale_attn);
        let raw_v = rng.mat(D, D, scale_attn);
        let mut w_v = vec![0.0; D * D];
        for i in 0..D {
            for j in 0..D {
                w_v[i * D + j] = 0.5 * (raw_v[i * D + j] + raw_v[j * D + i]);
            }
        }
        let w_ffn = rng.mat(FFN, D, scale_ffn);
        Self { w_qk, w_v, w_ffn }
    }
}

#[derive(Clone)]
struct EpTransformer {
    vocab_size: usize,
    w_emb: Vec<f64>,
    w_pos: Vec<f64>,
    blocks: Vec<TransformerBlock>,
    w_head: Vec<f64>,
    alpha: f64,
}

#[derive(Clone)]
struct BlockGrads {
    w_qk: Vec<f64>,
    w_v: Vec<f64>,
    w_ffn: Vec<f64>,
}

struct ModelGrads {
    w_emb: Vec<f64>,
    blocks: Vec<BlockGrads>,
    w_head: Vec<f64>,
}

impl ModelGrads {
    fn zeros(vocab_size: usize) -> Self {
        Self {
            w_emb: vec![0.0; vocab_size * D],
            blocks: (0..L_LAYERS)
                .map(|_| BlockGrads {
                    w_qk: vec![0.0; D * D],
                    w_v: vec![0.0; D * D],
                    w_ffn: vec![0.0; FFN * D],
                })
                .collect(),
            w_head: vec![0.0; vocab_size * D],
        }
    }
}

#[derive(Clone)]
struct LayerCache {
    h_act: [f64; SEQ_LEN * D],
    d_act: [f64; SEQ_LEN * D],
    q: [f64; SEQ_LEN * D],
    attn: [f64; HEADS * SEQ_LEN * SEQ_LEN],
    v_proj: [f64; SEQ_LEN * D],
    ffn_act: [f64; SEQ_LEN * FFN],
    mask: [bool; SEQ_LEN * FFN],
}

impl Default for LayerCache {
    fn default() -> Self {
        Self {
            h_act: [0.0; SEQ_LEN * D],
            d_act: [0.0; SEQ_LEN * D],
            q: [0.0; SEQ_LEN * D],
            attn: [0.0; HEADS * SEQ_LEN * SEQ_LEN],
            v_proj: [0.0; SEQ_LEN * D],
            ffn_act: [0.0; SEQ_LEN * FFN],
            mask: [false; SEQ_LEN * FFN],
        }
    }
}

impl EpTransformer {
    fn new(vocab_size: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let scale = (1.0 / D as f64).sqrt() * 0.7;
        Self {
            vocab_size,
            w_emb: rng.mat(vocab_size, D, scale),
            w_pos: rng.mat(SEQ_LEN, D, scale * 0.5),
            blocks: (0..L_LAYERS).map(|_| TransformerBlock::new(&mut rng)).collect(),
            w_head: rng.mat(vocab_size, D, scale),
            alpha: 0.45,
        }
    }

    fn init_states(&self, tokens: &[usize]) -> [[f64; SEQ_LEN * D]; L_LAYERS + 1] {
        let mut h0 = [0.0; SEQ_LEN * D];
        for t in 0..SEQ_LEN {
            let tok = tokens[t];
            for d in 0..D {
                h0[t * D + d] = self.w_emb[tok * D + d] + self.w_pos[t * D + d];
            }
        }
        [h0; L_LAYERS + 1]
    }

    fn block_force(
        &self,
        l: usize,
        h_in: &[f64; SEQ_LEN * D],
        fixed_masks: Option<&[bool; SEQ_LEN * FFN]>,
        force: &mut [f64; SEQ_LEN * D],
        cache: &mut LayerCache,
    ) {
        let blk = &self.blocks[l];

        for idx in 0..(SEQ_LEN * D) {
            let th = h_in[idx].tanh();
            cache.h_act[idx] = th;
            cache.d_act[idx] = 1.0 - th * th;
        }

        for t in 0..SEQ_LEN {
            let s_row = &cache.h_act[t * D..(t + 1) * D];
            for i in 0..D {
                let mut sq = 0.0;
                let mut sv = 0.0;
                let wq_row = &blk.w_qk[i * D..(i + 1) * D];
                let wv_row = &blk.w_v[i * D..(i + 1) * D];
                for j in 0..D {
                    let x = s_row[j];
                    sq += wq_row[j] * x;
                    sv += wv_row[j] * x;
                }
                cache.q[t * D + i] = sq;
                cache.v_proj[t * D + i] = sv;
            }
        }

        let mut attn_out = [0.0; SEQ_LEN * D];
        let inv_sqrt_dk = 1.0 / (D_HEAD as f64).sqrt();

        for head in 0..HEADS {
            let off = head * D_HEAD;
            for t in 0..SEQ_LEN {
                let mut max_score = f64::NEG_INFINITY;
                let mut scores = [0.0; SEQ_LEN];
                for tau in 0..=t {
                    let mut dot = 0.0;
                    for d in 0..D_HEAD {
                        dot += cache.q[t * D + off + d] * cache.q[tau * D + off + d];
                    }
                    let s = dot * inv_sqrt_dk;
                    scores[tau] = s;
                    if s > max_score {
                        max_score = s;
                    }
                }
                let mut sum_exp = 0.0;
                for tau in 0..=t {
                    scores[tau] = (scores[tau] - max_score).exp();
                    sum_exp += scores[tau];
                }
                let inv_sum = 1.0 / sum_exp;
                for tau in 0..=t {
                    let a = scores[tau] * inv_sum;
                    cache.attn[(head * SEQ_LEN + t) * SEQ_LEN + tau] = a;
                    for d in 0..D_HEAD {
                        attn_out[t * D + off + d] += a * cache.v_proj[tau * D + off + d];
                    }
                }
            }
        }

        let mut grad_q = [0.0; SEQ_LEN * D];
        for head in 0..HEADS {
            let off = head * D_HEAD;
            for t in 0..SEQ_LEN {
                for tau in 0..=t {
                    let a = cache.attn[(head * SEQ_LEN + t) * SEQ_LEN + tau] * inv_sqrt_dk;
                    for d in 0..D_HEAD {
                        let qt = cache.q[t * D + off + d];
                        let qtau = cache.q[tau * D + off + d];
                        grad_q[t * D + off + d] += a * qtau;
                        grad_q[tau * D + off + d] += a * qt;
                    }
                }
            }
        }

        cache.mask.fill(false);
        cache.ffn_act.fill(0.0);
        let mut ffn_pre = [0.0; FFN];
        let mut ranked = [(0usize, 0.0f64); FFN];

        for t in 0..SEQ_LEN {
            let s_row = &cache.h_act[t * D..(t + 1) * D];
            for m in 0..FFN {
                let mut sum = 0.0;
                let wf_row = &blk.w_ffn[m * D..(m + 1) * D];
                for j in 0..D {
                    sum += wf_row[j] * s_row[j];
                }
                ffn_pre[m] = sum;
                ranked[m] = (m, sum.abs());
            }
            if let Some(fm) = fixed_masks {
                for m in 0..FFN {
                    if fm[t * FFN + m] {
                        cache.mask[t * FFN + m] = true;
                        cache.ffn_act[t * FFN + m] = ffn_pre[m];
                    }
                }
            } else {
                ranked.select_nth_unstable_by(K_WTA - 1, |a, b| b.1.total_cmp(&a.1));
                for &(m, _) in &ranked[..K_WTA] {
                    cache.mask[t * FFN + m] = true;
                    cache.ffn_act[t * FFN + m] = ffn_pre[m];
                }
            }
        }

        force.fill(0.0);
        for t in 0..SEQ_LEN {
            for i in 0..D {
                let gq = 0.25 * grad_q[t * D + i];
                let ao = 0.5 * attn_out[t * D + i];
                let wq_row = &blk.w_qk[i * D..(i + 1) * D];
                let wv_row = &blk.w_v[i * D..(i + 1) * D];
                let f_row = &mut force[t * D..(t + 1) * D];
                for j in 0..D {
                    f_row[j] += wq_row[j] * gq + wv_row[j] * ao;
                }
            }
            for m in 0..FFN {
                if cache.mask[t * FFN + m] {
                    let act = 0.5 * cache.ffn_act[t * FFN + m];
                    let wf_row = &blk.w_ffn[m * D..(m + 1) * D];
                    let f_row = &mut force[t * D..(t + 1) * D];
                    for j in 0..D {
                        f_row[j] += wf_row[j] * act;
                    }
                }
            }
       }
   }

    fn compute_loss_and_grad(
        &self,
        h_top: &[f64; SEQ_LEN * D],
        targets: &[usize],
        probs_out: &mut [f64],
        d_h_top: &mut [f64; SEQ_LEN * D],
    ) -> f64 {
        d_h_top.fill(0.0);
        let mut total_loss = 0.0;
        let mut logits = vec![0.0; self.vocab_size];

        for t in 0..SEQ_LEN {
            let mut max_l = f64::NEG_INFINITY;
            for v in 0..self.vocab_size {
                let mut s = 0.0;
                for d in 0..D {
                    s += self.w_head[v * D + d] * h_top[t * D + d];
                }
                logits[v] = s;
                if s > max_l {
                    max_l = s;
                }
            }
            let mut sum_exp = 0.0;
            for v in 0..self.vocab_size {
                logits[v] = (logits[v] - max_l).exp();
                sum_exp += logits[v];
            }
            let target = targets[t];
            let inv_sum = 1.0 / sum_exp;
            for v in 0..self.vocab_size {
                let p = logits[v] * inv_sum;
                probs_out[t * self.vocab_size + v] = p;
                if v == target {
                    total_loss -= p.max(1e-12).ln();
                }
                let diff = (p - if v == target { 1.0 } else { 0.0 }) / (SEQ_LEN as f64);
                for d in 0..D {
                    d_h_top[t * D + d] += diff * self.w_head[v * D + d];
                }
            }
        }
        total_loss / (SEQ_LEN as f64)
    }

    fn relax(
            &self,
            tokens: &[usize],
            targets: &[usize],
            beta: f64,
            steps: usize,
            lr_x: f64,
            init: Option<&[[f64; SEQ_LEN * D]; L_LAYERS + 1]>,
            fixed_masks: Option<&[[bool; SEQ_LEN * FFN]; L_LAYERS]>,
        ) -> ([[f64; SEQ_LEN * D]; L_LAYERS + 1], [LayerCache; L_LAYERS]) {
            let mut h = match init {
                Some(s) => *s,
                None => self.init_states(tokens),
            };
            let mut vel = [[0.0; SEQ_LEN * D]; L_LAYERS + 1];
            let mut caches = std::array::from_fn(|_| LayerCache::default());
            let mut forces = [[0.0; SEQ_LEN * D]; L_LAYERS];
            let mut d_loss_dh = [0.0; SEQ_LEN * D];
            let mut probs_dummy = if beta.abs() > 0.0 {
                vec![0.0; SEQ_LEN * self.vocab_size]
            } else {
                Vec::new()
            };

            for _ in 0..steps {
                for l in 0..L_LAYERS {
                    let fm = fixed_masks.map(|m| &m[l]);
                    self.block_force(l, &h[l], fm, &mut forces[l], &mut caches[l]);
                }

                if beta.abs() > 0.0 {
                    self.compute_loss_and_grad(&h[L_LAYERS], targets, &mut probs_dummy, &mut d_loss_dh);
                }

                for l in 1..=L_LAYERS {
                    for idx in 0..(SEQ_LEN * D) {
                        // Градиент симметричной связи с нижним слоем: -(s[l] - s[l-1])
                        let down_pull = -(h[l][idx] - h[l - 1][idx]);
                        // Градиент симметричной связи с верхним слоем + сила потенциальной энергии блока forces[l]
                        let up_pull = if l < L_LAYERS {
                            (h[l + 1][idx] - h[l][idx]) + forces[l][idx] - self.alpha * h[l][idx]
                        } else {
                            -beta * d_loss_dh[idx] - self.alpha * h[l][idx]
                        };
                        let grad_h = down_pull + up_pull;
                        vel[l][idx] = 0.55 * vel[l][idx] + lr_x * grad_h;
                        h[l][idx] += vel[l][idx];
                    }
                }

            }
            (h, caches)
    }

    fn energy_param_grads(
            &self,
            h: &[[f64; SEQ_LEN * D]; L_LAYERS + 1],
            caches: &[LayerCache; L_LAYERS],
        ) -> ModelGrads {
            let mut g = ModelGrads::zeros(self.vocab_size);
            let inv_sqrt_dk = 1.0 / (D_HEAD as f64).sqrt();
            let mut force_l = [0.0; SEQ_LEN * D];
//             let mut dummy_cache = LayerCache::default();

            for l in 0..L_LAYERS {
                // Симметричная энергия ребра E_edge(h[l], h[l+1]) зависит от обоих слоёв
                let mut h_mid = [0.0; SEQ_LEN * D];
                for idx in 0..(SEQ_LEN * D) {
                    h_mid[idx] = 0.5 * (h[l][idx] + h[l + 1][idx]);
                }
                let mut mid_cache = LayerCache::default();
                self.block_force(l, &h_mid, Some(&caches[l].mask), &mut force_l, &mut mid_cache);

                let mut e_l = [0.0; SEQ_LEN * D];
                for idx in 0..(SEQ_LEN * D) {
                    e_l[idx] = mid_cache.d_act[idx];
                }

                let cache = &mid_cache;
                let blk = &self.blocks[l];

                for t in 0..SEQ_LEN {
                    for m in 0..FFN {
                        if !cache.mask[t * FFN + m] {
                            continue;
                        }
                        let act_m = cache.ffn_act[t * FFN + m];
                        let mut e_w = 0.0;
                        for j in 0..D {
                            e_w += e_l[t * D + j] * blk.w_ffn[m * D + j];
                        }
                        for j in 0..D {
                            let d_force = 0.5 * (e_l[t * D + j] * act_m + e_w * cache.h_act[t * D + j]);
                            g.blocks[l].w_ffn[m * D + j] -= d_force;
                        }
                    }
                }

                let mut attn_out = [0.0; SEQ_LEN * D];
                for head in 0..HEADS {
                    let off = head * D_HEAD;
                    for t in 0..SEQ_LEN {
                        for tau in 0..=t {
                            let a = cache.attn[(head * SEQ_LEN + t) * SEQ_LEN + tau];
                            for d in 0..D_HEAD {
                                attn_out[t * D + off + d] += a * cache.v_proj[tau * D + off + d];
                            }
                        }
                    }
                }
                for t in 0..SEQ_LEN {
                    for i in 0..D {
                        let ao = 0.25 * attn_out[t * D + i];
                        for j in 0..D {
                            let df = ao * e_l[t * D + j];
                            g.blocks[l].w_v[i * D + j] -= df;
                            g.blocks[l].w_v[j * D + i] -= df;
                        }
                    }
                }

                for head in 0..HEADS {
                    let off = head * D_HEAD;
                    for t in 0..SEQ_LEN {
                        for tau in 0..=t {
                            let a = 0.25 * cache.attn[(head * SEQ_LEN + t) * SEQ_LEN + tau] * inv_sqrt_dk;
                            for d in 0..D_HEAD {
                                let row = off + d;
                                let qt = cache.q[t * D + row];
                                let qtau = cache.q[tau * D + row];
                                for j in 0..D {
                                    g.blocks[l].w_qk[row * D + j] -=
                                        a * (e_l[t * D + j] * qtau + e_l[tau * D + j] * qt);
                                }
                            }
                        }
                    }
                }
            }
            g
    }

    fn ep_gradients(&self, tokens: &[usize], targets: &[usize], beta: f64, relax_steps: usize) -> (f64, ModelGrads) {
            let (h0, caches0) = self.relax(tokens, targets, 0.0, relax_steps, 0.22, None, None);
            let masks0: [[bool; SEQ_LEN * FFN]; L_LAYERS] =
                std::array::from_fn(|l| caches0[l].mask);

            let (h_pos, caches_pos) =
                self.relax(tokens, targets, beta, relax_steps, 0.22, Some(&h0), Some(&masks0));
            let (h_neg, caches_neg) =
                self.relax(tokens, targets, -beta, relax_steps, 0.22, Some(&h0), Some(&masks0));

            let g_pos = self.energy_param_grads(&h_pos, &caches_pos);
            let g_neg = self.energy_param_grads(&h_neg, &caches_neg);

            let mut grads = ModelGrads::zeros(self.vocab_size);
            let inv_2beta = 1.0 / (2.0 * beta);

            for l in 0..L_LAYERS {
                for idx in 0..(D * D) {
                    grads.blocks[l].w_qk[idx] =
                        (g_pos.blocks[l].w_qk[idx] - g_neg.blocks[l].w_qk[idx]) * inv_2beta;
                    grads.blocks[l].w_v[idx] =
                        (g_pos.blocks[l].w_v[idx] - g_neg.blocks[l].w_v[idx]) * inv_2beta;
                }
                for idx in 0..(FFN * D) {
                    grads.blocks[l].w_ffn[idx] =
                        (g_pos.blocks[l].w_ffn[idx] - g_neg.blocks[l].w_ffn[idx]) * inv_2beta;
                }
            }

            let mut probs = vec![0.0; SEQ_LEN * self.vocab_size];
            let mut d_h_dummy = [0.0; SEQ_LEN * D];
            let loss = self.compute_loss_and_grad(&h0[L_LAYERS], targets, &mut probs, &mut d_h_dummy);

            for t in 0..SEQ_LEN {
                let target = targets[t];
                for v in 0..self.vocab_size {
                    let diff = (probs[t * self.vocab_size + v] - if v == target { 1.0 } else { 0.0 })
                        / (SEQ_LEN as f64);
                    for d in 0..D {
                        grads.w_head[v * D + d] += diff * h0[L_LAYERS][t * D + d];
                    }
                }
                let tok = tokens[t];
                for d in 0..D {
                    let d_emb = -((h_pos[1][t * D + d] - h_neg[1][t * D + d]) * inv_2beta);
                    grads.w_emb[tok * D + d] += d_emb;
                }
            }

            (loss, grads)
    }

    fn bp_gradients(&self, tokens: &[usize], targets: &[usize], relax_steps: usize) -> (f64, ModelGrads) {
        let (h0, caches0) = self.relax(tokens, targets, 0.0, relax_steps, 0.22, None, None);
        let masks0: [[bool; SEQ_LEN * FFN]; L_LAYERS] =
            std::array::from_fn(|l| caches0[l].mask);

        let mut probs = vec![0.0; SEQ_LEN * self.vocab_size];
        let mut d_loss_dh_top = [0.0; SEQ_LEN * D];
        let loss = self.compute_loss_and_grad(&h0[L_LAYERS], targets, &mut probs, &mut d_loss_dh_top);

        let mut lambda = [[0.0; SEQ_LEN * D]; L_LAYERS + 1];
        lambda[L_LAYERS] = d_loss_dh_top;

        let eps_fd = 1e-6;
        let mut f_plus = [0.0; SEQ_LEN * D];
        let mut f_base = [0.0; SEQ_LEN * D];
        let mut dummy_cache = LayerCache::default();

        for _ in 0..relax_steps {
            let mut lam_next = lambda;
            for l in 1..=L_LAYERS {
                if l < L_LAYERS {
                    let mut v_pert = [0.0; SEQ_LEN * D];
                    for idx in 0..(SEQ_LEN * D) {
                        v_pert[idx] = h0[l][idx] + eps_fd * (lambda[l][idx] - lambda[l + 1][idx]);
                    }
                    self.block_force(l, &v_pert, Some(&masks0[l]), &mut f_plus, &mut dummy_cache);
                    self.block_force(l, &h0[l], Some(&masks0[l]), &mut f_base, &mut dummy_cache);

                    for idx in 0..(SEQ_LEN * D) {
                        let jtv = (f_plus[idx] - f_base[idx]) / eps_fd;
                        let diag = 2.0 + self.alpha;
                        let rhs = lambda[l + 1][idx] + jtv;
                        lam_next[l][idx] -= 0.22 * (diag * lambda[l][idx] - rhs);
                    }
                } else {
                    // На верхнем слое l == L_LAYERS нет слоя выше: (1 + alpha) * lambda_L = dL/dh_L
                    for idx in 0..(SEQ_LEN * D) {
                        lam_next[l][idx] = d_loss_dh_top[idx] / (1.0 + self.alpha);
                    }
                }
            }
            lambda = lam_next;
        }

        let mut h_pos_dir = h0;
        let mut h_neg_dir = h0;
        let delta = 1e-4;
        for l in 1..=L_LAYERS {
            for idx in 0..(SEQ_LEN * D) {
                h_pos_dir[l][idx] -= delta * lambda[l][idx];
                h_neg_dir[l][idx] += delta * lambda[l][idx];
            }
        }
        let g_p = self.energy_param_grads(&h_pos_dir, &caches0);
        let g_m = self.energy_param_grads(&h_neg_dir, &caches0);

        let mut grads = ModelGrads::zeros(self.vocab_size);
        let inv_2d = 1.0 / (2.0 * delta);
        for l in 0..L_LAYERS {
            for idx in 0..(D * D) {
                grads.blocks[l].w_qk[idx] = (g_p.blocks[l].w_qk[idx] - g_m.blocks[l].w_qk[idx]) * inv_2d;
                grads.blocks[l].w_v[idx] = (g_p.blocks[l].w_v[idx] - g_m.blocks[l].w_v[idx]) * inv_2d;
            }
            for idx in 0..(FFN * D) {
                grads.blocks[l].w_ffn[idx] = (g_p.blocks[l].w_ffn[idx] - g_m.blocks[l].w_ffn[idx]) * inv_2d;
            }
        }

        for t in 0..SEQ_LEN {
            let target = targets[t];
            for v in 0..self.vocab_size {
                let diff = (probs[t * self.vocab_size + v] - if v == target { 1.0 } else { 0.0 })
                    / (SEQ_LEN as f64);
                for d in 0..D {
                    grads.w_head[v * D + d] += diff * h0[L_LAYERS][t * D + d];
                }
            }
            let tok = tokens[t];
            for d in 0..D {
                grads.w_emb[tok * D + d] += lambda[1][t * D + d];
            }
        }

        (loss, grads)
    }

    fn apply_grads(&mut self, grads: &ModelGrads, lr_head: f64, lr_inner: f64) {
        let clip = |g: f64| g.clamp(-1.0, 1.0);
        for idx in 0..self.w_emb.len() {
            self.w_emb[idx] -= lr_inner * clip(grads.w_emb[idx]);
        }
        for idx in 0..self.w_head.len() {
            self.w_head[idx] -= lr_head * clip(grads.w_head[idx]);
        }
        for l in 0..L_LAYERS {
            for idx in 0..(D * D) {
                self.blocks[l].w_qk[idx] -= lr_inner * clip(grads.blocks[l].w_qk[idx]);
                self.blocks[l].w_v[idx] -= lr_inner * clip(grads.blocks[l].w_v[idx]);
            }
            for idx in 0..(FFN * D) {
                self.blocks[l].w_ffn[idx] -= lr_inner * clip(grads.blocks[l].w_ffn[idx]);
            }
        }
    }

        fn generate(&self, seed: &[usize], len: usize) -> Vec<usize> {
            let mut ctx = seed.to_vec();
            let mut out = Vec::new();
            let mut probs = vec![0.0; SEQ_LEN * self.vocab_size];
            let mut d_dummy = [0.0; SEQ_LEN * D];
            let mut rng = Rng::new(777);
            let temp = 0.65;

            for _ in 0..len {
                let window = &ctx[ctx.len() - SEQ_LEN..];
                let (h0, _) = self.relax(window, window, 0.0, 60, 0.22, None, None);
                self.compute_loss_and_grad(&h0[L_LAYERS], window, &mut probs, &mut d_dummy);

                let last_off = (SEQ_LEN - 1) * self.vocab_size;
                let mut scaled = vec![0.0; self.vocab_size];
                let mut sum_p = 0.0;
                for v in 0..self.vocab_size {
                    let p = probs[last_off + v].max(1e-12).powf(1.0 / temp);
                    scaled[v] = p;
                    sum_p += p;
                }
                let r = (rng.next_f64() + 0.5) * sum_p;
                let mut acc = 0.0;
                let mut chosen = 0;
                for v in 0..self.vocab_size {
                    acc += scaled[v];
                    if acc >= r {
                        chosen = v;
                        break;
                    }
                }
                out.push(chosen);
                ctx.push(chosen);
            }
            out
        }
}

fn cosine_sim(a: &[f64], b: &[f64]) -> f64 {
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn main() {
    println!(
        "=== tineto_LLM: Equilibrium Transformer (L={}, D={}, HEADS={}, FFN={}, k={}) ===",
        L_LAYERS, D, HEADS, FFN, K_WTA
    );

    let text = fs::read_to_string("src/main.rs").unwrap_or_else(|_| {
        "fn main() { let mut x = 0; for i in 0..16 { x += i; } println!(\"{}\", x); }".repeat(20)
    });

    let mut char_to_id = HashMap::new();
    let mut id_to_char = Vec::new();
    let mut data = Vec::new();
    for ch in text.chars().take(600) {
        let id = *char_to_id.entry(ch).or_insert_with(|| {
            let next_id = id_to_char.len();
            id_to_char.push(ch);
            next_id
        });
        data.push(id);
    }
    let vocab_size = id_to_char.len();
    println!("Корпус: {} символов, словарь: {} уникальных токенов\n", data.len(), vocab_size);

    let mut model_ep = EpTransformer::new(vocab_size, 42);
    let mut model_bp = model_ep.clone();

    let x0 = &data[0..SEQ_LEN];
    let y0 = &data[1..SEQ_LEN + 1];
    let (_, g_ep) = model_ep.ep_gradients(x0, y0, 0.002, 250);
    let (_, g_bp) = model_bp.bp_gradients(x0, y0, 250);

    println!("--- Косинусное сходство градиентов cos(grad_EP, grad_BP) в равновесии (beta=0.002) ---");
    for l in 0..L_LAYERS {
        let cos_qk = cosine_sim(&g_ep.blocks[l].w_qk, &g_bp.blocks[l].w_qk);
        let cos_v = cosine_sim(&g_ep.blocks[l].w_v, &g_bp.blocks[l].w_v);
        let cos_ffn = cosine_sim(&g_ep.blocks[l].w_ffn, &g_bp.blocks[l].w_ffn);
        println!(
            "Layer {:2} | cos(W_qk) = {:+.4} | cos(W_v) = {:+.4} | cos(W_ffn) = {:+.4}",
            l, cos_qk, cos_v, cos_ffn
        );
    }
    println!();

    let steps = 400;
    let t_start = Instant::now();

    println!("--- Динамика обучения (Cross-Entropy Loss) ---");
    println!("Step | Loss_BP | Loss_EP | Разница | Время");
    println!("---------------------------------------------");

    for step in 0..=steps {
        let pos = (step * 7) % (data.len() - SEQ_LEN - 1);
        let x = &data[pos..pos + SEQ_LEN];
        let y = &data[pos + 1..pos + SEQ_LEN + 1];

        let (loss_bp, grads_bp) = model_bp.bp_gradients(x, y, 45);
        let (loss_ep, grads_ep) = model_ep.ep_gradients(x, y, 0.02, 45);

        if step % 25 == 0 {
            println!(
                "{:4} | {:7.4} | {:7.4} | {:+7.4} | {:.2}s",
                step,
                loss_bp,
                loss_ep,
                loss_ep - loss_bp,
                t_start.elapsed().as_secs_f64()
            );
        }

        model_bp.apply_grads(&grads_bp, 0.05, 0.05);
        model_ep.apply_grads(&grads_ep, 0.05, 0.05);
    }

    let seed_str: String = data[0..SEQ_LEN].iter().map(|&id| id_to_char[id]).collect();
    let gen_ep: String = model_ep
        .generate(&data[0..SEQ_LEN], 48)
        .iter()
        .map(|&id| id_to_char[id])
        .collect();
    let gen_bp: String = model_bp
        .generate(&data[0..SEQ_LEN], 48)
        .iter()
        .map(|&id| id_to_char[id])
        .collect();
    println!("\n--- Генерация после обучения ---");
    println!("Контекст : {:?}", seed_str);
    println!("BP вывод : {:?}", gen_bp);
    println!("EP вывод : {:?}", gen_ep);
}

