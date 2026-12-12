use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::time::Instant;

const L_LAYERS: usize = 4;
const D: usize = 128;
const HEADS: usize = 4;
const D_HEAD: usize = D / HEADS; // 32
const FFN: usize = 384;
const K_WTA: usize = 96; // 25% разреженность
const SEQ_LEN: usize = 96;
const BPE_MERGES: usize = 180;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407))
    }
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 33) as f32 / (u32::MAX as f32) - 0.5
    }
    fn mat(&mut self, rows: usize, cols: usize, scale: f32) -> Vec<f32> {
        (0..rows * cols).map(|_| self.next_f32() * scale).collect()
    }
}

struct BpeTokenizer {
    merges: Vec<(usize, usize, usize)>,
    vocab: Vec<Vec<u8>>,
}

impl BpeTokenizer {
    fn train(text: &str, num_merges: usize) -> Self {
        let mut vocab: Vec<Vec<u8>> = Vec::new();
        let mut char_to_id: HashMap<char, usize> = HashMap::new();
        let mut ids: Vec<usize> = Vec::with_capacity(text.chars().count());

        for ch in text.chars() {
            let id = *char_to_id.entry(ch).or_insert_with(|| {
                let nid = vocab.len();
                let mut buf = [0u8; 4];
                vocab.push(ch.encode_utf8(&mut buf).as_bytes().to_vec());
                nid
            });
            ids.push(id);
        }
        let mut merges = Vec::with_capacity(num_merges);

        for _ in 0..num_merges {
            let mut counts: HashMap<(usize, usize), usize> = HashMap::new();
            for w in ids.windows(2) {
                *counts.entry((w[0], w[1])).or_insert(0) += 1;
            }
            let Some((&best_pair, &freq)) = counts.iter().max_by_key(|&(_, c)| c) else {
                break;
            };
            if freq < 3 {
                break;
            }
            let new_id = vocab.len();
            let mut combined = vocab[best_pair.0].clone();
            combined.extend_from_slice(&vocab[best_pair.1]);
            vocab.push(combined);
            merges.push((best_pair.0, best_pair.1, new_id));

            let mut next_ids = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == best_pair.0 && ids[i + 1] == best_pair.1 {
                    next_ids.push(new_id);
                    i += 2;
                } else {
                    next_ids.push(ids[i]);
                    i += 1;
                }
            }
            ids = next_ids;
        }
        Self { merges, vocab }
    }

    fn encode(&self, text: &str) -> Vec<usize> {
        let mut buf = [0u8; 4];
        let mut ids: Vec<usize> = text
            .chars()
            .filter_map(|ch| {
                let b = ch.encode_utf8(&mut buf).as_bytes();
                self.vocab.iter().position(|v| v.as_slice() == b)
            })
            .collect();
        for &(a, b, new_id) in &self.merges {
            let mut next_ids = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == a && ids[i + 1] == b {
                    next_ids.push(new_id);
                    i += 2;
                } else {
                    next_ids.push(ids[i]);
                    i += 1;
                }
            }
            ids = next_ids;
        }
        ids
    }

    fn decode(&self, ids: &[usize]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(tok) = self.vocab.get(id) {
                bytes.extend_from_slice(tok);
            }
        }
        String::from_utf8_lossy(&bytes).to_string()
    }
}

struct BitLinear {
    in_dim: usize,
    out_dim: usize,
    w: Vec<f32>,
    w_star: Vec<f32>,
    omega: Vec<f32>,
    gw: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl BitLinear {
    fn new(out_dim: usize, in_dim: usize, rng: &mut Rng) -> Self {
        let scale = (2.0 / in_dim as f32).sqrt();
        let size = out_dim * in_dim;
        let w = rng.mat(out_dim, in_dim, scale);
        Self {
            in_dim,
            out_dim,
            w_star: w.clone(),
            w,
            omega: vec![0.0; size],
            gw: vec![0.0; size],
            m: vec![0.0; size],
            v: vec![0.0; size],
        }
    }

    fn consolidate_snapshot(&mut self) {
        for idx in 0..self.w.len() {
            let imp = self.v[idx];
            self.omega[idx] = 0.85 * self.omega[idx] + 0.15 * imp;
            self.w_star[idx] = self.w[idx];
        }
        let mean = (self.omega.iter().sum::<f32>() / (self.omega.len() as f32)).max(1e-12);
        for o in &mut self.omega {
            *o = (*o / mean).min(25.0);
        }
    }

    fn forward(&self, x: &[f32], seq_len: usize, alpha_q: f32, out: &mut [f32]) -> (Vec<i8>, f32) {
        let n = self.w.len() as f32;
        let gamma = (self.w.iter().map(|v| v.abs()).sum::<f32>() / n).max(1e-6);
        let thresh = 0.35 * gamma;
        let mut q_w = vec![0i8; self.w.len()];
        for (idx, &val) in self.w.iter().enumerate() {
            q_w[idx] = if val > thresh {
                1
            } else if val < -thresh {
                -1
            } else {
                0
            };
        }

        let cont_scale = 1.0 - alpha_q;
        for t in 0..seq_len {
            let x_row = &x[t * self.in_dim..(t + 1) * self.in_dim];
            let o_row = &mut out[t * self.out_dim..(t + 1) * self.out_dim];
            for o in 0..self.out_dim {
                let q_row = &q_w[o * self.in_dim..(o + 1) * self.in_dim];
                let w_row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
                let mut acc_q = 0.0f32;
                let mut acc_w = 0.0f32;
                for i in 0..self.in_dim {
                    let xv = x_row[i];
                    match q_row[i] {
                        1 => acc_q += xv,
                        -1 => acc_q -= xv,
                        _ => {}
                    }
                    if cont_scale > 0.0 {
                        acc_w += w_row[i] * xv;
                    }
                }
                o_row[o] = alpha_q * (acc_q * gamma) + cont_scale * acc_w;
            }
        }
        (q_w, gamma)
    }

    fn backward(&mut self, x: &[f32], d_out: &[f32], q_w: &[i8], gamma: f32, seq_len: usize, d_x: &mut [f32]) {
        for t in 0..seq_len {
            let x_row = &x[t * self.in_dim..(t + 1) * self.in_dim];
            let do_row = &d_out[t * self.out_dim..(t + 1) * self.out_dim];
            let dx_row = &mut d_x[t * self.in_dim..(t + 1) * self.in_dim];

            for o in 0..self.out_dim {
                let g_w = do_row[o];
                if g_w == 0.0 {
                    continue;
                }
                let g_x = g_w * gamma;
                let gw_row = &mut self.gw[o * self.in_dim..(o + 1) * self.in_dim];
                let q_row = &q_w[o * self.in_dim..(o + 1) * self.in_dim];
                for i in 0..self.in_dim {
                    gw_row[i] += g_w * x_row[i];
                    match q_row[i] {
                        1 => dx_row[i] += g_x,
                        -1 => dx_row[i] -= g_x,
                        _ => {}
                    }
                }
            }
        }
    }

    fn step_adamw(&mut self, lr: f32, beta1: f32, beta2: f32, bc1: f32, bc2: f32, wd: f32, lambda_ewc: f32) {
        for idx in 0..self.w.len() {
            let g = self.gw[idx].clamp(-1.0, 1.0);
            self.m[idx] = beta1 * self.m[idx] + (1.0 - beta1) * g;
            self.v[idx] = beta2 * self.v[idx] + (1.0 - beta2) * g * g;
            let m_hat = self.m[idx] / bc1;
            let v_hat = self.v[idx] / bc2;

            let eff_lr = lr / (1.0 + 4.0 * self.omega[idx]);
            let stiff = eff_lr * lambda_ewc * self.omega[idx];
            let grad_step = eff_lr * m_hat / (v_hat.sqrt() + 1e-8);

            self.w[idx] = (self.w[idx] - grad_step + stiff * self.w_star[idx])
                / (1.0 + stiff + eff_lr * wd);
            self.gw[idx] = 0.0;
        }
    }
}
fn rms_norm_fwd(x: &[f32], weight: &[f32], seq_len: usize, out: &mut [f32], inv_rms: &mut [f32]) {
    for t in 0..seq_len {
        let row = &x[t * D..(t + 1) * D];
        let o_row = &mut out[t * D..(t + 1) * D];
        let ms = row.iter().map(|v| v * v).sum::<f32>() / (D as f32);
        let ir = 1.0 / (ms + 1e-5).sqrt();
        inv_rms[t] = ir;
        for d in 0..D {
            o_row[d] = row[d] * ir * weight[d];
        }
    }
}

fn rms_norm_bwd(
    x: &[f32],
    weight: &[f32],
    g_weight: &mut [f32],
    inv_rms: &[f32],
    d_out: &[f32],
    seq_len: usize,
    d_x: &mut [f32],
) {
    for t in 0..seq_len {
        let row = &x[t * D..(t + 1) * D];
        let do_row = &d_out[t * D..(t + 1) * D];
        let dx_row = &mut d_x[t * D..(t + 1) * D];
        let ir = inv_rms[t];

        let mut dot = 0.0;
        for d in 0..D {
            g_weight[d] += do_row[d] * row[d] * ir;
            dot += do_row[d] * weight[d] * row[d];
        }
        let scale = (ir * ir * ir) * dot / (D as f32);
        for d in 0..D {
            dx_row[d] += do_row[d] * weight[d] * ir - row[d] * scale;
        }
    }
}

fn apply_rope(vec: &mut [f32], seq_len: usize, inverse: bool) {
    let sign = if inverse { -1.0 } else { 1.0 };
    for t in 0..seq_len {
        for h in 0..HEADS {
            let off = t * D + h * D_HEAD;
            for i in 0..(D_HEAD / 2) {
                let freq = 1.0 / 10000.0f32.powf((2 * i) as f32 / (D_HEAD as f32));
                let angle = (t as f32) * freq * sign;
                let (sin_a, cos_a) = angle.sin_cos();
                let x0 = vec[off + 2 * i];
                let x1 = vec[off + 2 * i + 1];
                vec[off + 2 * i] = x0 * cos_a - x1 * sin_a;
                vec[off + 2 * i + 1] = x0 * sin_a + x1 * cos_a;
            }
        }
    }
}

struct Block {
    ln1_w: Vec<f32>,
    ln1_gw: Vec<f32>,
    ln1_m: Vec<f32>,
    ln1_v: Vec<f32>,
    wq: BitLinear,
    wk: BitLinear,
    wv: BitLinear,
    wo: BitLinear,
    ln2_w: Vec<f32>,
    ln2_gw: Vec<f32>,
    ln2_m: Vec<f32>,
    ln2_v: Vec<f32>,
    w_up: BitLinear,
    w_down: BitLinear,
}

impl Block {
    fn new(rng: &mut Rng) -> Self {
        Self {
            ln1_w: vec![1.0; D],
            ln1_gw: vec![0.0; D],
            ln1_m: vec![0.0; D],
            ln1_v: vec![0.0; D],
            wq: BitLinear::new(D, D, rng),
            wk: BitLinear::new(D, D, rng),
            wv: BitLinear::new(D, D, rng),
            wo: BitLinear::new(D, D, rng),
            ln2_w: vec![1.0; D],
            ln2_gw: vec![0.0; D],
            ln2_m: vec![0.0; D],
            ln2_v: vec![0.0; D],
            w_up: BitLinear::new(FFN, D, rng),
            w_down: BitLinear::new(D, FFN, rng),
        }
    }
}

struct TernaryKwtaLlm {
    vocab_size: usize,
    w_emb: Vec<f32>,
    w_emb_star: Vec<f32>,
    omega_emb: Vec<f32>,
    gw_emb: Vec<f32>,
    m_emb: Vec<f32>,
    v_emb: Vec<f32>,
    blocks: Vec<Block>,
    ln_f_w: Vec<f32>,
    ln_f_gw: Vec<f32>,
    ln_f_m: Vec<f32>,
    ln_f_v: Vec<f32>,
    step_num: usize,
}

impl TernaryKwtaLlm {
    fn new(vocab_size: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let scale = (1.0 / D as f32).sqrt();
        let w_emb = rng.mat(vocab_size, D, scale);
        Self {
            vocab_size,
            w_emb_star: w_emb.clone(),
            w_emb,
            omega_emb: vec![0.0; vocab_size * D],
            gw_emb: vec![0.0; vocab_size * D],
            m_emb: vec![0.0; vocab_size * D],
            v_emb: vec![0.0; vocab_size * D],
            blocks: (0..L_LAYERS).map(|_| Block::new(&mut rng)).collect(),
            ln_f_w: vec![1.0; D],
            ln_f_gw: vec![0.0; D],
            ln_f_m: vec![0.0; D],
            ln_f_v: vec![0.0; D],
            step_num: 0,
        }
    }

    fn param_count(&self) -> usize {
        let emb = self.vocab_size * D;
        let per_blk = 4 * D * D + 2 * D * FFN + 2 * D;
        emb + L_LAYERS * per_blk + D
    }

    fn forward_backward(&mut self, tokens: &[usize], targets: Option<&[usize]>, alpha_q: f32) -> (f32, Vec<f32>) {
        let seq_len = tokens.len();
        let emb_scale = (D as f32).sqrt();
        let mut h = vec![0.0; seq_len * D];
        for (t, &tok) in tokens.iter().enumerate() {
            for d in 0..D {
                h[t * D + d] = self.w_emb[tok * D + d] * emb_scale;
            }
        }

        struct LayerAct {
            h_in: Vec<f32>,
            ln1_out: Vec<f32>,
            inv_rms1: Vec<f32>,
            q: Vec<f32>,
            k: Vec<f32>,
            v: Vec<f32>,
            qq: (Vec<i8>, f32),
            qk: (Vec<i8>, f32),
            qv: (Vec<i8>, f32),
            qo: (Vec<i8>, f32),
            attn_probs: Vec<f32>,
            attn_out: Vec<f32>,
            h_mid: Vec<f32>,
            ln2_out: Vec<f32>,
            inv_rms2: Vec<f32>,
            qup: (Vec<i8>, f32),
            qdown: (Vec<i8>, f32),
            ffn_act: Vec<f32>,
            kwta_mask: Vec<bool>,
        }

        let mut acts = Vec::with_capacity(L_LAYERS);
        let inv_sqrt_dk = 1.0 / (D_HEAD as f32).sqrt();

        for l in 0..L_LAYERS {
            let blk = &self.blocks[l];
            let h_in = h.clone();
            let mut ln1_out = vec![0.0; seq_len * D];
            let mut inv_rms1 = vec![0.0; seq_len];
            rms_norm_fwd(&h_in, &blk.ln1_w, seq_len, &mut ln1_out, &mut inv_rms1);

            let mut q = vec![0.0; seq_len * D];
            let mut k = vec![0.0; seq_len * D];
            let mut v = vec![0.0; seq_len * D];
            let qq = blk.wq.forward(&ln1_out, seq_len, alpha_q, &mut q);
            let qk = blk.wk.forward(&ln1_out, seq_len, alpha_q, &mut k);
            let qv = blk.wv.forward(&ln1_out, seq_len, alpha_q, &mut v);

            apply_rope(&mut q, seq_len, false);
            apply_rope(&mut k, seq_len, false);

            let mut attn_probs = vec![0.0; HEADS * seq_len * seq_len];
            let mut attn_out = vec![0.0; seq_len * D];

            for head in 0..HEADS {
                let off = head * D_HEAD;
                for t in 0..seq_len {
                    let mut scores = vec![0.0; t + 1];
                    let mut max_s = f32::NEG_INFINITY;
                    for tau in 0..=t {
                        let mut dot = 0.0;
                        for d in 0..D_HEAD {
                            dot += q[t * D + off + d] * k[tau * D + off + d];
                        }
                        let s = dot * inv_sqrt_dk;
                        scores[tau] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_exp = 0.0;
                    for tau in 0..=t {
                        scores[tau] = (scores[tau] - max_s).exp();
                        sum_exp += scores[tau];
                    }
                    for tau in 0..=t {
                        let p = scores[tau] / sum_exp;
                        attn_probs[(head * seq_len + t) * seq_len + tau] = p;
                        for d in 0..D_HEAD {
                            attn_out[t * D + off + d] += p * v[tau * D + off + d];
                        }
                    }
                }
            }

            let mut o_proj = vec![0.0; seq_len * D];
            let qo = blk.wo.forward(&attn_out, seq_len, alpha_q, &mut o_proj);
            let mut h_mid = vec![0.0; seq_len * D];
            for idx in 0..(seq_len * D) {
                h_mid[idx] = h_in[idx] + o_proj[idx];
            }

            let mut ln2_out = vec![0.0; seq_len * D];
            let mut inv_rms2 = vec![0.0; seq_len];
            rms_norm_fwd(&h_mid, &blk.ln2_w, seq_len, &mut ln2_out, &mut inv_rms2);

            let mut ffn_pre = vec![0.0; seq_len * FFN];
            let qup = blk.w_up.forward(&ln2_out, seq_len, alpha_q, &mut ffn_pre);

            let mut ffn_act = vec![0.0; seq_len * FFN];
            let mut kwta_mask = vec![false; seq_len * FFN];
            for t in 0..seq_len {
                let mut ranked: Vec<(usize, f32)> = (0..FFN)
                    .map(|m| (m, ffn_pre[t * FFN + m].abs()))
                    .collect();
                ranked.select_nth_unstable_by(K_WTA - 1, |a, b| b.1.total_cmp(&a.1));
                for &(m, _) in &ranked[..K_WTA] {
                    kwta_mask[t * FFN + m] = true;
                    ffn_act[t * FFN + m] = ffn_pre[t * FFN + m];
                }
            }

            let mut ffn_out = vec![0.0; seq_len * D];
            let qdown = blk.w_down.forward(&ffn_act, seq_len, alpha_q, &mut ffn_out);
            for idx in 0..(seq_len * D) {
                h[idx] = h_mid[idx] + ffn_out[idx];
            }

            acts.push(LayerAct {
                h_in,
                ln1_out,
                inv_rms1,
                q,
                k,
                v,
                qq,
                qk,
                qv,
                qo,
                attn_probs,
                attn_out,
                h_mid,
                ln2_out,
                inv_rms2,
                qup,
                qdown,
                ffn_act,
                kwta_mask,
            });
        }
        let mut ln_f_out = vec![0.0; seq_len * D];
        let mut inv_rms_f = vec![0.0; seq_len];
        rms_norm_fwd(&h, &self.ln_f_w, seq_len, &mut ln_f_out, &mut inv_rms_f);

        let mut probs = vec![0.0; seq_len * self.vocab_size];
        let mut d_ln_f = vec![0.0; seq_len * D];
        let mut loss = 0.0;

        for t in 0..seq_len {
            let mut logits = vec![0.0; self.vocab_size];
            let mut max_l = f32::NEG_INFINITY;
            for v_id in 0..self.vocab_size {
                let mut s = 0.0;
                for d in 0..D {
                    s += self.w_emb[v_id * D + d] * ln_f_out[t * D + d];
                }
                let capped = 30.0 * (s / 30.0).tanh();
                logits[v_id] = capped;
                if capped > max_l {
                    max_l = capped;
                }
            }
            let mut sum_exp = 0.0;
            for v_id in 0..self.vocab_size {
                logits[v_id] = (logits[v_id] - max_l).exp();
                sum_exp += logits[v_id];
            }
            for v_id in 0..self.vocab_size {
                let p = logits[v_id] / sum_exp;
                probs[t * self.vocab_size + v_id] = p;
                if let Some(tgts) = targets {
                    let target = tgts[t];
                    if v_id == target {
                        loss -= p.max(1e-10).ln();
                    }
                    let diff = (p - if v_id == target { 1.0 } else { 0.0 }) / (seq_len as f32);
                    for d in 0..D {
                        self.gw_emb[v_id * D + d] += diff * ln_f_out[t * D + d];
                        d_ln_f[t * D + d] += diff * self.w_emb[v_id * D + d];
                    }
                }
            }
        }

        if targets.is_none() {
            return (0.0, probs);
        }

        let mut d_h = vec![0.0; seq_len * D];
        rms_norm_bwd(&h, &self.ln_f_w, &mut self.ln_f_gw, &inv_rms_f, &d_ln_f, seq_len, &mut d_h);

        for l in (0..L_LAYERS).rev() {
            let act = &acts[l];
            let blk = &mut self.blocks[l];

            let mut d_ffn_act = vec![0.0; seq_len * FFN];
            blk.w_down.backward(&act.ffn_act, &d_h, &act.qdown.0, act.qdown.1, seq_len, &mut d_ffn_act);
            for idx in 0..(seq_len * FFN) {
                if !act.kwta_mask[idx] {
                    d_ffn_act[idx] = 0.0;
                }
            }

            let mut d_ln2 = vec![0.0; seq_len * D];
            blk.w_up.backward(&act.ln2_out, &d_ffn_act, &act.qup.0, act.qup.1, seq_len, &mut d_ln2);

            let mut d_h_mid = d_h.clone();
            rms_norm_bwd(&act.h_mid, &blk.ln2_w, &mut blk.ln2_gw, &act.inv_rms2, &d_ln2, seq_len, &mut d_h_mid);

            let mut d_attn_out = vec![0.0; seq_len * D];
            blk.wo.backward(&act.attn_out, &d_h_mid, &act.qo.0, act.qo.1, seq_len, &mut d_attn_out);

            let mut d_q = vec![0.0; seq_len * D];
            let mut d_k = vec![0.0; seq_len * D];
            let mut d_v = vec![0.0; seq_len * D];

            for head in 0..HEADS {
                let off = head * D_HEAD;
                for t in 0..seq_len {
                    let mut d_probs = vec![0.0; t + 1];
                    for tau in 0..=t {
                        let p = act.attn_probs[(head * seq_len + t) * seq_len + tau];
                        for d in 0..D_HEAD {
                            d_probs[tau] += d_attn_out[t * D + off + d] * act.v[tau * D + off + d];
                            d_v[tau * D + off + d] += p * d_attn_out[t * D + off + d];
                        }
                    }
                    let mut sum_pd = 0.0;
                    for tau in 0..=t {
                        let p = act.attn_probs[(head * seq_len + t) * seq_len + tau];
                        sum_pd += p * d_probs[tau];
                    }
                    for tau in 0..=t {
                        let p = act.attn_probs[(head * seq_len + t) * seq_len + tau];
                        let d_score = p * (d_probs[tau] - sum_pd) * inv_sqrt_dk;
                        for d in 0..D_HEAD {
                            d_q[t * D + off + d] += d_score * act.k[tau * D + off + d];
                            d_k[tau * D + off + d] += d_score * act.q[t * D + off + d];
                        }
                    }
                }
            }

            apply_rope(&mut d_q, seq_len, true);
            apply_rope(&mut d_k, seq_len, true);

            let mut d_ln1 = vec![0.0; seq_len * D];
            blk.wq.backward(&act.ln1_out, &d_q, &act.qq.0, act.qq.1, seq_len, &mut d_ln1);
            blk.wk.backward(&act.ln1_out, &d_k, &act.qk.0, act.qk.1, seq_len, &mut d_ln1);
            blk.wv.backward(&act.ln1_out, &d_v, &act.qv.0, act.qv.1, seq_len, &mut d_ln1);

            d_h = d_h_mid;
            rms_norm_bwd(&act.h_in, &blk.ln1_w, &mut blk.ln1_gw, &act.inv_rms1, &d_ln1, seq_len, &mut d_h);
        }

        for (t, &tok) in tokens.iter().enumerate() {
            for d in 0..D {
                self.gw_emb[tok * D + d] += d_h[t * D + d] * emb_scale;
            }
        }

        (loss / (seq_len as f32), probs)
    }

    fn consolidate(&mut self) {
        for idx in 0..self.w_emb.len() {
            self.omega_emb[idx] = 0.85 * self.omega_emb[idx] + 0.15 * self.v_emb[idx];
            self.w_emb_star[idx] = self.w_emb[idx];
        }
        let mean = (self.omega_emb.iter().sum::<f32>() / (self.omega_emb.len() as f32)).max(1e-12);
        for o in &mut self.omega_emb {
            *o = (*o / mean).min(25.0);
        }

        for blk in &mut self.blocks {
            blk.wq.consolidate_snapshot();
            blk.wk.consolidate_snapshot();
            blk.wv.consolidate_snapshot();
            blk.wo.consolidate_snapshot();
            blk.w_up.consolidate_snapshot();
            blk.w_down.consolidate_snapshot();
        }
    }

    fn step_adamw(&mut self, lr: f32, lambda_ewc: f32) {
        self.step_num += 1;
        let (beta1, beta2, wd) = (0.9f32, 0.999f32, 0.01f32);
        let bc1 = 1.0 - beta1.powi(self.step_num as i32);
        let bc2 = 1.0 - beta2.powi(self.step_num as i32);

        let update_vec = |w: &mut [f32], gw: &mut [f32], m: &mut [f32], v: &mut [f32], decay: f32| {
            for idx in 0..w.len() {
                let g = gw[idx].clamp(-1.0, 1.0);
                m[idx] = beta1 * m[idx] + (1.0 - beta1) * g;
                v[idx] = beta2 * v[idx] + (1.0 - beta2) * g * g;
                let mh = m[idx] / bc1;
                let vh = v[idx] / bc2;
                w[idx] = w[idx] * (1.0 - lr * decay) - lr * mh / (vh.sqrt() + 1e-8);
                gw[idx] = 0.0;
            }
        };

        for idx in 0..self.w_emb.len() {
            let g = self.gw_emb[idx].clamp(-1.0, 1.0);
            self.m_emb[idx] = beta1 * self.m_emb[idx] + (1.0 - beta1) * g;
            self.v_emb[idx] = beta2 * self.v_emb[idx] + (1.0 - beta2) * g * g;
            let mh = self.m_emb[idx] / bc1;
            let vh = self.v_emb[idx] / bc2;

            let eff_lr = lr / (1.0 + 4.0 * self.omega_emb[idx]);
            let stiff = eff_lr * lambda_ewc * self.omega_emb[idx];
            let grad_step = eff_lr * mh / (vh.sqrt() + 1e-8);

            self.w_emb[idx] = (self.w_emb[idx] - grad_step + stiff * self.w_emb_star[idx])
                / (1.0 + stiff + eff_lr * wd);
            self.gw_emb[idx] = 0.0;
        }

        update_vec(&mut self.ln_f_w, &mut self.ln_f_gw, &mut self.ln_f_m, &mut self.ln_f_v, 0.0);

        for blk in &mut self.blocks {
            update_vec(&mut blk.ln1_w, &mut blk.ln1_gw, &mut blk.ln1_m, &mut blk.ln1_v, 0.0);
            update_vec(&mut blk.ln2_w, &mut blk.ln2_gw, &mut blk.ln2_m, &mut blk.ln2_v, 0.0);
            blk.wq.step_adamw(lr, beta1, beta2, bc1, bc2, wd, lambda_ewc);
            blk.wk.step_adamw(lr, beta1, beta2, bc1, bc2, wd, lambda_ewc);
            blk.wv.step_adamw(lr, beta1, beta2, bc1, bc2, wd, lambda_ewc);
            blk.wo.step_adamw(lr, beta1, beta2, bc1, bc2, wd, lambda_ewc);
            blk.w_up.step_adamw(lr, beta1, beta2, bc1, bc2, wd, lambda_ewc);
            blk.w_down.step_adamw(lr, beta1, beta2, bc1, bc2, wd, lambda_ewc);
        }
    }

           fn generate(&mut self, seed: &[usize], max_tokens: usize, _temp: f32) -> Vec<usize> {
               let mut ctx = seed.to_vec();
               let mut out = Vec::with_capacity(max_tokens);

            for _ in 0..max_tokens {
                let start = ctx.len().saturating_sub(SEQ_LEN);
                let window = &ctx[start..];
                let (_, probs) = self.forward_backward(window, None, 1.0);
                let last_off = (window.len() - 1) * self.vocab_size;
                let mut chosen = 0;
                let mut best_p = f32::NEG_INFINITY;
                for v in 0..self.vocab_size {
                    let p = probs[last_off + v];
                    if p > best_p {
                        best_p = p;
                        chosen = v;
                    }
                }
            out.push(chosen);
            ctx.push(chosen);
        }
        out
    }

    fn stats(&self) -> (f32, f32, f32, f32) {
    let mut total_w = 0usize;
    let mut non_zero = 0usize;
    let mut sum_omega = 0.0f32;

    for blk in &self.blocks {
        for layer in [&blk.wq, &blk.wk, &blk.wv, &blk.wo, &blk.w_up, &blk.w_down] {
            let n = layer.w.len() as f32;
            let gamma = (layer.w.iter().map(|v| v.abs()).sum::<f32>() / n).max(1e-6);
            let thresh = 0.35 * gamma;
            for i in 0..layer.w.len() {
                total_w += 1;
                if layer.w[i].abs() > thresh {
                    non_zero += 1;
                }
                sum_omega += layer.omega[i];
            }
        }
    }
    let density = 100.0 * (non_zero as f32) / (total_w.max(1) as f32);
    let sparsity = 100.0 - density;
    let avg_stiff = sum_omega / (total_w.max(1) as f32);
    let emb_stiff = self.omega_emb.iter().sum::<f32>() / (self.omega_emb.len().max(1) as f32);
    (density, sparsity, avg_stiff, emb_stiff)
}

fn save_checkpoint(&self, tok: &BpeTokenizer, path: &str) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    let write_vec = |w: &mut BufWriter<File>, v: &[f32]| -> io::Result<()> {
        w.write_all(&(v.len() as u64).to_le_bytes())?;
        for &val in v {
            w.write_all(&val.to_le_bytes())?;
        }
        Ok(())
    };

    w.write_all(&(self.vocab_size as u64).to_le_bytes())?;
    w.write_all(&(self.step_num as u64).to_le_bytes())?;

    // Сохраняем словарь BPE
    w.write_all(&(tok.vocab.len() as u64).to_le_bytes())?;
    for item in &tok.vocab {
        w.write_all(&(item.len() as u32).to_le_bytes())?;
        w.write_all(item)?;
    }
    w.write_all(&(tok.merges.len() as u64).to_le_bytes())?;
    for &(a, b, nid) in &tok.merges {
        w.write_all(&(a as u32).to_le_bytes())?;
        w.write_all(&(b as u32).to_le_bytes())?;
        w.write_all(&(nid as u32).to_le_bytes())?;
    }

    // Сохраняем веса и упругую память
    write_vec(&mut w, &self.w_emb)?;
    write_vec(&mut w, &self.w_emb_star)?;
    write_vec(&mut w, &self.omega_emb)?;
    write_vec(&mut w, &self.m_emb)?;
    write_vec(&mut w, &self.v_emb)?;
    write_vec(&mut w, &self.ln_f_w)?;

    for blk in &self.blocks {
        write_vec(&mut w, &blk.ln1_w)?;
        write_vec(&mut w, &blk.ln2_w)?;
        for layer in [&blk.wq, &blk.wk, &blk.wv, &blk.wo, &blk.w_up, &blk.w_down] {
            write_vec(&mut w, &layer.w)?;
            write_vec(&mut w, &layer.w_star)?;
            write_vec(&mut w, &layer.omega)?;
            write_vec(&mut w, &layer.m)?;
            write_vec(&mut w, &layer.v)?;
        }
    }
    w.flush()
}

fn load_checkpoint(path: &str) -> io::Result<(Self, BpeTokenizer)> {
    let mut r = BufReader::new(File::open(path)?);
    let mut b8 = [0u8; 8];
    let mut b4 = [0u8; 4];

    let read_vec = |r: &mut BufReader<File>| -> io::Result<Vec<f32>> {
        let mut l8 = [0u8; 8];
        r.read_exact(&mut l8)?;
        let len = u64::from_le_bytes(l8) as usize;
        let mut out = Vec::with_capacity(len);
        let mut f4 = [0u8; 4];
        for _ in 0..len {
            r.read_exact(&mut f4)?;
            out.push(f32::from_le_bytes(f4));
        }
        Ok(out)
    };

    r.read_exact(&mut b8)?;
    let vocab_size = u64::from_le_bytes(b8) as usize;
    r.read_exact(&mut b8)?;
    let step_num = u64::from_le_bytes(b8) as usize;

    r.read_exact(&mut b8)?;
    let v_len = u64::from_le_bytes(b8) as usize;
    let mut vocab = Vec::with_capacity(v_len);
    for _ in 0..v_len {
        r.read_exact(&mut b4)?;
        let slen = u32::from_le_bytes(b4) as usize;
        let mut buf = vec![0u8; slen];
        r.read_exact(&mut buf)?;
        vocab.push(buf);
    }

    r.read_exact(&mut b8)?;
    let m_len = u64::from_le_bytes(b8) as usize;
    let mut merges = Vec::with_capacity(m_len);
    for _ in 0..m_len {
        r.read_exact(&mut b4)?;
        let a = u32::from_le_bytes(b4) as usize;
        r.read_exact(&mut b4)?;
        let b = u32::from_le_bytes(b4) as usize;
        r.read_exact(&mut b4)?;
        let nid = u32::from_le_bytes(b4) as usize;
        merges.push((a, b, nid));
    }

    let mut model = Self::new(vocab_size, 42);
    model.step_num = step_num;
    model.w_emb = read_vec(&mut r)?;
    model.w_emb_star = read_vec(&mut r)?;
    model.omega_emb = read_vec(&mut r)?;
    model.m_emb = read_vec(&mut r)?;
    model.v_emb = read_vec(&mut r)?;
    model.ln_f_w = read_vec(&mut r)?;

    for blk in &mut model.blocks {
        blk.ln1_w = read_vec(&mut r)?;
        blk.ln2_w = read_vec(&mut r)?;
        for layer in [&mut blk.wq, &mut blk.wk, &mut blk.wv, &mut blk.wo, &mut blk.w_up, &mut blk.w_down] {
            layer.w = read_vec(&mut r)?;
            layer.w_star = read_vec(&mut r)?;
            layer.omega = read_vec(&mut r)?;
            layer.m = read_vec(&mut r)?;
            layer.v = read_vec(&mut r)?;
        }
    }
        Ok((model, BpeTokenizer { merges, vocab }))
    }
}

fn train_corpus(model: &mut TernaryKwtaLlm, data: &[usize], steps: usize, lambda_ewc: f32, anneal: bool) -> f32 {
    if data.len() <= SEQ_LEN + 1 {
        return 0.0;
    }
    let t0 = Instant::now();
    let mut ema_loss = 0.0f32;
    let print_every = (steps / 5).max(1);

    for step in 0..=steps {
        let alpha_q = if anneal {
            (step as f32 / (steps as f32 * 0.45).max(1.0)).min(1.0)
        } else {
            1.0
        };

        let mut batch_loss = 0.0;
        for b in 0..2 {
            let pos = (step * 23 + b * 97) % (data.len() - SEQ_LEN - 1);
            let (l, _) = model.forward_backward(
                &data[pos..pos + SEQ_LEN],
                Some(&data[pos + 1..pos + SEQ_LEN + 1]),
                alpha_q,
            );
            batch_loss += l * 0.5;
        }
        ema_loss = if step == 0 { batch_loss } else { 0.94 * ema_loss + 0.06 * batch_loss };

        let warmup = ((step + 1) as f32 / 30.0).min(1.0);
        let progress = step as f32 / (steps.max(1) as f32);
        let cosine = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
        let base_lr = if lambda_ewc > 0.0 { 0.0025 } else { 0.004 };
        let lr = base_lr * warmup * (0.1 + 0.9 * cosine);

        model.step_adamw(lr, lambda_ewc);

        if step % print_every == 0 {
            let elapsed = t0.elapsed().as_secs_f32().max(1e-4);
            let tok_sec = ((step + 1) * 2 * SEQ_LEN) as f32 / elapsed;
            println!(
                "  шаг {:4}/{:4} | Loss={:.4} | PPL={:6.2} | {:.0} ток/с | alpha_q={:.2}",
                step, steps, ema_loss, ema_loss.exp(), tok_sec, alpha_q
            );
        }
    }
    ema_loss
}

fn main() {
    let ckpt_path = "tineto_158b.bin";
        let (mut model, tok) = match TernaryKwtaLlm::load_checkpoint(ckpt_path) {
        Ok((m, t)) => {
            println!(
                "Загружен снимок '{}' ({} параметров, шаг={}, словарь={} BPE токенов).",
                ckpt_path, m.param_count(), m.step_num, t.vocab.len()
            );
            (m, t)
        }
        Err(_) => {
            // Инициализируем BPE-словарь по исходникам проекта
            let mut seed_text = String::new();
                for path in ["docs/report_ru.md", "docs/report_en.md", "src/main.rs"] {
                if let Ok(c) = fs::read_to_string(path) {
                    seed_text.push_str(&c);
                    seed_text.push('\n');
                }
            }
            if seed_text.is_empty() {
                seed_text = "fn main() { let mut x = 0; for i in 0..16 { x += i; } }\n".repeat(40);
            }
            let t = BpeTokenizer::train(&seed_text, BPE_MERGES);
            let m = TernaryKwtaLlm::new(t.vocab.len(), 42);
            println!(
                "Создан новый агент Tineto-1.58b ({} параметров, BPE словарь: {} токенов).",
                m.param_count(),
                t.vocab.len()
            );
            (m, t)
        }
    };

   println!("Команды REPL:");
   println!("  /teach <файл> [шагов] — обучить на файле и консолидировать память (IMEX EWC)");
   println!("  /chat_init [шагов]    — обучить формату диалога User/Assistant поверх знаний");
   println!("  /gen <промпт>         — продолжить текст без изменения весов (frozen)");
   println!("  /stats                — плотность 1.58-bit весов {{-1,0,+1}} и упругость omega");
   println!("  /save                 — сохранить снимок в {}", ckpt_path);
   println!("  /quit                 — сохранить и выйти");
   println!("  <сообщение>           — задать вопрос в диалоге (с онлайн-адаптацией)\n");

   let stdin = io::stdin();
   for line in stdin.lock().lines() {
       let Ok(raw) = line else { break };
       let input = raw.trim();
       if input.is_empty() {
           continue;
       }

       if input == "/quit" || input == "/exit" {
           let _ = model.save_checkpoint(&tok, ckpt_path);
           println!("Снимок сохранён в {}. Выход.", ckpt_path);
           break;
       } else if input == "/save" {
           match model.save_checkpoint(&tok, ckpt_path) {
               Ok(_) => println!("Снимок сохранён в {}.", ckpt_path),
               Err(e) => println!("Ошибка сохранения: {}", e),
           }
       } else if input == "/stats" {
           let (density, sparsity, avg_stiff, emb_stiff) = model.stats();
           println!(
               "шагов={} | активных {{-1,+1}}={:.1}% (нулей={:.1}%) | stiffness_bit={:.3} | stiffness_emb={:.3}",
               model.step_num, density, sparsity, avg_stiff, emb_stiff
           );
               } else if let Some(rest) = input.strip_prefix("/chat_init") {
                   let steps: usize = rest.trim().parse().unwrap_or(350);
                   let dialog_corpus = concat!(
                       "User: привет! кто ты?\n",
                       "Assistant: Привет! Я Tineto-1.58b, локальная языковая модель на чистом Rust.\n",
                       "User: привет! как дела?\n",
                       "Assistant: Привет! Всё отлично, готов к работе и общению на русском и английском.\n",
                       "User: как ты работаешь?\n",
                       "Assistant: Я использую тернарные веса 1.58-бит, маршрутизацию k-WTA и упругую память.\n",
                       "User: что ты умеешь?\n",
                       "Assistant: Я умею дообучаться на новых текстах прямо на процессоре без забывания.\n",
                       "User: hello! who are you?\n",
                       "Assistant: Hello! I am Tineto-1.58b, a local continual-learning model in pure Rust.\n",
                       "User: how do you work?\n",
                       "Assistant: I use 1.58-bit ternary weights, sparse k-WTA routing, and elastic memory.\n",
                   ).repeat(16);
                   let dialog_lower = dialog_corpus
                       .lines()
                       .map(|line| {
                           if let Some(q) = line.strip_prefix("User: ") {
                               format!("User: {}", q.to_lowercase())
                           } else {
                               line.to_string()
                           }
                       })
                       .collect::<Vec<_>>()
                       .join("\n") + "\n";
                   let ids = tok.encode(&dialog_lower);
                   let is_first = model.step_num == 0;
                   let lambda = if is_first { 0.0 } else { 6.0 };
                   println!("Обучение двуязычному диалогу (RU/EN, {} шагов, lambda_ewc={})...", steps, lambda);
                   let final_loss = train_corpus(&mut model, &ids, steps, lambda, is_first);
                   model.consolidate();
                   println!("Диалоговый режим готов (Loss={:.4}). Память консолидирована.\n", final_loss);
               } else if let Some(pair) = input.strip_prefix("/learn ") {
                   if let Some((q, a)) = pair.split_once('|') {
                       let sample = format!("User: {}\nAssistant: {}\n", q.trim().to_lowercase(), a.trim()).repeat(12);
                       let ids = tok.encode(&sample);
                       if ids.len() > 8 {
                           let len = ids.len().min(SEQ_LEN);
                           for _ in 0..25 {
                               model.forward_backward(&ids[..len - 1], Some(&ids[1..len]), 1.0);
                               model.step_adamw(0.002, 10.0);
                           }
                           model.consolidate();
                           println!("Запомнил новый ответ и консолидировал память.\n");
                       }
                   } else {
                       println!("Формат: /learn Вопрос | Ответ\n");
                   }
       } else if let Some(rest) = input.strip_prefix("/teach ") {
           let mut parts = rest.split_whitespace();
           let path = parts.next().unwrap_or("");
           let steps: usize = parts.next().and_then(|s| s.parse().ok()).unwrap_or(300);

                   match fs::read_to_string(path) {
                       Ok(content) => {
                           let ids = tok.encode(&content);
                   let is_first_train = model.step_num == 0;
                   let lambda = if is_first_train { 0.0 } else { 12.0 };
                   println!(
                       "Обучение на '{}' ({} BPE токенов, {} шагов, lambda_ewc={})...",
                       path, ids.len(), steps, lambda
                   );
                   let final_loss = train_corpus(&mut model, &ids, steps, lambda, is_first_train);
                   model.consolidate();
                   println!(
                       "Готово! Финальный Loss={:.4} (PPL={:.2}). Память консолидирована (IMEX EWC).",
                       final_loss, final_loss.exp()
                   );
               }
               Err(e) => println!("Ошибка чтения '{}': {}", path, e),
           }
       } else if let Some(prompt) = input.strip_prefix("/gen ") {
           let seed_ids = tok.encode(prompt);
           if seed_ids.is_empty() {
               println!("(пустой промпт после токенизации)");
               continue;
           }
           let gen_ids = model.generate(&seed_ids, 45, 0.55);
           println!("Tineto-1.58b [frozen]>\n{}{}\n", prompt, tok.decode(&gen_ids));
                   } else {
                       let q_norm = input.to_lowercase();
                       let prompt_turn = format!("User: {}\nAssistant: ", q_norm);
                       let seed_ids = tok.encode(&prompt_turn);
                       let gen_ids = model.generate(&seed_ids, 45, 0.15);
                       let reply = tok.decode(&gen_ids);
                       let clean_reply = reply.split('\n').next().unwrap_or(&reply).trim();
                       println!("Assistant> {}\n", clean_reply);
                   }
   }
}

