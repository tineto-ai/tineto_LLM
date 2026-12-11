use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};

const D_IN: usize = 48;
const D_OUT: usize = 16;
const D: usize = D_IN + D_OUT;
const HIDDEN: usize = 256;

#[derive(Clone)]
struct Layer {
    dim_in: usize,
    dim_out: usize,
    w: Vec<f64>,
    b: Vec<f64>,
    w_star: Vec<f64>,
    omega: Vec<f64>,
    x: Vec<f64>,
    eps: Vec<f64>,
}

impl Layer {
    fn new(dim_lower: usize, dim_upper: usize, seed: u64) -> Self {
        let mut s = seed;
        let mut next_rand = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) as f64 / (u32::MAX as f64) - 0.5) * 0.35
        };
        let size = dim_lower * dim_upper;
        let w: Vec<f64> = (0..size).map(|_| next_rand()).collect();
        let b: Vec<f64> = (0..dim_lower).map(|_| next_rand() * 0.1).collect();
        Self {
            dim_in: dim_upper,
            dim_out: dim_lower,
            w_star: w.clone(),
            w,
            b,
            omega: vec![0.0; size],
            x: vec![0.0; dim_upper],
            eps: vec![0.0; dim_lower],
        }
    }

    #[inline]
    fn act(z: f64) -> f64 { z.tanh() }

    #[inline]
    fn d_act(z: f64) -> f64 {
        let t = z.tanh();
        1.0 - t * t
    }

    #[inline]
    fn sigmoid(z: f64) -> f64 {
        1.0 / (1.0 + (-z.clamp(-20.0, 20.0)).exp())
    }

    #[inline]
    fn d_sigmoid(z: f64) -> f64 {
        let s = Self::sigmoid(z);
        s * (1.0 - s)
    }

    fn predict_lower(&self) -> Vec<f64> {
        let mut pred = self.b.clone();
        for i in 0..self.dim_out {
            let mut sum = 0.0;
            for j in 0..self.dim_in {
                sum += self.w[i * self.dim_in + j] * Self::act(self.x[j]);
            }
            pred[i] += sum;
        }
        pred
    }

    fn predict_lower_gated(&self, gate: &[f64]) -> Vec<f64> {
        let mut pred = self.b.clone();
        for i in 0..self.dim_out {
            let mut sum = 0.0;
            for j in 0..self.dim_in {
                sum += self.w[i * self.dim_in + j] * (Self::act(self.x[j]) * gate[j]);
            }
            pred[i] += sum;
        }
        pred
    }

    fn normalize_weights(&mut self) {
        for i in 0..self.dim_out {
            let mut norm_sq = 0.0;
            for j in 0..self.dim_in {
                let val = self.w[i * self.dim_in + j];
                norm_sq += val * val;
            }
            let norm = norm_sq.sqrt();
            if norm > 2.5 {
                let scale = 2.5 / norm;
                for j in 0..self.dim_in {
                    self.w[i * self.dim_in + j] *= scale;
                }
            }
        }
    }
}

struct CoreAgent {
    l1: Layer,
    l2: Layer,
    w_gate: Vec<f64>,
    b_gate: Vec<f64>,
    w_gate_star: Vec<f64>,
    omega_gate: Vec<f64>,
    lr_x: f64,
    lr_w: f64,
    gamma: f64,
    lambda_mem: f64,
    err_ema: f64,
    total_steps: u64,
    consolidate_count: u64,
}

impl CoreAgent {
    fn new() -> Self {
        let mut s = 987654321u64;
        let mut next_rand = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) as f64 / (u32::MAX as f64) - 0.5) * 1.2
        };
        let w_gate: Vec<f64> = (0..HIDDEN * D_IN).map(|_| next_rand()).collect();
        let b_gate = vec![0.0; HIDDEN];
        let w_gate_star = w_gate.clone();
        let omega_gate = vec![0.0; HIDDEN * D_IN];

        let mut agent = Self {
            l1: Layer::new(D, HIDDEN, 42),
            l2: Layer::new(HIDDEN, D, 1337),
            w_gate,
            b_gate,
            w_gate_star,
            omega_gate,
            lr_x: 0.16,
            lr_w: 0.065,
            gamma: 0.0002,
            lambda_mem: 14.0,
            err_ema: 0.0,
            total_steps: 0,
            consolidate_count: 0,
        };
        agent.l2.x[0] = 1.5;
        agent
    }

    fn compute_gate(&self) -> (Vec<f64>, Vec<f64>) {
        let mut pre_gate = self.b_gate.clone();
        let mut gate = vec![0.0; HIDDEN];
        for j in 0..HIDDEN {
            let mut sum = 0.0;
            for k in 0..D_IN {
                sum += self.w_gate[j * D_IN + k] * Layer::act(self.l2.x[k]);
            }
            pre_gate[j] += sum;
            gate[j] = Layer::sigmoid(pre_gate[j]);
        }
        let mut ranked: Vec<(usize, f64)> = gate.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let mut sparse_gate = vec![0.0; HIDDEN];
        for &(idx, val) in ranked.iter().take(HIDDEN / 4) {
            sparse_gate[idx] = val;
        }
        (pre_gate, sparse_gate)
    }

    fn predict_only(&mut self, stimulus: &[f64], steps: usize) -> (Vec<f64>, Vec<f64>) {
        let saved_x = self.l1.x.clone();
        let saved_eps = self.l1.eps.clone();
        self.l1.x.fill(0.0);
        let (_, gate) = self.compute_gate();

        for _ in 0..steps {
            let pred0 = self.l1.predict_lower_gated(&gate);
            for i in 0..D_IN {
                self.l1.eps[i] = stimulus[i] - pred0[i];
            }
            for i in D_IN..D {
                self.l1.eps[i] = 0.0;
            }
            let pred1 = self.l2.predict_lower();
            for j in 0..HIDDEN {
                self.l2.eps[j] = self.l1.x[j] - pred1[j];
            }
            for j in 0..HIDDEN {
                if gate[j] == 0.0 {
                    self.l1.x[j] = 0.0;
                    continue;
                }
                let mut bu = 0.0;
                for i in 0..D_IN {
                    bu += self.l1.w[i * HIDDEN + j] * self.l1.eps[i];
                }
                let dx1 = -0.15 * self.l2.eps[j] + Layer::d_act(self.l1.x[j]) * gate[j] * bu;
                self.l1.x[j] += self.lr_x * dx1;
            }
        }
        let pred = self.l1.predict_lower_gated(&gate);
        let eff = (0..HIDDEN).map(|j| Layer::act(self.l1.x[j]) * gate[j]).collect();
        self.l1.x = saved_x;
        self.l1.eps = saved_eps;
        (pred, eff)
    }

    fn relax_clamped(&mut self, x0: &[f64], gate: &[f64], steps: usize) -> Vec<f64> {
        for _ in 0..steps {
            let pred0 = self.l1.predict_lower_gated(gate);
            for i in 0..D {
                self.l1.eps[i] = x0[i] - pred0[i];
            }
            let pred1 = self.l2.predict_lower();
            for j in 0..HIDDEN {
                self.l2.eps[j] = self.l1.x[j] - pred1[j];
            }
            for j in 0..HIDDEN {
                if gate[j] == 0.0 { continue; }
                let mut bu = 0.0;
                for i in 0..D {
                    bu += self.l1.w[i * HIDDEN + j] * self.l1.eps[i];
                }
                let dx1 = -0.15 * self.l2.eps[j] + Layer::d_act(self.l1.x[j]) * gate[j] * bu;
                self.l1.x[j] += self.lr_x * dx1;
            }
        }
        (0..HIDDEN).map(|j| Layer::act(self.l1.x[j]) * gate[j]).collect()
    }

    fn relax_free(&mut self, stimulus: &[f64], steps: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        self.l1.x.fill(0.0);
        let (_, gate) = self.compute_gate();
        for _ in 0..steps {
            let pred0 = self.l1.predict_lower_gated(&gate);
            for i in 0..D_IN {
                self.l1.eps[i] = stimulus[i] - pred0[i];
            }
            for i in D_IN..D {
                self.l1.eps[i] = 0.0;
            }
            let pred1 = self.l2.predict_lower();
            for j in 0..HIDDEN {
                self.l2.eps[j] = self.l1.x[j] - pred1[j];
            }
            for j in 0..HIDDEN {
                if gate[j] == 0.0 {
                    self.l1.x[j] = 0.0;
                    continue;
                }
                let mut bu = 0.0;
                for i in 0..D_IN {
                    bu += self.l1.w[i * HIDDEN + j] * self.l1.eps[i];
                }
                let dx1 = -0.15 * self.l2.eps[j] + Layer::d_act(self.l1.x[j]) * gate[j] * bu;
                self.l1.x[j] += self.lr_x * dx1;
            }
        }
        let pred_free = self.l1.predict_lower_gated(&gate);
        let eff = (0..HIDDEN).map(|j| Layer::act(self.l1.x[j]) * gate[j]).collect();
        (pred_free, eff, gate)
    }

    fn step(&mut self, x0_true: &[f64]) -> f64 {
        self.total_steps += 1;
        let (pred_free, eff_free, gate) = self.relax_free(&x0_true[..D_IN], 35);
        let pred_err = mse(&pred_free[D_IN..], &x0_true[D_IN..]);

        if self.err_ema == 0.0 {
            self.err_ema = pred_err;
        } else {
            self.err_ema = 0.95 * self.err_ema + 0.05 * pred_err;
        }

        let beta = 0.02;
        let scale_ep = (D_IN as f64 / 16.0).sqrt();
        let x0_nudged: Vec<f64> = (0..D)
            .map(|i| pred_free[i] + beta * (x0_true[i] - pred_free[i]))
            .collect();

        let eff_clamp = self.relax_clamped(&x0_nudged, &gate, 50);
        let pred_clamped = self.l1.predict_lower_gated(&gate);
        let eps_clamped: Vec<f64> = (0..D).map(|i| x0_true[i] - pred_clamped[i]).collect();

        let cur_err = mse(&pred_free[D_IN..], &x0_true[D_IN..]);
        let consolidate = cur_err < self.err_ema;

        if consolidate {
            self.consolidate_count += 1;
        }

        for i in 0..D {
            let eps_free_i = if i < D_IN { x0_true[i] - pred_free[i] } else { 0.0 };
            let b_grad = x0_true[i] - pred_free[i];
            self.l1.b[i] += self.lr_w * (b_grad - self.gamma * self.l1.b[i]);

            for j in 0..HIDDEN {
                let idx = i * HIDDEN + j;
                if gate[j] == 0.0 { continue; }
                let grad = if i < D_IN {
                    (eps_clamped[i] * eff_clamp[j] - eps_free_i * eff_free[j]) / (beta * scale_ep)
                } else {
                    let nudged_err = x0_nudged[i] - pred_clamped[i];
                    (nudged_err * eff_clamp[j]) / (beta * scale_ep)
                };
                let eff_lr = self.lr_w / (1.0 + 20.0 * self.l1.omega[idx]);
                let stiff = eff_lr * self.lambda_mem * self.l1.omega[idx];
                self.l1.w[idx] = (self.l1.w[idx] + eff_lr * grad + stiff * self.l1.w_star[idx])
                    / (1.0 + stiff + eff_lr * self.gamma);
                if consolidate {
                    let importance = eps_clamped[i].powi(2) * eff_clamp[j].powi(2);
                    self.l1.omega[idx] = (0.97 * self.l1.omega[idx] + 0.03 * importance).min(4.0);
                    self.l1.w_star[idx] = 0.90 * self.l1.w_star[idx] + 0.10 * self.l1.w[idx];
                }
            }
        }
        self.l1.normalize_weights();

        let (pre_gate, _) = self.compute_gate();
        for j in 0..HIDDEN {
            let mut bu = 0.0;
            for i in 0..D {
                bu += self.l1.w[i * HIDDEN + j] * (x0_true[i] - pred_free[i]);
            }
            let d_gate = Layer::act(self.l1.x[j]) * Layer::d_sigmoid(pre_gate[j]) * bu;
            self.b_gate[j] += (self.lr_w * 0.4) * (d_gate - self.gamma * self.b_gate[j]);
            for k in 0..D_IN {
                let idx = j * D_IN + k;
                let act_k = Layer::act(self.l2.x[k]);
                let lr_g = self.lr_w * 0.6;
                let stiff_g = lr_g * self.lambda_mem * self.omega_gate[idx];
                self.w_gate[idx] = (self.w_gate[idx]
                    + lr_g * (d_gate * act_k)
                    + stiff_g * self.w_gate_star[idx])
                    / (1.0 + stiff_g + lr_g * self.gamma);
                if consolidate {
                    let imp = d_gate.powi(2) * act_k.powi(2);
                    self.omega_gate[idx] = (0.97 * self.omega_gate[idx] + 0.03 * imp).min(4.0);
                    self.w_gate_star[idx] = 0.90 * self.w_gate_star[idx] + 0.10 * self.w_gate[idx];
                }
            }
        }
        pred_err
    }

    /// Нормирует omega так, чтобы средняя важность по всем синапсам была ~1.
    /// Без этого importance ~1e-8, и упругая защита на 6 порядков слабее градиента.
    fn normalize_importance(&mut self) {
        let n = self.l1.omega.len() as f64;
        let mean = self.l1.omega.iter().sum::<f64>() / n.max(1.0);
        if mean > 1e-12 {
            let scale = 1.0 / mean;
            for o in self.l1.omega.iter_mut() {
                *o = (*o * scale).min(1e6);
            }
        }
        let ng = self.omega_gate.len() as f64;
        let mean_g = self.omega_gate.iter().sum::<f64>() / ng.max(1.0);
        if mean_g > 1e-12 {
            let scale_g = 1.0 / mean_g;
            for o in self.omega_gate.iter_mut() {
                *o = (*o * scale_g).min(1e6);
            }
        }
    }

    fn avg_stiffness(&self) -> f64 {
        self.l1.omega.iter().sum::<f64>() / (self.l1.omega.len() as f64)
    }

    fn diag(&self) -> (usize, f64, f64) {
        let (_, gate) = self.compute_gate();
        let mut active = 0;
        let mut sum_eff = 0.0;
        let mut sum_eps = 0.0;
        let mut cnt = 0;
        for j in 0..HIDDEN {
            if gate[j] == 0.0 { continue; }
            active += 1;
            let eff = Layer::act(self.l1.x[j]) * gate[j];
            sum_eff += eff;
            for i in 0..D_IN {
                sum_eps += self.l1.eps[i].abs();
            }
            cnt += 1;
        }
        let avg_eff = if cnt > 0 { sum_eff / cnt as f64 } else { 0.0 };
        let avg_eps = if cnt > 0 { sum_eps / (cnt as f64 * D_IN as f64) } else { 0.0 };
        (active, avg_eff, avg_eps)
    }
}

struct WordSpace {
    word_to_vec: HashMap<String, [f64; D_OUT]>,
}

impl WordSpace {
    fn new() -> Self {
        Self { word_to_vec: HashMap::new() }
    }

    fn hash_word(word: &str) -> [f64; D_OUT] {
        let mut h: u64 = 14695981039346656037;
        for b in word.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(1099511628211);
        }
        let mut v = [0.0; D_OUT];
        for item in &mut v {
            h = h.wrapping_mul(6364136223846793005).wrapping_add(1);
            *item = (h >> 33) as f64 / (u32::MAX as f64) - 0.5;
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-6);
        for item in &mut v {
            *item /= norm;
        }
        v
    }

    fn register_and_get(&mut self, word: &str) -> [f64; D_OUT] {
        if let Some(&v) = self.word_to_vec.get(word) {
            v
        } else {
            let v = Self::hash_word(word);
            self.word_to_vec.insert(word.to_string(), v);
            v
        }
    }

    fn decode_nearest(&self, pred_tail: &[f64], exclude: &[&str]) -> String {
        let norm_p: f64 = pred_tail.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-6);
        let mut best_word = String::from("...");
        let mut best_cos = f64::NEG_INFINITY;
        for (word, emb) in &self.word_to_vec {
            if exclude.contains(&word.as_str()) {
                continue;
            }
            let dot: f64 = pred_tail.iter().zip(emb.iter()).map(|(a, b)| a * b).sum();
            let norm_e: f64 = emb.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-6);
            let cos = dot / (norm_p * norm_e);
            if cos > best_cos {
                best_cos = cos;
                best_word = word.clone();
            }
        }
        best_word
    }
}

fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            for lc in ch.to_lowercase() {
                current.push(lc);
            }
        } else {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
            if !ch.is_whitespace() {
                tokens.push(ch.to_string());
            }
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

fn mse(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum::<f64>() / (a.len() as f64)
}

fn save_state(path: &str, agent: &CoreAgent, space: &WordSpace) -> io::Result<()> {
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    w.write_all(&agent.total_steps.to_le_bytes())?;
    w.write_all(&agent.err_ema.to_le_bytes())?;
    w.write_all(&agent.consolidate_count.to_le_bytes())?;
    let write_vec = |w: &mut BufWriter<File>, v: &[f64]| -> io::Result<()> {
        w.write_all(&(v.len() as u64).to_le_bytes())?;
        for &val in v {
            w.write_all(&val.to_le_bytes())?;
        }
        Ok(())
    };
    write_vec(&mut w, &agent.l1.w)?;
    write_vec(&mut w, &agent.l1.b)?;
    write_vec(&mut w, &agent.l1.w_star)?;
    write_vec(&mut w, &agent.l1.omega)?;
    write_vec(&mut w, &agent.l2.w)?;
    write_vec(&mut w, &agent.l2.b)?;
    write_vec(&mut w, &agent.l2.w_star)?;
    write_vec(&mut w, &agent.l2.omega)?;
    write_vec(&mut w, &agent.w_gate)?;
    write_vec(&mut w, &agent.b_gate)?;
    write_vec(&mut w, &agent.w_gate_star)?;
    write_vec(&mut w, &agent.omega_gate)?;
    w.write_all(&(space.word_to_vec.len() as u64).to_le_bytes())?;
    for (word, emb) in &space.word_to_vec {
        let bytes = word.as_bytes();
        w.write_all(&(bytes.len() as u32).to_le_bytes())?;
        w.write_all(bytes)?;
        for &val in emb {
            w.write_all(&val.to_le_bytes())?;
        }
    }
    w.flush()
}

fn load_state(path: &str) -> io::Result<(CoreAgent, WordSpace)> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    let mut buf8 = [0u8; 8];
    r.read_exact(&mut buf8)?;
    let total_steps = u64::from_le_bytes(buf8);
    r.read_exact(&mut buf8)?;
    let err_ema = f64::from_le_bytes(buf8);
    r.read_exact(&mut buf8)?;
    let consolidate_count = u64::from_le_bytes(buf8);

    let read_vec = |r: &mut BufReader<File>| -> io::Result<Vec<f64>> {
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b8)?;
        let len = u64::from_le_bytes(b8) as usize;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            r.read_exact(&mut b8)?;
            out.push(f64::from_le_bytes(b8));
        }
        Ok(out)
    };

    let mut agent = CoreAgent::new();
    agent.total_steps = total_steps;
    agent.err_ema = err_ema;
    agent.consolidate_count = consolidate_count;
    agent.l1.w = read_vec(&mut r)?;
    agent.l1.b = read_vec(&mut r)?;
    agent.l1.w_star = read_vec(&mut r)?;
    agent.l1.omega = read_vec(&mut r)?;
    agent.l2.w = read_vec(&mut r)?;
    agent.l2.b = read_vec(&mut r)?;
    agent.l2.w_star = read_vec(&mut r)?;
    agent.l2.omega = read_vec(&mut r)?;
    agent.w_gate = read_vec(&mut r)?;
    agent.b_gate = read_vec(&mut r)?;
    agent.w_gate_star = read_vec(&mut r)?;
    agent.omega_gate = read_vec(&mut r)?;

    r.read_exact(&mut buf8)?;
    let vocab_len = u64::from_le_bytes(buf8) as usize;
    let mut space = WordSpace::new();
    let mut buf4 = [0u8; 4];
    for _ in 0..vocab_len {
        r.read_exact(&mut buf4)?;
        let slen = u32::from_le_bytes(buf4) as usize;
        let mut sbytes = vec![0u8; slen];
        r.read_exact(&mut sbytes)?;
        let word = String::from_utf8_lossy(&sbytes).to_string();
        let mut emb = [0.0; D_OUT];
        for val in &mut emb {
            r.read_exact(&mut buf8)?;
            *val = f64::from_le_bytes(buf8);
        }
        space.word_to_vec.insert(word, emb);
    }
    Ok((agent, space))
}

fn train_on_text(agent: &mut CoreAgent, space: &mut WordSpace, text: &str, epochs: usize) -> usize {
    let tokens = tokenize(text);
    for t in &tokens {
        space.register_and_get(t);
    }
    if tokens.len() < 4 {
        return 0;
    }
    let mut updates = 0;
    for _ in 0..epochs {
        for w in tokens.windows(4) {
            let e0 = space.register_and_get(&w[0]);
            let e1 = space.register_and_get(&w[1]);
            let e2 = space.register_and_get(&w[2]);
            let et = space.register_and_get(&w[3]);
            let mut x0 = vec![0.0; D];
            x0[0..16].copy_from_slice(&e0);
            x0[16..32].copy_from_slice(&e1);
            x0[32..48].copy_from_slice(&e2);
            x0[48..64].copy_from_slice(&et);
            agent.step(&x0);
            updates += 1;
        }
    }
    // Нормировка важности после обучения
    agent.normalize_importance();
    updates
}

fn generate_reply(agent: &mut CoreAgent, space: &mut WordSpace, seed_tokens: &[String], max_len: usize) -> String {
    if space.word_to_vec.is_empty() {
        return String::from("(память пуста — напиши фразу или /teach <файл>)");
    }
    let mut ctx: Vec<String> = if seed_tokens.len() >= 3 {
        seed_tokens[seed_tokens.len() - 3..].to_vec()
    } else {
        let mut padded = vec![".".to_string(); 3 - seed_tokens.len()];
        padded.extend_from_slice(seed_tokens);
        padded
    };
    let mut generated = Vec::new();
    for _ in 0..max_len {
        let e0 = space.register_and_get(&ctx[0]);
        let e1 = space.register_and_get(&ctx[1]);
        let e2 = space.register_and_get(&ctx[2]);
        let mut stim = vec![0.0; D_IN];
        stim[0..16].copy_from_slice(&e0);
        stim[16..32].copy_from_slice(&e1);
        stim[32..48].copy_from_slice(&e2);
        let (pred, _) = agent.predict_only(&stim, 30);
        let next_word = space.decode_nearest(&pred[D_IN..], &[ctx[2].as_str()]);
        generated.push(next_word.clone());
        ctx.remove(0);
        ctx.push(next_word);
    }
    generated.join(" ")
}

fn main() {
    let state_file = "agent.bin";
    let (mut agent, mut space) = match load_state(state_file) {
        Ok(loaded) => {
            println!(
                "Загружен снимок из {} (шагов: {}, слов: {})",
                state_file, loaded.0.total_steps, loaded.1.word_to_vec.len()
            );
            loaded
        }
        Err(_) => {
            println!("Новый агент tineto_LLM (EP + k-WTA + IMEX EWC).");
            (CoreAgent::new(), WordSpace::new())
        }
    };
    println!("Команды: /teach <файл> | /gen <фраза> | /stats | /save | /help | /diag | /quit");
    println!("Или просто пиши текст — агент учится и отвечает.\n");

    let stdin = io::stdin();
    let mut turn: u64 = 0;
    for line in stdin.lock().lines() {
        let input = match line {
            Ok(l) => l.trim().to_string(),
            Err(_) => break,
        };
        if input.is_empty() {
            continue;
        }
        if input == "/quit" || input == "/exit" {
            let _ = save_state(state_file, &agent, &space);
            println!("Память сохранена в {}. Выход.", state_file);
            break;
        } else if input == "/save" {
            match save_state(state_file, &agent, &space) {
                Ok(_) => println!("Снимок сохранён в {}.", state_file),
                Err(e) => println!("Ошибка сохранения: {}", e),
            }
        } else if input == "/help" {
            println!("Команды:");
            println!("  /teach <файл>  — обучить на файле (3 эпохи)");
            println!("  /gen <фраза>   — сгенерировать ответ по фразе");
            println!("  /stats         — шаги, словарь, err_ema, stiffness, consolidate");
            println!("  /diag          — диагностика (активные нейроны, avg_eff, avg_eps)");
            println!("  /save          — сохранить agent.bin");
            println!("  /quit          — сохранить и выйти");
            println!("  <текст>        — обучиться на тексте и ответить");
        } else if input == "/stats" {
            let cons_pct = if agent.total_steps > 0 {
                100.0 * agent.consolidate_count as f64 / agent.total_steps as f64
            } else {
                0.0
            };
            println!(
                "шагов={} | словарь={} слов | err_ema={:.5e} | stiffness={:.6e} | consolidate={:.1}% ({}/{})",
                agent.total_steps,
                space.word_to_vec.len(),
                agent.err_ema,
                agent.avg_stiffness(),
                cons_pct,
                agent.consolidate_count,
                agent.total_steps
            );
        } else if input == "/diag" {
            let (active, avg_eff, avg_eps) = agent.diag();
            println!(
                "diag: active={} | avg_eff={:.4e} | avg_eps={:.4e}",
                active, avg_eff, avg_eps
            );
        } else if let Some(path) = input.strip_prefix("/teach ") {
            match fs::read_to_string(path.trim()) {
                Ok(content) => {
                    let steps = train_on_text(&mut agent, &mut space, &content, 3);
                    println!(
                        "Изучен '{}' ({} обновлений, словарь: {} слов, err_ema={:.5e}).",
                        path.trim(),
                        steps,
                        space.word_to_vec.len(),
                        agent.err_ema
                    );
                }
                Err(e) => println!("Не удалось прочитать файл: {}", e),
            }
        } else if let Some(prompt) = input.strip_prefix("/gen ") {
            let tokens = tokenize(prompt);
            let reply = generate_reply(&mut agent, &mut space, &tokens, 12);
            println!("Agent [frozen]> {}", reply);
        } else {
            let tokens = tokenize(&input);
            train_on_text(&mut agent, &mut space, &input, 4);
            let reply = generate_reply(&mut agent, &mut space, &tokens, 10);
            println!("Agent> {}", reply);

            turn += 1;
            if turn % 50 == 0 {
                let _ = save_state(state_file, &agent, &space);
            }
        }
    }
}