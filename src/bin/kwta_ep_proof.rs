const IN_DIM: usize = 8;
const HID_DIM: usize = 32;
const OUT_DIM: usize = 4;
const K_ACTIVE: usize = 8;

#[derive(Clone)]
struct ContinuousKwtaSystem {
    w1: Vec<f64>,
    w2: Vec<f64>,
    alpha: f64,
}

impl ContinuousKwtaSystem {
    fn new(seed: u64) -> Self {
        let mut s = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut next_rand = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) as f64 / (u32::MAX as f64) - 0.5) * 1.1
        };
        Self {
            w1: (0..HID_DIM * IN_DIM).map(|_| next_rand()).collect(),
            w2: (0..OUT_DIM * HID_DIM).map(|_| next_rand()).collect(),
            alpha: 0.25,
        }
    }

    #[inline]
    fn act(z: f64) -> f64 { z.tanh() }

    fn pre_h(&self, x: &[f64]) -> Vec<f64> {
        let mut z = vec![0.0; HID_DIM];
        for j in 0..HID_DIM {
            let mut sum = 0.0;
            for i in 0..IN_DIM {
                sum += self.w1[j * IN_DIM + i] * x[i];
            }
            z[j] = sum;
        }
        z
    }

    fn topk_operator(u: &[f64]) -> (Vec<f64>, Vec<bool>, f64) {
        let mut ranked: Vec<(usize, f64)> =
            u.iter().enumerate().map(|(j, &v)| (j, v.abs())).collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        let mut h = vec![0.0; HID_DIM];
        let mut mask = vec![false; HID_DIM];
        for &(idx, _) in ranked.iter().take(K_ACTIVE) {
            mask[idx] = true;
            h[idx] = u[idx];
        }
        let gap = ranked[K_ACTIVE - 1].1 - ranked[K_ACTIVE].1;
        (h, mask, gap)
    }

    fn find_equilibrium(
        &self,
        x: &[f64],
        y_target: &[f64],
        beta: f64,
        steps: usize,
        lr: f64,
        init_state: Option<(&[f64], &[f64])>,
    ) -> (Vec<f64>, Vec<f64>, Vec<bool>, f64) {
        let z1 = self.pre_h(x);
        let act_z1: Vec<f64> = z1.iter().map(|&v| Self::act(v)).collect();

        let (mut u, mut y) = match init_state {
            Some((u_prev, y_prev)) => (u_prev.to_vec(), y_prev.to_vec()),
            None => (
                act_z1.iter().map(|&v| v / (1.0 + self.alpha)).collect(),
                vec![0.0; OUT_DIM],
            ),
        };
        for _ in 0..steps {
            let (h, mask, _) = Self::topk_operator(&u);
            let mut w2_h = vec![0.0; OUT_DIM];
            for o in 0..OUT_DIM {
                let mut sum = 0.0;
                for j in 0..HID_DIM {
                    if mask[j] {
                        sum += self.w2[o * HID_DIM + j] * h[j];
                    }
                }
                w2_h[o] = sum;
            }
            for o in 0..OUT_DIM {
                let df_dy = (y[o] - w2_h[o]) + beta * (y[o] - y_target[o]);
                y[o] -= lr * df_dy;
            }
            for j in 0..HID_DIM {
                let mut feedback = 0.0;
                if mask[j] {
                    for o in 0..OUT_DIM {
                        feedback += self.w2[o * HID_DIM + j] * (y[o] - w2_h[o]);
                    }
                }
                let df_du = (u[j] - act_z1[j]) - feedback + self.alpha * u[j];
                u[j] -= lr * df_du;
            }
        }

        let (_, mask, gap) = Self::topk_operator(&u);
        (u, y, mask, gap)
    }

    fn compute_hessian_lambda_min(&self, mask0: &[bool]) -> f64 {
        let active_indices: Vec<usize> = mask0
            .iter()
            .enumerate()
            .filter_map(|(j, &m)| if m { Some(j) } else { None })
            .collect();

        let n = K_ACTIVE + OUT_DIM;
        let mut h_mat = vec![0.0; n * n];

        for a in 0..K_ACTIVE {
            let ja = active_indices[a];
            h_mat[a * n + a] = 1.0 + self.alpha;
            for b in 0..K_ACTIVE {
                let jb = active_indices[b];
                let mut dot = 0.0;
                for o in 0..OUT_DIM {
                    dot += self.w2[o * HID_DIM + ja] * self.w2[o * HID_DIM + jb];
                }
                h_mat[a * n + b] += dot;
            }
        }
        for a in 0..K_ACTIVE {
            let ja = active_indices[a];
            for o in 0..OUT_DIM {
                let val = -self.w2[o * HID_DIM + ja];
                h_mat[a * n + (K_ACTIVE + o)] = val;
                h_mat[(K_ACTIVE + o) * n + a] = val;
            }
        }
        for o in 0..OUT_DIM {
            h_mat[(K_ACTIVE + o) * n + (K_ACTIVE + o)] = 1.0;
        }

        let eigs = jacobi_eigenvalues(&mut h_mat, n);
        eigs.into_iter().fold(f64::INFINITY, f64::min)
    }

    fn max_drive(&self, y0: &[f64], y_target: &[f64], mask0: &[bool]) -> f64 {
        let mut max_d = 1e-12f64;
        for j in 0..HID_DIM {
            if !mask0[j] { continue; }
            let mut drive = 0.0;
            for o in 0..OUT_DIM {
                drive += self.w2[o * HID_DIM + j] * (y0[o] - y_target[o]);
            }
            max_d = max_d.max(drive.abs());
        }
        max_d
    }

    /// Точный линейный порог смены носителя через резольвенту
    /// ((1+alpha) I + mu W2^T W2) du = mu W2^T (y* - y^0), mu = beta/(1+beta)
    fn exact_linear_beta_crit(
        &self,
        u0: &[f64],
        y0: &[f64],
        y_target: &[f64],
        mask0: &[bool],
    ) -> f64 {
        let active_indices: Vec<usize> = mask0
            .iter()
            .enumerate()
            .filter_map(|(j, &m)| if m { Some(j) } else { None })
            .collect();
        let inactive_indices: Vec<usize> = mask0
            .iter()
            .enumerate()
            .filter_map(|(j, &m)| if !m { Some(j) } else { None })
            .collect();

        // Предвычисляем gram = W2_{:,I0}^T W2_{:,I0} и rhs_base = W2_{:,I0}^T (y* - y^0)
        let mut gram = [0.0f64; K_ACTIVE * K_ACTIVE];
        let mut rhs_base = [0.0f64; K_ACTIVE];
        for a in 0..K_ACTIVE {
            let ja = active_indices[a];
            let mut r_sum = 0.0;
            for o in 0..OUT_DIM {
                r_sum += self.w2[o * HID_DIM + ja] * (y_target[o] - y0[o]);
            }
            rhs_base[a] = r_sum;
            for b in 0..K_ACTIVE {
                let jb = active_indices[b];
                let mut dot = 0.0;
                for o in 0..OUT_DIM {
                    dot += self.w2[o * HID_DIM + ja] * self.w2[o * HID_DIM + jb];
                }
                gram[a * K_ACTIVE + b] = dot;
            }
        }

        // Проверка стабильности конуса при mu: каждый активный u_j после сдвига
        // должен остаться строго выше самого большого неактивного
        let inside_cone = |mu: f64| -> bool {
            let mut mat = vec![0.0; K_ACTIVE * K_ACTIVE];
            let mut rhs = vec![0.0; K_ACTIVE];
            for a in 0..K_ACTIVE {
                rhs[a] = mu * rhs_base[a];
                for b in 0..K_ACTIVE {
                    mat[a * K_ACTIVE + b] = mu * gram[a * K_ACTIVE + b];
                }
                mat[a * K_ACTIVE + a] += 1.0 + self.alpha;
            }
            let du = solve_linear_system(&mut mat, &mut rhs, K_ACTIVE);

            // Для каждого активного ищем, не пересекает ли он какой-либо неактивный
            for a in 0..K_ACTIVE {
                let ja = active_indices[a];
                let u_a_new = (u0[ja] + du[a]).abs();
                for &l in &inactive_indices {
                    if u_a_new <= u0[l].abs() {
                        return false;
                    }
                }
            }
            true
        };

        let mu_max = 2.0 / 3.0; // beta = 2.0
        if inside_cone(mu_max) {
            return 2.0;
        }

        let mut lo = 0.0;
        let mut hi = mu_max;
        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            if inside_cone(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let mu_crit = 0.5 * (lo + hi);
        mu_crit / (1.0 - mu_crit)
    }

    fn find_empirical_beta_crit(
        &self,
        x: &[f64],
        y_target: &[f64],
        u0: &[f64],
        y0: &[f64],
        mask0: &[bool],
    ) -> f64 {
        let mut low = 0.0;
        let mut high = 2.0;

        let (_, _, mask_hi, _) =
            self.find_equilibrium(x, y_target, high, 1200, 0.12, Some((u0, y0)));
        if mask_hi == *mask0 {
            return high;
        }

        for _ in 0..22 {
            let mid = 0.5 * (low + high);
            let (_, _, mask_mid, _) =
                self.find_equilibrium(x, y_target, mid, 1200, 0.12, Some((u0, y0)));
            if mask_mid == *mask0 {
                low = mid;
            } else {
                high = mid;
            }
        }
        0.5 * (low + high)
    }
}

fn jacobi_eigenvalues(a: &mut [f64], n: usize) -> Vec<f64> {
    for _ in 0..100 {
        let mut max_val = 0.0;
        let mut p = 0;
        let mut q = 1;
        for i in 0..n {
            for j in (i + 1)..n {
                let v = a[i * n + j].abs();
                if v > max_val {
                    max_val = v;
                    p = i;
                    q = j;
                }
            }
        }
        if max_val < 1e-13 { break; }
        let app = a[p * n + p];
        let aqq = a[q * n + q];
        let apq = a[p * n + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        a[p * n + p] = app - t * apq;
        a[q * n + q] = aqq + t * apq;
        a[p * n + q] = 0.0;
        a[q * n + p] = 0.0;
        for r in 0..n {
            if r != p && r != q {
                let arp = a[r * n + p];
                let arq = a[r * n + q];
                a[r * n + p] = c * arp - s * arq;
                a[p * n + r] = a[r * n + p];
                a[r * n + q] = s * arp + c * arq;
                a[q * n + r] = a[r * n + q];
            }
        }
    }
    (0..n).map(|i| a[i * n + i]).collect()
}

fn solve_linear_system(a: &mut [f64], b: &mut [f64], n: usize) -> Vec<f64> {
    for i in 0..n {
        let mut pivot = i;
        for r in (i + 1)..n {
            if a[r * n + i].abs() > a[pivot * n + i].abs() {
                pivot = r;
            }
        }
        for c in i..n {
            a.swap(i * n + c, pivot * n + c);
        }
        b.swap(i, pivot);

        let diag = a[i * n + i];
        if diag.abs() < 1e-14 { continue; }
        for r in (i + 1)..n {
            let factor = a[r * n + i] / diag;
            for c in i..n {
                a[r * n + c] -= factor * a[i * n + c];
            }
            b[r] -= factor * b[i];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for c in (i + 1)..n {
            sum -= a[i * n + c] * x[c];
        }
        let diag = a[i * n + i];
        if diag.abs() > 1e-14 {
            x[i] = sum / diag;
        }
    }
    x
}

fn pearson_corr(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    num / (dx2.sqrt() * dy2.sqrt()).max(1e-12)
}

fn main() {
    let x = [0.8, -0.4, 0.6, 0.2, -0.9, 0.3, 0.5, -0.7];
    let y_target = [1.5, -1.2, 0.9, 1.4];

    let n_seeds = 200;
    let mut beta_emps = Vec::new();
    let mut beta_bound_old = Vec::new();
    let mut beta_bound_new = Vec::new();
    let mut count_old = 0;
    let mut count_new = 0;

    println!("Сравнение двух предикторов beta_crit на {} seed'ах:", n_seeds);
    println!("  old = delta_k * lambda_min / max_drive  (эвристика)");
    println!("  new = резольвента ((1+a)I + mu W2^T W2)^-1  (точный линейный)");
    println!("---------------------------------------------------------------------------------------------");
    println!("Seed | delta_k  | beta_old | beta_new | beta_emp | old/emp | new/emp");
    println!("---------------------------------------------------------------------------------------------");

    for seed in 1..=(n_seeds as u64) {
        let sys = ContinuousKwtaSystem::new(seed);

        let (u0, y0, mask0, gap0) =
            sys.find_equilibrium(&x, &y_target, 0.0, 1500, 0.12, None);

        let lambda_min = sys.compute_hessian_lambda_min(&mask0);
        let max_d = sys.max_drive(&y0, &y_target, &mask0);

        let beta_old = (gap0 * lambda_min) / max_d;
        let beta_new = sys.exact_linear_beta_crit(&u0, &y0, &y_target, &mask0);

        let beta_emp = sys.find_empirical_beta_crit(&x, &y_target, &u0, &y0, &mask0);

        if beta_emp < 1.99 {
            if beta_emp >= beta_old { count_old += 1; }
            if beta_emp >= beta_new { count_new += 1; }

            if beta_emps.len() < 10 {
                println!(
                    "{:4} | {:8.5} | {:8.5} | {:8.5} | {:8.5} | {:7.2}x | {:7.2}x",
                    seed, gap0, beta_old, beta_new, beta_emp,
                    beta_emp / beta_old.max(1e-12),
                    beta_emp / beta_new.max(1e-12)
                );
            }
            beta_emps.push(beta_emp);
            beta_bound_old.push(beta_old);
            beta_bound_new.push(beta_new);
        }
    }

    let valid = beta_emps.len();
    let r_old = pearson_corr(&beta_bound_old, &beta_emps);
    let r_new = pearson_corr(&beta_bound_new, &beta_emps);

    let log_old: Vec<f64> = beta_bound_old.iter().map(|v| v.max(1e-12).ln()).collect();
    let log_new: Vec<f64> = beta_bound_new.iter().map(|v| v.max(1e-12).ln()).collect();
    let log_emp: Vec<f64> = beta_emps.iter().map(|v| v.max(1e-12).ln()).collect();
    let r_log_old = pearson_corr(&log_old, &log_emp);
    let r_log_new = pearson_corr(&log_new, &log_emp);

    println!("---------------------------------------------------------------------------------------------");
    println!("Валидных случаев: {}", valid);
    println!("Строгая нижняя граница выполнена:");
    println!("  old: {}/{} ({:.1}%)", count_old, valid, 100.0 * count_old as f64 / valid as f64);
    println!("  new: {}/{} ({:.1}%)", count_new, valid, 100.0 * count_new as f64 / valid as f64);
    println!();
    println!("Корреляция Пирсона r(beta, beta_emp):");
    println!("  old: {:.4}", r_old);
    println!("  new: {:.4}", r_new);
    println!("Логарифмическая корреляция r(ln beta, ln beta_emp):");
    println!("  old: {:.4}", r_log_old);
    println!("  new: {:.4}", r_log_new);
}