//! Fixed point V = T(V) of the layer-0 values, one bag size after the other.
//!
//! With u = 1 + gamma V the equation is u = 1 + P(u), where P(u) is the best
//! expected u at the end of the section with a discount for each placed piece.
//! P is monotone and P(t u) = t P(u).
//!
//! A four-line clear takes ten pieces and a two-line clear five, so a state with
//! b pieces in the bag ends the section with `four(b)` or `two(b)` pieces. Without
//! two-line clears the operator of a policy is therefore 7-cyclic, and for a value
//! of thousands it has seven eigenvalues close to modulus one. Going through the
//! bag sizes in the order 1 4 7 3 6 2 5 and using new values at once makes a sweep
//! seven steps of value iteration, with one slow mode left, the common scale.
//!
//! Such a sweep maps the old u to c + H u, where c is the expected discounted
//! number of clears before an old value is read. The fixed point is x / e with
//! x - H x = e c. `extrapolate` takes the shape x from the last sweeps (Anderson
//! mixing) and e as one more unknown of the same least squares problem. An inexact
//! c slows this down but does not move the fixed point.
use super::plan::Plan;
use super::rows::Real;
use super::sweep::{Cache, Timing};
use std::time::Instant;

const ORDER: [usize; 7] = [1, 4, 7, 3, 6, 2, 5];
/// Pieces in the bag after ten and after five more pieces.
fn four(b: usize) -> usize {
    (b + 3) % 7 + 1
}
fn two(b: usize) -> usize {
    (b + 1) % 7 + 1
}

pub struct Options {
    pub gamma: f64,
    /// Accepted |T(V) - V|.
    pub tolerance: f64,
    pub max_sweeps: usize,
    /// Keep the layer-5 structures between sweeps.
    pub keep: bool,
    /// Start in f64, for values that are already close.
    pub fine: bool,
}
pub struct Solution {
    pub values: Vec<f64>,
    pub sweeps: usize,
    /// Bound on |T(V) - V|, and what follows for |V - V*|.
    pub residual: f64,
    pub error: f64,
}
/// Change per sweep below which f32 rounding limits the extrapolation, and the
/// same relative to the largest value.
const FINE: f64 = 1.0;
const ROUNDING: f64 = 1e-5;
/// Sweeps used for it.
const HISTORY: usize = 4;

/// Least squares b = sum_i x_i columns_i by Gram-Schmidt. Columns that nearly
/// depend on earlier ones get 0.
fn least_squares(dot: &dyn Fn(&[f64], &[f64]) -> f64, columns: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    // Orthonormal vectors, and for each the column and its products with them.
    let mut basis: Vec<(Vec<f64>, usize, Vec<f64>)> = Vec::new();
    for (i, column) in columns.iter().enumerate() {
        let (mut v, mut row) = (column.clone(), vec![0.0; basis.len()]);
        // The second round removes the rounding errors of the first.
        for _ in 0..2 {
            for (product, (q, ..)) in row.iter_mut().zip(&basis) {
                let d = dot(q, &v);
                v.iter_mut().zip(q).for_each(|(v, q)| *v -= d * q);
                *product += d;
            }
        }
        let rest = dot(&v, &v).sqrt();
        if rest > 1e-6 * dot(column, column).sqrt() {
            v.iter_mut().for_each(|v| *v /= rest);
            row.push(rest);
            basis.push((v, i, row));
        }
    }
    let mut x = vec![0.0; columns.len()];
    let mut y: Vec<f64> = basis.iter().map(|(q, ..)| dot(q, b)).collect();
    for (k, (_, i, row)) in basis.iter().enumerate().rev() {
        y[k] /= row[k];
        x[*i] = y[k];
        for l in 0..k {
            y[l] -= row[l] * y[k];
        }
    }
    x
}

/// Next u from (old u, new u) of the last sweeps, newest first.
fn extrapolate(weight: &[f64], c: &[f64], past: &[[Vec<f64>; 2]]) -> Vec<f64> {
    let dot = |a: &[f64], b: &[f64]| -> f64 {
        a.iter()
            .zip(b)
            .zip(weight)
            .map(|((a, b), w)| a * b * w)
            .sum()
    };
    let size = |x: &[f64]| -> f64 { x.iter().zip(weight).map(|(x, w)| x * w).sum() };
    let minus =
        |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(a, b)| a - b).collect() };
    // Shapes x of size one, as H x and x - H x.
    let shapes: Vec<[Vec<f64>; 2]> = past
        .iter()
        .map(|[old, new]| {
            let s = size(old);
            let h: Vec<f64> = new.iter().zip(c).map(|(y, c)| (y - c) / s).collect();
            let r = old.iter().zip(&h).map(|(x, h)| x / s - h).collect();
            [h, r]
        })
        .collect();
    // r = e c + sum_j g_j (r - r_j) for the residuals r_j of earlier sweeps.
    let ([h, r], earlier) = shapes.split_first().expect("one sweep");
    let mut columns = vec![c.to_vec()];
    columns.extend(earlier.iter().map(|[_, other]| minus(r, other)));
    let x = least_squares(&dot, &columns, r);
    let mut mixed = h.clone();
    for ([other, _], g) in earlier.iter().zip(&x[1..]) {
        for ((m, h), o) in mixed.iter_mut().zip(h).zip(other) {
            *m -= g * (h - o);
        }
    }
    // Never raise the size more than tenfold.
    let s = size(&past[0][0]);
    let t = if x[0] * s > 0.1 { 1.0 / x[0] } else { 10.0 * s };
    c.iter()
        .zip(&mixed)
        .map(|(c, m)| (c + t * m).max(0.0))
        .collect()
}

/// Renew the values with `size` pieces in the bag. The operator is applied to
/// values rounded to F.
fn renew<F: Real>(
    plan: &Plan,
    v: &mut [f64],
    size: usize,
    gamma: f64,
    cache: &Cache,
    time: &mut Timing,
) {
    let input: Vec<F> = v.iter().map(|&x| F::from_f64(x)).collect();
    let new = plan.sweep(&input, F::from_f64(gamma), size, cache, time);
    for ((v, new), s) in v.iter_mut().zip(new).zip(&plan.queue.states) {
        if s.1.count_ones() as usize == size {
            *v = new.f64();
        }
    }
}

/// Solve from `start`. `progress` gets the values after every sweep.
pub fn solve(
    plan: &Plan,
    start: Vec<f64>,
    o: &Options,
    progress: &mut dyn FnMut(&[f64]),
) -> Solution {
    let clock = Instant::now();
    let bag: Vec<usize> = plan
        .queue
        .states
        .iter()
        .map(|s| s.1.count_ones() as usize)
        .collect();
    // States that a sweep reads before it renews them.
    let place = |b: usize| ORDER.iter().position(|&x| x == b).expect("bag size");
    let is_late = |b: usize| {
        ORDER
            .iter()
            .any(|&x| (four(x) == b || two(x) == b) && place(x) <= place(b))
    };
    let late: Vec<usize> = (0..bag.len()).filter(|&s| is_late(bag[s])).collect();
    // Without failures and two-line clears c counts the sections of the sweep.
    let count = |b: usize| {
        (0..=place(b))
            .map(|i| o.gamma.powi(10 * i as i32))
            .sum::<f64>()
    };
    let c: Vec<f64> = late.iter().map(|&s| count(bag[s])).collect();
    let cache = Cache::new(o.keep);
    let pick = |v: &[f64]| -> Vec<f64> { late.iter().map(|&s| 1.0 + o.gamma * v[s]).collect() };
    let mut past: Vec<[Vec<f64>; 2]> = Vec::new();
    let (mut v, mut fine) = (start, o.fine);
    let mut sweeps = 0;
    loop {
        sweeps += 1;
        let old = pick(&v);
        let (sweep, mut time) = (Instant::now(), Timing::default());
        for b in ORDER {
            let run = if fine { renew::<f64> } else { renew::<f32> };
            run(plan, &mut v, b, o.gamma, &cache, &mut time);
        }
        let new = pick(&v);
        // P is nonexpansive and only these inputs changed after they were read.
        let change = new
            .iter()
            .zip(&old)
            .fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()));
        let top = new.iter().fold(0.0, |m: f64, &u| m.max(u));
        eprintln!(
            "sweep {sweeps} {} residual<={change:.3e} mean={:.7} elapsed_s={:.1} total_s={:.1} {time:.1?}",
            if fine { "f64" } else { "f32" },
            v.iter().sum::<f64>() / v.len() as f64,
            sweep.elapsed().as_secs_f64(),
            clock.elapsed().as_secs_f64(),
        );
        progress(&v);
        if fine && change <= o.tolerance || sweeps >= o.max_sweeps {
            // With |T(V) - V| <= d the vectors u / (1 + d) and u / (1 - d) are
            // below and above the fixed point.
            let error = if change < 1.0 {
                top * change / (1.0 - change) / o.gamma
            } else {
                f64::INFINITY
            };
            return Solution {
                values: v,
                sweeps,
                residual: change,
                error,
            };
        }
        fine |= change <= FINE.max(ROUNDING * top);
        // Hopeless states are rare in play and would dominate the sums.
        let mut best = [0f64; 8];
        for (&s, &u) in late.iter().zip(&new) {
            best[bag[s]] = best[bag[s]].max(u);
        }
        let weight = late.iter().zip(&new).map(|(&s, &u)| {
            let typical = u >= 0.98 * best[bag[s]];
            if typical {
                plan.queue.weight[s]
            } else {
                0.0
            }
        });
        let weight: Vec<f64> = weight.collect();
        past.insert(0, [old, new]);
        past.truncate(HISTORY);
        for (&s, u) in late.iter().zip(extrapolate(&weight, &c, &past)) {
            v[s] = (u - 1.0) / o.gamma;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_reads_new_values() {
        for b in 1..8 {
            let after = |n| (0..n).fold(b, |x, _| if x == 1 { 7 } else { x - 1 });
            assert_eq!((after(5), after(10)), (two(b), four(b)));
        }
        for (i, &b) in ORDER.iter().enumerate().skip(1) {
            assert!(ORDER[..i].contains(&four(b)));
        }
    }

    /// u = c + H u with a slow mode and a fast one.
    #[test]
    fn extrapolation_removes_the_slow_mode() {
        let c = [1.0, 1.1, 0.9];
        let apply = |u: &[f64]| -> Vec<f64> {
            let mean = (u[0] + u[1] + u[2]) / 3.0;
            (0..3)
                .map(|i| c[i] + 0.999 * (mean + 0.01 * (u[i] - mean)))
                .collect()
        };
        let mut past: Vec<[Vec<f64>; 2]> = Vec::new();
        let mut u = vec![10.0, 20.0, 30.0];
        for _ in 0..8 {
            let new = apply(&u);
            past.insert(0, [u, new]);
            past.truncate(HISTORY);
            u = extrapolate(&[0.2, 0.5, 0.3], &c, &past);
        }
        assert!(apply(&u).iter().zip(&u).all(|(a, b)| (a - b).abs() < 1e-9));
        assert!((u[0] - 1000.0).abs() < 1.0);
    }
}
