//! Direct solver for the layer-0 V* from graph.bin alone. It needs no state
//! index, no stored layers and no policies. See docs/DIRECT.md.
mod antichain;
mod fields;
mod plan;
mod queue;
mod rows;
mod solve;
mod sweep;

use anyhow::{bail, ensure, Context, Result};
use std::path::Path;
use std::time::Instant;

const STATES: usize = 817_740;
/// Weight of the survival next to the value in `survival-direct`.
const SHARE: f64 = 1.0 / 1024.0;

/// Layer-0 values as f32 or f64, by file size.
fn read(path: &Path) -> Result<Vec<f64>> {
    let bytes =
        std::fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    if bytes.len() == 4 * STATES {
        let values = bytes.as_chunks().0.iter();
        Ok(values.map(|&b| f64::from(f32::from_le_bytes(b))).collect())
    } else if bytes.len() == 8 * STATES {
        let values = bytes.as_chunks().0.iter();
        Ok(values.map(|&b| f64::from_le_bytes(b)).collect())
    } else {
        bail!(
            "{} has {} bytes, layer-0 values need {} as f32 or {} as f64",
            path.display(),
            bytes.len(),
            4 * STATES,
            8 * STATES
        )
    }
}
/// Whether a start value is an f64 file, as left by an interrupted run.
fn is_f64(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.len() == 8 * STATES as u64)
}
/// Replace a file only when its content is complete.
fn write(path: &Path, bytes: Vec<u8>) -> Result<()> {
    let part = path.with_extension("part");
    std::fs::write(&part, bytes).with_context(|| format!("failed to write {}", part.display()))?;
    std::fs::rename(&part, path).with_context(|| format!("failed to write {}", path.display()))
}
fn f32s(v: impl IntoIterator<Item = f32>) -> Vec<u8> {
    v.into_iter().flat_map(f32::to_le_bytes).collect()
}
fn f64s(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn number(args: &[String], i: usize, default: f64) -> Result<f64> {
    match args.get(i) {
        Some(x) => x.parse().with_context(|| format!("invalid number {x}")),
        None => Ok(default),
    }
}

fn load(graph: &str) -> Result<plan::Plan> {
    let start = Instant::now();
    let fields = fields::Fields::load(Path::new(graph))?;
    let merged: Vec<usize> = fields
        .down
        .iter()
        .map(|d| d.len())
        .chain([fields.four.len()])
        .collect();
    eprintln!("fields by layer {:?}", fields.physical);
    eprintln!(
        "merged {merged:?} elapsed_s={:.1}",
        start.elapsed().as_secs_f64()
    );
    let plan = plan::Plan::new(fields);
    let structures: Vec<usize> = plan.levels[..3].iter().map(|l| l.len() - 1).collect();
    eprintln!(
        "structures of layers 8 to 6 {structures:?} elapsed_s={:.1}",
        start.elapsed().as_secs_f64()
    );
    Ok(plan)
}

/// Whether there is room for the layer-5 structures between sweeps.
fn keep() -> Result<bool> {
    match std::env::var("ZXCL_DIRECT_CACHE").as_deref() {
        Ok("0") => Ok(false),
        Ok("1") => Ok(true),
        Ok("auto") | Err(_) => {
            let info = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
            let line = info.lines().find_map(|l| l.strip_prefix("MemAvailable:"));
            let kib = line.and_then(|l| l.trim().strip_suffix("kB")?.trim().parse::<u64>().ok());
            Ok(kib.is_none_or(|k| k >= 14 << 20))
        }
        Ok(x) => bail!("ZXCL_DIRECT_CACHE is {x}, expected 0, 1 or auto"),
    }
}

pub fn run(args: &[String]) -> Result<()> {
    match args[1].as_str() {
        "solve-direct" => {
            ensure!(
                (4..=7).contains(&args.len()),
                "usage: zxcl solve-direct GRAPH OUT_DIR [GAMMA] [START_VALUE|START_FILE] [TOLERANCE]"
            );
            let gamma = number(args, 4, 1.0)?;
            ensure!(gamma > 0.0 && gamma <= 1.0, "gamma must be in (0, 1]");
            let start = match args.get(5).map(|s| (s, s.parse::<f64>())) {
                None => vec![1000.0; STATES],
                Some((_, Ok(x))) => vec![x; STATES],
                Some((path, _)) => read(Path::new(path))?,
            };
            ensure!(
                start.iter().all(|v| v.is_finite() && *v >= 0.0),
                "start values must be finite and not negative"
            );
            let options = solve::Options {
                gamma,
                tolerance: number(args, 6, 1e-8)?,
                max_sweeps: 100,
                keep: keep()?,
                fine: args.get(5).is_some_and(|s| is_f64(Path::new(s))),
            };
            let out = Path::new(&args[3]);
            std::fs::create_dir_all(out)?;
            // Fail before the work if the directory cannot be written.
            let last = out.join("last_sweep.f64.bin");
            write(&last, f64s(&start))?;
            let clock = Instant::now();
            let plan = load(&args[2])?;
            let s = solve::solve(&plan, start, &options, &mut |v| {
                if let Err(e) = write(&last, f64s(v)) {
                    eprintln!("warning: this sweep is not saved: {e:#}");
                }
            });
            ensure!(
                s.residual <= options.tolerance,
                "residual {:e} after {} sweeps, continue from {}",
                s.residual,
                s.sweeps,
                last.display()
            );
            write(&out.join("layer0.values.f64.bin"), f64s(&s.values))?;
            write(
                &out.join("layer0.values.f32.bin"),
                f32s(s.values.iter().map(|&v| v as f32)),
            )?;
            // Only needed to continue.
            let _ = std::fs::remove_file(&last);
            println!(
                "gamma={gamma} sweeps={} residual<={:.3e} error<={:.3e} mean={:.9} elapsed_s={:.1}",
                s.sweeps,
                s.residual,
                s.error,
                s.values.iter().sum::<f64>() / STATES as f64,
                clock.elapsed().as_secs_f64()
            );
            Ok(())
        }
        "survival-direct" => {
            ensure!(
                args.len() == 6,
                "usage: zxcl survival-direct GRAPH LAYER0_VALUES OUT_DIR LOOPS"
            );
            let values = read(Path::new(&args[3]))?;
            let loops: usize = args[5].parse().context("invalid number of loops")?;
            let out = Path::new(&args[4]);
            std::fs::create_dir_all(out)?;
            let plan = load(&args[2])?;
            let cache = sweep::Cache::new(keep()?);
            // T(V + e S) - T(V) is e times the expected S at the end of the loop,
            // because a small e does not change which moves are the best.
            let mut alive = vec![1f64; STATES];
            for n in 1..=loops {
                let (clock, mut time) = (Instant::now(), sweep::Timing::default());
                let input: Vec<f64> = values
                    .iter()
                    .zip(&alive)
                    .map(|(v, s)| v + SHARE * s)
                    .collect();
                let mut sum = vec![0f64; STATES];
                for bag in 1..8 {
                    let part = plan.sweep(&input, 1.0, bag, &cache, &mut time);
                    sum.iter_mut().zip(part).for_each(|(o, x)| *o += x);
                }
                for ((s, new), v) in alive.iter_mut().zip(&sum).zip(&values) {
                    *s = ((new - v) / SHARE).clamp(0.0, 1.0);
                }
                write(&out.join(format!("survive{n}.f64.bin")), f64s(&alive))?;
                eprintln!(
                    "loops {n} mean survival {:.9} elapsed_s={:.1}",
                    alive.iter().sum::<f64>() / STATES as f64,
                    clock.elapsed().as_secs_f64()
                );
            }
            Ok(())
        }
        "compare-layer0" => {
            ensure!(args.len() == 4, "usage: zxcl compare-layer0 VALUES VALUES");
            let (a, b) = (read(Path::new(&args[2]))?, read(Path::new(&args[3]))?);
            let differences = a.iter().zip(&b).map(|(a, b)| (a - b).abs());
            println!("{:.6}", differences.fold(0.0, f64::max));
            Ok(())
        }
        _ => {
            ensure!(
                (5..=6).contains(&args.len()),
                "usage: zxcl sweep-direct GRAPH LAYER0_VALUES OUT_FILE [GAMMA]"
            );
            let gamma = number(args, 5, 1.0)? as f32;
            let v0: Vec<f32> = read(Path::new(&args[3]))?
                .iter()
                .map(|&v| v as f32)
                .collect();
            let plan = load(&args[2])?;
            let (cache, mut time) = (sweep::Cache::new(keep()?), sweep::Timing::default());
            let mut out = vec![0f32; STATES];
            for bag in 1..8 {
                let part = plan.sweep(&v0, gamma, bag, &cache, &mut time);
                out.iter_mut().zip(part).for_each(|(o, x)| *o += x);
            }
            eprintln!("{time:.1?}");
            write(Path::new(&args[4]), f32s(out))
        }
    }
}
