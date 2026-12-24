//! `bench-field-sweep`: time the field, row and late kernels against the per-state
//! reference kernels on one layer, with byte-for-byte comparison of values and policies.
use crate::afterstate::{Afterstate, Fold};
use crate::field_sweep::{Late, LayerSweep};
use crate::layer_store::FieldChainLayer;
use crate::*;
use anyhow::ensure;

pub fn run(args: &[String]) -> Result<()> {
    ensure!(
        (8..=10).contains(&args.len()),
        "usage: {} bench-field-sweep <graph.bin> <pruned_dir> <layer 1..8> <next_layer_V.f32> <layer0_V.f32> <work_dir> [rounds=3] [reference_policy.u16]\n  Set ZXCL_AFTERSTATE_INDEX. <next_layer_V.f32> holds the original per-state values of layer+1.",
        args[0]
    );
    let graph = FieldGraph::load_graph_bin(&args[2])?;
    let dir = Path::new(&args[3]);
    let k: usize = args[4].parse()?;
    ensure!((1..=8).contains(&k), "expected layer 1..8");
    let work = Path::new(&args[7]);
    let rounds: usize = args.get(8).map_or(Ok(3), |s| s.parse())?;
    fs::create_dir_all(work)?;

    let index = build_q_index_from_old(&enumerate_states());
    let qfwd = build_qforward_graph(&index);
    let n = index.states.len();
    let legal = build_qfwd_legal_placed_table(&qfwd, n);
    let two_line = graph
        .hash_lookup(crate::graph::TWO_LINE_HASH)
        .context("two-line terminal not in graph")?;
    let full = (0..=9)
        .map(|l| FieldChainLayer::open_index_only(q_pruned_prefix(dir, l)))
        .collect::<Result<Vec<_>>>()?;
    let compact =
        Afterstate::from_env(&index, &qfwd, &full)?.context("set ZXCL_AFTERSTATE_INDEX")?;
    let mode = Some(&compact);
    ensure!(
        mode.is_some_and(|m| m.actions.is_some()),
        "unset ZXCL_FIELD_SWEEP for the comparison"
    );
    let table = build_terminal_reset_avg_table(
        &qfwd,
        &load_f32_values_vec(Path::new(&args[6]), n as u64)?,
        1.0,
        n,
    );
    let terminal = Afterstate::terminal(mode, &table);

    // Compact the next layer once. Both kernels read the same pinned vector.
    let raw_next = load_f32_values_vec(Path::new(&args[5]), full[k + 1].total_states)?;
    let next_layer = Afterstate::layer(mode, &full, k + 1);
    let next: Vec<f32> = split(next_layer.metas.len())
        .into_par_iter()
        .map(|r| -> Result<Vec<f32>> {
            let mut fold = Fold::new(mode, k + 1, r.clone()).unwrap();
            let (mut qids, mut out) = (Vec::new(), Vec::new());
            for bi in r {
                let m = &full[k + 1].metas[bi];
                full[k + 1].read_block_chains_into(bi, &mut qids);
                let at = m.chain_offset as usize;
                let mut bytes: Vec<u8> = raw_next[at..at + m.count as usize]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                fold.finish_block(bi, &qids, &mut bytes, 1.0)?;
                out.extend(
                    bytes
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes(b.try_into().unwrap())),
                );
            }
            Ok(out)
        })
        .collect::<Result<Vec<_>>>()?
        .concat();
    drop(raw_next);

    // The late kernel derives these values from the boundary on its own. Published files
    // may differ in the last bits, so give all kernels the derived ones.
    let late = Late::new(&compact, &full, &graph, &index, &terminal, 1.0)?;
    let late = late.filter(|late| late.ready(k));
    let next = match &late {
        Some(late) => {
            let derived = late.values(next_layer, k + 1, &index)?;
            let worst = (derived.iter().zip(&next)).fold(0f32, |w, (a, b)| w.max((a - b).abs()));
            println!("layer={k} next values from structures, largest difference {worst}");
            derived
        }
        None => next,
    };

    let cur = &full[k];
    let ranges = split(cur.metas.len());
    let cache = (4usize << 30) / rayon::current_num_threads();
    let path = |name: &str| work.join(name);
    let kernels = 3 + usize::from(late.is_some());
    let mut times = [[f64::MAX; 4]; 2];
    let mut setup = 0.0f64;
    let mut replay_time = f64::MAX;
    for round in 0..rounds {
        for which in (0..kernels).map(|i| (round + i) % kernels) {
            let tag = ["state", "field", "row", "late"][which];
            let out = File::create(path(&format!("{tag}.improve")))?;
            let policy = File::create(path(&format!("{tag}.policy")))?;
            let start = Instant::now();
            let sweep = LayerSweep::new(
                mode,
                k,
                &full,
                &graph,
                &terminal,
                two_line,
                Some(Values::Ram(&next)),
                true,
                which >= 2,
                late.as_ref().filter(|_| which == 3),
                1.0,
            )?;
            setup = setup.max(start.elapsed().as_secs_f64());
            let bits = match &sweep {
                Some(s) if which == 1 && s.can_replay() => {
                    Some(s.create_replay(&path("field.bits"))?)
                }
                _ => None,
            };
            let start = Instant::now();
            ranges.par_iter().try_for_each(|r| -> Result<()> {
                if let (1.., Some(sweep)) = (which, &sweep) {
                    sweep.improve(r.clone(), &out, Some(&policy), bits.as_ref(), None)?;
                } else {
                    compute_full_mdp_chunk_f32(
                        k,
                        mode,
                        r.clone(),
                        cur,
                        None,
                        &out,
                        Some(&policy),
                        &graph,
                        &qfwd,
                        &legal,
                        &table,
                        Some(next_layer),
                        None,
                        Some(&next),
                        1.0,
                        cache,
                        n,
                        65_536,
                        two_line,
                        false,
                        false,
                        false,
                        false,
                    )?;
                }
                Ok(())
            })?;
            times[0][which] = times[0][which].min(start.elapsed().as_secs_f64());
            if let (Some(sweep), Some((replay, file))) = (&sweep, &bits) {
                sweep.finish_replay(replay, file)?;
                let replay = sweep.open_replay(&path("field.bits"))?;
                let out = File::create(path("bits.evaluate"))?;
                let start = Instant::now();
                ranges.par_iter().try_for_each(|r| {
                    sweep.replay(r.clone(), &replay, Some(&out), None).map(drop)
                })?;
                replay_time = replay_time.min(start.elapsed().as_secs_f64());
                ensure!(
                    fs::read(path("bits.evaluate"))? == fs::read(path("field.improve"))?,
                    "values differ when replaying winner bits"
                );
            }
        }
        let policy = File::open(path("state.policy"))?;
        for which in [round % 2, 1 - round % 2] {
            let tag = ["state", "field"][which];
            let out = File::create(path(&format!("{tag}.evaluate")))?;
            let sweep = LayerSweep::new(
                mode,
                k,
                &full,
                &graph,
                &terminal,
                two_line,
                Some(Values::Ram(&next)),
                true,
                false,
                None,
                1.0,
            )?;
            let start = Instant::now();
            ranges.par_iter().try_for_each(|r| -> Result<()> {
                if let (1, Some(sweep)) = (which, &sweep) {
                    sweep.evaluate(r.clone(), &policy, Some(&out), None)?;
                } else {
                    compute_fixed_policy_chunk_f32(
                        k,
                        mode,
                        r.clone(),
                        cur,
                        &policy,
                        Some(&out),
                        None,
                        &graph,
                        &qfwd,
                        &table,
                        Some(next_layer),
                        None,
                        Some(&next),
                        1.0,
                        cache,
                        n,
                        65_536,
                        two_line,
                    )?;
                }
                Ok(())
            })?;
            times[1][which] = times[1][which].min(start.elapsed().as_secs_f64());
        }
    }
    let read = |name: &str| fs::read(path(name));
    let values = read("state.improve")?;
    ensure!(!values.is_empty(), "no output");
    let names = ["field", "row", "late"].map(|n| format!("{n}.improve"));
    let improved = names.iter().take(kernels - 1).map(|n| n.as_str());
    for name in improved.chain(["state.evaluate", "field.evaluate"]) {
        ensure!(values == read(name)?, "values differ in {name}");
    }
    let policy = read("state.policy")?;
    for name in ["field", "row", "late"].iter().take(kernels - 1) {
        let other = read(&format!("{name}.policy"))?;
        ensure!(policy == other, "policies differ in {name}");
    }
    let agree = match args.get(9) {
        Some(p) => {
            let reference = fs::read(p)?;
            ensure!(reference.len() == policy.len(), "reference policy size");
            let same = reference
                .chunks_exact(2)
                .zip(policy.chunks_exact(2))
                .filter(|(a, b)| a == b)
                .count();
            format!(
                " published_policy_agreement={:.6}",
                same as f64 / (policy.len() / 2) as f64
            )
        }
        None => String::new(),
    };
    let ns = |t: f64| 1e9 * t * rayon::current_num_threads() as f64 / cur.total_states as f64;
    for (name, [state, field, ..]) in ["improve", "evaluate"].iter().zip(times) {
        println!(
            "layer={k} {name}: states={} per_state={state:.4}s field={field:.4}s speedup={:.2}x ns_per_state={:.2}->{:.2} (thread time)",
            cur.total_states,
            state / field,
            ns(state),
            ns(field),
        );
    }
    for (name, &time) in ["row", "late"].iter().zip(&times[0][2..kernels]) {
        println!(
            "layer={k} improve by {name} kernel, no winner bits: {time:.4}s speedup={:.2}x ns_per_state={:.2} (thread time)",
            times[0][0] / time,
            ns(time),
        );
    }
    if replay_time < f64::MAX {
        println!(
            "layer={k} winner bits: {replay_time:.4}s speedup={:.2}x ns_per_state={:.2} (thread time) bits_per_state={:.3}",
            times[1][0] / replay_time,
            ns(replay_time),
            8.0 * fs::metadata(path("field.bits"))?.len() as f64 / cur.total_states as f64
        );
    }
    println!("layer={k} values and policies identical, layer setup {setup:.4}s{agree}");
    Ok(())
}

fn split(blocks: usize) -> Vec<std::ops::Range<usize>> {
    let step = (blocks / (16 * rayon::current_num_threads())).clamp(1, 512);
    (0..blocks)
        .step_by(step)
        .map(|s| s..(s + step).min(blocks))
        .collect()
}
