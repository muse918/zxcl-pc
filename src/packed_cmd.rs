use crate::layer_store::FieldChainLayer;
use crate::packed::{Encoder, Mapping, Row, Writer, EXT};
use anyhow::{ensure, Result};
use std::path::Path;
pub fn convert(args: &[String]) -> Result<()> {
    use crate::layer_store::FieldChainWriter;
    use crate::q_pruned_prefix;
    use rayon::prelude::*;
    let check_only = args[1] == "check-packed";
    let pack = args[1] == "pack-pruned";
    let base = if check_only { 3 } else { 4 };
    ensure!(
        (base..=base + 1).contains(&args.len()),
        "expected input, output (except for check-packed), and an optional layer"
    );
    let src = Path::new(&args[2]);
    let one = args.get(base).map(|s| s.parse::<usize>()).transpose()?;
    ensure!(one.is_none_or(|k| k < 10), "expected layer 0..9");
    let map = Mapping::get();
    for k in one.unwrap_or(0)..=one.unwrap_or(9) {
        let input = FieldChainLayer::open_index_only(q_pruned_prefix(src, k))?;
        ensure!(
            input.packed.is_some() != pack,
            "unexpected source format in F{k}"
        );
        if check_only {
            let packed = input.packed.as_ref().unwrap();
            input
                .metas
                .par_iter()
                .enumerate()
                .try_for_each(|(i, m)| packed.visit(i, m, |_, _, _| {}))?;
            println!("F{k} verified {} states", input.total_states);
            continue;
        }
        let dir = Path::new(&args[3]);
        std::fs::create_dir_all(dir)?;
        let target = q_pruned_prefix(dir, k);
        for suffix in ["field_index.bin", "chains.u24.bin", EXT] {
            ensure!(
                !target.with_extension(suffix).exists(),
                "destination exists at {}",
                target.display()
            );
        }
        let tmp = dir.join(format!("converting_{k}_{}", std::process::id()));
        let mut packed = pack.then(|| Writer::new(&tmp)).transpose()?;
        let mut plain = (!pack)
            .then(|| FieldChainWriter::create(&tmp))
            .transpose()?;
        let mut a = 0;
        while a < input.metas.len() {
            let mut b = a;
            let mut n = 0;
            while b < input.metas.len() && n < 8_000_000 && b - a < 16384 {
                n += u64::from(input.metas[b].count);
                b += 1;
            }
            if let Some(w) = &mut packed {
                let mut buf = Vec::new();
                let from = input.read_block_range_chains_bytes_into_with_buf(a, b, &mut buf);
                let rows: Vec<Result<Row>> = input.metas[a..b]
                    .par_iter()
                    .map_init(Encoder::default, |e, m| {
                        let start = 3 * (m.chain_offset - from) as usize;
                        e.encode_u24(map, &buf[start..start + 3 * m.count as usize])
                    })
                    .collect();
                for (m, row) in input.metas[a..b].iter().zip(rows) {
                    w.push(m.field_id, row?)?;
                }
            } else {
                let rows: Vec<Result<Vec<u8>>> = (a..b)
                    .into_par_iter()
                    .map(|i| {
                        let m = &input.metas[i];
                        let mut raw = Vec::with_capacity(3 * m.count as usize);
                        input
                            .packed
                            .as_ref()
                            .unwrap()
                            .read(i, m, |q| raw.extend_from_slice(&q.to_le_bytes()[..3]))?;
                        Ok(raw)
                    })
                    .collect();
                for (m, bytes) in input.metas[a..b].iter().zip(rows) {
                    plain
                        .as_mut()
                        .unwrap()
                        .push_sorted_u24_block(m.field_id, &bytes?)?;
                }
            }
            a = b;
        }
        let states = if let Some(w) = packed {
            w.finish()?
        } else {
            plain.unwrap().finish()?
        };
        ensure!(states == input.total_states, "wrong output count");
        crate::fast_build::publish(&tmp, &target, pack)?;
        let out = FieldChainLayer::open_index_only(&target)?;
        println!(
            "F{k} states={states} file_bytes={} index_bytes={}",
            std::fs::metadata(&out.chains_path)?.len(),
            std::fs::metadata(&out.index_path)?.len()
        );
    }
    Ok(())
}
