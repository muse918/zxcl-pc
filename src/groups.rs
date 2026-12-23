use crate::qstate::{reverse_bag, QStateIndex};
use anyhow::{ensure, Context, Result};
use std::collections::HashMap;
const TAIL4: u32 = 7u32.pow(4);

pub(crate) struct Groups {
    pub(crate) by_qid: Vec<u32>,
    pub(crate) widths: Vec<u8>,
}

impl Groups {
    // Canonical group order = first occurrence in the sorted quotient-chain list.
    // Within a group, qids DECREASE as the revealed piece increases: the highest
    // varying component of the chain key is the remaining bag mask (B minus bit).
    // A refill has a single possible reveal. Reversing qids thus preserves the
    // exact f32 addition order used by QForwardGraph, including for partial groups.
    pub fn new(index: &QStateIndex) -> Result<Self> {
        let mut ids = HashMap::new();
        let mut by_qid = Vec::with_capacity(index.states.len());
        let mut widths = Vec::new();
        let mut seen = Vec::new();
        for q in &index.states {
            let reveal = (q.tail5 / TAIL4) as u8;
            let bag = reverse_bag(q.bag_mask, reveal).context("invalid reveal")?;
            let key = (q.avail, q.tail5 % TAIL4, bag);
            let id = *ids.entry(key).or_insert_with(|| {
                widths.push(bag.count_ones() as u8);
                seen.push(0u8);
                (widths.len() - 1) as u32
            });
            let mask = &mut seen[id as usize];
            ensure!(
                mask.trailing_zeros() > u32::from(reveal),
                "unexpected reveal order in group {id}"
            );
            *mask |= 1 << reveal;
            by_qid.push(id);
        }
        for ((_, _, bag), id) in ids {
            ensure!(seen[id as usize] == bag, "incomplete quotient group {id}");
        }
        Ok(Self { by_qid, widths })
    }

    pub fn len(&self) -> usize {
        self.widths.len()
    }

    #[inline]
    pub fn id(&self, qid: u32) -> u32 {
        self.by_qid[qid as usize]
    }
}
