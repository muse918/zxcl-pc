//! Zeroed anonymous memory that asks for transparent huge pages. The sweep
//! tables are read in a scattered order, so 4 KiB pages cost a TLB miss each.
use anyhow::{Context, Result};
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};

/// Plain numbers for which every bit pattern, including all zeros, is valid.
pub(crate) trait Plain: Copy {}
impl Plain for u16 {}
impl Plain for u32 {}
impl Plain for u64 {}
impl Plain for f32 {}

pub(crate) struct Huge<T> {
    map: Option<memmap2::MmapMut>,
    len: usize,
    kind: PhantomData<T>,
}

impl<T: Plain> Huge<T> {
    pub fn zeroed(len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .context("allocation overflow")?;
        let map = if bytes == 0 {
            None
        } else {
            let map = memmap2::MmapMut::map_anon(bytes)
                .with_context(|| format!("failed to allocate {bytes} bytes"))?;
            // Only a hint. Older kernels or disabled THP keep small pages.
            #[cfg(target_os = "linux")]
            let _ = map.advise(memmap2::Advice::HugePage);
            Some(map)
        };
        Ok(Self {
            map,
            len,
            kind: PhantomData,
        })
    }
}

impl<T: Plain> Deref for Huge<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        match &self.map {
            // SAFETY: the mapping is page aligned, holds `len` elements and T
            // accepts any bit pattern.
            Some(m) => unsafe { std::slice::from_raw_parts(m.as_ptr().cast(), self.len) },
            None => &[],
        }
    }
}

impl<T: Plain> DerefMut for Huge<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        match &mut self.map {
            // SAFETY: as above, and the mapping is private to this value.
            Some(m) => unsafe { std::slice::from_raw_parts_mut(m.as_mut_ptr().cast(), self.len) },
            None => &mut [],
        }
    }
}
