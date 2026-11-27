//! `paged_prefill_workspace_bound` covers every batch within its limits: no
//! batch, however its lengths are spread, asks `prepare_paged_prefill_workspace_size`
//! for more than the bound, whether the scheduler splits it, hands its long
//! requests to the Hopper kernel, or neither.
#![cfg(feature = "flashinfer")]

mod common;

use common::Dev;
use hal_api::ops::attention::{PagedPrefillLimits, PagedPrefillShape, PagedRagged, KvLayout};
use hal_api::tensor::DevicePtr;

const HEAD_DIM: u32 = 256;
const PAGE_SIZE: u32 = 16;

/// A small deterministic generator: the test needs variety, not quality.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

#[test]
fn no_batch_within_the_limits_needs_more_than_the_bound() {
    let Some(dev) = Dev::open(0) else { return };
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for (qo_heads, kv_heads) in [(16u32, 2u32), (32, 4), (8, 8), (24, 3)] {
        for (max_rows, max_batch, max_context) in [(8192usize, 1024usize, 4096usize), (2048, 64, 8192), (512, 8, 1024)] {
            let limits = PagedPrefillLimits {
                max_qo_rows: max_rows as u32,
                max_batch_size: max_batch as u32,
                max_context: max_context as u32,
                num_qo_heads: qo_heads,
                num_kv_heads: kv_heads,
                head_dim: HEAD_DIM,
                page_size: PAGE_SIZE,
            };
            let bound = dev.exec.paged_prefill_workspace_bound(&limits).unwrap();
            assert!(bound.device_float_bytes > 0, "{limits:?}: a split plan needs float scratch");
            for _ in 0..300 {
                let seqs = 1 + rng.below(max_batch.min(max_rows));
                let mut left = max_rows;
                let (mut qo, mut pages, mut last) = (vec![0i32], vec![0i32], Vec::new());
                for i in 0..seqs {
                    // Mostly decodes and short chunks, some long ones.
                    let cap = (left - (seqs - i - 1)).min(max_context);
                    let q = match rng.below(4) {
                        0 => 1,
                        1 => 1 + rng.below(8),
                        2 => 1 + rng.below(96),
                        _ => 1 + rng.below(cap),
                    }
                    .min(cap);
                    left -= q;
                    let kv = q + rng.below(max_context - q + 1);
                    qo.push(qo[i] + q as i32);
                    pages.push(pages[i] + kv.div_ceil(PAGE_SIZE as usize) as i32);
                    last.push(((kv - 1) % PAGE_SIZE as usize + 1) as i32);
                }
                let shape = PagedPrefillShape {
                    total_qo_rows: qo[seqs] as u32,
                    batch_size: seqs as u32,
                    num_qo_heads: qo_heads,
                    num_kv_heads: kv_heads,
                    head_dim: HEAD_DIM,
                    page_size: PAGE_SIZE,
                    causal: true,
                    graph: None,
                };
                let nowhere = DevicePtr { base: 0, byte_offset: 0 };
                let ragged = PagedRagged {
                    qo_indptr_host: &qo,
                    kv_page_indptr_host: &pages,
                    kv_last_page_len_host: &last,
                    qo_indptr: nowhere,
                    page_indptr: nowhere,
                    page_indices: nowhere,
                    last_page_len: nowhere,
                    page_size: PAGE_SIZE,
                    layout: KvLayout::Nhd,
                };
                let s = dev.exec.prepare_paged_prefill_workspace_size(&shape, &ragged).unwrap();
                assert!(
                    s.device_float_bytes <= bound.device_float_bytes
                        && s.device_int_bytes <= bound.device_int_bytes
                        && s.host_int_bytes <= bound.host_int_bytes,
                    "{qo_heads}/{kv_heads} heads, {limits:?}: {s:?} beyond {bound:?} for qo {qo:?} pages {pages:?}"
                );
            }
        }
    }
}
