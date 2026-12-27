//! The kernels of ragged attention on a card, in CubeCL's terms: its `Tensor` is not Burn's.
//!
//! Every tensor is read and written through its own strides: CubeCL may pad the rows of a tensor it allocates
//! (`MemoryLayoutStrategy::Optimized`), so `[rows, heads]` with two heads need not be two floats a row.

use cubecl::prelude::*;

/// The least of a run's length and a tile.
#[cube]
fn fill(start: usize, end: usize, #[comptime] tile: usize) -> usize {
    let left = end - start;
    if left < tile { left } else { tile }
}

/// How many rows of a tile of `count` from `start` row `row` reads: all, or those up to its own.
#[allow(clippy::implicit_saturating_sub, reason = "a kernel spells its arithmetic out")]
#[cube]
fn read(start: usize, count: usize, row: usize, #[comptime] causal: bool) -> usize {
    if causal {
        let end = row + 1;
        let own = if end > start { end - start } else { 0usize };
        if own < count { own } else { count }
    } else {
        count
    }
}

/// Whether row `at` of a tile of `count` from `start` reads row `row`: each does, or those from it on.
#[cube]
fn reads(at: usize, count: usize, start: usize, row: usize, #[comptime] causal: bool) -> bool {
    if causal { at < count && start + at >= row } else { at < count }
}

/// Field `field` of block `block` of a block table.
#[cube]
fn entry(blocks: &Tensor<u32>, block: usize, field: usize) -> usize {
    blocks[block * blocks.stride(0) + field * blocks.stride(1)] as usize
}

/// Where head `head` of row `row` starts, in a `[rows, heads, dim]` or `[rows, heads, ..]` tensor.
#[cube]
fn first(x: &Tensor<f32>, row: usize, head: usize) -> usize {
    row * x.stride(0) + head * x.stride(1)
}

/// Stage rows `start..start + count` of one head of `x` into `shared`, `dim` values a row.
#[cube]
fn stage(
    x: &Tensor<f32>,
    shared: &mut Shared<[f32]>,
    start: usize,
    count: usize,
    head: usize,
    #[comptime] dim: usize,
    #[comptime] tile: usize,
) {
    let step = x.stride(2);
    let mut at = UNIT_POS_X as usize;
    while at < tile * dim {
        let row = at / dim;
        if row < count {
            shared[at] = x[first(x, start + row, head) + (at % dim) * step];
        }
        at += CUBE_DIM_X as usize;
    }
}

/// Stage `count` values of one head of a `[rows, heads]` or `[rows, heads, 1]` tensor, from row `start`.
#[cube]
fn stage_rows(
    x: &Tensor<f32>,
    shared: &mut Shared<[f32]>,
    start: usize,
    count: usize,
    head: usize,
    #[comptime] tile: usize,
) {
    let mut at = UNIT_POS_X as usize;
    while at < tile {
        if at < count {
            shared[at] = x[first(x, start + at, head)];
        }
        at += CUBE_DIM_X as usize;
    }
}

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub(super) fn forward_kernel(
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    v: &Tensor<f32>,
    blocks: &Tensor<u32>,
    out: &mut Tensor<f32>,
    log_sums: &mut Tensor<f32>,
    scale: f32,
    #[comptime] dim: usize,
    #[comptime] tile: usize,
    #[comptime] causal: bool,
) {
    let block = CUBE_POS_X as usize;
    let head = CUBE_POS_Y as usize;
    let row = entry(blocks, block, 0) + UNIT_POS_X as usize;
    let active = row < entry(blocks, block, 1);
    let memory = entry(blocks, block, 2);
    let memory_end = entry(blocks, block, 3);

    let mut query = Array::<f32>::new(dim);
    let mut sum = Array::<f32>::new(dim);
    #[unroll]
    for d in 0..dim {
        query[d] = f32::new(0.0_f32);
        sum[d] = f32::new(0.0_f32);
    }
    if active {
        let (base, step) = (first(q, row, head), q.stride(2));
        #[unroll]
        for d in 0..dim {
            query[d] = q[base + d * step] * scale;
        }
    }
    let mut most = f32::new(-1.0e30_f32);
    let mut total = f32::new(0.0_f32);
    let mut scores = Array::<f32>::new(tile);
    let mut keys = Shared::<[f32]>::new_slice(tile * dim);
    let mut values = Shared::<[f32]>::new_slice(tile * dim);

    let mut start = memory;
    while start < memory_end {
        let count = fill(start, memory_end, tile);
        stage(k, &mut keys, start, count, head, dim, tile);
        stage(v, &mut values, start, count, head, dim, tile);
        sync_cube();
        if active {
            let seen = read(start, count, row, causal);
            let mut best = most;
            #[unroll]
            for j in 0..tile {
                if j < seen {
                    let mut dot = f32::new(0.0_f32);
                    #[unroll]
                    for d in 0..dim {
                        dot += query[d] * keys[j * dim + d];
                    }
                    scores[j] = dot;
                    if dot > best {
                        best = dot;
                    }
                }
            }
            let fade = (most - best).exp();
            total *= fade;
            #[unroll]
            for d in 0..dim {
                sum[d] *= fade;
            }
            #[unroll]
            for j in 0..tile {
                if j < seen {
                    let weight = (scores[j] - best).exp();
                    total += weight;
                    #[unroll]
                    for d in 0..dim {
                        sum[d] += weight * values[j * dim + d];
                    }
                }
            }
            most = best;
        }
        sync_cube();
        start += tile;
    }
    if active {
        let (base, step) = (row * out.stride(0) + head * out.stride(1), out.stride(2));
        let at = row * log_sums.stride(0) + head * log_sums.stride(1);
        if total > f32::new(0.0_f32) {
            #[unroll]
            for d in 0..dim {
                out[base + d * step] = sum[d] / total;
            }
            log_sums[at] = most + total.ln();
        } else {
            #[unroll]
            for d in 0..dim {
                out[base + d * step] = f32::new(0.0_f32);
            }
            log_sums[at] = f32::new(0.0_f32);
        }
    }
}

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub(super) fn query_grad_kernel(
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    v: &Tensor<f32>,
    grad: &Tensor<f32>,
    log_sums: &Tensor<f32>,
    delta: &Tensor<f32>,
    blocks: &Tensor<u32>,
    dq: &mut Tensor<f32>,
    scale: f32,
    #[comptime] dim: usize,
    #[comptime] tile: usize,
    #[comptime] causal: bool,
) {
    let block = CUBE_POS_X as usize;
    let head = CUBE_POS_Y as usize;
    let row = entry(blocks, block, 0) + UNIT_POS_X as usize;
    let active = row < entry(blocks, block, 1);
    let memory = entry(blocks, block, 2);
    let memory_end = entry(blocks, block, 3);

    let mut query = Array::<f32>::new(dim);
    let mut back = Array::<f32>::new(dim);
    let mut sum = Array::<f32>::new(dim);
    #[unroll]
    for d in 0..dim {
        query[d] = f32::new(0.0_f32);
        back[d] = f32::new(0.0_f32);
        sum[d] = f32::new(0.0_f32);
    }
    let mut level = f32::new(0.0_f32);
    let mut shift = f32::new(0.0_f32);
    if active {
        let (base, step) = (first(q, row, head), q.stride(2));
        let (from, pace) = (first(grad, row, head), grad.stride(2));
        #[unroll]
        for d in 0..dim {
            query[d] = q[base + d * step] * scale;
            back[d] = grad[from + d * pace];
        }
        level = log_sums[first(log_sums, row, head)];
        shift = delta[first(delta, row, head)];
    }
    let mut keys = Shared::<[f32]>::new_slice(tile * dim);
    let mut values = Shared::<[f32]>::new_slice(tile * dim);

    let mut start = memory;
    while start < memory_end {
        let count = fill(start, memory_end, tile);
        stage(k, &mut keys, start, count, head, dim, tile);
        stage(v, &mut values, start, count, head, dim, tile);
        sync_cube();
        if active {
            let seen = read(start, count, row, causal);
            #[unroll]
            for j in 0..tile {
                if j < seen {
                    let mut dot = f32::new(0.0_f32);
                    let mut push = f32::new(0.0_f32);
                    #[unroll]
                    for d in 0..dim {
                        dot += query[d] * keys[j * dim + d];
                        push += back[d] * values[j * dim + d];
                    }
                    let change = (dot - level).exp() * (push - shift);
                    #[unroll]
                    for d in 0..dim {
                        sum[d] += change * keys[j * dim + d];
                    }
                }
            }
        }
        sync_cube();
        start += tile;
    }
    if active {
        let (base, step) = (row * dq.stride(0) + head * dq.stride(1), dq.stride(2));
        #[unroll]
        for d in 0..dim {
            dq[base + d * step] = sum[d] * scale;
        }
    }
}

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub(super) fn key_grad_kernel(
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    v: &Tensor<f32>,
    grad: &Tensor<f32>,
    log_sums: &Tensor<f32>,
    delta: &Tensor<f32>,
    blocks: &Tensor<u32>,
    dk: &mut Tensor<f32>,
    dv: &mut Tensor<f32>,
    scale: f32,
    #[comptime] dim: usize,
    #[comptime] tile: usize,
    #[comptime] causal: bool,
) {
    let block = CUBE_POS_X as usize;
    let head = CUBE_POS_Y as usize;
    let row = entry(blocks, block, 0) + UNIT_POS_X as usize;
    let active = row < entry(blocks, block, 1);
    let queries = entry(blocks, block, 2);
    let queries_end = entry(blocks, block, 3);

    let mut key = Array::<f32>::new(dim);
    let mut value = Array::<f32>::new(dim);
    let mut key_sum = Array::<f32>::new(dim);
    let mut value_sum = Array::<f32>::new(dim);
    #[unroll]
    for d in 0..dim {
        key[d] = f32::new(0.0_f32);
        value[d] = f32::new(0.0_f32);
        key_sum[d] = f32::new(0.0_f32);
        value_sum[d] = f32::new(0.0_f32);
    }
    if active {
        let (base, step) = (first(k, row, head), k.stride(2));
        let (from, pace) = (first(v, row, head), v.stride(2));
        #[unroll]
        for d in 0..dim {
            key[d] = k[base + d * step] * scale;
            value[d] = v[from + d * pace];
        }
    }
    let mut asked = Shared::<[f32]>::new_slice(tile * dim);
    let mut backs = Shared::<[f32]>::new_slice(tile * dim);
    let mut levels = Shared::<[f32]>::new_slice(tile);
    let mut shifts = Shared::<[f32]>::new_slice(tile);

    let mut start = queries;
    while start < queries_end {
        let count = fill(start, queries_end, tile);
        stage(q, &mut asked, start, count, head, dim, tile);
        stage(grad, &mut backs, start, count, head, dim, tile);
        stage_rows(log_sums, &mut levels, start, count, head, tile);
        stage_rows(delta, &mut shifts, start, count, head, tile);
        sync_cube();
        if active {
            #[unroll]
            for i in 0..tile {
                if reads(i, count, start, row, causal) {
                    let mut dot = f32::new(0.0_f32);
                    let mut push = f32::new(0.0_f32);
                    #[unroll]
                    for d in 0..dim {
                        dot += key[d] * asked[i * dim + d];
                        push += value[d] * backs[i * dim + d];
                    }
                    let weight = (dot - levels[i]).exp();
                    let change = weight * (push - shifts[i]);
                    #[unroll]
                    for d in 0..dim {
                        value_sum[d] += weight * backs[i * dim + d];
                        key_sum[d] += change * asked[i * dim + d];
                    }
                }
            }
        }
        sync_cube();
        start += tile;
    }
    if active {
        let (base, step) = (row * dk.stride(0) + head * dk.stride(1), dk.stride(2));
        let (from, pace) = (row * dv.stride(0) + head * dv.stride(1), dv.stride(2));
        #[unroll]
        for d in 0..dim {
            dk[base + d * step] = key_sum[d] * scale;
            dv[from + d * pace] = value_sum[d];
        }
    }
}
