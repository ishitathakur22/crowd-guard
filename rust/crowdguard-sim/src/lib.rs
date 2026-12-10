//! Opt-in CPU kernels for the existing CrowdGuard simulation.

mod density;
mod flow;

use std::mem::size_of;
use std::slice;

const ABI_VERSION: u32 = 1;
const OK: i32 = 0;
const INVALID_LAYOUT: i32 = 1;

#[unsafe(no_mangle)]
pub extern "C" fn crowdguard_sim_abi_version() -> u32 {
    ABI_VERSION
}

fn cell_count(width: usize, height: usize) -> Option<usize> {
    if width > i32::MAX as usize || height > i32::MAX as usize {
        return None;
    }
    width
        .checked_mul(height)
        .filter(|&cells| cells <= isize::MAX as usize / size_of::<f64>())
}

/// Compute a zero-padded local-density field into caller-owned storage.
///
/// # Safety
/// The input and output must be valid, aligned, non-overlapping contiguous
/// arrays of `width * height` doubles that remain live throughout the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crowdguard_sim_local_density(
    width: usize,
    height: usize,
    radius: usize,
    input: *const f64,
    output: *mut f64,
) -> i32 {
    let Some(cells) = cell_count(width, height) else {
        return INVALID_LAYOUT;
    };
    if cells == 0 {
        return OK;
    }
    if input.is_null() || output.is_null() || radius > (usize::MAX - 1) / 2 {
        return INVALID_LAYOUT;
    }
    // SAFETY: the caller provides the lengths, lifetime, alignment and aliasing guarantees above.
    let input = unsafe { slice::from_raw_parts(input, cells) };
    let output = unsafe { slice::from_raw_parts_mut(output, cells) };
    density::local_density(width, height, radius, input, output);
    OK
}

/// Compute nearest-exit cost and descent pointers in row-major order.
///
/// # Safety
/// `walls`, `density`, and `distances` must each have `width * height` elements.
/// `goals` must hold `2 * goal_count` integers, and `next_steps` must hold
/// `2 * width * height`. All pointers for nonempty arrays must be valid and
/// aligned. Output arrays must not overlap any other array.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crowdguard_sim_flow_field(
    width: usize,
    height: usize,
    walls: *const u8,
    density: *const f64,
    goals: *const i32,
    goal_count: usize,
    distances: *mut f64,
    next_steps: *mut i32,
) -> i32 {
    let Some(cells) = cell_count(width, height) else {
        return INVALID_LAYOUT;
    };
    if cells == 0 {
        return OK;
    }
    if walls.is_null()
        || density.is_null()
        || distances.is_null()
        || next_steps.is_null()
        || (goal_count > 0 && goals.is_null())
        || goal_count > isize::MAX as usize / (2 * size_of::<i32>())
    {
        return INVALID_LAYOUT;
    }
    // SAFETY: array lengths and non-aliasing are part of the caller contract.
    let walls = unsafe { slice::from_raw_parts(walls, cells) };
    let density = unsafe { slice::from_raw_parts(density, cells) };
    let goals = if goal_count == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(goals, goal_count * 2) }
    };
    let distances = unsafe { slice::from_raw_parts_mut(distances, cells) };
    let next_steps = unsafe { slice::from_raw_parts_mut(next_steps, cells * 2) };
    flow::build_flow_field(width, height, walls, density, goals, distances, next_steps);
    OK
}
