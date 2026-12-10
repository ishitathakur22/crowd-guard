use std::cmp::Ordering;
use std::collections::BinaryHeap;

const DIRECTIONS: [(isize, isize); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (-1, -1),
    (1, -1),
    (-1, 1),
];

struct Entry {
    cost: f64,
    cell: usize,
}

impl Ord for Entry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse the heap order. Row-major cell order is Python's `(y, x)` tie break.
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.cell.cmp(&self.cell))
    }
}

impl PartialOrd for Entry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Entry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Entry {}

fn weighted_cost(step: f64, density: f64) -> f64 {
    if density <= 0.0 {
        return step;
    }
    // Python's min(density / 3.5, 2.0) keeps a NaN first argument.
    let ratio = density / 3.5;
    let capped = if ratio > 2.0 { 2.0 } else { ratio };
    step * (1.0 + 2.0 * capped.powf(4.0))
}

pub(crate) fn build_flow_field(
    width: usize,
    height: usize,
    walls: &[u8],
    density: &[f64],
    goals: &[i32],
    distances: &mut [f64],
    next_steps: &mut [i32],
) {
    distances.fill(f64::INFINITY);
    next_steps.fill(-1);
    let mut queue = BinaryHeap::new();
    for &[x, y] in goals.as_chunks::<2>().0 {
        let (x, y) = (x as usize, y as usize);
        if x < width && y < height {
            let cell = y * width + x;
            if walls[cell] == 0 && distances[cell] != 0.0 {
                distances[cell] = 0.0;
                queue.push(Entry { cost: 0.0, cell });
            }
        }
    }

    while let Some(Entry { cost, cell }) = queue.pop() {
        if cost > distances[cell] {
            continue;
        }
        let (cx, cy) = (cell % width, cell / width);
        for (dx, dy) in DIRECTIONS {
            let (x, y) = (cx.wrapping_add_signed(dx), cy.wrapping_add_signed(dy));
            if x >= width || y >= height {
                continue;
            }
            let next = y * width + x;
            if walls[next] != 0 {
                continue;
            }
            // Match the existing 1.414 convention, including its rounding.
            let step = if dx != 0 && dy != 0 {
                1_414.0 / 1_000.0
            } else {
                1.0
            };
            let candidate = cost + weighted_cost(step, density[next]);
            if candidate < distances[next] {
                distances[next] = candidate;
                next_steps[next * 2] = cx as i32;
                next_steps[next * 2 + 1] = cy as i32;
                queue.push(Entry {
                    cost: candidate,
                    cell: next,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_cost_prefers_the_earlier_coordinate() {
        let mut distances = [0.0; 3];
        let mut steps = [0; 6];
        build_flow_field(
            3,
            1,
            &[0; 3],
            &[0.0; 3],
            &[2, 0, 0, 0],
            &mut distances,
            &mut steps,
        );
        assert_eq!(distances, [0.0, 1.0, 0.0]);
        assert_eq!(steps, [-1, -1, 0, 0, -1, -1]);
    }

    #[test]
    fn walls_leave_disconnected_cells_unreachable() {
        let mut distances = [0.0; 3];
        let mut steps = [0; 6];
        build_flow_field(
            3,
            1,
            &[0, 1, 0],
            &[0.0; 3],
            &[1, 0, 2, 0],
            &mut distances,
            &mut steps,
        );
        assert_eq!(distances, [f64::INFINITY, f64::INFINITY, 0.0]);
        assert_eq!(steps, [-1; 6]);
    }
}
