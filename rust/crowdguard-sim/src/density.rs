pub(crate) fn local_density(
    width: usize,
    height: usize,
    radius: usize,
    input: &[f64],
    output: &mut [f64],
) {
    if radius == 0 {
        output.copy_from_slice(input);
        return;
    }

    // Preserve the Python kernel's y-then-x addition order and full window
    // denominator. The out-of-bounds cells contribute zero to the numerator.
    let side = (2 * radius + 1) as f64;
    let area = side * side;
    for y in 0..height {
        for x in 0..width {
            let mut total = 0.0;
            for yy in y.saturating_sub(radius)..=y.saturating_add(radius).min(height - 1) {
                let start = yy * width + x.saturating_sub(radius);
                let end = yy * width + x.saturating_add(radius).min(width - 1);
                for value in &input[start..=end] {
                    total += value;
                }
            }
            output[y * width + x] = total / area;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_keeps_the_full_denominator_at_edges() {
        let mut output = [0.0; 6];
        local_density(3, 2, 1, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &mut output);
        assert_eq!(
            output,
            [
                12.0 / 9.0,
                21.0 / 9.0,
                16.0 / 9.0,
                12.0 / 9.0,
                21.0 / 9.0,
                16.0 / 9.0
            ]
        );
    }
}
