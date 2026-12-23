const MASK: u32 = 0xFFFF;

#[inline(always)]
fn step_lcg(x: u16, a: u16, c: u16) -> u16 {
    x.wrapping_mul(a).wrapping_add(c)
}

/// Computes the modular inverse of an odd `val` modulo `2^bits` (1 <= bits <= 16)
/// using Newton-Raphson lifting.
#[inline(always)]
fn modinv_pow2(val: u32, bits: u32) -> u32 {
    let mut inv = 1u32;
    // Each iteration doubles the number of correct bits (1 -> 2 -> 4 -> 8 -> 16)
    for _ in 0..4 {
        inv = inv.wrapping_mul(2u32.wrapping_sub(val.wrapping_mul(inv))) & MASK;
    }
    inv & ((1u32 << bits) - 1)
}

#[derive(Debug, Clone)]
pub struct Solution {
    pub a: u16,
    pub c: u16,
    pub states: Vec<u16>,
}

/// Recovers `(a, c, [X_0, X_1, ...])` for a 16-bit LCG (`m = 2^16`)
/// where each observed output is `y_n = X_n >> 8`.
pub fn recover_lcg(
    outputs: &[u8],
    full_period_only: bool,
    max_solutions: Option<usize>,
) -> Vec<Solution> {
    assert!(
        outputs.len() >= 5,
        "Provide at least 5 consecutive 8-bit outputs to avoid excessive false positives."
    );

    let mut solutions = Vec::new();

    let y0 = outputs[0] as u32;
    let y1 = outputs[1] as u32;
    let y2 = outputs[2] as u32;
    let y3 = outputs[3];
    let y4 = outputs[4];

    let base0 = y0 << 8;
    let base1 = y1 << 8;
    let base2 = y2 << 8;

    for r0 in 0..256u32 {
        let x0 = base0 | r0;
        for r1 in 0..256u32 {
            let x1 = base1 | r1;
            let d0 = x1.wrapping_sub(x0) & MASK;
            if d0 == 0 {
                continue;
            }

            let tz = d0.trailing_zeros();
            let bits = 16 - tz;
            let mod_red = 1u32 << bits;
            let mask_red = mod_red - 1;
            let mask_tz = (1u32 << tz) - 1;

            let d0_odd = d0 >> tz;
            let inv_d0 = modinv_pow2(d0_odd, bits);

            for r2 in 0..256u32 {
                let x2 = base2 | r2;
                let d1 = x2.wrapping_sub(x1) & MASK;

                // d1 must be divisible by 2^tz
                if (d1 & mask_tz) != 0 {
                    continue;
                }

                let d1_red = (d1 >> tz) & mask_red;
                let a_base = d1_red.wrapping_mul(inv_d0) & mask_red;

                let x0_16 = x0 as u16;
                let x1_16 = x1 as u16;
                let x2_16 = x2 as u16;

                // Enumerate all lifts of `a` modulo 2^16
                for k in 0..(1u32 << tz) {
                    let a = (a_base + (k << bits)) as u16;
                    if full_period_only && (a & 3) != 1 {
                        continue;
                    }

                    let c = x1_16.wrapping_sub(a.wrapping_mul(x0_16));
                    if full_period_only && (c & 1) == 0 {
                        continue;
                    }

                    let x3 = step_lcg(x2_16, a, c);
                    if (x3 >> 8) as u8 != y3 {
                        continue;
                    }
                    let x4 = step_lcg(x3, a, c);
                    if (x4 >> 8) as u8 != y4 {
                        continue;
                    }

                    // Verify any remaining outputs
                    let mut cur = x4;
                    let mut ok = true;
                    let mut states = Vec::with_capacity(outputs.len());
                    states.extend_from_slice(&[x0_16, x1_16, x2_16, x3, x4]);

                    for &y_next in &outputs[5..] {
                        cur = step_lcg(cur, a, c);
                        if (cur >> 8) as u8 != y_next {
                            ok = false;
                            break;
                        }
                        states.push(cur);
                    }

                    if ok {
                        solutions.push(Solution { a, c, states });
                        if let Some(limit) = max_solutions {
                            if solutions.len() >= limit {
                                return solutions;
                            }
                        }
                    }
                }
            }
        }
    }

    solutions
}

fn main() {
    let true_a: u16 = 25173;
    let true_c: u16 = 13849;
    let seed: u16 = 0x1234;

    let mut x = seed;
    let mut observed = Vec::with_capacity(8);
    for _ in 0..8 {
        observed.push((x >> 8) as u8);
        x = step_lcg(x, true_a, true_c);
    }

    println!("Observed top 8 bits: {:?}", observed);

    let matches = recover_lcg(&observed, true, Some(20));
    println!("Found {} match(es):", matches.len());
    for sol in matches {
        println!(
            "  a={}, c={}, X0=0x{:04x} ({})",
            sol.a, sol.c, sol.states[0], sol.states[0]
        );
    }
}
