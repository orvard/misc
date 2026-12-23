import math


MASK = (1 << 16) - 1


def step_lcg(x: int, a: int, c: int) -> int:
    return (a * x + c) & MASK


def modinv_odd(val: int, mod: int = 1 << 16) -> int | None:
    """Return modular inverse of odd val mod 2^16, or None if even."""
    if val % 2 == 0:
        return None
    return pow(val, -1, mod)


def recover_lcg_full_period(
    outputs: list[int],
    full_period_only: bool = True,
    max_solutions: int | None = 20,
) -> list[tuple[int, int, list[int]]]:
    """
    Recover (a, c, [X_0, X_1, ...]) for a 16-bit LCG (m = 2^16)
    where each observed output is y_n = X_n >> 8.

    For full-period LCGs (Hull-Dobell):
      - a % 4 == 1
      - c % 2 == 1
    If full_period_only=False, falls back to a broader search on (r0, r1, r2, a)
    which is much slower in pure Python.
    """
    if len(outputs) < 5:
        raise ValueError("Provide at least 5 consecutive 8-bit outputs to avoid excessive false positives.")

    solutions: list[tuple[int, int, list[int]]] = []

    # Candidate multipliers a
    if full_period_only:
        a_candidates = range(1, 1 << 16, 4)
    else:
        a_candidates = range(0, 1 << 16)

    # Precompute base states for the first few outputs
    y0, y1, y2, y3, y4 = outputs[:5]
    base0 = y0 << 8
    base1 = y1 << 8
    base2 = y2 << 8
    base3 = y3 << 8
    base4 = y4 << 8

    # First, for a given a, X_{n+1} - X_n = a * (X_n - X_{n-1}) mod 2^16.
    # Because truncation adds at most +/-255 to each state, the differences
    # (y_{n+1} - y_n) << 8 approximate Delta_n within small bounds.
    # Even simpler and exact for 16-bit: test r0, r1, r2 against the relation
    #   (X3 - X2) * inv(X1 - X0) == (X2 - X1) * inv(X1 - X0) ...
    # Actually, the fastest exact pure-Python filter here is to use
    #   Delta1 = (X2 - X1) & MASK, Delta0 = (X1 - X0) & MASK
    # Note that (X2 - X1) == a * (X1 - X0) (mod 2^16).
    # For a fixed (r0, r1, r2), X0, X1, X2 are known, so if Delta0 is odd,
    # a is uniquely determined as (Delta1 * modinv_odd(Delta0)) & MASK!

    for r0 in range(256):
        x0 = base0 | r0
        for r1 in range(256):
            x1 = base1 | r1
            d0 = (x1 - x0) & MASK
            if d0 == 0:
                continue

            # Reduce powers of 2 to handle even d0
            tz = (d0 & -d0).bit_length() - 1
            mod_red = 1 << (16 - tz)
            d0_odd = d0 >> tz
            inv_d0 = pow(d0_odd, -1, mod_red)

            for r2 in range(256):
                x2 = base2 | r2
                d1 = (x2 - x1) & MASK
                if (d1 & ((1 << tz) - 1)) != 0:
                    continue
                d1_red = (d1 >> tz) % mod_red
                a_base = (d1_red * inv_d0) % mod_red

                # Enumerate all a in [0, 2^16) matching a_base mod 2^(16-tz)
                for k in range(1 << tz):
                    a = a_base + k * mod_red
                    if full_period_only and (a & 3) != 1:
                        continue

                    c = (x1 - a * x0) & MASK
                    if full_period_only and (c & 1) == 0:
                        continue

                    # Verify X3 and X4 match y3 and y4
                    x3 = step_lcg(x2, a, c)
                    if (x3 >> 8) != y3:
                        continue
                    x4 = step_lcg(x3, a, c)
                    if (x4 >> 8) != y4:
                        continue

                    # Verify any remaining outputs
                    states = [x0, x1, x2, x3, x4]
                    cur = x4
                    ok = True
                    for y_next in outputs[5:]:
                        cur = step_lcg(cur, a, c)
                        if (cur >> 8) != y_next:
                            ok = False
                            break
                        states.append(cur)

                    if ok:
                        solutions.append((a, c, states))
                        if max_solutions is not None and len(solutions) >= max_solutions:
                            return solutions

    return solutions


if __name__ == "__main__":
    # Example: generate outputs from a known 16-bit full-period LCG
    true_a = 25173
    true_c = 13849
    seed = 0x1234

    states_true = []
    x = seed
    for _ in range(8):
        states_true.append(x)
        x = step_lcg(x, true_a, true_c)

    observed = [s >> 8 for s in states_true]
    print("Observed top 8 bits:", observed)

    matches = recover_lcg_full_period(observed, full_period_only=True)
    print(f"Found {len(matches)} match(es):")
    for a, c, st in matches:
        print(f"  a={a}, c={c}, X0=0x{st[0]:04x} ({st[0]})")
