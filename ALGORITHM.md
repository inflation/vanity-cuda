# Search algorithm and performance

The first Base64 characters encode the low bytes of the Montgomery coordinate $u$ of $sB$.

## Curve walk

Each GPU thread holds a center point $C$ with affine coordinates $(u, v)$. With
$n$ = `BATCH`, a read-only table holds $P_i = (i+1)G$ for $i < n$, with $G = 8B$. Each iteration
checks the $2n + 1$ keys $C$ and $C \pm P_i$, then moves the center by $S = (2n+1)G$.
The curve equation $v^2 = u^3 + Au^2 + u$ gives

```math
u(C \pm P) = \lambda_\pm^2 - A - u_C - u_P, \qquad \lambda_\pm = \frac{\pm v_P - v_C}{u_P - u_C}
```

Both signs share the denominator $u_P - u_C$. All $n + 1$ denominators of a thread (including the
center step) share one Montgomery batch inversion. Each pair $(C + P_i,\ C - P_i)$ takes

- one multiply for the forward prefix product, and two for the backward pass,
- two multiplies for $\lambda_\pm$, and
- two partial squares when the prefix prefilter is enabled.

That makes about **2.5 multiplications per key**. The host recovers $v$ for lane starts with
Okeya–Sakurai, using a fixed sign of $G$, so every point is consistently $P$ or $-P$.

## Batch inversion

Each thread $t$ ends its forward pass with one product $a_t$. Warps
compute prefix and suffix products with shuffles, and warp 0 combines the warp totals and inverts
once per block. The inverse for thread $t$ is

```math
a_t^{-1} = \Big(\prod_{s<t} a_s\Big)\Big(\prod_{s>t} a_s\Big)\Big(\prod_s a_s\Big)^{-1}
```

The inversion itself is a variable-time safegcd (Bernstein–Yang), ported from libsecp256k1's
`modinv32` with signed 30-bit limbs.

## Field arithmetic

Elements of $\mathbb{F}_p$, $p = 2^{255} - 19$, are 8 × 32-bit limbs kept
lazily in $[0, 2^{256})$ and reduced using $2^{256} \equiv 38 \pmod p$.

- Multiplication is plain 64-bit C row sums, which compile to one `IMAD.WIDE` per product.
- Squaring is a dedicated PTX carry chain with 36 products.
- Add and sub are PTX carry chains.

## Prefix matching

The host groups the requested prefixes by length after expanding case variants. The GPU compares
the first eight bytes of a candidate's canonical coordinate against the corresponding masked values.
It uses a different initial test depending on the patterns.

- **One- and two-character prefixes, or multiple prefixes with a shortest length below five.**
  The exact path uses bitmaps for the first two Base64 characters and searches the sorted
  values for each length.
- **One prefix of at least three characters after expansion.** The kernel estimates up to four
  complete decoded bytes with a 32-bit partial square. The difference between the desired low
  bits and this estimate is a multiple of 19 in $[-95,2090]$, modulo the known bits. Adding 95
  and multiplying by the modular inverse of 19 maps every possible correction into $[0,115]$.
  Only values in that interval need a full square and exact comparison.
- **Multiple prefixes, all at least five characters long.** A 64-bit partial square omits carries
  into the high half of the product. Folding the high half introduces an error of $38e$, with
  $0 \le e \le 16$. After lazy reduction, the estimate shifted right by 16 can differ from the
  true value by at most one modulo $2^{48}$. The kernel tests the fourth through sixth Base64
  characters with that tolerance. An unspecified sixth character matches every value.

CPU threads prepare fresh lanes while the GPU searches. A hit replaces one lane's 64-byte center,
and the host uses blocking synchronization while each launch runs.

## Optimization log

The measurements were taken on an RTX 4080 SUPER (sm_89). The card is power- and thermal-limited
(about 315 W, about 81 °C), so absolute numbers drift by several percent between runs. Each change
was compared against its predecessor in interleaved A/B runs.

| Optimization | Throughput or gain |
|---|---|
| x-only differential walk, batch inversion | 2.8 G |
| Affine center ± table walk (shared $\lambda$ denominators) | 7.6 G |
| BATCH / occupancy sweep | 10.5 G |
| `IMAD.WIDE` row multiplication, dedicated squaring | 12.9 G |
| Bitmap pre-filters | 13.4 G |
| Per-thread lanes with CPU-produced seeds | 13.6 G |
| Fast filter on the low 64 bits of $u$ (approximate `sqr_low`) | 14.0 G |
| Variable-time safegcd instead of Fermat inversion (3.5× faster inversion) | 16.8 G |
| Block-shared inversion (one per 128 threads) | +5% |
| 32-bit single-prefix filter | +22–25% for 3–4 characters, +7–8% for 5, 6 and 10 characters |

The single-prefix figures are median paired kernel speedups over 16 interleaved CUDA-event
measurements per prefix length. Each measurement timed four launches from the same starting points.

An earlier Nsight Compute profile measured the bitmap kernel on the same GPU.

- The integer multiply pipe (fmaheavy) is about 75–80% busy, the ALU about 50%, and the issue
  slots about 50%.
- The rest is dependency latency at 6 warps per scheduler. Register use limits occupancy.
- Time splits about 68% backward pass, 19% forward pass and 8% per-iteration work (scans,
  inversion, center step).
- The global-memory traffic of the batch-inversion prefix products is about 3% of runtime.
