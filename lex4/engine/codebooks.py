"""Universal hardware-native 8D/4D vector & algebraic E8 lattice codebooks for Lexicon v4.

100% model-agnostic: operates on arbitrary [M, K] linear weight matrices (K divisible by 8; 128 for RHT).

Supported hardware-native bitrates (exact word/nibble-aligned per 8-weight block):
  - 1.50 bpw (12 bits / 8w): E8 Voronoi (E8 / 2B E8, 4x1b + 4x2b, zero LUT)
  - 2.00 bpw (16 bits / 8w): Sym8D-16 (K=512 spherical Gaussian centroids + 7 signs, 4 KiB FP8 LUT)
                             OR E8 Voronoi (E8 / 4 E8, 8x2b, zero LUT)
  - 2.50 bpw (20 bits / 8w): E8 Voronoi (E8 / 4B E8, 4x2b + 4x3b, zero LUT)
                             OR Sym4D-10 (K=64 spherical 4D centroids + 4 signs, 256 B register LUT!)
  - 3.00 bpw (24 bits / 8w): E8 Voronoi (E8 / 8 E8, 8x3b, zero LUT)
                             OR Sym4D-12 (K=256 spherical 4D centroids + 4 signs, 1 KiB LUT)
"""
from __future__ import annotations

import math
import numpy as np
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:
    @triton.jit
    def _sym8d_parity_sub_inplace_kernel(
        ax_ptr, odd_ptr, cb_ptr, dots_ptr,
        N, K: tl.constexpr,
        stride_am, stride_ck, stride_dm,
        BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        """Zero-sync in-place odd-parity penalty: for odd rows, dots[m, k] -= 2 * min_{d=0..7}(ax[m, d] * cb[k, d])."""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rk = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mm = rm < N
        mk = rk < K
        is_odd = tl.load(odd_ptr + rm, mask=mm, other=0) != 0
        # Fast skip if no row in this block is odd (rare, ~2^-32)
        base_a = ax_ptr + rm * stride_am
        base_c = cb_ptr + rk * stride_ck

        p = tl.load(base_a + 0, mask=mm, other=0.0)[:, None] * tl.load(base_c + 0, mask=mk, other=0.0)[None, :]
        for d in tl.static_range(1, 8):
            v = tl.load(base_a + d, mask=mm, other=0.0)[:, None] * tl.load(base_c + d, mask=mk, other=0.0)[None, :]
            p = tl.minimum(p, v)
        d_ptrs = dots_ptr + rm[:, None] * stride_dm + rk[None, :]
        mask_2d = (mm & is_odd)[:, None] & mk[None, :]
        cur = tl.load(d_ptrs, mask=mask_2d, other=0.0)
        tl.store(d_ptrs, cur - 2.0 * p, mask=mask_2d)


# ---------------------------------------------------------------------------
# 1. Exact Conway-Sloane E8 Lattice Quantizer + Half-Bit Voronoi Codes
# ---------------------------------------------------------------------------

# Standard Conway-Sloane E8 generator matrix G (rows = basis vectors of E8, det(G) = 1).
# Every point q = z @ G (z in Z^8) lies in E8 = {v in Z^8 u (Z+1/2)^8 : sum(v) even}.
_E8_G = np.array([
    [2.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    [-1.0, 1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    [0.0, -1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    [0.0,  0.0, -1.0,  1.0,  0.0,  0.0,  0.0,  0.0],
    [0.0,  0.0,  0.0, -1.0,  1.0,  0.0,  0.0,  0.0],
    [0.0,  0.0,  0.0,  0.0, -1.0,  1.0,  0.0,  0.0],
    [0.0,  0.0,  0.0,  0.0,  0.0, -1.0,  1.0,  0.0],
    [0.5,  0.5,  0.5,  0.5,  0.5,  0.5,  0.5,  0.5],
], dtype=np.float64)

# Similarity endomorphism B of E8: acts on pairs (x0, x1) -> (x0+x1, x0-x1), B^T B = 2 I_8, B(E8) subset E8!
_E8_B = np.zeros((8, 8), dtype=np.float64)
for _j in range(4):
    _E8_B[2 * _j, 2 * _j] = 1.0
    _E8_B[2 * _j, 2 * _j + 1] = 1.0
    _E8_B[2 * _j + 1, 2 * _j] = 1.0
    _E8_B[2 * _j + 1, 2 * _j + 1] = -1.0


def _snf_basis_for_e8_b() -> tuple[np.ndarray, np.ndarray]:
    """Compute exact unimodular E8 basis G_half (det=+-1) where B(E8) has diagonal moduli [1,1,1,1,2,2,2,2].

    Since q = z @ G -> q @ B = z @ (G B) = (z @ U) @ G where U = G B G^{-1} in Z^{8x8} has det(U) = 16.
    We want z' in Z^8 such that z' @ G_half mod (2^m * B E8) reduces coordinate-wise modulo
    [2^m, 2^m, 2^m, 2^m, 2^(m+1), 2^(m+1), 2^(m+1), 2^(m+1)]!
    """
    G_inv = np.linalg.inv(_E8_G)
    U = np.rint(_E8_G @ _E8_B @ G_inv).astype(np.int64)
    # Verify exact integrality
    assert np.max(np.abs(_E8_G @ _E8_B @ G_inv - U)) < 1e-10

    # Integer Smith Normal Form: P @ U @ Q = D = diag(d0..d7), P, Q unimodular in GL(8, Z)
    A = U.copy()
    P = np.eye(8, dtype=np.int64)
    Q = np.eye(8, dtype=np.int64)
    for k in range(8):
        while True:
            # Find smallest nonzero entry in A[k:, k:]
            sub = np.abs(A[k:, k:])
            nz = np.argwhere(sub > 0)
            i0, j0 = min(((int(r) + k, int(c) + k) for r, c in nz), key=lambda rc: abs(int(A[rc[0], rc[1]])))
            if i0 != k:
                A[[k, i0]] = A[[i0, k]]
                P[[k, i0]] = P[[i0, k]]
            if j0 != k:
                A[:, [k, j0]] = A[:, [j0, k]]
                Q[:, [k, j0]] = Q[:, [j0, k]]
            if A[k, k] < 0:
                A[k] = -A[k]
                P[k] = -P[k]
            # Eliminate row k and col k
            changed = False
            for i in range(k + 1, 8):
                if A[i, k] != 0:
                    q_div = A[i, k] // A[k, k]
                    A[i] -= q_div * A[k]
                    P[i] -= q_div * P[k]
                    if A[i, k] != 0:
                        changed = True
            for j in range(k + 1, 8):
                if A[k, j] != 0:
                    q_div = A[k, j] // A[k, k]
                    A[:, j] -= q_div * A[:, k]
                    Q[:, j] -= q_div * Q[:, k]
                    if A[k, j] != 0:
                        changed = True
            if not changed and np.all(A[k + 1:, k] == 0) and np.all(A[k, k + 1:] == 0):
                # Check divisibility of lower-right block by A[k, k]
                rem = A[k + 1:, k + 1:] % A[k, k]
                if np.all(rem == 0):
                    break
                r_bad, c_bad = np.argwhere(rem != 0)[0]
                A[k] += A[k + 1 + r_bad]
                P[k] += P[k + 1 + r_bad]
    diag = np.diag(A).tolist()
    assert diag == [1, 1, 1, 1, 2, 2, 2, 2], f"Unexpected SNF of E8 endomorphism B: {diag}"
    # P @ U @ Q = D => (Q^{-1}) @ G is the basis where B(E8) = (Z @ D) @ G_half!
    # Check: row vector v in B(E8) <=> v = w @ G @ B = w @ U @ G = (w @ P^{-1}) @ D @ (Q^{-1} @ G).
    Q_inv = np.rint(np.linalg.inv(Q)).astype(np.int64)
    assert np.array_equal(Q_inv @ Q, np.eye(8, dtype=np.int64))
    G_half = Q_inv.astype(np.float64) @ _E8_G
    G_half_inv = np.linalg.inv(G_half)
    return G_half, G_half_inv


_E8_G_HALF, _E8_G_HALF_INV = _snf_basis_for_e8_b()


@torch.no_grad()
def quantize_e8_nearest(x: torch.Tensor) -> torch.Tensor:
    """Exact Conway-Sloane O(1) nearest E8 lattice point for [..., 8] FP32 tensor."""
    # Candidate 1: D8 (integer coords with even sum)
    f1 = torch.round(x)
    s1 = f1.sum(dim=-1).to(torch.int64)
    odd1 = (s1 & 1) != 0
    if odd1.any():
        diff1 = x - f1
        idx1 = diff1.abs().argmax(dim=-1, keepdim=True)
        step1 = torch.where(diff1.gather(-1, idx1) >= 0, 1.0, -1.0)
        f1 = f1.scatter_add(-1, idx1, torch.where(odd1.unsqueeze(-1), step1, torch.zeros_like(step1)))

    # Candidate 2: D8 + (1/2)^8 (half-integer coords with even sum)
    xh = x - 0.5
    f2 = torch.round(xh)
    s2 = f2.sum(dim=-1).to(torch.int64)
    # Note sum(f2 + 0.5) = sum(f2) + 4, so even sum <=> sum(f2) even!
    odd2 = (s2 & 1) != 0
    if odd2.any():
        diff2 = xh - f2
        idx2 = diff2.abs().argmax(dim=-1, keepdim=True)
        step2 = torch.where(diff2.gather(-1, idx2) >= 0, 1.0, -1.0)
        f2 = f2.scatter_add(-1, idx2, torch.where(odd2.unsqueeze(-1), step2, torch.zeros_like(step2)))
    f2 = f2 + 0.5

    d1 = (x - f1).pow(2).sum(dim=-1, keepdim=True)
    d2 = (x - f2).pow(2).sum(dim=-1, keepdim=True)
    return torch.where(d1 <= d2, f1, f2)


class E8VoronoiCodec:
    """Exact Conway-Sloane algebraic E8 Voronoi lattice codec at ANY half-bit rate (1.5, 2.0, 2.5, 3.0, 3.5, 4.0 bpw).

    Zero lookup tables! Quantizes [..., 8] vectors into the Voronoi shaping region of M * E8
    with an optimal scale factor `beta` tuned for N(0, 1) inputs (and overload projection back into
    the Voronoi cell so every single output is an exact, bit-packed representable codeword).
    """

    def __init__(self, bpw: float, device: torch.device | str = "cuda"):
        half_steps = int(round(bpw * 2))
        if abs(bpw * 2 - half_steps) > 1e-6 or half_steps < 3 or half_steps > 8:
            raise ValueError(f"E8VoronoiCodec supports 1.5..4.0 in 0.5 steps, got {bpw}")
        self.bpw = half_steps / 2.0
        self.bits_per_8 = half_steps * 4  # 12, 16, 20, 24, 28, 32
        self.m = half_steps // 2
        self.r = half_steps % 2  # 0 => M = 2^m I; 1 => M = 2^m B
        self.device = torch.device(device)

        if self.r == 0:
            self.G = torch.tensor(_E8_G, dtype=torch.float32, device=self.device)
            self.G_inv = torch.tensor(np.linalg.inv(_E8_G), dtype=torch.float32, device=self.device)
            self.moduli = torch.full((8,), 1 << self.m, dtype=torch.int64, device=self.device)
            # M = 2^m * I -> M^{-1} = 2^{-m} * I
            self.M = (2.0 ** self.m) * torch.eye(8, dtype=torch.float32, device=self.device)
            self.M_inv = (2.0 ** (-self.m)) * torch.eye(8, dtype=torch.float32, device=self.device)
        else:
            self.G = torch.tensor(_E8_G_HALF, dtype=torch.float32, device=self.device)
            self.G_inv = torch.tensor(_E8_G_HALF_INV, dtype=torch.float32, device=self.device)
            self.moduli = torch.tensor([1 << self.m] * 4 + [1 << (self.m + 1)] * 4, dtype=torch.int64, device=self.device)
            B = torch.tensor(_E8_B, dtype=torch.float32, device=self.device)
            self.M = (2.0 ** self.m) * B
            self.M_inv = (2.0 ** (-(self.m + 1))) * B  # since B^{-1} = 0.5 * B

        # Small tie-breaking dither inside E8 Voronoi cell so boundary points stay unique & symmetric
        self.dither = torch.tensor([0.11, -0.07, 0.05, -0.03, 0.02, -0.013, 0.009, -0.005], dtype=torch.float32, device=self.device) * 1e-3
        # Optimal scale `beta` for unit-variance Gaussian N(0, I_8) (calibrated on demand)
        self.beta = self._calibrate_gaussian_beta()

    @torch.no_grad()
    def _decode_from_codes(self, c: torch.Tensor) -> torch.Tensor:
        """Exact zero-LUT decode: c in prod Z_{moduli} -> point in Voronoi cell V(M E8)."""
        y = c.to(torch.float32) @ self.G
        # Shift into fundamental Voronoi cell of M E8: q = y - Q_{E8}((y + dither) @ M_inv) @ M
        u = (y + self.dither) @ self.M_inv
        k = quantize_e8_nearest(u)
        return y - k @ self.M

    @torch.no_grad()
    def encode_decode(self, x: torch.Tensor, beta: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize [..., 8] tensor `x` (roughly unit-RMS) -> (q_hat, codes_int64[.., 8]).

        Handles overload gracefully by projecting scaled vectors inside the Voronoi cell before
        modulo folding so extreme Gaussian tails clip cleanly to the Voronoi boundary instead of wrapping!
        """
        b = float(self.beta if beta is None else beta)
        orig = x.shape
        xf = x.reshape(-1, 8).to(device=self.device, dtype=torch.float32)
        xs = xf * b

        # Nearest E8 lattice point
        q = quantize_e8_nearest(xs)

        # Overload guard: check if q lies inside V(M E8), i.e., Q_{E8}((q + dither) @ M_inv) == 0.
        # If outside (rare Gaussian tail), radially pull xs inward until its nearest E8 lies in V(M E8)!
        k = quantize_e8_nearest((q + self.dither) @ self.M_inv)
        out_mask = k.abs().sum(dim=-1) > 0.5
        if out_mask.any():
            # Binary/radial pull-back only on overloaded tail vectors (~1-3% of vectors)
            idx_out = out_mask.nonzero(as_tuple=False).squeeze(-1)
            v = xs.index_select(0, idx_out)
            lo = torch.zeros(len(idx_out), 1, device=self.device)
            hi = torch.ones(len(idx_out), 1, device=self.device)
            best_q = torch.zeros_like(v)
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                qm = quantize_e8_nearest(v * mid)
                km = quantize_e8_nearest((qm + self.dither) @ self.M_inv)
                inside = (km.abs().sum(dim=-1, keepdim=True) < 0.5)
                best_q = torch.where(inside, qm, best_q)
                lo = torch.where(inside, mid, lo)
                hi = torch.where(inside, hi, mid)
            q.index_copy_(0, idx_out, best_q)

        # Exact integer coordinates in basis G modulo self.moduli
        z = torch.round(q @ self.G_inv).to(torch.int64)
        c = torch.remainder(z, self.moduli)
        # Reconstruct strictly from codes to guarantee 100% bit-exact encode/decode bijection!
        q_dec = self._decode_from_codes(c) / b
        return q_dec.reshape(orig), c.reshape(*orig[:-1], 8)

    @torch.no_grad()
    def _calibrate_gaussian_beta(self, n_samples: int = 16384) -> float:
        g = torch.Generator(device=self.device).manual_seed(12345)
        x = torch.randn((n_samples, 8), generator=g, device=self.device)
        # Coarse-to-fine 1D golden-section / grid search for max Gaussian SNR
        # Expected Voronoi radius scales ~ 2^(bpw - 0.3)
        center = 2.0 ** (self.bpw - 0.85)
        grid = np.geomspace(center * 0.45, center * 2.2, 15)
        best_b, best_mse = float(center), float("inf")
        for b in grid:
            qh, _ = self.encode_decode(x, beta=float(b))
            mse = (x - qh).pow(2).mean().item()
            if mse < best_mse:
                best_mse, best_b = mse, float(b)
        for b in np.linspace(best_b * 0.85, best_b * 1.15, 11):
            qh, _ = self.encode_decode(x, beta=float(b))
            mse = (x - qh).pow(2).mean().item()
            if mse < best_mse:
                best_mse, best_b = mse, float(b)
        return best_b


# ---------------------------------------------------------------------------
# 2. Data-Free Sign-Symmetric Vector Codebooks (Sym8D-16, Sym4D-10, Sym4D-12)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _sym_parity_encode_exact(
    x: torch.Tensor,
    cb_pos: torch.Tensor,
    cb_norm2: torch.Tensor,
    *,
    full_sign: bool,
    max_rows: int = 131072,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """EXACT global nearest-neighbor over all 2^dim * K (full_sign=True) or 2^(dim-1) * K (even-parity,
    full_sign=False) sign-symmetric codewords `sgn * cb_pos[idx]` with ZERO CPU-GPU synchronizations."""
    N, D = x.shape
    if N > max_rows:
        idx_out = torch.empty(N, dtype=torch.int32, device=x.device)
        sgn_out = torch.empty_like(x)
        q_out = torch.empty_like(x)
        for off in range(0, N, max_rows):
            j = min(N, off + max_rows)
            ik, sg, q = _sym_parity_encode_exact(x[off:j], cb_pos, cb_norm2, full_sign=full_sign, max_rows=max_rows)
            idx_out[off:j], sgn_out[off:j], q_out[off:j] = ik, sg, q
        return idx_out, sgn_out, q_out

    sgn = torch.where(x >= 0.0, 1.0, -1.0)
    ax = x.abs().contiguous()
    dots = ax @ cb_pos.t()
    if not full_sign:
        odd = sgn.prod(dim=-1) < 0.0
        K_cb = cb_pos.shape[0]
        if _HAS_TRITON and x.is_cuda and D == 8 and x.dtype == torch.float32:
            odd_u8 = odd.to(torch.uint8)
            grid = (triton.cdiv(N, 32), triton.cdiv(K_cb, 64))
            _sym8d_parity_sub_inplace_kernel[grid](
                ax, odd_u8, cb_pos, dots,
                N, K_cb,
                ax.stride(0), cb_pos.stride(0), dots.stride(0),
                BLOCK_M=32, BLOCK_K=64,
                num_warps=4,
            )
        else:
            if odd.any():
                ax_o = ax[odd]
                No = ax_o.shape[0]
                pen = torch.empty((No, K_cb), device=x.device, dtype=x.dtype)
                chk = 4096 if K_cb >= 256 else 16384
                for i in range(0, No, chk):
                    pen[i:i + chk] = (ax_o[i:i + chk, None, :] * cb_pos[None, :, :]).amin(dim=-1)
                dots[odd] = dots[odd] - 2.0 * pen
    else:
        odd = None

    idx = torch.argmin(cb_norm2.unsqueeze(0) - 2.0 * dots, dim=-1)
    c_sel = cb_pos.index_select(0, idx)
    if odd is not None:
        # Zero-sync sign flip on odd rows via scatter (NO boolean masking, NO CPU-GPU sync!)
        j_flip = torch.argmin(ax * c_sel, dim=-1, keepdim=True)
        flip = torch.ones_like(sgn)
        flip.scatter_(1, j_flip, torch.where(odd.unsqueeze(-1), -1.0, 1.0))
        sgn = sgn * flip
    return idx.to(torch.int32), sgn, sgn * c_sel


@torch.no_grad()
def train_sym_codebook(
    dim: int,
    n_centroids: int,
    *,
    full_sign: bool = False,
    n_samples: int = 200_000,
    iters: int = 35,
    seed: int = 2026,
    fp8_quantize: bool = False,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Train a universal, data-free ALL-POSITIVE sign-symmetric Gaussian codebook [n_centroids, dim].

    - `full_sign=True`:  `dim` sign bits + log2(K) idx bits (all 2^dim orthants).
    - `full_sign=False`: `dim - 1` even-parity sign bits + log2(K) idx bits (2^(dim-1) even-parity
                         orthants -> 2x denser positive-orthant codebook! Matches Round 11 10.41 dB Sym-8D!).
    """
    dev = torch.device(device)
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((n_samples, dim), generator=g, device=dev, dtype=torch.float32)

    # Initialize positive-orthant centroids from |N(0, I_dim)| (or E8-shifted lattice for 8D K>=256)
    if dim == 8 and not full_sign and n_centroids >= 256:
        pts = []
        def _rec(idx, cur, r2, s2):
            if idx == 8:
                if (s2 & 3) == 0 and r2 <= 22.01:
                    pts.append((r2, tuple(cur)))
                return
            for v2 in (1, 3, 5, 7):
                v = v2 * 0.5
                nr2 = r2 + v * v
                if nr2 <= 22.01:
                    cur.append(v); _rec(idx + 1, cur, nr2, s2 + v2); cur.pop()
        _rec(0, [], 0.0, 0)
        pts.sort(key=lambda p: p[0])
        cb = (torch.tensor([p[1] for p in pts[:n_centroids]], dtype=torch.float32, device=dev) * 0.85).clone()
    else:
        perm = torch.randperm(n_samples, generator=g, device=dev)
        cb = x[perm[:n_centroids]].abs().clone()

    for _ in range(iters):
        cb_n2 = cb.pow(2).sum(dim=-1)
        idx, sgn, _ = _sym_parity_encode_exact(x, cb, cb_n2, full_sign=full_sign)
        # Signed projection into positive orthant: sgn * x
        target = sgn * x
        sums = torch.zeros_like(cb)
        cnts = torch.zeros(n_centroids, device=dev, dtype=torch.float32)
        sums.index_add_(0, idx.long(), target)
        cnts.index_add_(0, idx.long(), torch.ones(n_samples, device=dev))
        empty = cnts < 1.0
        if empty.any():
            n_emp = int(empty.sum().item())
            cb[empty] = x[torch.randint(0, n_samples, (n_emp,), generator=g, device=dev)].abs()
        valid = ~empty
        cb[valid] = (sums[valid] / cnts[valid].unsqueeze(-1)).clamp_min(0.0)

    if fp8_quantize:
        amax = cb.abs().max().clamp_min(1e-8)
        scale = amax / 448.0
        cb = (cb / scale).to(torch.float8_e4m3fn).to(torch.float32) * scale
    return cb.contiguous()


class SymVQCodec:
    """Hardware-native Sign-Symmetric Vector Quantizer (Sym8D-16, Sym4D-10, Sym4D-12).

    Deq cost on Blackwell SM121a:
      - Sym8D-16 (even-parity, K=512): 512 x 8B = 4 KiB FP8 SMEM LUT, 1 ld.shared.v2.u32 + popc/XOR!
      - Sym4D-10 (even-parity, K=128): 128 x 4B = 512 B FP8 LUT (or full-sign K=64 = 256 B), 2.50 bpw!
      - Sym4D-12 (even-parity, K=512): 512 x 4B = 2 KiB FP8 LUT (or full-sign K=256 = 1 KiB), 3.00 bpw!
    """

    def __init__(
        self,
        dim: int,
        n_centroids: int,
        *,
        full_sign: bool = False,
        fp8_lut: bool = False,
        device: torch.device | str = "cuda",
    ):
        self.dim = int(dim)
        self.n_centroids = int(n_centroids)
        self.full_sign = bool(full_sign)
        self.fp8_lut = bool(fp8_lut)
        self.device = torch.device(device)
        sign_bits = self.dim if self.full_sign else (self.dim - 1)
        idx_bits = int(round(math.log2(self.n_centroids)))
        assert (1 << idx_bits) == self.n_centroids
        self.bits_per_vec = sign_bits + idx_bits
        self.bpw = self.bits_per_vec / self.dim
        self.cb = train_sym_codebook(
            self.dim, self.n_centroids, full_sign=self.full_sign, fp8_quantize=self.fp8_lut, device=self.device
        )
        # Canonical bit-exact FP8 LUT + scale (identical between quantization and Blackwell SM121a runtime!)
        amax = float(self.cb.abs().max().clamp_min(1e-8).item())
        self.cb_scale = amax / 448.0
        self.cb_u8 = (self.cb.abs() / self.cb_scale).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
        if self.fp8_lut:
            self.cb = (self.cb_u8.view(torch.float8_e4m3fn).to(torch.float32) * self.cb_scale).contiguous()
        self._cb_norm2 = self.cb.pow(2).sum(dim=-1)

    @torch.no_grad()
    def encode_decode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact global nearest-neighbor quantize [..., dim] -> (q_hat, idx_int32)."""
        orig = x.shape
        xf = x.reshape(-1, self.dim).to(device=self.device, dtype=torch.float32)
        idx, _, q = _sym_parity_encode_exact(xf, self.cb, self._cb_norm2, full_sign=self.full_sign)
        return q.reshape(orig), idx.reshape(orig[:-1])

    @torch.no_grad()
    def encode_decode_full(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact global nearest-neighbor quantize [..., dim] -> (q_hat, idx_int32, sgn_f32)."""
        orig = x.shape
        xf = x.reshape(-1, self.dim).to(device=self.device, dtype=torch.float32)
        idx, sgn, q = _sym_parity_encode_exact(xf, self.cb, self._cb_norm2, full_sign=self.full_sign)
        return q.reshape(orig), idx.reshape(orig[:-1]), sgn.reshape(orig)


# ---------------------------------------------------------------------------
# 3. Universal Block-128 RHT + Cholesky LDLQ Quantizer
# ---------------------------------------------------------------------------

def make_hadamard_128(device: torch.device | str = "cuda", dtype=torch.float32) -> torch.Tensor:
    H = torch.tensor([[1.0]], device=device, dtype=dtype)
    for _ in range(7):
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(128.0)


@torch.no_grad()
def ldlq_quantize_matrix(
    W: torch.Tensor,
    H_in: torch.Tensor | None,
    quantize_vec_fn,
    *,
    vec_dim: int = 8,
    ldlq_block: int = 8,
    group_size: int = 128,
    damp_rel: float = 0.025,
    scale_dtype: str = "fp16",
    L_unit_cached: torch.Tensor | None = None,
    refit_H: torch.Tensor | None = None,
    return_codes: bool = False,
):
    """Universal Hessian-aware block-LDLQ quantization of [M, K] matrix `W` (supports batching B experts along M!).

    Processes columns in blocks of `group_size` (each group has one per-row RMS scale in fp16/fp8/ue8m0)
    with right-to-left exact block-`ldlq_block` LDLQ error feedback using `block_ldl` of `H_in` (or
    precomputed `L_unit_cached`). When `refit_H` is provided, performs exact closed-form GxG Hessian
    group-scale polish and re-quantizes the final single scale to `scale_dtype` (zero extra bits!).
    When `return_codes=True`, `quantize_vec_fn` must return `(q_norm, idx_i32, sgn_f32)` (i.e.
    `SymVQCodec.encode_decode_full`), and returns `(Q, rel_mse, idx_full, sgn_full, scales_out)`.
    """
    dev = W.device
    M, K = W.shape
    blk = max(int(ldlq_block), int(vec_dim))
    assert K % group_size == 0 and group_size % blk == 0 and blk % vec_dim == 0
    Wf = W.float().clone()
    W_orig = W.float()

    if L_unit_cached is not None:
        L_unit = L_unit_cached
    elif H_in is not None:
        L_unit = precompute_ldlq_L(H_in, blk=blk, damp_rel=damp_rel)
    else:
        L_unit = None

    Q = torch.zeros_like(Wf)
    Q_unit = torch.empty_like(Wf) if refit_H is not None else None
    n_groups = K // group_size
    idx_full = torch.empty((M, K // vec_dim), dtype=torch.int32, device=dev) if return_codes else None
    sgn_full = torch.empty((M, K), dtype=torch.float32, device=dev) if return_codes else None
    scales_mg = torch.empty((M, n_groups), dtype=torch.float32, device=dev) if return_codes else None

    for g_idx in range(n_groups - 1, -1, -1):
        c0 = g_idx * group_size
        c1 = c0 + group_size
        W_grp = Wf[:, c0:c1]
        rms = W_grp.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        if scale_dtype == "fp16":
            rms = rms.to(torch.float16).to(torch.float32)
        elif scale_dtype == "fp8":
            s_glob = rms.max().clamp_min(1e-8) / 448.0
            rms = (rms / s_glob).to(torch.float8_e4m3fn).to(torch.float32).clamp_min(1e-8) * s_glob
        elif scale_dtype == "ue8m0":
            exp = torch.ceil(torch.log2(rms))
            rms = torch.pow(2.0, exp)
        if scales_mg is not None:
            scales_mg[:, g_idx] = rms.squeeze(-1)

        flush = min(group_size, 128)
        assert group_size % flush == 0 and flush % blk == 0
        for f_off in range(group_size - flush, -1, -flush):
            fc0 = c0 + f_off
            fc1 = fc0 + flush
            W_fl = Wf[:, fc0:fc1]
            E_fl = torch.empty((M, flush), dtype=torch.float32, device=dev) if (L_unit is not None and fc0 > 0) else None
            for v_off in range(flush - blk, -1, -blk):
                j0 = fc0 + v_off
                j1 = j0 + blk
                w_blk = W_fl[:, v_off:v_off + blk]
                normed = (w_blk / rms).reshape(-1, vec_dim)
                if return_codes:
                    q_norm, idx_b, sgn_b = quantize_vec_fn(normed)
                    idx_full[:, j0 // vec_dim:j1 // vec_dim] = idx_b.reshape(M, blk // vec_dim)
                    sgn_full[:, j0:j1] = sgn_b.reshape(M, blk)
                else:
                    q_norm, _ = quantize_vec_fn(normed)
                q_u = q_norm.reshape(M, blk)
                if Q_unit is not None:
                    Q_unit[:, j0:j1] = q_u
                q_blk = q_u * rms
                Q[:, j0:j1] = q_blk
                if L_unit is not None:
                    err_true = W_orig[:, j0:j1] - q_blk
                    if E_fl is not None:
                        E_fl[:, v_off:v_off + blk] = err_true
                    if v_off > 0:
                        W_fl[:, :v_off].addmm_(err_true, L_unit[j0:j1, fc0:j0])
            if E_fl is not None:
                Wf[:, :fc0].addmm_(E_fl, L_unit[fc0:fc1, :fc0])

    if refit_H is not None and Q_unit is not None:
        Q, c_refit = refit_g128_scales(
            W_orig, Q_unit, refit_H, group_size=group_size, scale_dtype=scale_dtype, return_scales=True
        )
        if scales_mg is not None:
            scales_mg = c_refit

    diff = W.float() - Q
    if H_in is not None:
        Hf32 = H_in.to(device=dev, dtype=torch.float32)
        err_h = (diff @ Hf32 * diff).sum().item()
        sig_h = (W.float() @ Hf32 * W.float()).sum().item()
        rel_mse = err_h / max(sig_h, 1e-12)
    else:
        rel_mse = diff.pow(2).sum().item() / max(W.float().pow(2).sum().item(), 1e-12)
    if return_codes:
        sc_out = scales_mg.squeeze(-1) if n_groups == 1 else scales_mg.t().contiguous()
        if scale_dtype == "fp16":
            sc_out = sc_out.to(torch.float16)
        return Q, rel_mse, idx_full, sgn_full, sc_out
    return Q, rel_mse


@torch.no_grad()
def precompute_ldlq_L(H_in: torch.Tensor, blk: int = 8, damp_rel: float = 0.025) -> torch.Tensor:
    """Exact block-LDL factor L_blk (`H = L_blk @ D_blk @ L_blk.T`, diagonal `blk x blk` blocks = I_blk).

    Unlike scalar diagonal normalization (`L / diag`), inverting each `blk x blk` diagonal block makes
    block-`blk` LDLQ error feedback algebraically exact across vector blocks of size `blk`.
    """
    K = H_in.shape[0]
    assert K % blk == 0
    # Use FP32 Cholesky (EXL3 standard; avoids 1:64 FP64 slowdown on Blackwell GB10/Ada/Ampere)
    Hf = H_in.to(dtype=torch.float32)
    Hf = 0.5 * (Hf + Hf.t())
    damp = max(damp_rel * float(Hf.diagonal().mean().item()), 1e-6)
    Hf.diagonal().add_(damp)
    L = torch.linalg.cholesky(Hf)
    m = K // blk
    DL = torch.diagonal(L.reshape(m, blk, m, blk), dim1=0, dim2=2).permute(2, 0, 1)  # [m, blk, blk]
    DL_inv = torch.linalg.inv(DL)
    # Single vectorized bmm instead of m Python iterations (100x faster!)
    Lv = torch.bmm(L.reshape(K, m, blk).permute(1, 0, 2), DL_inv).permute(1, 0, 2)
    return Lv.reshape(K, K).contiguous()


@torch.no_grad()
def refit_g128_scales(
    W: torch.Tensor,
    Q: torch.Tensor,
    H: torch.Tensor,
    *,
    group_size: int = 128,
    scale_dtype: str = "fp8",
    return_scales: bool = False,
):
    """Zero-extra-bits post-LDLQ closed-form Hessian group-scale polish (`M` batched GxG solves, <1 ms).

    Holds all quantized vector codes fixed and solves the exact Hessian-optimal per-128-group scale
    multiplier `c [M, G]` minimizing `||(W - c * Q) H^{1/2}||_F^2` (including cross-group H coupling!).
    """
    M, K = W.shape
    G = K // group_size
    Hf = H.to(device=W.device, dtype=torch.float32)
    HW = W.float() @ Hf
    Qg = Q.float().view(M, G, group_size)
    if G == 1:
        Qf = Q.float()
        HQ = Qf @ Hf
        num = (Qf * HW).sum(dim=-1)
        den = (Qf * HQ).sum(dim=-1).clamp_min(1e-12)
        c = (num / den).clamp_min(1e-8).unsqueeze(-1)
    else:
        b = (Qg * HW.view(M, G, group_size)).sum(dim=-1)  # [M, G]
        A = torch.empty((M, G, G), dtype=torch.float32, device=W.device)
        for g in range(G):
            tmp = (Qg[:, g, :] @ Hf[g * group_size:(g + 1) * group_size, :]).view(M, G, group_size)
            A[:, g, :] = (tmp * Qg).sum(dim=-1)
        d_mean = A.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).clamp_min(1e-12)
        A = A + (1e-4 * d_mean).unsqueeze(-1) * torch.eye(G, device=W.device).unsqueeze(0)
        c = torch.linalg.solve(A, b.unsqueeze(-1)).squeeze(-1).clamp_min(1e-8)
    # Guard against wild sign/blowup on degenerate rows: keep within 4x of raw group RMS
    raw_rms = W.float().view(M, G, group_size).pow(2).mean(dim=-1).sqrt().clamp_min(1e-8)
    q_rms = Qg.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8)
    base_s = raw_rms / q_rms
    c = torch.maximum(torch.minimum(c, 4.0 * base_s), 0.25 * base_s)
    if scale_dtype == "fp8":
        sc_g = c.max().clamp_min(1e-8) / 448.0
        c = (c / sc_g).to(torch.float8_e4m3fn).to(torch.float32).clamp_min(1e-8) * sc_g
    elif scale_dtype == "fp16":
        c = c.to(torch.float16).to(torch.float32)
    Q_out = (Qg * c.unsqueeze(-1)).reshape(M, K)
    if return_scales:
        return Q_out, c
    return Q_out


# ---------------------------------------------------------------------------
# 4. Lexicon v4.2 Hardware-Native L=14 1-Mul Weyl Trellis Codec (2.0..4.0 bpw)
#    - 1 shared 256-byte exact inverse-CDF Gaussian FP8 LUT across ALL 5 tiers!
#    - 1 IMAD + 1 SHF.R per 2 weights (zero popc, zero sign masks, single SOA u64 plane!)
#    - +0.9 to +2.1 dB Gaussian R(D) gain over SymVQ at the exact same bitrates!
# ---------------------------------------------------------------------------

TRELLIS_L14_MULT = 0xCBAC1FED
TRELLIS_L14_ADD = 0x9E3779B1
TRELLIS_L14_GAUSS_MSE = (0.07410, 0.03780, 0.01920, 0.01060, 0.00570)

_VITERBI_L14_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <stdint.h>

template <int B_STEP>
__global__ void __launch_bounds__(512, 2)
viterbi_l14_pack_kernel(
    const float* __restrict__ X,       // [B, 64, 2] normalized inputs (128 weights per row)
    const float* __restrict__ g_lut,   // [256] FP32 exact values of FP8 LUT * g_scale
    uint8_t* __restrict__ back_all,    // [B, 64, BACK_STRIDE] L2-cached traceback scratch
    float* __restrict__ Q_out,         // [B, 64, 2] quantized unit-scale outputs
    uint64_t* __restrict__ words_out,  // [B, B_STEP] packed reverse-order bitstream (c[63] @ bit 0 .. c[0] @ top)
    int B, float beta
) {
    extern __shared__ uint8_t smem[];
    constexpr int S = 16384;
    constexpr int T = 64;
    constexpr int K_in = 1 << B_STEP;
    constexpr int S_shift = S >> B_STEP;
    constexpr int BACK_STRIDE = (B_STEP == 4) ? 512 : S_shift;
    constexpr int W64 = B_STEP;  // 64 * B_STEP bits / 64 = B_STEP uint64s (4, 5, 6, 7, 8)
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;

    __shared__ float s_glut[256];
    __shared__ float s_e0[256];
    __shared__ float s_e1[256];
    __shared__ float s_gmin[16];
    if (tid < 256) {
        s_glut[tid] = beta * g_lut[tid];
    }

    __half* cost = reinterpret_cast<__half*>(smem);
    __half2* cost2 = reinterpret_cast<__half2*>(smem);
    float* min_c = reinterpret_cast<float*>(smem + S * sizeof(__half));
    uint8_t* back_b = back_all + (size_t)b * T * BACK_STRIDE;

    const __half2 INF_H2 = __halves2half2(__float2half(60000.0f), __float2half(60000.0f));
    #pragma unroll 4
    for (int i = tid; i < (S >> 1); i += 512) {
        cost2[i] = (i == 0) ? __halves2half2(__float2half(0.0f), __float2half(60000.0f)) : INF_H2;
    }
    __syncthreads();

    const float* xb = X + (size_t)b * T * 2;

    for (int t = 0; t < T; ++t) {
        const float x0 = xb[t * 2 + 0];
        const float x1 = xb[t * 2 + 1];

        // Precompute exact squared Euclidean emission LUTs once per step (256 entries -> 0 FMAs in 16K loop!)
        if (tid < 256) {
            float g = s_glut[tid];
            float d0 = g - x0;
            float d1 = g - x1;
            s_e0[tid] = d0 * d0;
            s_e1[tid] = d1 * d1;
        }

        float local_min = 1e30f;
        if constexpr (B_STEP == 4) {
            // Vectorized half2 loads (16 LDS instead of 32, zero bank conflicts!)
            float b0 = 1e30f, b1 = 1e30f;
            int h0 = 0, h1 = 0;
            #pragma unroll
            for (int hi = 0; hi < 16; ++hi) {
                float2 v = __half22float2(cost2[tid + hi * 512]);
                if (v.x < b0) { b0 = v.x; h0 = hi; }
                if (v.y < b1) { b1 = v.y; h1 = hi; }
            }
            min_c[tid * 2 + 0] = b0;
            min_c[tid * 2 + 1] = b1;
            back_b[t * 512 + tid] = (uint8_t)((h0 & 0xF) | ((h1 & 0xF) << 4));
            local_min = fminf(b0, b1);
        } else if constexpr (B_STEP == 5) {
            float bv = 1e30f;
            int bh = 0;
            #pragma unroll 8
            for (int hi = 0; hi < 32; ++hi) {
                float v = __half2float(cost[tid + hi * 512]);
                if (v < bv) { bv = v; bh = hi; }
            }
            min_c[tid] = bv;
            back_b[t * 512 + tid] = (uint8_t)bh;
            local_min = bv;
        } else {
            // Cooperative 512-thread sub-warp argmin for B_STEP = 6, 7, 8 (G = 2, 4, 8 threads/state -> 32 loads/thread!)
            constexpr int G = 512 / S_shift;
            const int p = tid / G;
            const int sub = tid % G;
            float bv = 1e30f;
            int bh = 0;
            #pragma unroll 8
            for (int hi = sub; hi < K_in; hi += G) {
                float v = __half2float(cost[p + hi * S_shift]);
                if (v < bv) { bv = v; bh = hi; }
            }
            #pragma unroll
            for (int off = G >> 1; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffff, bv, off);
                int oh = __shfl_down_sync(0xffffffff, bh, off);
                if (ov < bv || (ov == bv && oh < bh)) { bv = ov; bh = oh; }
            }
            if (sub == 0) {
                min_c[p] = bv;
                back_b[t * S_shift + p] = (uint8_t)bh;
                local_min = bv;
            }
        }

        for (int off = 16; off > 0; off >>= 1) {
            local_min = fminf(local_min, __shfl_down_sync(0xffffffff, local_min, off));
        }
        if ((tid & 31) == 0) s_gmin[tid >> 5] = local_min;
        __syncthreads();
        if (tid == 0) {
            float gm = s_gmin[0];
            #pragma unroll
            for (int w = 1; w < 16; ++w) gm = fminf(gm, s_gmin[w]);
            s_gmin[0] = gm;
        }
        __syncthreads();
        const float gm = s_gmin[0];

        // Paired half2 update: (2*idx, 2*idx+1) share identical (s >> B_STEP), halving min_c reads & IMADs!
        #pragma unroll 4
        for (int idx = tid; idx < (S >> 1); idx += 512) {
            const uint32_t s0 = static_cast<uint32_t>(idx) << 1;
            const float bc = min_c[s0 >> B_STEP] - gm;
            const uint32_t u0 = s0 * 0xCBAC1FEDu + 0x9E3779B1u;
            const uint32_t u1 = u0 + 0xCBAC1FEDu;
            float nc0 = fminf(bc + s_e0[u0 >> 24] + s_e1[(u0 >> 16) & 0xFFu], 60000.0f);
            float nc1 = fminf(bc + s_e0[u1 >> 24] + s_e1[(u1 >> 16) & 0xFFu], 60000.0f);
            cost2[idx] = __floats2half2_rn(nc0, nc1);
        }
        __syncthreads();
    }

    __shared__ float s_best_v[16];
    __shared__ int s_best_s[16];
    float bv = 1e30f;
    int bs = 0;
    for (int idx = tid; idx < (S >> 1); idx += 512) {
        float2 v = __half22float2(cost2[idx]);
        if (v.x < bv) { bv = v.x; bs = idx * 2; }
        if (v.y < bv) { bv = v.y; bs = idx * 2 + 1; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, bv, off);
        int os = __shfl_down_sync(0xffffffff, bs, off);
        if (ov < bv) { bv = ov; bs = os; }
    }
    if ((tid & 31) == 0) { s_best_v[tid >> 5] = bv; s_best_s[tid >> 5] = bs; }
    __syncthreads();
    if (tid == 0) {
        float gv = s_best_v[0]; int gs = s_best_s[0];
        for (int w = 1; w < 16; ++w) {
            if (s_best_v[w] < gv) { gv = s_best_v[w]; gs = s_best_s[w]; }
        }
        float* qb = Q_out + (size_t)b * T * 2;
        uint32_t* w32 = reinterpret_cast<uint32_t*>(words_out + (size_t)b * W64);
        uint64_t bit_acc = 0ull;
        int bit_cnt = 0;
        int wi = 0;
        int cur = gs;
        constexpr int mask_c = K_in - 1;
        for (int t = T - 1; t >= 0; --t) {
            uint32_t u = (uint32_t)cur * 0xCBAC1FEDu + 0x9E3779B1u;
            qb[t * 2 + 0] = s_glut[u >> 24];
            qb[t * 2 + 1] = s_glut[(u >> 16) & 0xFFu];
            uint64_t code = static_cast<uint64_t>(cur & mask_c);
            bit_acc |= (code << bit_cnt);
            bit_cnt += B_STEP;
            if (bit_cnt >= 32) {
                w32[wi++] = static_cast<uint32_t>(bit_acc & 0xFFFFFFFFull);
                bit_acc >>= 32;
                bit_cnt -= 32;
            }
            int p = cur >> B_STEP;
            int hi;
            if constexpr (B_STEP == 4) {
                uint8_t byte = back_b[t * 512 + (p >> 1)];
                hi = (p & 1) ? (byte >> 4) : (byte & 0xF);
            } else {
                hi = (int)back_b[t * S_shift + p];
            }
            cur = p + hi * S_shift;
        }
        if (bit_cnt > 0) {
            w32[wi++] = static_cast<uint32_t>(bit_acc & 0xFFFFFFFFull);
        }
    }
}

template <int B_STEP>
static void launch_viterbi_l14(
    const float* X, const float* g_lut, uint8_t* back_all,
    float* Q, uint64_t* words, int B, float beta, cudaStream_t stream
) {
    constexpr int S_shift = 16384 >> B_STEP;
    constexpr size_t smem_bytes = 16384 * sizeof(__half) + S_shift * sizeof(float);
    viterbi_l14_pack_kernel<B_STEP><<<B, 512, smem_bytes, stream>>>(
        X, g_lut, back_all, Q, words, B, beta
    );
}

std::vector<torch::Tensor> viterbi_l14_pack_cuda(
    torch::Tensor X, torch::Tensor g_lut, torch::Tensor back_buf, int b_step, float beta
) {
    TORCH_CHECK(X.dim() == 3 && X.size(1) == 64 && X.size(2) == 2, "X must be [B, 64, 2]");
    TORCH_CHECK(b_step >= 4 && b_step <= 8, "b_step must be in 4..8");
    int B = (int)X.size(0);
    size_t back_stride = (b_step == 4) ? 512 : (size_t)(16384 >> b_step);
    size_t need = (size_t)B * 64 * back_stride;
    TORCH_CHECK((size_t)back_buf.numel() >= need, "back_buf too small");
    auto Q = torch::empty_like(X);
    auto words = torch::empty({B, b_step}, X.options().dtype(torch::kInt64));
    auto stream = at::cuda::getCurrentCUDAStream();
    const float* xp = X.data_ptr<float>();
    const float* gp = g_lut.data_ptr<float>();
    uint8_t* bp = back_buf.data_ptr<uint8_t>();
    float* qp = Q.data_ptr<float>();
    uint64_t* wp = reinterpret_cast<uint64_t*>(words.data_ptr<int64_t>());
    switch (b_step) {
        case 4: launch_viterbi_l14<4>(xp, gp, bp, qp, wp, B, beta, stream); break;
        case 5: launch_viterbi_l14<5>(xp, gp, bp, qp, wp, B, beta, stream); break;
        case 6: launch_viterbi_l14<6>(xp, gp, bp, qp, wp, B, beta, stream); break;
        case 7: launch_viterbi_l14<7>(xp, gp, bp, qp, wp, B, beta, stream); break;
        case 8: launch_viterbi_l14<8>(xp, gp, bp, qp, wp, B, beta, stream); break;
    }
    return {Q, words};
}
"""


_VITERBI_EXT_CACHE = None
_VITERBI_BACK_CACHE: dict[str, torch.Tensor] = {}


def _get_viterbi_back_buf(need_bytes: int, device: torch.device) -> torch.Tensor:
    key = str(device)
    buf = _VITERBI_BACK_CACHE.get(key)
    if buf is None or buf.numel() < need_bytes:
        alloc = max(need_bytes, 134_217_728)  # 128 MiB reusable L2/global scratch (zero per-call malloc!)
        buf = torch.empty((alloc,), device=device, dtype=torch.uint8)
        _VITERBI_BACK_CACHE[key] = buf
    return buf


def get_viterbi_l14_ext():
    global _VITERBI_EXT_CACHE
    if _VITERBI_EXT_CACHE is None:
        import os
        from torch.utils.cpp_extension import load_inline
        arch = (os.environ.get("LEX4_CUDA_ARCH") or os.environ.get("LEXICON_CUDA_ARCH") or "").strip()
        if not arch:
            maj, mn = torch.cuda.get_device_capability()
            arch = f"sm_{maj}{mn}a" if maj >= 9 else f"sm_{maj}{mn}"
        base_dir = (
            os.environ.get("LEX4_EXT_CACHE")
            or os.environ.get("LEXICON_V4_EXT_CACHE")
            or os.environ.get("TORCH_EXTENSIONS_DIR")
            or "/tmp/lex4_ext"
        )
        build_dir = os.path.join(base_dir, "viterbi_l14_v2")
        os.makedirs(build_dir, exist_ok=True)
        _VITERBI_EXT_CACHE = load_inline(
            name="lexicon_v42_viterbi_l14_v2",
            cpp_sources="std::vector<torch::Tensor> viterbi_l14_pack_cuda(torch::Tensor, torch::Tensor, torch::Tensor, int, float);",
            cuda_sources=_VITERBI_L14_CUDA_SRC,
            functions=["viterbi_l14_pack_cuda"],
            extra_cuda_cflags=["-O3", f"-arch={arch}", "--use_fast_math"],
            build_directory=build_dir,
            verbose=False,
        )
    return _VITERBI_EXT_CACHE


def build_trellis_l14_lut(device: torch.device | str = "cuda") -> tuple[torch.Tensor, torch.Tensor, float]:
    """Canonical 256-entry inverse-CDF Gaussian FP8 LUT shared across all 5 Trellis-L14 tiers.

    Returns `(g_u8 [256] uint8, g_f32 [256] float32, g_scale float)` where `g_f32 == fp8(g_u8) * g_scale`.
    """
    dev = torch.device(device)
    p = (torch.arange(256, device=dev, dtype=torch.float64) + 0.5) / 256.0
    g_exact = (math.sqrt(2.0) * torch.erfinv(2.0 * p - 1.0)).float()
    g_exact = g_exact / g_exact.pow(2).mean().sqrt()
    g_scale = float(g_exact.abs().max().item()) / 448.0
    g_fp8 = (g_exact / g_scale).to(torch.float8_e4m3fn)
    g_u8 = g_fp8.view(torch.uint8).contiguous()
    g_f32 = (g_fp8.to(torch.float32) * g_scale).contiguous()
    return g_u8, g_f32, g_scale


@torch.no_grad()
def unpack_trellis_l14_soa_ref(
    p0_u64: torch.Tensor,
    g_f32: torch.Tensor,
    tier: int,
    w_sc: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact Python reference decoder for `[K//128, 4+tier, N]` uint64/int64 SOA Trellis-L14 payload."""
    K128, W64, N = p0_u64.shape
    b_step = 4 + int(tier)
    assert W64 == b_step
    W32 = 2 * W64
    dev = p0_u64.device
    # [K128, N, W64] uint64 -> [K128, N, W32] uint32 (little-endian: lo32 first, hi32 second)
    u64 = p0_u64.permute(0, 2, 1).contiguous()
    w32 = u64.view(torch.int32).to(torch.int64) & 0xFFFFFFFF  # [K128, N, W32]
    out = torch.empty((N, K128, 64, 2), device=dev, dtype=torch.float32)
    g_lut = g_f32.to(dev)
    for t in range(64):
        bit_off = (63 - t) * b_step
        wi = bit_off >> 5
        sh = bit_off & 31
        w_lo = w32[:, :, wi]
        if wi + 1 < W32 and sh > 0:
            w_hi = w32[:, :, wi + 1]
            s = ((w_lo >> sh) | (w_hi << (32 - sh))) & 0x3FFF
        else:
            s = (w_lo >> sh) & 0x3FFF
        u = ((s * TRELLIS_L14_MULT) + TRELLIS_L14_ADD) & 0xFFFFFFFF
        i0 = (u >> 24) & 0xFF
        i1 = (u >> 16) & 0xFF
        out[:, :, t, 0] = g_lut[i0].t()
        out[:, :, t, 1] = g_lut[i1].t()
    out = out.reshape(N, K128 * 128)
    if w_sc is not None:
        out = out * w_sc.to(dev, dtype=torch.float32).unsqueeze(1)
    return out


@torch.no_grad()
def ldlq_quantize_trellis_l14(
    W: torch.Tensor,
    tier: int,
    g_f32: torch.Tensor,
    *,
    L_unit_cached: torch.Tensor | None = None,
    refit_H: torch.Tensor | None = None,
    beta: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Block-128 LDLQ + On-Chip SMEM Viterbi-L14 + Closed-Form Hessian FP16 Scale Refit.

    Returns `(Q [M, K] f32, p0_soa [K//128, 4+tier, M] int64 (bit-pattern uint64), w_sc [M] fp16)`.
    """
    dev = W.device
    M, K = W.shape
    assert K % 128 == 0
    b_step = 4 + int(tier)
    K128 = K // 128
    ext = get_viterbi_l14_ext()

    W_orig = W.float().contiguous()
    Wf = W_orig.clone()
    rms = W_orig.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    rms = rms.to(torch.float16).to(torch.float32)

    Q_unit = torch.empty_like(W_orig)
    Q = torch.empty_like(W_orig)
    # SOA layout [K128, W64, M] int64 (uint64 bit-pattern)
    p0_soa = torch.empty((K128, b_step, M), device=dev, dtype=torch.int64)
    back_stride = 512 if b_step == 4 else (16384 >> b_step)
    back_buf = _get_viterbi_back_buf(M * 64 * back_stride, dev)

    for tile in range(K128 - 1, -1, -1):
        j0 = tile * 128
        j1 = j0 + 128
        X_in = (Wf[:, j0:j1] / rms).reshape(M, 64, 2).contiguous()
        q_u, words_bw = ext.viterbi_l14_pack_cuda(X_in, g_f32, back_buf, b_step, float(beta))
        q_u = q_u.reshape(M, 128)
        Q_unit[:, j0:j1] = q_u
        p0_soa[tile] = words_bw.t().contiguous()
        q_blk = q_u * rms
        Q[:, j0:j1] = q_blk
        if L_unit_cached is not None and j0 > 0:
            err_true = W_orig[:, j0:j1] - q_blk
            Wf[:, :j0].addmm_(err_true, L_unit_cached[j0:j1, :j0])

    if refit_H is not None:
        Q, c_refit = refit_g128_scales(
            W_orig, Q_unit, refit_H, group_size=K, scale_dtype="fp16", return_scales=True
        )
        sc_out = c_refit.squeeze(-1).to(torch.float16).contiguous()
    else:
        sc_out = rms.squeeze(-1).to(torch.float16).contiguous()
    return Q, p0_soa, sc_out


# ---------------------------------------------------------------------------
# 5. Lexicon v4.4 ("Lex4 v3") High-Precision 7-Tier Trellis-L14 Codec (2.0..5.0 bpw)
#    - Exact 256-entry BF16 inverse-CDF Gaussian LUT (512 B, ~53 dB LUT floor, zero FP8 snapping!)
#    - Fresh Steele-Vigna LCG multiplier 0xD1342543 (+ 0x9E3779B1 Weyl add)
#    - 7 half-bit tiers: tier=0..6 -> b_step=4..10 -> 2.0 / 2.5 / 3.0 / 3.5 / 4.0 / 4.5 / 5.0 bpw
#    - Empirically optimal per-tier codebook radius `beta` absorbed into per-row FP16 scale!
# ---------------------------------------------------------------------------

TRELLIS_V3_MULT = 0xD1342543
TRELLIS_V3_ADD = 0x9E3779B1
TRELLIS_V3_GAUSS_MSE = (0.07250, 0.03650, 0.01985, 0.01028, 0.00521, 0.00264, 0.00149)
TRELLIS_V3_OPT_BETA = (1.00, 1.04, 1.08, 1.12, 1.14, 1.20, 1.26)

_VITERBI_L14_V3_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <stdint.h>

template <int B_STEP>
__global__ void __launch_bounds__(512, 2)
viterbi_l14_v3_pack_kernel(
    const float* __restrict__ X,       // [B, 64, 2] normalized inputs (128 weights per row)
    const float* __restrict__ g_lut,   // [256] exact BF16-rounded unit-variance Gaussian LUT in FP32
    uint8_t* __restrict__ back_all,    // [B, 64, BACK_BYTES] L2-cached traceback scratch
    float* __restrict__ Q_raw_out,     // [B, 64, 2] exact unscaled g_lut outputs (WITHOUT beta!)
    uint64_t* __restrict__ words_out,  // [B, B_STEP] packed reverse-order bitstream (c[63] @ bit 0 .. c[0] @ top)
    int B, float beta
) {
    extern __shared__ uint8_t smem[];
    constexpr int S = 16384;
    constexpr int T = 64;
    constexpr int K_in = 1 << B_STEP;
    constexpr int S_shift = S >> B_STEP;
    constexpr int BACK_BYTES = (B_STEP == 4) ? 512 : ((B_STEP <= 8) ? S_shift : (S_shift * 2));
    constexpr int W64 = B_STEP;  // 64 * B_STEP bits / 64 = B_STEP uint64s (4..10)
    constexpr uint32_t MULT = 0xD1342543u;
    constexpr uint32_t ADD  = 0x9E3779B1u;
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;

    __shared__ float s_glut_raw[256];
    __shared__ float s_glut_b[256];
    __shared__ float s_e0[256];
    __shared__ float s_e1[256];
    __shared__ float s_gmin[16];
    if (tid < 256) {
        float gv = g_lut[tid];
        s_glut_raw[tid] = gv;
        s_glut_b[tid] = beta * gv;
    }

    __half* cost = reinterpret_cast<__half*>(smem);
    __half2* cost2 = reinterpret_cast<__half2*>(smem);
    float* min_c = reinterpret_cast<float*>(smem + S * sizeof(__half));
    uint8_t* back_b = back_all + (size_t)b * T * BACK_BYTES;

    const __half2 INF_H2 = __halves2half2(__float2half(60000.0f), __float2half(60000.0f));
    #pragma unroll 4
    for (int i = tid; i < (S >> 1); i += 512) {
        cost2[i] = (i == 0) ? __halves2half2(__float2half(0.0f), __float2half(60000.0f)) : INF_H2;
    }
    __syncthreads();

    const float* xb = X + (size_t)b * T * 2;

    for (int t = 0; t < T; ++t) {
        const float x0 = xb[t * 2 + 0];
        const float x1 = xb[t * 2 + 1];

        if (tid < 256) {
            float g = s_glut_b[tid];
            float d0 = g - x0;
            float d1 = g - x1;
            s_e0[tid] = d0 * d0;
            s_e1[tid] = d1 * d1;
        }

        float local_min = 1e30f;
        if constexpr (B_STEP == 4) {
            float b0 = 1e30f, b1 = 1e30f;
            int h0 = 0, h1 = 0;
            #pragma unroll
            for (int hi = 0; hi < 16; ++hi) {
                float2 v = __half22float2(cost2[tid + hi * 512]);
                if (v.x < b0) { b0 = v.x; h0 = hi; }
                if (v.y < b1) { b1 = v.y; h1 = hi; }
            }
            min_c[tid * 2 + 0] = b0;
            min_c[tid * 2 + 1] = b1;
            back_b[t * 512 + tid] = (uint8_t)((h0 & 0xF) | ((h1 & 0xF) << 4));
            local_min = fminf(b0, b1);
        } else if constexpr (B_STEP == 5) {
            float bv = 1e30f;
            int bh = 0;
            #pragma unroll 8
            for (int hi = 0; hi < 32; ++hi) {
                float v = __half2float(cost[tid + hi * 512]);
                if (v < bv) { bv = v; bh = hi; }
            }
            min_c[tid] = bv;
            back_b[t * 512 + tid] = (uint8_t)bh;
            local_min = bv;
        } else {
            // Cooperative 512-thread sub-warp argmin for B_STEP = 6..10 (G = 2, 4, 8, 16, 32 <= warpSize!)
            constexpr int G = 512 / S_shift;
            const int p = tid / G;
            const int sub = tid % G;
            float bv = 1e30f;
            int bh = 0;
            #pragma unroll 8
            for (int hi = sub; hi < K_in; hi += G) {
                float v = __half2float(cost[p + hi * S_shift]);
                if (v < bv) { bv = v; bh = hi; }
            }
            #pragma unroll
            for (int off = G >> 1; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffff, bv, off);
                int oh = __shfl_down_sync(0xffffffff, bh, off);
                if (ov < bv || (ov == bv && oh < bh)) { bv = ov; bh = oh; }
            }
            if (sub == 0) {
                min_c[p] = bv;
                if constexpr (B_STEP <= 8) {
                    back_b[t * BACK_BYTES + p] = (uint8_t)bh;
                } else {
                    reinterpret_cast<uint16_t*>(back_b + t * BACK_BYTES)[p] = (uint16_t)bh;
                }
                local_min = bv;
            }
        }

        for (int off = 16; off > 0; off >>= 1) {
            local_min = fminf(local_min, __shfl_down_sync(0xffffffff, local_min, off));
        }
        if ((tid & 31) == 0) s_gmin[tid >> 5] = local_min;
        __syncthreads();
        if (tid == 0) {
            float gm = s_gmin[0];
            #pragma unroll
            for (int w = 1; w < 16; ++w) gm = fminf(gm, s_gmin[w]);
            s_gmin[0] = gm;
        }
        __syncthreads();
        const float gm = s_gmin[0];

        #pragma unroll 4
        for (int idx = tid; idx < (S >> 1); idx += 512) {
            const uint32_t s0 = static_cast<uint32_t>(idx) << 1;
            const float bc = min_c[s0 >> B_STEP] - gm;
            const uint32_t u0 = s0 * MULT + ADD;
            const uint32_t u1 = u0 + MULT;
            float nc0 = fminf(bc + s_e0[u0 >> 24] + s_e1[(u0 >> 16) & 0xFFu], 60000.0f);
            float nc1 = fminf(bc + s_e0[u1 >> 24] + s_e1[(u1 >> 16) & 0xFFu], 60000.0f);
            cost2[idx] = __floats2half2_rn(nc0, nc1);
        }
        __syncthreads();
    }

    __shared__ float s_best_v[16];
    __shared__ int s_best_s[16];
    float bv = 1e30f;
    int bs = 0;
    for (int idx = tid; idx < (S >> 1); idx += 512) {
        float2 v = __half22float2(cost2[idx]);
        if (v.x < bv) { bv = v.x; bs = idx * 2; }
        if (v.y < bv) { bv = v.y; bs = idx * 2 + 1; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, bv, off);
        int os = __shfl_down_sync(0xffffffff, bs, off);
        if (ov < bv) { bv = ov; bs = os; }
    }
    if ((tid & 31) == 0) { s_best_v[tid >> 5] = bv; s_best_s[tid >> 5] = bs; }
    __syncthreads();
    if (tid == 0) {
        float gv = s_best_v[0]; int gs = s_best_s[0];
        for (int w = 1; w < 16; ++w) {
            if (s_best_v[w] < gv) { gv = s_best_v[w]; gs = s_best_s[w]; }
        }
        float* qb = Q_raw_out + (size_t)b * T * 2;
        uint32_t* w32 = reinterpret_cast<uint32_t*>(words_out + (size_t)b * W64);
        uint64_t bit_acc = 0ull;
        int bit_cnt = 0;
        int wi = 0;
        int cur = gs;
        constexpr int mask_c = K_in - 1;
        for (int t = T - 1; t >= 0; --t) {
            uint32_t u = (uint32_t)cur * MULT + ADD;
            qb[t * 2 + 0] = s_glut_raw[u >> 24];
            qb[t * 2 + 1] = s_glut_raw[(u >> 16) & 0xFFu];
            uint64_t code = static_cast<uint64_t>(cur & mask_c);
            bit_acc |= (code << bit_cnt);
            bit_cnt += B_STEP;
            if (bit_cnt >= 32) {
                w32[wi++] = static_cast<uint32_t>(bit_acc & 0xFFFFFFFFull);
                bit_acc >>= 32;
                bit_cnt -= 32;
            }
            int p = cur >> B_STEP;
            int hi;
            if constexpr (B_STEP == 4) {
                uint8_t byte = back_b[t * 512 + (p >> 1)];
                hi = (p & 1) ? (byte >> 4) : (byte & 0xF);
            } else if constexpr (B_STEP <= 8) {
                hi = (int)back_b[t * BACK_BYTES + p];
            } else {
                hi = (int)reinterpret_cast<const uint16_t*>(back_b + t * BACK_BYTES)[p];
            }
            cur = p + hi * S_shift;
        }
        if (bit_cnt > 0) {
            w32[wi++] = static_cast<uint32_t>(bit_acc & 0xFFFFFFFFull);
        }
    }
}

template <int B_STEP>
static void launch_viterbi_l14_v3(
    const float* X, const float* g_lut, uint8_t* back_all,
    float* Q_raw, uint64_t* words, int B, float beta, cudaStream_t stream
) {
    constexpr int S_shift = 16384 >> B_STEP;
    constexpr size_t smem_bytes = 16384 * sizeof(__half) + S_shift * sizeof(float);
    viterbi_l14_v3_pack_kernel<B_STEP><<<B, 512, smem_bytes, stream>>>(
        X, g_lut, back_all, Q_raw, words, B, beta
    );
}

std::vector<torch::Tensor> viterbi_l14_v3_pack_cuda(
    torch::Tensor X, torch::Tensor g_lut, torch::Tensor back_buf, int b_step, float beta
) {
    TORCH_CHECK(X.dim() == 3 && X.size(1) == 64 && X.size(2) == 2, "X must be [B, 64, 2]");
    TORCH_CHECK(b_step >= 4 && b_step <= 10, "b_step must be in 4..10");
    int B = (int)X.size(0);
    size_t s_shift = (size_t)(16384 >> b_step);
    size_t back_bytes = (b_step == 4) ? 512 : ((b_step <= 8) ? s_shift : (s_shift * 2));
    size_t need = (size_t)B * 64 * back_bytes;
    TORCH_CHECK((size_t)back_buf.numel() >= need, "back_buf too small");
    auto Q_raw = torch::empty_like(X);
    auto words = torch::empty({B, b_step}, X.options().dtype(torch::kInt64));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const float* xp = X.data_ptr<float>();
    const float* gp = g_lut.data_ptr<float>();
    uint8_t* bp = back_buf.data_ptr<uint8_t>();
    float* qp = Q_raw.data_ptr<float>();
    uint64_t* wp = reinterpret_cast<uint64_t*>(words.data_ptr<int64_t>());
    switch (b_step) {
        case 4:  launch_viterbi_l14_v3<4>(xp, gp, bp, qp, wp, B, beta, stream); break;
        case 5:  launch_viterbi_l14_v3<5>(xp, gp, bp, qp, wp, B, beta, stream); break;
        case 6:  launch_viterbi_l14_v3<6>(xp, gp, bp, qp, wp, B, beta, stream); break;
        case 7:  launch_viterbi_l14_v3<7>(xp, gp, bp, qp, wp, B, beta, stream); break;
        case 8:  launch_viterbi_l14_v3<8>(xp, gp, bp, qp, wp, B, beta, stream); break;
        case 9:  launch_viterbi_l14_v3<9>(xp, gp, bp, qp, wp, B, beta, stream); break;
        case 10: launch_viterbi_l14_v3<10>(xp, gp, bp, qp, wp, B, beta, stream); break;
    }
    return {Q_raw, words};
}
"""

_VITERBI_V3_EXT_CACHE = None


def get_viterbi_l14_v3_ext():
    global _VITERBI_V3_EXT_CACHE
    if _VITERBI_V3_EXT_CACHE is None:
        import os
        from torch.utils.cpp_extension import load_inline
        arch = (os.environ.get("LEX4_CUDA_ARCH") or os.environ.get("LEXICON_CUDA_ARCH") or "").strip()
        if not arch:
            maj, mn = torch.cuda.get_device_capability()
            arch = f"sm_{maj}{mn}a" if maj >= 9 else f"sm_{maj}{mn}"
        base_dir = (
            os.environ.get("LEX4_EXT_CACHE")
            or os.environ.get("LEXICON_V4_EXT_CACHE")
            or os.environ.get("TORCH_EXTENSIONS_DIR")
            or "/tmp/lex4_ext"
        )
        build_dir = os.path.join(base_dir, "viterbi_l14_v3")
        os.makedirs(build_dir, exist_ok=True)
        _VITERBI_V3_EXT_CACHE = load_inline(
            name="lexicon_v44_viterbi_l14_v3",
            cpp_sources="std::vector<torch::Tensor> viterbi_l14_v3_pack_cuda(torch::Tensor, torch::Tensor, torch::Tensor, int, float);",
            cuda_sources=_VITERBI_L14_V3_CUDA_SRC,
            functions=["viterbi_l14_v3_pack_cuda"],
            extra_cuda_cflags=["-O3", f"-arch={arch}", "--use_fast_math"],
            build_directory=build_dir,
            verbose=False,
        )
    return _VITERBI_V3_EXT_CACHE


def build_trellis_v3_lut(device: torch.device | str = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
    """Canonical 256-entry exact BF16 inverse-CDF Gaussian LUT shared across all 7 Lex4 v3 tiers.

    Returns `(g_bf16_u16 [256] uint16, g_f32 [256] float32)` where `g_f32 == g_bf16_u16.view(bfloat16).float()`.
    """
    dev = torch.device(device)
    p = (torch.arange(256, device=dev, dtype=torch.float64) + 0.5) / 256.0
    g_exact = (math.sqrt(2.0) * torch.erfinv(2.0 * p - 1.0)).float()
    g_exact = g_exact / g_exact.pow(2).mean().sqrt()
    g_bf16 = g_exact.to(torch.bfloat16).contiguous()
    g_bf16_u16 = g_bf16.view(torch.uint16).contiguous()
    g_f32 = g_bf16.to(torch.float32).contiguous()
    return g_bf16_u16, g_f32


@torch.no_grad()
def unpack_trellis_v3_soa_ref(
    p0_u64: torch.Tensor,
    g_f32: torch.Tensor,
    tier: int,
    w_sc: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact Python reference decoder for `[K//128, 4+tier, N]` uint64/int64 SOA Lex4 v3 payload."""
    K128, W64, N = p0_u64.shape
    b_step = 4 + int(tier)
    assert W64 == b_step and 4 <= b_step <= 10
    W32 = 2 * W64
    dev = p0_u64.device
    u64 = p0_u64.permute(0, 2, 1).contiguous()
    w32 = u64.view(torch.int32).to(torch.int64) & 0xFFFFFFFF  # [K128, N, W32]
    out = torch.empty((N, K128, 64, 2), device=dev, dtype=torch.float32)
    g_lut = g_f32.to(dev)
    for t in range(64):
        bit_off = (63 - t) * b_step
        wi = bit_off >> 5
        sh = bit_off & 31
        w_lo = w32[:, :, wi]
        if wi + 1 < W32 and sh > 0:
            w_hi = w32[:, :, wi + 1]
            s = ((w_lo >> sh) | (w_hi << (32 - sh))) & 0x3FFF
        else:
            s = (w_lo >> sh) & 0x3FFF
        u = ((s * TRELLIS_V3_MULT) + TRELLIS_V3_ADD) & 0xFFFFFFFF
        i0 = (u >> 24) & 0xFF
        i1 = (u >> 16) & 0xFF
        out[:, :, t, 0] = g_lut[i0].t()
        out[:, :, t, 1] = g_lut[i1].t()
    out = out.reshape(N, K128 * 128)
    if w_sc is not None:
        out = out * w_sc.to(dev, dtype=torch.float32).unsqueeze(1)
    return out


@torch.no_grad()
def ldlq_quantize_trellis_v3(
    W: torch.Tensor,
    tier: int,
    g_f32: torch.Tensor,
    *,
    L_unit_cached: torch.Tensor | None = None,
    refit_H: torch.Tensor | None = None,
    beta: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Block-128 LDLQ + On-Chip SMEM Viterbi-L14 v3 (tiers 0..6, 2.0..5.0 bpw) + Closed-Form FP16 Refit.

    Applies optimal per-tier radius `beta` during Viterbi search and absorbs `beta` cleanly into
    the per-row FP16 scale `w_sc` so runtime decoding has ZERO extra scale overhead!
    Returns `(Q [M, K] f32, p0_soa [K//128, 4+tier, M] int64, w_sc [M] fp16)`.
    """
    dev = W.device
    M, K = W.shape
    assert K % 128 == 0
    tier_i = int(tier)
    assert 0 <= tier_i <= 6, f"Lex4 v3 tier must be in 0..6, got {tier_i}"
    b_step = 4 + tier_i
    beta_use = float(TRELLIS_V3_OPT_BETA[tier_i]) if beta is None else float(beta)
    K128 = K // 128
    ext = get_viterbi_l14_v3_ext()

    W_orig = W.float().contiguous()
    rms = W_orig.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    rms = rms.to(torch.float16).to(torch.float32)

    Q_raw = torch.empty_like(W_orig)
    p0_soa = torch.empty((K128, b_step, M), device=dev, dtype=torch.int64)
    s_shift = 16384 >> b_step
    back_bytes = 512 if b_step == 4 else (s_shift if b_step <= 8 else s_shift * 2)

    if L_unit_cached is None:
        # Data-free mode: all K128 tiles are independent -> batch up to 4 tiles per launch!
        t_chunk = min(K128, 4)
        back_buf = _get_viterbi_back_buf(t_chunk * M * 64 * back_bytes, dev)
        X_norm = (W_orig / rms).reshape(M, K128, 64, 2)
        for t0 in range(0, K128, t_chunk):
            t1 = min(K128, t0 + t_chunk)
            nt = t1 - t0
            X_in = X_norm[:, t0:t1].permute(1, 0, 2, 3).reshape(nt * M, 64, 2).contiguous()
            q_raw, words_bw = ext.viterbi_l14_v3_pack_cuda(X_in, g_f32, back_buf, b_step, beta_use)
            Q_raw[:, t0 * 128 : t1 * 128] = q_raw.reshape(nt, M, 128).permute(1, 0, 2).reshape(M, nt * 128)
            p0_soa[t0:t1] = words_bw.reshape(nt, M, b_step).permute(0, 2, 1).contiguous()
    else:
        Wf = W_orig.clone()
        back_buf = _get_viterbi_back_buf(M * 64 * back_bytes, dev)
        for tile in range(K128 - 1, -1, -1):
            j0 = tile * 128
            j1 = j0 + 128
            X_in = (Wf[:, j0:j1] / rms).reshape(M, 64, 2).contiguous()
            q_raw, words_bw = ext.viterbi_l14_v3_pack_cuda(X_in, g_f32, back_buf, b_step, beta_use)
            q_raw = q_raw.reshape(M, 128)
            Q_raw[:, j0:j1] = q_raw
            p0_soa[tile] = words_bw.t().contiguous()
            if j0 > 0:
                q_blk = q_raw * (rms * beta_use)
                err_true = W_orig[:, j0:j1] - q_blk
                Wf[:, :j0].addmm_(err_true, L_unit_cached[j0:j1, :j0])

    if refit_H is not None:
        Q, c_refit = refit_g128_scales(
            W_orig, Q_raw, refit_H, group_size=K, scale_dtype="fp16", return_scales=True
        )
        sc_out = c_refit.squeeze(-1).to(torch.float16).contiguous()
    else:
        num = (W_orig * Q_raw).sum(dim=-1)
        den = Q_raw.pow(2).sum(dim=-1).clamp_min(1e-12)
        c_opt = torch.where(den > 1e-12, num / den, (rms * beta_use).squeeze(-1))
        sc_out = c_opt.to(torch.float16).contiguous()
        Q = Q_raw * sc_out.float().unsqueeze(-1)
    return Q, p0_soa, sc_out
