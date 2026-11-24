"""Procedural dense test volume: an emission nebula on a regular grid.

The grid is the uncompressed input of srnxr_compress_grid.py. Fields over [-1, 1]^3:
  density      emitting gas: a warped, slightly prolate shell broken into ridged filaments,
               a wispy inner cavity and a faint outer halo
  temperature  ionization in [0, 1]: hot (1) inside, cooling towards the shell rim
  dust         absorbing globules and lanes just outside the bright rim
All fields fall smoothly to 0 before the domain faces.

  python srnxr_make_nebula_grid.py nebula_256.npz [--res 256] [--seed 7]

The .npz holds `fields` (float32 [C, Z, Y, X], cell centered samples), `names` and `bounds`
(min xyz, max xyz).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

FIELD_NAMES = ["density", "temperature", "dust"]


class Perlin:
    """Periodic 3D gradient noise in [-1, 1] (approximately)."""

    def __init__(self, rng, size=128):
        g = rng.normal(size=(size, size, size, 3)).astype(np.float32)
        self.grad = g / np.linalg.norm(g, axis=-1, keepdims=True)
        self.size = size

    def __call__(self, p):
        s = self.size
        pf = np.floor(p)
        f = (p - pf).astype(np.float32)
        i = pf.astype(np.int64) % s
        u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0)
        out = np.zeros(p.shape[:-1], np.float32)
        for dz in (0, 1):
            wz = u[..., 2] if dz else 1.0 - u[..., 2]
            for dy in (0, 1):
                wy = u[..., 1] if dy else 1.0 - u[..., 1]
                for dx in (0, 1):
                    wx = u[..., 0] if dx else 1.0 - u[..., 0]
                    g = self.grad[(i[..., 0] + dx) % s, (i[..., 1] + dy) % s, (i[..., 2] + dz) % s]
                    d = f - np.array([dx, dy, dz], np.float32)
                    out += wx * wy * wz * np.sum(g * d, axis=-1)
        return out * 1.6


def fbm(noise, p, octaves, freq, gain=0.5, ridged=False):
    acc = np.zeros(p.shape[:-1], np.float32)
    amp, norm = 1.0, 0.0
    for o in range(octaves):
        # a fixed offset per octave decorrelates the lattices
        n = noise(p * freq + np.float32(17.31 * o))
        if ridged:
            n = (1.0 - np.abs(n)) ** 2
        acc += amp * n
        norm += amp
        amp *= gain
        freq *= 2.0
    return acc / norm


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def nebula(p, noises):
    nw, nr, nd, nt = noises
    # domain warp: large scale billows of the shell
    warp = np.stack([fbm(nw, p + np.float32(k * 5.3), 3, 1.3) for k in range(3)], -1)
    q = p + 0.22 * warp
    q = q * np.array([1.0, 1.0, 0.78], np.float32)  # prolate along z
    r = np.linalg.norm(q, axis=-1)
    radius = 0.52 + 0.06 * fbm(nt, p, 2, 2.0)
    shell = np.exp(-((r - radius) / 0.085) ** 2)
    filaments = fbm(nr, q, 5, 3.0, gain=0.55, ridged=True)
    filaments = np.clip((filaments - 0.35) * 1.8, 0.0, None) ** 1.6
    cavity = np.exp(-(r / 0.32) ** 2) * np.clip(0.5 + 0.8 * fbm(nr, q + 3.1, 3, 2.2), 0.0, None)
    halo = 0.12 * np.exp(-((r - 0.82) / 0.12) ** 2) * np.clip(0.4 + fbm(nw, q, 3, 2.5), 0.0, None)
    density = shell * (0.15 + 1.6 * filaments) + 0.35 * cavity + halo

    temperature = np.clip(1.25 - 1.05 * r / radius + 0.25 * fbm(nt, q + 7.7, 3, 2.0), 0.0, 1.0)

    rim = np.exp(-((r - radius - 0.09) / 0.055) ** 2)
    clumps = np.clip(fbm(nd, q, 4, 4.0) * 2.2 - 0.1, 0.0, None)
    dust = rim * clumps ** 1.5

    # fade to zero before the domain faces (and outside the outer halo)
    fade = (1.0 - smoothstep(0.88, 0.98, np.abs(p).max(axis=-1))) * \
        (1.0 - smoothstep(0.95, 1.1, np.linalg.norm(p, axis=-1)))
    return np.stack([density * fade, temperature * fade, dust * fade], 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("output")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    noises = [Perlin(rng) for _ in range(4)]
    n = args.res
    c = ((np.arange(n, dtype=np.float32) + 0.5) / n) * 2.0 - 1.0  # cell centers
    fields = np.zeros((len(FIELD_NAMES), n, n, n), np.float32)  # [C, Z, Y, X]
    yy, xx = np.meshgrid(c, c, indexing="ij")
    for iz in range(n):
        p = np.stack([xx, yy, np.full_like(xx, c[iz])], -1)
        fields[:, iz] = nebula(p, noises)
    fields[0] /= np.percentile(fields[0], 99.9)
    fields[2] /= max(np.percentile(fields[2], 99.9), 1e-6)
    np.clip(fields, 0.0, None, out=fields)
    bounds = np.array([-1, -1, -1, 1, 1, 1], np.float32)
    np.savez(args.output, fields=fields, names=np.array(FIELD_NAMES), bounds=bounds)
    for k, name in enumerate(FIELD_NAMES):
        f = fields[k]
        print(f"{name}: min {f.min():.3f} max {f.max():.3f} mean {f.mean():.4f} "
              f"nonzero {np.mean(f > 1e-3) * 100:.1f} %")
    print(f"wrote {args.output} ({fields.nbytes / 2**20:.0f} MiB of float32), "
          f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
