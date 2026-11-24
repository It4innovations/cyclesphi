"""Compress a dense 3D grid into a `.srnxr` version 2 neural volume (input x, y, z).

The layout is the one of srnxr_make_synthetic.py (adaptive octree, one SIREN per leaf, 15 %
expanded leaf boxes, Gaussian blending), but the networks are fitted to a sampled volume
instead of an analytic field:

  * the octree is refined where the grid varies (range of the fields in the node, relative to
    the global maximum of each field, above --threshold),
  * leaves whose expanded box holds no signal in the --empty-fields (all samples below
    --empty-eps times the field maximum) share network 0, a zero network with a zero output
    scale: they decode to exactly 0, cost one tiny network and get a zero majorant,
  * every other leaf gets its own SIREN, fitted with Adam on all leaves at once against the
    trilinear interpolation of the grid (torch, CUDA if available).

Input: an .npz with `fields` (float32 [C, Z, Y, X], cell centered samples), `names` and
`bounds` (min xyz, max xyz), e.g. from srnxr_make_nebula_grid.py.

  python srnxr_compress_grid.py nebula_256.npz nebula.srnxr [--width 128] [--layers 3]
                                [--max-depth 3] [--steps 6000] [--empty-fields density dust]

Prints a JSON report: file size, compression ratio against the float32 / float16 grid,
held-out NRMSE and PSNR of the decoded fields against the grid (float64 reference decoder).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import srnxr_format as fmt
import srnxr_reference as ref
from srnxr_make_synthetic import siren_hidden_init


def voxel_range(grid_shape, bounds, box, pad=1):
    """Index slices [z, y, x] of the cells overlapping box (min xyz, max xyz)."""
    out = []
    for axis, n in zip((2, 1, 0), grid_shape):
        lo_b, hi_b = bounds[axis], bounds[3 + axis]
        cell = (hi_b - lo_b) / n
        lo = int(np.floor((box[axis] - lo_b) / cell - 0.5)) - pad
        hi = int(np.ceil((box[3 + axis] - lo_b) / cell - 0.5)) + 1 + pad
        out.append(slice(max(lo, 0), min(hi, n)))
    return tuple(out)


def sample_trilinear(fields, bounds, p):
    """Trilinear interpolation of [C, Z, Y, X] cell centered samples at p [N, 3] (numpy)."""
    c, nz, ny, nx = fields.shape
    dims = np.array([nx, ny, nz], np.float64)
    u = (p - bounds[:3]) / (bounds[3:] - bounds[:3]) * dims - 0.5
    u = np.clip(u, 0.0, dims - 1.0)
    i0 = np.minimum(np.floor(u).astype(np.int64), (dims - 2).astype(np.int64))
    f = u - i0
    out = np.zeros((p.shape[0], c))
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                w = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) *
                     (f[:, 2] if dz else 1 - f[:, 2]))
                v = fields[:, i0[:, 2] + dz, i0[:, 1] + dy, i0[:, 0] + dx]
                out += w[:, None] * v.T
    return out


def build_octree(fields, bounds, fmax, max_depth, min_depth, threshold):
    """Breadth-first octree, refine where some field ranges over more than threshold * max."""
    nodes = [[fmt.INVALID_INDEX, fmt.INVALID_INDEX, fmt.INVALID_INDEX, 0]]
    node_bounds = [bounds.astype(np.float32)]
    queue = [0]
    while queue:
        n = queue.pop(0)
        depth = nodes[n][3]
        b = node_bounds[n]
        refine = depth < min_depth
        if not refine and depth < max_depth:
            sub = fields[(slice(None),) + voxel_range(fields.shape[1:], bounds, b, pad=0)]
            spread = (sub.reshape(sub.shape[0], -1).max(1) - sub.reshape(sub.shape[0], -1).min(1))
            refine = bool(np.any(spread / fmax > threshold))
        if not refine:
            continue
        center = (np.float32(0.5) * (b[:3] + b[3:])).astype(np.float32)
        nodes[n][0] = len(nodes)
        for k in range(8):
            upper = [(k >> a) & 1 for a in range(3)]
            lo = np.where(upper, center, b[:3]).astype(np.float32)
            hi = np.where(upper, b[3:], center).astype(np.float32)
            nodes.append([fmt.INVALID_INDEX, fmt.INVALID_INDEX, n, depth + 1])
            node_bounds.append(np.concatenate([lo, hi]))
            queue.append(len(nodes) - 1)
    leaf_node = []
    for i, nd in enumerate(nodes):
        if nd[0] == fmt.INVALID_INDEX:
            nd[1] = len(leaf_node)
            leaf_node.append(i)
    return (np.array(nodes, np.uint32), np.array(node_bounds, np.float32),
            np.array(leaf_node, np.uint32))


def fit_torch(args, fields, bounds, params, head, expanded, input_tf, out_tf, w0):
    """Adam on all fitted leaves at once, fresh uniform samples of the grid every step."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    leaves = len(params)
    out_dim = fields.shape[0]
    layers = len(params[0])
    grid = torch.tensor(fields, device=dev)[None]  # [1, C, Z, Y, X]
    bmin = torch.tensor(bounds[:3], dtype=torch.float32, device=dev)
    bsize = torch.tensor(bounds[3:] - bounds[:3], dtype=torch.float32, device=dev)

    def stack(i, j):
        return torch.tensor(np.stack([p[i][j] for p in params]), dtype=torch.float32, device=dev)

    ws = [stack(l, 0).requires_grad_() for l in range(layers)]
    bs = [stack(l, 1).requires_grad_() for l in range(layers)]
    hw = torch.tensor(np.stack([h[0] for h in head]), dtype=torch.float32,
                      device=dev).requires_grad_()
    hb = torch.tensor(np.stack([h[1] for h in head]), dtype=torch.float32,
                      device=dev).requires_grad_()
    emin = torch.tensor(expanded[:, :3], device=dev)
    esize = torch.tensor(expanded[:, 4:7] - expanded[:, :3], device=dev)
    ioff = torch.tensor(input_tf[:, :3], device=dev)
    iscale = torch.tensor(input_tf[:, 4:7], device=dev)
    oscale = torch.tensor(out_tf[:, :out_dim], device=dev)
    ooff = torch.tensor(out_tf[:, out_dim:], device=dev)
    w0t = [float(v) for v in w0]

    def forward(x):
        h = x
        for l in range(layers):
            h = torch.sin(w0t[l] * (torch.bmm(h, ws[l].transpose(1, 2)) + bs[l][:, None, :]))
        return torch.bmm(h, hw.transpose(1, 2)) + hb[:, None, :]

    def batch(n):
        q = emin[:, None, :] + torch.rand(leaves, n, 3, device=dev) * esize[:, None, :]
        g = ((q - bmin) / bsize * 2.0 - 1.0).reshape(1, 1, 1, -1, 3)
        y = F.grid_sample(grid, g, mode="bilinear", padding_mode="border", align_corners=False)
        y = y.reshape(out_dim, leaves, n).permute(1, 2, 0)
        x = (q - ioff[:, None, :]) * iscale[:, None, :]
        return x, (y - ooff[:, None, :]) / oscale[:, None, :]

    opt = torch.optim.Adam(ws + bs + [hw, hb], lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    for step in range(args.steps):
        x, y = batch(args.batch)
        loss = torch.mean((forward(x) - y) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == args.steps - 1:
            print(f"step {step} loss {loss.item():.3e}", flush=True)
    with torch.no_grad():
        x, y = batch(4096)
        nrmse = torch.sqrt(torch.mean((forward(x) - y) ** 2, dim=1)).cpu().numpy()
    out_params = [[(ws[l][i].detach().cpu().numpy(), bs[l][i].detach().cpu().numpy())
                   for l in range(layers)] for i in range(leaves)]
    out_head = [(hw[i].detach().cpu().numpy(), hb[i].detach().cpu().numpy())
                for i in range(leaves)]
    return out_params, out_head, nrmse


def with_time(p):
    """Query points [N, 4] of the reference decoder (t is ignored by a 3D model)."""
    return np.concatenate([p, np.full((p.shape[0], 1), 0.5)], 1).astype(np.float32)


def write_png(path, img):
    """8-bit grayscale PNG of img in [0, 1] (no imaging library needed)."""
    import struct
    import zlib

    a = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    raw = b"".join(b"\x00" + row.tobytes() for row in a[::-1])

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", a.shape[1],
                                                                  a.shape[0], 8, 0, 0, 0, 0)) +
                chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("grid", help=".npz with fields [C, Z, Y, X], names, bounds")
    ap.add_argument("output")
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3, help="number of sine layers")
    ap.add_argument("--w0", type=float, nargs="+", default=[30.0])
    ap.add_argument("--max-depth", type=int, default=3)
    ap.add_argument("--min-depth", type=int, default=2)
    ap.add_argument("--threshold", type=float, default=0.1,
                    help="refine a node when a field ranges over more than this times its max")
    ap.add_argument("--empty-fields", nargs="+", default=None,
                    help="fields that decide whether a leaf is empty (default: all)")
    ap.add_argument("--empty-eps", type=float, default=2e-3)
    ap.add_argument("--overlap", type=float, default=0.15)
    ap.add_argument("--sigma", type=float, default=0.4)
    ap.add_argument("--steps", type=int, default=6000, help="Adam steps")
    ap.add_argument("--batch", type=int, default=2048, help="samples per leaf and step")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--master", action="store_true", help="also store the FP32 master weights")
    ap.add_argument("--preview", default=None,
                    help="prefix of PNG slices (z = 0) of the grid and of the decoded model")
    args = ap.parse_args()

    t_start = time.time()
    rng = np.random.default_rng(args.seed)
    data = np.load(args.grid)
    fields = np.ascontiguousarray(data["fields"], dtype=np.float32)
    names = [str(n) for n in data["names"]]
    bounds = np.asarray(data["bounds"], np.float64)
    out_dim = fields.shape[0]
    w0 = np.array(args.w0 * args.layers if len(args.w0) == 1 else args.w0, np.float32)
    assert w0.size == args.layers, "--w0 needs one value or one per sine layer"
    fmax = np.maximum(fields.reshape(out_dim, -1).max(1), 1e-12)
    empty_idx = [names.index(n) for n in (args.empty_fields or names)]

    dmin = np.array([*bounds[:3], 0.0], np.float32)
    dmax = np.array([*bounds[3:], 1.0], np.float32)
    nodes, node_bounds, leaf_node = build_octree(fields, bounds.astype(np.float32), fmax,
                                                 args.max_depth, args.min_depth, args.threshold)
    leaf_count = leaf_node.size
    in_dim, width, layers = 3, args.width, args.layers

    strict = np.zeros((leaf_count, 8), np.float32)
    expanded = np.zeros((leaf_count, 8), np.float32)
    input_tf = np.zeros((leaf_count, 8), np.float32)
    blend = np.zeros((leaf_count, 9), np.float32)
    out_tf = np.zeros((leaf_count, 2 * out_dim), np.float32)
    empty = np.zeros(leaf_count, bool)
    for leaf in range(leaf_count):
        b = node_bounds[leaf_node[leaf]]
        smin = np.concatenate([b[:3], dmin[3:]])
        smax = np.concatenate([b[3:], dmax[3:]])
        size = smax - smin
        emin, emax = smin.copy(), smax.copy()
        emin[:3] = np.maximum(smin[:3] - args.overlap * size[:3], dmin[:3])
        emax[:3] = np.minimum(smax[:3] + args.overlap * size[:3], dmax[:3])
        strict[leaf] = np.concatenate([smin, smax])
        expanded[leaf] = np.concatenate([emin, emax])
        input_tf[leaf, :4] = 0.5 * (emin + emax)
        input_tf[leaf, 4:] = 2.0 / (emax - emin)
        blend[leaf, :4] = 0.5 * (smin + smax)
        blend[leaf, 4:7] = 2.0 / size[:3]
        blend[leaf, 7] = 0.0
        blend[leaf, 8] = args.sigma
        box = np.concatenate([emin[:3], emax[:3]])
        sub = fields[(slice(None),) + voxel_range(fields.shape[1:], bounds, box)]
        sub_max = sub.reshape(out_dim, -1).max(1)
        empty[leaf] = bool(np.all(sub_max[empty_idx] < args.empty_eps * fmax[empty_idx]))
        if not empty[leaf]:
            q = emin[:3] + rng.random((8000, 3)) * (emax[:3] - emin[:3])
            target = sample_trilinear(fields, bounds, q)
            # floor of the scale: a field that is flat in the leaf is not blown up
            out_tf[leaf, :out_dim] = np.maximum(target.std(axis=0), 0.02 * fmax)
            out_tf[leaf, out_dim:] = target.mean(axis=0)
    fit_leaves = np.flatnonzero(~empty)
    print(f"octree: {nodes.shape[0]} nodes, {leaf_count} leaves, {fit_leaves.size} fitted, "
          f"{int(empty.sum())} empty, max depth {int(nodes[:, 3].max())}", flush=True)

    params = [siren_hidden_init(rng, width, layers, in_dim, w0) for _ in fit_leaves]
    head_bound = np.sqrt(6 / width) / w0[-1]
    head = [(rng.uniform(-head_bound, head_bound, size=(out_dim, width)), np.zeros(out_dim))
            for _ in fit_leaves]
    params, head, fit_nrmse = fit_torch(args, fields, bounds, params, head, expanded[fit_leaves],
                                        input_tf[fit_leaves], out_tf[fit_leaves], w0)

    # network 0: the shared zero network of the empty leaves, then one network per fitted leaf
    nw = fmt.network_weight_count(in_dim, out_dim, layers, width)
    nb = fmt.network_bias_count(out_dim, layers, width)
    weights32 = [np.zeros(nw, np.float32)]
    biases = [np.zeros(nb, np.float32)]
    for hidden, (hw, hb) in zip(params, head):
        weights32.append(np.concatenate([w.ravel() for w, _ in hidden] + [hw.ravel()])
                         .astype(np.float32))
        biases.append(np.concatenate([bb for _, bb in hidden] + [hb]).astype(np.float32))
    network_count = len(weights32)
    layout = np.array([(width, i * nw, i * nb, 0) for i in range(network_count)], np.uint32)
    leaf_network = np.zeros(leaf_count, np.uint32)
    leaf_network[fit_leaves] = np.arange(1, network_count, dtype=np.uint32)
    weights16 = np.concatenate(weights32).astype(np.float16)

    model = fmt.SrnxrModel(
        input_dim=in_dim, output_dim=out_dim, hidden_layer_count=layers, hidden_width=width,
        field_names=names, layer_w0=w0, domain_min=dmin, domain_max=dmax,
        nodes=nodes, node_bounds=node_bounds, leaf_node=leaf_node,
        leaf_strict_bounds=strict, leaf_expanded_bounds=expanded, leaf_input_transform=input_tf,
        leaf_blend=blend, leaf_network=leaf_network, leaf_output_transform=out_tf,
        network_layout=layout, weights=weights16, biases=np.concatenate(biases),
        weights_fp32=np.concatenate(weights32) if args.master else None,
        metadata={
            "synthetic": False,
            "generator": "tools/srnxr/srnxr_compress_grid.py",
            "source_grid": os.path.basename(args.grid),
            "grid_shape_zyx": list(fields.shape[1:]),
            "args": vars(args),
            "fit": "Adam on uniform samples of the trilinear grid (torch)",
            "empty_leaves": "share network 0 (zero weights) with a zero output scale",
            "overlap_convention": "strict box extended by overlap * size on both sides of every "
                                  "spatial axis, clipped to the domain",
            "blend_convention": "r = |(p - strict center) / strict half extent| over xyz, "
                                "w = exp(-r^2 / (2 sigma^2)), support = expanded box",
        },
    )
    fmt.write(args.output, model)

    # held-out error of the decoded fields against the grid, uniform over the domain and over
    # the support of the signal (points where the grid density is non-negligible)
    m2 = fmt.read(args.output)
    hold = bounds[:3] + rng.random((60000, 3)) * (bounds[3:] - bounds[:3])
    truth = sample_trilinear(fields, bounds, hold)
    rec, _ = ref.decode(m2, with_time(hold))
    sig = np.any(truth[:, empty_idx] > args.empty_eps * fmax[empty_idx], axis=1)
    err = rec - truth
    nrmse = np.sqrt(np.mean(err ** 2, axis=0)) / fmax
    nrmse_sig = np.sqrt(np.mean(err[sig] ** 2, axis=0)) / fmax
    psnr = 20 * np.log10(1.0 / np.maximum(nrmse, 1e-12))
    file_bytes = os.path.getsize(args.output)
    report = {
        "file": args.output,
        "file_bytes": file_bytes,
        "grid_shape_zyx": list(fields.shape[1:]),
        "grid_bytes_f32": int(fields.nbytes),
        "compression_ratio_vs_f32": fields.nbytes / file_bytes,
        "compression_ratio_vs_f16": fields.nbytes / 2 / file_bytes,
        "leaves": int(leaf_count),
        "fitted_leaves": int(fit_leaves.size),
        "empty_leaves": int(empty.sum()),
        "nodes": int(nodes.shape[0]),
        "network_count": int(network_count),
        "width": width,
        "layers": layers,
        "fit_nrmse_normalized_mean": np.asarray(fit_nrmse).mean(axis=0).tolist(),
        "heldout_nrmse_vs_grid": dict(zip(names, nrmse.tolist())),
        "heldout_nrmse_vs_grid_in_signal": dict(zip(names, nrmse_sig.tolist())),
        "heldout_psnr_db": dict(zip(names, psnr.tolist())),
        "seconds": time.time() - t_start,
    }
    print(json.dumps(report, indent=1))

    if args.preview:
        n = 192
        c = (np.arange(n) + 0.5) / n
        yy, xx = np.meshgrid(bounds[1] + c * (bounds[4] - bounds[1]),
                             bounds[0] + c * (bounds[3] - bounds[0]), indexing="ij")
        p = np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, 0.5 * (bounds[2] + bounds[5]))], 1)
        g = sample_trilinear(fields, bounds, p)
        d, _ = ref.decode(m2, with_time(p))
        for k, name in enumerate(names):
            write_png(f"{args.preview}_{name}_grid.png", g[:, k].reshape(n, n) / fmax[k])
            write_png(f"{args.preview}_{name}_srnxr.png", d[:, k].reshape(n, n) / fmax[k])
        print("wrote previews", args.preview + "_*.png")


if __name__ == "__main__":
    main()
