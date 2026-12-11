import argparse
import os
import numpy as np
import scipy.sparse as sp


def convert_npz(npz_path, out_path, index_base=1):
    with np.load(npz_path) as data:
        keys = set(data.files)
        is_sparse = "format" in keys and "shape" in keys
        h = None
        if not is_sparse:
            j_key = (
                "J"
                if "J" in keys
                else ("couplings" if "couplings" in keys else data.files[0])
            )
            J = np.asarray(data[j_key])
            if J.ndim != 2 or J.shape[0] != J.shape[1]:
                raise ValueError(
                    f"Expected square 2D matrix in '{j_key}', got shape {J.shape}. Available keys: {sorted(keys)}"
                )
            n_nodes = J.shape[0]
            rows, cols = np.nonzero(J)
            weights = J[rows, cols]
            if "h" in keys:
                h = np.asarray(data["h"]).ravel()

    if is_sparse:
        J = sp.load_npz(npz_path).tocoo()
        n_nodes = J.shape[0]
        rows, cols, weights = J.row, J.col, J.data

    edges = {}
    for u, v, w in zip(rows, cols, weights):
        u, v, w = int(u), int(v), float(w)
        if w == 0.0:
            continue
        if u == v:
            edges[(u, u)] = edges.get((u, u), 0.0) + w
        else:
            key = (min(u, v), max(u, v))
            if key in edges and not np.isclose(edges[key], w):
                raise ValueError(
                    f"Asymmetric coupling for edge {key}: {edges[key]} vs {w}"
                )
            edges[key] = w

    if h is not None:
        for i, val in enumerate(h):
            val = float(val)
            if val != 0.0:
                edges[(i, i)] = edges.get((i, i), 0.0) + val

    sorted_edges = sorted(edges.items())

    with open(out_path, "w") as f:
        f.write(f"{n_nodes} {len(sorted_edges)}\n")
        for (u, v), w in sorted_edges:
            w_str = str(int(w)) if w.is_integer() else str(w)
            f.write(f"{u + index_base} {v + index_base} {w_str}\n")

    print(
        f"Converted {npz_path} -> {out_path} ({n_nodes} nodes, {len(sorted_edges)} edges)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Input .npz file or directory")
    parser.add_argument("output", help="Output .txt file or directory")
    parser.add_argument(
        "-d",
        "--dir",
        action="store_true",
        help="Convert all .npz files in the input directory",
    )
    parser.add_argument(
        "--base", type=int, default=1, help="Node index base (default: 1)"
    )
    args = parser.parse_args()

    if args.dir:
        for root, _, files in os.walk(args.input):
            npz_files = [f for f in sorted(files) if f.endswith(".npz")]
            if not npz_files:
                continue
            rel = os.path.relpath(root, args.input)
            out_dir = args.output if rel == "." else os.path.join(args.output, rel)
            os.makedirs(out_dir, exist_ok=True)
            for fname in npz_files:
                in_file = os.path.join(root, fname)
                out_file = os.path.join(out_dir, os.path.splitext(fname)[0] + ".txt")
                convert_npz(in_file, out_file, args.base)
    else:
        convert_npz(args.input, args.output, args.base)
