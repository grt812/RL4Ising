import sys

"""
Verify Ising Model file in the standard spin glass format.

N = nodes 
M = edges 
u,v = node indecies
J_uv = coupling weight

N M
u v J_uv

"""


def verify_ising_file(filepath):
    with open(filepath, "r") as f:
        lines = [
            line.strip()
            for line in f
            if line.strip() and not line.strip().startswith(("c", "#"))
        ]

    if not lines:
        print("File is empty.")
        return False

    header = lines[0].split()
    if len(header) != 2:
        print(f"Invalid header format: '{lines[0]}'")
        return False

    try:
        n_nodes, n_edges = int(header[0]), int(header[1])
    except ValueError:
        print(f"Header values must be integers: '{lines[0]}'")
        return False

    if n_nodes <= 0 or n_edges < 0:
        print("Node count must be positive and edge count non-negative.")
        return False

    edge_lines = lines[1:]
    if len(edge_lines) != n_edges:
        print(f"Expected {n_edges} edges, found {len(edge_lines)}.")
        return False

    seen_edges = set()
    uses_zero = False
    uses_n = False

    for idx, line in enumerate(edge_lines, start=2):
        parts = line.split()
        if len(parts) != 3:
            print(f"Line {idx}: Expected 3 values, got {len(parts)}.")
            return False

        try:
            u, v = int(parts[0]), int(parts[1])
            w = float(parts[2])
        except ValueError:
            print(f"Line {idx}: Invalid types in '{line}'.")
            return False

        if u < 0 or v < 0 or u > n_nodes or v > n_nodes:
            print(f"Line {idx}: Node index out of bounds [0, {n_nodes}].")
            return False

        if u == 0 or v == 0:
            uses_zero = True
        if u == n_nodes or v == n_nodes:
            uses_n = True

        edge = (min(u, v), max(u, v))
        if edge in seen_edges:
            print(f"Line {idx}: Duplicate edge ({u}, {v}).")
            return False
        seen_edges.add(edge)

    if uses_zero and uses_n:
        print(f"Inconsistent indexing: file uses both 0 and {n_nodes}.")
        return False

    base = 0 if uses_zero else 1
    print(f"Valid ({n_nodes} nodes, {n_edges} edges, {base}-based indexing).")
    return True


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python verify_ising.py <filepath>")
    else:
        verify_ising_file(sys.argv[1])
