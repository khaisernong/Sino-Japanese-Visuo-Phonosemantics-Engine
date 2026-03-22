"""Build directed stroke graphs from SVG path data.

A stroke graph has nodes ``(stroke_id, point_id)`` with ``(x, y)``
attributes.  Edges encode sequential order within a stroke plus
inter-stroke order edges.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import networkx as nx
import numpy as np

logger = logging.getLogger(__name__)

# ── SVG path helpers ─────────────────────────────────────────────────
_CMD_RE = re.compile(r"([MmLlCcSsQqTtAaZz])")
_NUM_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


def _tokenise_svg_path(d: str) -> list[tuple[str, list[float]]]:
    """Split an SVG ``d`` string into ``(command, [args])`` pairs."""
    parts = _CMD_RE.split(d)
    tokens: list[tuple[str, list[float]]] = []
    cmd = "M"
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if _CMD_RE.fullmatch(part):
            cmd = part
        else:
            nums = [float(n) for n in _NUM_RE.findall(part)]
            tokens.append((cmd, nums))
    return tokens


def _sample_line(x0: float, y0: float, x1: float, y1: float, n: int) -> np.ndarray:
    """Return *n* evenly-spaced points along a line segment."""
    ts = np.linspace(0, 1, n)
    return np.column_stack([x0 + ts * (x1 - x0), y0 + ts * (y1 - y0)])


def _sample_cubic_bezier(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, n: int
) -> np.ndarray:
    ts = np.linspace(0, 1, n).reshape(-1, 1)
    return (
        (1 - ts) ** 3 * p0
        + 3 * (1 - ts) ** 2 * ts * p1
        + 3 * (1 - ts) * ts**2 * p2
        + ts**3 * p3
    )


def _trace_svg_path(d: str, n_points: int) -> np.ndarray:
    """Trace an SVG path string and return *n_points* sampled (x, y) coordinates."""
    tokens = _tokenise_svg_path(d)
    raw_pts: list[np.ndarray] = []
    cx, cy = 0.0, 0.0

    for cmd, args in tokens:
        if cmd in ("M", "m"):
            # Move-to
            pairs = list(zip(args[0::2], args[1::2]))
            for dx, dy in pairs:
                if cmd == "m":
                    cx, cy = cx + dx, cy + dy
                else:
                    cx, cy = dx, dy
                raw_pts.append(np.array([[cx, cy]]))
        elif cmd in ("L", "l"):
            pairs = list(zip(args[0::2], args[1::2]))
            for dx, dy in pairs:
                x0, y0 = cx, cy
                if cmd == "l":
                    cx, cy = cx + dx, cy + dy
                else:
                    cx, cy = dx, dy
                raw_pts.append(_sample_line(x0, y0, cx, cy, max(2, n_points // 4)))
        elif cmd in ("C", "c"):
            # Cubic Bézier
            for i in range(0, len(args), 6):
                if i + 5 >= len(args):
                    break
                p0 = np.array([cx, cy])
                if cmd == "c":
                    p1 = p0 + np.array([args[i], args[i + 1]])
                    p2 = p0 + np.array([args[i + 2], args[i + 3]])
                    p3 = p0 + np.array([args[i + 4], args[i + 5]])
                else:
                    p1 = np.array([args[i], args[i + 1]])
                    p2 = np.array([args[i + 2], args[i + 3]])
                    p3 = np.array([args[i + 4], args[i + 5]])
                raw_pts.append(_sample_cubic_bezier(p0, p1, p2, p3, max(2, n_points // 2)))
                cx, cy = float(p3[0]), float(p3[1])
        elif cmd in ("Q", "q"):
            # Quadratic Bézier → approximate via cubic
            for i in range(0, len(args), 4):
                if i + 3 >= len(args):
                    break
                p0 = np.array([cx, cy])
                if cmd == "q":
                    p1 = p0 + np.array([args[i], args[i + 1]])
                    p3 = p0 + np.array([args[i + 2], args[i + 3]])
                else:
                    p1 = np.array([args[i], args[i + 1]])
                    p3 = np.array([args[i + 2], args[i + 3]])
                p1c = p0 + 2 / 3 * (p1 - p0)
                p2c = p3 + 2 / 3 * (p1 - p3)
                raw_pts.append(_sample_cubic_bezier(p0, p1c, p2c, p3, max(2, n_points // 2)))
                cx, cy = float(p3[0]), float(p3[1])
        elif cmd in ("Z", "z"):
            pass  # close path — no new points

    if not raw_pts:
        return np.zeros((n_points, 2))

    all_pts = np.vstack(raw_pts)
    # Re-sample to exactly n_points via linear interpolation along arc length
    if len(all_pts) < 2:
        return np.tile(all_pts[0], (n_points, 1))

    diffs = np.diff(all_pts, axis=0)
    seg_lens = np.sqrt((diffs**2).sum(axis=1))
    cum_len = np.concatenate([[0], np.cumsum(seg_lens)])
    total = cum_len[-1]
    if total < 1e-12:
        return np.tile(all_pts[0], (n_points, 1))

    targets = np.linspace(0, total, n_points)
    xs = np.interp(targets, cum_len, all_pts[:, 0])
    ys = np.interp(targets, cum_len, all_pts[:, 1])
    return np.column_stack([xs, ys])


# ── Public API ────────────────────────────────────────────────────
def build_stroke_graph(
    stroke_paths: list[str],
    *,
    points_per_stroke: int = 32,
    inter_stroke_edges: bool = True,
) -> nx.DiGraph:
    """Build a directed stroke graph from a list of SVG path ``d`` strings.

    Nodes are ``(stroke_id, point_id)`` with attributes ``x``, ``y``.
    Edges: sequential within stroke.  Optionally, an edge from the
    last point of stroke *k* to the first point of stroke *k+1*.
    """
    G = nx.DiGraph()

    for sid, d_str in enumerate(stroke_paths):
        pts = _trace_svg_path(d_str, points_per_stroke)
        for pid in range(len(pts)):
            G.add_node((sid, pid), x=float(pts[pid, 0]), y=float(pts[pid, 1]), stroke=sid)
            if pid > 0:
                G.add_edge((sid, pid - 1), (sid, pid), kind="intra")

    if inter_stroke_edges:
        for sid in range(1, len(stroke_paths)):
            G.add_edge(
                (sid - 1, points_per_stroke - 1),
                (sid, 0),
                kind="inter",
            )

    return G


def build_stroke_graph_from_svg(svg_path: str | Path, *, points_per_stroke: int = 32) -> nx.DiGraph:
    """Parse an SVG file (KanjiVG / MakeMeAHanzi) and build a directed stroke graph."""
    import xml.etree.ElementTree as ET

    tree = ET.parse(str(svg_path))  # noqa: S314 — trusted local files
    root = tree.getroot()
    paths: list[str] = []
    for el in root.iter("{http://www.w3.org/2000/svg}path"):
        d = el.get("d", "")
        if d:
            paths.append(d)

    if not paths:
        raise ValueError(f"No <path> elements found in {svg_path}")
    return build_stroke_graph(paths, points_per_stroke=points_per_stroke)


def stroke_graph_features(G: nx.DiGraph) -> dict[str, float]:
    """Compute summary statistics of a stroke graph."""
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    strokes = {d.get("stroke", 0) for _, d in G.nodes(data=True)}
    return {
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "n_strokes": len(strokes),
        "density": nx.density(G) if n_nodes > 1 else 0.0,
    }
