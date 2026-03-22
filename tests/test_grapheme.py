"""Tests for grapheme modules — stroke graph + component tree."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest


class TestStrokeGraph:
    def test_build_stroke_graph_basic(self):
        from cjksem.grapheme.stroke_graph import build_stroke_graph

        paths = ["M 0 0 L 100 0", "M 0 50 L 100 50"]
        G = build_stroke_graph(paths, points_per_stroke=8)
        assert isinstance(G, nx.DiGraph)
        # 2 strokes × 8 points = 16 nodes
        assert G.number_of_nodes() == 16
        # 7 intra edges per stroke (8-1) = 14, plus 1 inter edge = 15
        assert G.number_of_edges() == 15

    def test_stroke_graph_features(self):
        from cjksem.grapheme.stroke_graph import build_stroke_graph, stroke_graph_features

        paths = ["M 0 0 L 100 0"]
        G = build_stroke_graph(paths, points_per_stroke=4)
        feats = stroke_graph_features(G)
        assert feats["n_strokes"] == 1
        assert feats["n_nodes"] == 4

    def test_empty_stroke_path(self):
        from cjksem.grapheme.stroke_graph import build_stroke_graph

        G = build_stroke_graph(["M 50 50"], points_per_stroke=4)
        assert G.number_of_nodes() == 4


class TestComponents:
    def test_parse_ids_left_right(self):
        from cjksem.grapheme.components import parse_ids

        tree = parse_ids("⿰氵每")
        assert tree.operator == "⿰"
        assert len(tree.children) == 2
        assert tree.children[0].value == "氵"
        assert tree.children[0].position == "left"
        assert tree.children[1].value == "每"
        assert tree.children[1].position == "right"

    def test_parse_ids_top_bottom(self):
        from cjksem.grapheme.components import parse_ids

        tree = parse_ids("⿱雨田")
        assert tree.operator == "⿱"
        assert tree.children[0].position == "top"
        assert tree.children[1].position == "bottom"

    def test_component_tree_depth(self):
        from cjksem.grapheme.components import component_tree_depth, parse_ids

        # ⿰氵⿱日月 → depth 2
        tree = parse_ids("⿰氵⿱日月")
        assert component_tree_depth(tree) == 2

    def test_extract_radical_position(self):
        from cjksem.grapheme.components import extract_radical_position

        pos = extract_radical_position("⿰氵每", "氵")
        assert pos == "left"

    def test_leaves(self):
        from cjksem.grapheme.components import parse_ids

        tree = parse_ids("⿰氵⿱日月")
        leaves = tree.leaves()
        leaf_vals = [l.value for l in leaves]
        assert leaf_vals == ["氵", "日", "月"]
