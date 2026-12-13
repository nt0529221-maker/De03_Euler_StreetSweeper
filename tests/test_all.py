from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from typing import Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

try:
    import networkx as nx
except ImportError:
    nx = None

from src.benchmark import (
    build_synthetic_cpp_grid,
    build_synthetic_euler_grid,
    compare_naive_walk_vs_hierholzer,
)
from src.chinese_postman import (
    compute_odd_pairs_shortest_paths,
    count_perfect_matchings,
    dijkstra_shortest_path,
    floyd_warshall_all_pairs,
    generate_perfect_matchings,
    solve_chinese_postman,
    solve_mwpm_bitmask_dp,
    solve_mwpm_blossom,
)
from src.datasets import (
    DATASET_BUILDERS,
    build_excerpt_example_graph,
    build_infographic_example_graph,
    build_scenario1_euler_graph,
    build_scenario2_cpp_graph,
    export_dataset_files,
)
from src.euler import (
    EULER_CIRCUIT,
    EULER_DISCONNECTED,
    EULER_EMPTY,
    EULER_NONE,
    EULER_PATH,
    check_euler_condition,
    hierholzer,
    naive_greedy_walk,
    replay_trace_states,
)
from src.models import MultiGraph, Node, RoadEdge


def _assert_valid_euler_walk(
    tc: unittest.TestCase,
    graph: MultiGraph,
    node_path: Sequence[str],
    edge_path: Sequence[RoadEdge],
    closed: bool,
) -> None:
    tc.assertEqual(len(edge_path), graph.num_edges)
    tc.assertEqual(len(node_path), graph.num_edges + 1)

    traversed_ids = [edge.edge_id for edge in edge_path]
    expected_ids = [edge.edge_id for edge in graph.edges]
    tc.assertEqual(len(set(traversed_ids)), len(expected_ids))
    tc.assertEqual(set(traversed_ids), set(expected_ids))

    for i, edge in enumerate(edge_path):
        u, v = node_path[i], node_path[i + 1]
        tc.assertIn(u, (edge.u, edge.v))
        tc.assertEqual(edge.other(u), v)

    if closed:
        tc.assertEqual(node_path[0], node_path[-1])


class TestDe03EulerStreetSweeper(unittest.TestCase):
    def test_01_excerpt_example_euler_path(self) -> None:
        graph = build_excerpt_example_graph()
        check = check_euler_condition(graph)
        self.assertEqual(check.status, EULER_PATH)
        self.assertEqual(check.degrees, {"A": 2, "B": 3, "C": 2, "D": 1})
        self.assertEqual(set(check.odd_vertices), {"B", "D"})

        res = solve_chinese_postman(graph, start_node="B")
        self.assertFalse(res.needed_cpp)
        self.assertEqual(res.euler_route.start_node, "B")
        self.assertEqual(res.euler_route.end_node, "D")
        self.assertAlmostEqual(res.repeat_percentage, 0.0, places=6)
        _assert_valid_euler_walk(self, graph, res.euler_route.node_path, res.euler_route.edge_path, closed=False)

        with self.assertRaises(ValueError):
            hierholzer(graph, start_node="A")

    def test_02_infographic_example_four_odd_cpp(self) -> None:
        graph = build_infographic_example_graph()
        check = check_euler_condition(graph)
        self.assertEqual(check.status, EULER_NONE)
        self.assertEqual(check.degrees, {"A": 3, "B": 3, "C": 3, "D": 2, "E": 5, "F": 2})
        self.assertEqual(set(check.odd_vertices), {"A", "B", "C", "E"})

        res = solve_chinese_postman(graph, start_node="A")
        self.assertTrue(res.needed_cpp)
        self.assertEqual(len(res.all_matchings), 3)
        self.assertAlmostEqual(res.ideal_length, 9.0, places=6)
        self.assertAlmostEqual(res.extra_length, 2.0, places=6)
        self.assertAlmostEqual(res.actual_length, 11.0, places=6)
        self.assertAlmostEqual(res.repeat_percentage, (2.0 / 9.0) * 100.0, places=6)
        _assert_valid_euler_walk(
            self, res.augmented_graph, res.euler_route.node_path, res.euler_route.edge_path, closed=True
        )

    def test_03_scenario1_euler_circuit_constraints(self) -> None:
        graph = build_scenario1_euler_graph()
        self.assertGreaterEqual(graph.num_nodes, 20)
        self.assertGreaterEqual(graph.num_edges, 26)
        self.assertTrue(graph.is_connected(ignore_isolated=False))

        check = check_euler_condition(graph)
        self.assertEqual(check.status, EULER_CIRCUIT)
        self.assertEqual(len(check.odd_vertices), 0)

        res = solve_chinese_postman(graph, start_node="N01")
        self.assertFalse(res.needed_cpp)
        self.assertEqual(res.extra_length, 0.0)
        self.assertEqual(res.repeat_percentage, 0.0)
        self.assertEqual(res.actual_length, res.ideal_length)
        self.assertGreaterEqual(res.euler_route.num_splices, 1)
        _assert_valid_euler_walk(self, graph, res.euler_route.node_path, res.euler_route.edge_path, closed=True)

    def test_04_scenario2_cpp_six_odd_fifteen_matchings_and_greedy_trap(self) -> None:
        graph = build_scenario2_cpp_graph()
        self.assertGreaterEqual(graph.num_nodes, 20)
        self.assertGreaterEqual(graph.num_edges, 26)
        self.assertTrue(graph.is_connected(ignore_isolated=False))

        check = check_euler_condition(graph)
        self.assertEqual(check.status, EULER_NONE)
        self.assertEqual(len(check.odd_vertices), 6)

        res = solve_chinese_postman(graph, start_node="N01", shortest_path_algo="dijkstra")
        self.assertTrue(res.needed_cpp)
        self.assertEqual(len(res.all_matchings), 15)
        self.assertIsNotNone(res.optimal_matching)
        self.assertIsNotNone(res.greedy_matching)
        self.assertIsNotNone(res.worst_matching)

        self.assertAlmostEqual(res.ideal_length, 12040.0, places=6)
        self.assertAlmostEqual(res.extra_length, 1320.0, places=6)
        self.assertAlmostEqual(res.actual_length, 13360.0, places=6)
        self.assertEqual(len(res.duplicated_edges), 4)

        assert res.greedy_matching is not None and res.optimal_matching is not None and res.worst_matching is not None
        self.assertFalse(res.greedy_matching.is_optimal)
        self.assertAlmostEqual(res.greedy_matching.total_extra_length, 1580.0, places=6)
        self.assertLess(res.optimal_matching.total_extra_length, res.greedy_matching.total_extra_length)
        self.assertLess(res.greedy_matching.total_extra_length, res.worst_matching.total_extra_length)

        _assert_valid_euler_walk(
            self, res.augmented_graph, res.euler_route.node_path, res.euler_route.edge_path, closed=True
        )

    def test_05_dijkstra_vs_floyd_warshall_and_networkx_reference(self) -> None:
        graph = build_scenario2_cpp_graph()
        odds = graph.odd_vertices()

        dijk_mat, _ = compute_odd_pairs_shortest_paths(graph, odds, algo="dijkstra")
        fw_mat, _ = compute_odd_pairs_shortest_paths(graph, odds, algo="floyd_warshall")
        full_fw_dist, _ = floyd_warshall_all_pairs(graph)

        nx_graph = None
        if nx is not None:
            nx_graph = nx.Graph()
            for edge in graph.edges:
                nx_graph.add_edge(edge.u, edge.v, weight=edge.length_m)

        for u in odds:
            for v in odds:
                self.assertAlmostEqual(dijk_mat[u][v], fw_mat[u][v], places=6)
                self.assertAlmostEqual(dijk_mat[u][v], full_fw_dist[u][v], places=6)
                if u != v:
                    sp = dijkstra_shortest_path(graph, u, v)
                    self.assertAlmostEqual(sp.distance, dijk_mat[u][v], places=6)
                if nx_graph is not None:
                    nx_dist = nx.shortest_path_length(nx_graph, u, v, weight="weight")
                    self.assertAlmostEqual(dijk_mat[u][v], nx_dist, places=6)

        res_dijk = solve_chinese_postman(graph, shortest_path_algo="dijkstra")
        res_fw = solve_chinese_postman(graph, shortest_path_algo="floyd_warshall")
        self.assertAlmostEqual(res_dijk.actual_length, res_fw.actual_length, places=6)

    def test_06_hierholzer_subcycle_splicing_on_bowtie_and_multigraph(self) -> None:
        graph = MultiGraph("Bowtie + Parallel")
        graph.add_nodes(Node(nid, f"Đỉnh {nid}", "Test", "Mẫu", 0, 0) for nid in ("A", "B", "C", "D", "E"))
        graph.add_edges([
            RoadEdge("E1", "A", "B", "AB-1", "Mẫu", 10.0),
            RoadEdge("E2", "B", "C", "BC", "Mẫu", 10.0),
            RoadEdge("E3", "C", "A", "CA", "Mẫu", 10.0),
            RoadEdge("E4", "C", "D", "CD", "Mẫu", 10.0),
            RoadEdge("E5", "D", "E", "DE", "Mẫu", 10.0),
            RoadEdge("E6", "E", "C", "EC", "Mẫu", 10.0),
            RoadEdge("E7", "A", "B", "AB-2", "Mẫu", 12.0, is_duplicated=True, source_edge_id="E1"),
            RoadEdge("E8", "A", "B", "AB-3", "Mẫu", 15.0, is_duplicated=True, source_edge_id="E1"),
        ])

        route = hierholzer(graph, start_node="A")
        _assert_valid_euler_walk(self, graph, route.node_path, route.edge_path, closed=True)
        self.assertGreaterEqual(route.num_splices, 1)
        self.assertAlmostEqual(route.total_length, 87.0, places=6)

    def test_07_matching_combinatorial_counts(self) -> None:
        self.assertEqual(len(generate_perfect_matchings(["A", "B"])), 1)
        self.assertEqual(len(generate_perfect_matchings(["A", "B", "C", "D"])), 3)
        self.assertEqual(len(generate_perfect_matchings(["1", "2", "3", "4", "5", "6"])), 15)
        self.assertEqual(len(generate_perfect_matchings(["1", "2", "3", "4", "5", "6", "7", "8"])), 105)
        with self.assertRaises(ValueError):
            generate_perfect_matchings(["A", "B", "C"])

    def test_08_disconnected_graph_and_isolated_vertex_handling(self) -> None:
        disconnected = MultiGraph("Disconnected")
        disconnected.add_nodes(Node(nid, nid, "Test", "Mẫu", 0, 0) for nid in ("A", "B", "C", "X", "Y", "Z"))
        disconnected.add_edges([
            RoadEdge("E1", "A", "B", "AB", "Mẫu", 1.0),
            RoadEdge("E2", "B", "C", "BC", "Mẫu", 1.0),
            RoadEdge("E3", "C", "A", "CA", "Mẫu", 1.0),
            RoadEdge("E4", "X", "Y", "XY", "Mẫu", 1.0),
            RoadEdge("E5", "Y", "Z", "YZ", "Mẫu", 1.0),
            RoadEdge("E6", "Z", "X", "ZX", "Mẫu", 1.0),
        ])

        check = check_euler_condition(disconnected)
        self.assertEqual(check.status, EULER_DISCONNECTED)
        self.assertFalse(check.is_connected)
        with self.assertRaises(ValueError):
            solve_chinese_postman(disconnected)

        with_isolated = MultiGraph("With Isolated")
        with_isolated.add_nodes(Node(nid, nid, "Test", "Mẫu", 0, 0) for nid in ("A", "B", "C", "ISO"))
        with_isolated.add_edges([
            RoadEdge("E1", "A", "B", "AB", "Mẫu", 5.0),
            RoadEdge("E2", "B", "C", "BC", "Mẫu", 5.0),
            RoadEdge("E3", "C", "A", "CA", "Mẫu", 5.0),
        ])

        iso_check = check_euler_condition(with_isolated)
        self.assertEqual(iso_check.status, EULER_CIRCUIT)
        self.assertEqual(iso_check.isolated_nodes, ["ISO"])
        route = hierholzer(with_isolated, start_node="A")
        _assert_valid_euler_walk(self, with_isolated, route.node_path, route.edge_path, closed=True)
        with self.assertRaises(ValueError):
            hierholzer(with_isolated, start_node="ISO")

        empty_graph = MultiGraph("Empty")
        empty_graph.add_nodes([Node("A", "A", "T", "M", 0, 0), Node("B", "B", "T", "M", 1, 1)])
        self.assertEqual(check_euler_condition(empty_graph).status, EULER_EMPTY)
        with self.assertRaises(ValueError):
            solve_chinese_postman(empty_graph)

    def test_09_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RoadEdge("E1", "A", "B", "Âm", "Mẫu", -100.0)
        with self.assertRaises(ValueError):
            RoadEdge("E1", "A", "B", "Không", "Mẫu", 0.0)
        with self.assertRaises(ValueError):
            RoadEdge("E1", "A", "B", "NaN", "Mẫu", float("nan"))
        with self.assertRaises(ValueError):
            RoadEdge("E1", "A", "B", "Vô cực", "Mẫu", float("inf"))
        with self.assertRaises(ValueError):
            RoadEdge("E1", "A", "A", "Khuyên", "Mẫu", 50.0)
        with self.assertRaises(ValueError):
            Node("N1", "N1", "T", "M", float("nan"), 0.0)

        graph = MultiGraph("DupID")
        graph.add_nodes([Node("A", "A", "T", "M", 0, 0), Node("B", "B", "T", "M", 1, 1)])
        graph.add_edge(RoadEdge("E1", "A", "B", "AB", "M", 10.0))
        with self.assertRaises(ValueError):
            graph.add_edge(RoadEdge("E1", "A", "B", "AB-trung", "M", 10.0))

    def test_10_export_csv_json_consistency(self) -> None:
        graph = build_scenario2_cpp_graph()
        with tempfile.TemporaryDirectory() as tmp_dir:
            exported = export_dataset_files(graph, "scenario2", Path(tmp_dir))
            self.assertTrue(exported["nodes_csv"].exists())
            self.assertTrue(exported["edges_csv"].exists())
            self.assertTrue(exported["json"].exists())
            lines_nodes = exported["nodes_csv"].read_text(encoding="utf-8-sig").strip().splitlines()
            lines_edges = exported["edges_csv"].read_text(encoding="utf-8-sig").strip().splitlines()
            self.assertEqual(len(lines_nodes), graph.num_nodes + 1)
            self.assertEqual(len(lines_edges), graph.num_edges + 1)

    def test_11_force_closed_circuit_on_euler_path(self) -> None:
        graph = build_excerpt_example_graph()
        res = solve_chinese_postman(graph, start_node="A", force_closed_circuit=True)
        self.assertTrue(res.needed_cpp)
        self.assertEqual(len(res.all_matchings), 1)
        self.assertEqual(res.total_possible_matchings, 1)
        self.assertEqual(res.euler_route.start_node, "A")
        self.assertEqual(res.euler_route.end_node, "A")
        self.assertAlmostEqual(res.ideal_length, 4.0, places=6)
        self.assertAlmostEqual(res.extra_length, 1.0, places=6)
        self.assertAlmostEqual(res.actual_length, 5.0, places=6)
        self.assertAlmostEqual(res.repeat_percentage, 25.0, places=6)
        _assert_valid_euler_walk(
            self, res.augmented_graph, res.euler_route.node_path, res.euler_route.edge_path, closed=True
        )

    def test_12_bitmask_dp_matches_exhaustive_and_handles_ten_odd(self) -> None:
        for graph in (
            build_infographic_example_graph(),
            build_scenario2_cpp_graph(),
            build_synthetic_cpp_grid(5, 5, num_odd=8, seed=101),
        ):
            odds = graph.odd_vertices()
            _, pair_sp = compute_odd_pairs_shortest_paths(graph, odds, algo="dijkstra")
            dp_pairs = solve_mwpm_bitmask_dp(odds, pair_sp)
            dp_cost = sum(pair_sp[(u, v)].distance for u, v in dp_pairs)
            enum_best = min(
                sum(pair_sp[(u, v)].distance for u, v in pairs)
                for pairs in generate_perfect_matchings(odds)
            )
            self.assertAlmostEqual(dp_cost, enum_best, places=6)

        ten_odd_graph = build_synthetic_cpp_grid(6, 6, num_odd=10, seed=202)
        res = solve_chinese_postman(ten_odd_graph, start_node="G0_0", record_trace=False)
        self.assertTrue(res.needed_cpp)
        self.assertEqual(res.matching_method, "bitmask_dp")
        self.assertEqual(res.total_possible_matchings, count_perfect_matchings(10))
        self.assertEqual(res.total_possible_matchings, 945)
        self.assertIsNone(res.worst_matching)
        self.assertTrue(all(not m.is_worst for m in res.all_matchings))
        _assert_valid_euler_walk(
            self, res.augmented_graph, res.euler_route.node_path, res.euler_route.edge_path, closed=True
        )

        odds10 = ten_odd_graph.odd_vertices()
        _, sp10 = compute_odd_pairs_shortest_paths(ten_odd_graph, odds10, algo="dijkstra")
        best_945 = min(
            sum(sp10[(u, v)].distance for u, v in pairs)
            for pairs in generate_perfect_matchings(odds10)
        )
        self.assertAlmostEqual(res.extra_length, best_945, places=6)

    def test_13_naive_greedy_walk_misses_edges_vs_hierholzer(self) -> None:
        graph = build_scenario1_euler_graph()
        naive = naive_greedy_walk(graph, start_node="N01")
        hier = hierholzer(graph, start_node="N01", record_trace=False)

        self.assertFalse(naive.covered_all_edges)
        self.assertEqual(len(naive.edge_path), 4)
        self.assertEqual(len(naive.missed_edges), 26)
        self.assertEqual(hier.num_edges_traversed, 30)
        self.assertGreaterEqual(hier.num_splices, 1)

    def test_14_floyd_warshall_subset_and_connected_components_order(self) -> None:
        graph = build_scenario2_cpp_graph()
        odds = graph.odd_vertices()
        full_dist, full_sp = floyd_warshall_all_pairs(graph)
        sub_dist, sub_sp = floyd_warshall_all_pairs(graph, subset=odds)

        self.assertEqual(len(sub_sp), len(odds) * (len(odds) - 1))
        for u in odds:
            for v in odds:
                self.assertAlmostEqual(full_dist[u][v], sub_dist[u][v], places=6)
                if u != v:
                    self.assertAlmostEqual(full_sp[(u, v)].distance, sub_sp[(u, v)].distance, places=6)

        multi = MultiGraph("OrderCheck")
        multi.add_nodes(Node(nid, nid, "T", "M", 0, 0) for nid in ("N1", "N2", "ISO", "N3", "N4"))
        multi.add_edges([
            RoadEdge("E1", "N1", "N2", "1-2", "M", 1.0),
            RoadEdge("E2", "N3", "N4", "3-4", "M", 1.0),
        ])
        self.assertEqual(multi.connected_components(ignore_isolated=True), [["N1", "N2"], ["N3", "N4"]])
        self.assertEqual(multi.connected_components(ignore_isolated=False), [["N1", "N2"], ["ISO"], ["N3", "N4"]])

    def test_15_benchmark_helpers_sanity(self) -> None:
        euler_grid = build_synthetic_euler_grid(5, 4, seed=42)
        self.assertEqual(check_euler_condition(euler_grid).status, EULER_CIRCUIT)
        cpp_grid = build_synthetic_cpp_grid(5, 4, num_odd=6, seed=42)
        self.assertEqual(len(cpp_grid.odd_vertices()), 6)
        comp = compare_naive_walk_vs_hierholzer()
        self.assertEqual(len(comp), 3)
        self.assertTrue(any(row["naive_missed"] > 0 for row in comp))

    def test_16_hierholzer_delta_trace_replay_matches_full_snapshots(self) -> None:
        for graph in (build_excerpt_example_graph(), build_scenario1_euler_graph()):
            default_route = hierholzer(graph, start_node=graph.default_start)
            self.assertEqual(default_route.traces, [])

            delta_route = hierholzer(graph, start_node=graph.default_start, record_trace=True, include_snapshots=False)
            snap_route = hierholzer(graph, start_node=graph.default_start, record_trace=True, include_snapshots=True)
            self.assertEqual(len(delta_route.traces), len(snap_route.traces))
            self.assertTrue(all(not s.stack_snapshot and not s.circuit_rev_snapshot for s in delta_route.traces))

            replayed = [
                (step.step, list(stack_view), list(circuit_view))
                for step, stack_view, circuit_view in replay_trace_states(delta_route.traces)
            ]
            expected = [
                (step.step, list(step.stack_snapshot), list(step.circuit_rev_snapshot))
                for step in snap_route.traces
            ]
            self.assertEqual(replayed, expected)

    def test_17_edmonds_blossom_matches_dp_and_scales_past_twenty_odd(self) -> None:
        if nx is None:
            self.skipTest("Thư viện tùy chọn networkx chưa được cài.")

        ten_odd = build_synthetic_cpp_grid(6, 6, num_odd=10, seed=303)
        odds10 = ten_odd.odd_vertices()
        _, sp10 = compute_odd_pairs_shortest_paths(ten_odd, odds10, algo="dijkstra")
        dp_cost = sum(sp10[p].distance for p in solve_mwpm_bitmask_dp(odds10, sp10))
        blossom_cost = sum(sp10[p].distance for p in solve_mwpm_blossom(odds10, sp10))
        self.assertAlmostEqual(blossom_cost, dp_cost, places=6)

        large_odd_graph = build_synthetic_cpp_grid(8, 8, num_odd=22, seed=404)
        res = solve_chinese_postman(large_odd_graph, start_node="G0_0")
        self.assertTrue(res.needed_cpp)
        self.assertEqual(res.matching_method, "blossom")
        self.assertEqual(len(res.odd_vertices), 22)
        self.assertIsNone(res.worst_matching)
        _assert_valid_euler_walk(
            self, res.augmented_graph, res.euler_route.node_path, res.euler_route.edge_path, closed=True
        )

    def test_18_float_tie_breaking_consistency(self) -> None:
        g = MultiGraph("FloatTie", unit="km", default_start="A")
        g.add_nodes(Node(nid, nid, "T", "M", float(i), 0.0) for i, nid in enumerate(("A", "B", "C", "D", "M")))
        g.add_edges([
            RoadEdge("E1", "A", "B", "AB", "M", 0.1),
            RoadEdge("E2", "C", "D", "CD", "M", 0.2),
            RoadEdge("E3", "A", "M", "AM", "M", 0.125),
            RoadEdge("E4", "M", "C", "MC", "M", 0.125),
            RoadEdge("E5", "B", "D", "BD", "M", 0.05),
            RoadEdge("E6", "A", "D", "AD_long", "M", 10.0),
            RoadEdge("E7", "B", "C", "BC_long", "M", 10.0),
        ])
        res = solve_chinese_postman(g, start_node="A")
        self.assertTrue(res.needed_cpp)
        self.assertIsNotNone(res.optimal_matching)
        assert res.optimal_matching is not None
        self.assertEqual(res.optimal_matching.total_duplicated_edges, 2)
        odds = g.odd_vertices()
        _, sp = compute_odd_pairs_shortest_paths(g, odds, algo="dijkstra")
        dp_pairs = solve_mwpm_bitmask_dp(odds, sp)
        dp_hops = sum(sp[p].hop_count for p in dp_pairs)
        self.assertEqual(dp_hops, 2)

    def test_19_web_demo_datasets_in_sync(self) -> None:
        from main import WEB_DEMO_PATH, extract_web_demo_datasets, sync_web_demo_datasets

        html = WEB_DEMO_PATH.read_text(encoding="utf-8")
        embedded, _, _ = extract_web_demo_datasets(html)
        expected = {slug: builder().to_dict() for slug, builder in DATASET_BUILDERS.items()}
        self.assertEqual(embedded, expected)
        self.assertFalse(sync_web_demo_datasets(WEB_DEMO_PATH))


if __name__ == "__main__":
    unittest.main(verbosity=2)
