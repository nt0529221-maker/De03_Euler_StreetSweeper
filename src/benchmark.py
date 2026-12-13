from __future__ import annotations

import random
import time
from typing import Dict, List, Sequence, Tuple

from .chinese_postman import (
    compute_odd_pairs_shortest_paths,
    count_perfect_matchings,
    generate_perfect_matchings,
    solve_mwpm_bitmask_dp,
)
from .datasets import build_excerpt_example_graph, build_scenario1_euler_graph
from .euler import EULER_CIRCUIT, check_euler_condition, hierholzer, naive_greedy_walk
from .models import MultiGraph, Node, RoadEdge


def _build_grid_base(rows: int, cols: int, seed: int) -> MultiGraph:
    """Sinh mạng lưới đường phố dạng lưới đô thị liên thông (rows x cols) có trọng số dương."""
    if rows < 2 or cols < 2:
        raise ValueError("Lưới mô phỏng cần kích thước tối thiểu 2x2.")

    rng = random.Random(seed)
    graph = MultiGraph(
        name=f"Lưới mô phỏng {rows}x{cols}",
        description="Mạng đường phố tổng hợp phục vụ đo hiệu năng thuật toán.",
        unit="m",
        default_start="G0_0",
    )

    for r in range(rows):
        for c in range(cols):
            graph.add_node(Node(f"G{r}_{c}", f"Nút ({r},{c})", "Mô phỏng", "Giao lộ", float(c * 10), float(r * 10)))

    eid = 0
    for r in range(rows):
        for c in range(cols):
            u = f"G{r}_{c}"
            if c + 1 < cols:
                eid += 1
                v = f"G{r}_{c + 1}"
                graph.add_edge(RoadEdge(f"E{eid:05d}", u, v, f"Đường ngang {u}-{v}", "Trục chính", float(rng.randint(150, 550))))
            if r + 1 < rows:
                eid += 1
                v = f"G{r + 1}_{c}"
                graph.add_edge(RoadEdge(f"E{eid:05d}", u, v, f"Đường dọc {u}-{v}", "Đường nội khu", float(rng.randint(150, 550))))

    return graph


def build_synthetic_euler_grid(rows: int, cols: int, seed: int = 42) -> MultiGraph:
    """Sinh đa đồ thị lưới liên thông có 0 đỉnh bậc lẻ (đảm bảo EULER_CIRCUIT) để đo Hierholzer."""
    graph = _build_grid_base(rows, cols, seed=seed)
    rng = random.Random(seed + 1000)

    perimeter: List[str] = []
    for c in range(cols):
        perimeter.append(f"G0_{c}")
    for r in range(1, rows):
        perimeter.append(f"G{r}_{cols - 1}")
    for c in range(cols - 2, -1, -1):
        perimeter.append(f"G{rows - 1}_{c}")
    for r in range(rows - 2, 0, -1):
        perimeter.append(f"G{r}_0")

    odd_set = set(graph.odd_vertices())
    odd_positions = [pos for pos, nid in enumerate(perimeter) if nid in odd_set]
    dup_idx = 0
    for idx in range(0, len(odd_positions), 2):
        pos_u = odd_positions[idx]
        pos_v = odd_positions[idx + 1]
        for step in range(pos_u, pos_v):
            a, b = perimeter[step], perimeter[step + 1]
            dup_idx += 1
            graph.add_edge(
                RoadEdge(
                    f"P{dup_idx:05d}",
                    a,
                    b,
                    f"Tuyến biên {a}-{b}",
                    "Đường kết nối",
                    float(rng.randint(180, 480)),
                )
            )

    if check_euler_condition(graph).status != EULER_CIRCUIT:
        raise RuntimeError("Lỗi sinh lưới Euler mẫu: đồ thị chưa đạt EULER_CIRCUIT.")
    return graph


def build_synthetic_cpp_grid(rows: int, cols: int, num_odd: int = 6, seed: int = 42) -> MultiGraph:
    """Sinh đồ thị lưới liên thông có đúng `num_odd` đỉnh bậc lẻ (chẵn >= 2) để benchmark CPP."""
    if num_odd < 2 or num_odd % 2 != 0:
        raise ValueError(f"Số đỉnh lẻ mục tiêu phải là số chẵn >= 2 (nhận {num_odd}).")

    graph = build_synthetic_euler_grid(rows, cols, seed=seed)
    node_ids = list(graph.nodes.keys())
    if num_odd > len(node_ids):
        raise ValueError(f"Số đỉnh lẻ ({num_odd}) vượt quá số đỉnh của lưới ({len(node_ids)}).")

    rng = random.Random(seed + 2000)
    chosen = rng.sample(node_ids, num_odd)
    for idx in range(0, num_odd, 2):
        u, v = chosen[idx], chosen[idx + 1]
        graph.add_edge(
            RoadEdge(
                f"ODD{idx // 2 + 1:03d}",
                u,
                v,
                f"Nhánh mở rộng {u}-{v}",
                "Đường kết nối",
                float(rng.randint(200, 600)),
            )
        )
    return graph


def compare_naive_walk_vs_hierholzer() -> List[Dict[str, object]]:
    """Đối chứng thuật toán duyệt đơn giản (bỏ sót cạnh) vs Hierholzer (100% cạnh)."""
    bowtie = MultiGraph("Đồ thị Bowtie (2 tam giác chung đỉnh C)", unit="đoạn", default_start="A")
    bowtie.add_nodes(Node(nid, f"Đỉnh {nid}", "Đối chứng", "Mẫu", 0.0, 0.0) for nid in ("A", "B", "C", "D", "E"))
    bowtie.add_edges([
        RoadEdge("E1", "A", "B", "A-B", "Mẫu", 1.0),
        RoadEdge("E2", "B", "C", "B-C", "Mẫu", 1.0),
        RoadEdge("E3", "C", "A", "C-A", "Mẫu", 1.0),
        RoadEdge("E4", "C", "D", "C-D", "Mẫu", 1.0),
        RoadEdge("E5", "D", "E", "D-E", "Mẫu", 1.0),
        RoadEdge("E6", "E", "C", "E-C", "Mẫu", 1.0),
    ])

    cases = [
        ("excerpt", build_excerpt_example_graph()),
        ("bowtie", bowtie),
        ("scenario1", build_scenario1_euler_graph()),
    ]
    rows: List[Dict[str, object]] = []
    for slug, graph in cases:
        naive = naive_greedy_walk(graph, start_node=graph.default_start)
        hier = hierholzer(graph, start_node=graph.default_start, record_trace=False)
        rows.append({
            "slug": slug,
            "graph_name": graph.name,
            "total_edges": graph.num_edges,
            "naive_covered": len(naive.edge_path),
            "naive_missed": len(naive.missed_edges),
            "naive_coverage_pct": round(naive.coverage_percentage, 2),
            "hierholzer_covered": hier.num_edges_traversed,
            "hierholzer_splices": hier.num_splices,
            "hierholzer_coverage_pct": 100.0,
        })
    return rows


def benchmark_hierholzer_scaling(
    grid_sizes: Sequence[Tuple[int, int]] = ((5, 4), (10, 10), (20, 20), (30, 30)),
    repeats: int = 5,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Đo thời gian thực thi Hierholzer (record_trace=False) để kiểm chứng độ phức tạp tuyến tính O(|V|+|E|)."""
    rows: List[Dict[str, object]] = []
    for idx, (r, c) in enumerate(grid_sizes):
        graph = build_synthetic_euler_grid(r, c, seed=seed + idx)
        route = hierholzer(graph, start_node=graph.default_start, record_trace=False)
        t0 = time.perf_counter()
        for _ in range(repeats):
            route = hierholzer(graph, start_node=graph.default_start, record_trace=False)
        elapsed_ms = ((time.perf_counter() - t0) / repeats) * 1000.0
        us_per_edge = (elapsed_ms * 1000.0) / max(graph.num_edges, 1)
        rows.append({
            "grid": f"{r}x{c}",
            "num_nodes": graph.num_nodes,
            "num_edges": graph.num_edges,
            "num_splices": route.num_splices,
            "avg_time_ms": round(elapsed_ms, 4),
            "us_per_edge": round(us_per_edge, 4),
        })
    return rows


def benchmark_dijkstra_vs_floyd_warshall(
    grid_sizes: Sequence[Tuple[int, int]] = ((5, 4), (8, 8), (12, 12), (15, 15)),
    num_odd: int = 6,
    repeats: int = 3,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """So sánh thời gian tính khoảng cách giữa k đỉnh lẻ: Dijkstra Min-Heap vs Floyd-Warshall."""
    rows: List[Dict[str, object]] = []
    for idx, (r, c) in enumerate(grid_sizes):
        graph = build_synthetic_cpp_grid(r, c, num_odd=num_odd, seed=seed + idx)
        odds = graph.odd_vertices()

        d_mat, _ = compute_odd_pairs_shortest_paths(graph, odds, algo="dijkstra")
        fw_mat, _ = compute_odd_pairs_shortest_paths(graph, odds, algo="floyd_warshall")
        if any(abs(d_mat[u][v] - fw_mat[u][v]) > 1e-9 for u in odds for v in odds):
            raise RuntimeError("Sai lệch khoảng cách giữa Dijkstra và Floyd-Warshall trong benchmark.")

        t0 = time.perf_counter()
        for _ in range(repeats):
            compute_odd_pairs_shortest_paths(graph, odds, algo="dijkstra")
        dijk_ms = ((time.perf_counter() - t0) / repeats) * 1000.0

        t1 = time.perf_counter()
        for _ in range(repeats):
            compute_odd_pairs_shortest_paths(graph, odds, algo="floyd_warshall")
        fw_ms = ((time.perf_counter() - t1) / repeats) * 1000.0

        rows.append({
            "grid": f"{r}x{c}",
            "num_nodes": graph.num_nodes,
            "num_edges": graph.num_edges,
            "num_odd": len(odds),
            "dijkstra_ms": round(dijk_ms, 4),
            "floyd_warshall_ms": round(fw_ms, 4),
            "speedup_ratio": round(fw_ms / dijk_ms, 2) if dijk_ms > 0 else 0.0,
        })
    return rows


def benchmark_matching_exhaustive_vs_dp(
    odd_counts: Sequence[int] = (4, 6, 8, 10, 12),
    repeats: int = 3,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """So sánh liệt kê vét cạn (k-1)!! với Quy hoạch động Bitmask DP O(k * 2^k)."""
    rows: List[Dict[str, object]] = []
    for k in odd_counts:
        graph = build_synthetic_cpp_grid(6, 6, num_odd=k, seed=seed + k)
        odds = graph.odd_vertices()
        _, pair_sp = compute_odd_pairs_shortest_paths(graph, odds, algo="dijkstra")

        dp_pairs = solve_mwpm_bitmask_dp(odds, pair_sp)
        t0 = time.perf_counter()
        for _ in range(repeats):
            dp_pairs = solve_mwpm_bitmask_dp(odds, pair_sp)
        dp_ms = ((time.perf_counter() - t0) / repeats) * 1000.0
        dp_cost = sum(pair_sp[(u, v)].distance for u, v in dp_pairs)

        enum_ms: float | None = None
        if k <= 10:
            t1 = time.perf_counter()
            for _ in range(repeats):
                all_m = generate_perfect_matchings(odds)
                best_enum = min(sum(pair_sp[(u, v)].distance for u, v in pairs) for pairs in all_m)
            enum_ms = ((time.perf_counter() - t1) / repeats) * 1000.0
            if abs(best_enum - dp_cost) > 1e-9:
                raise RuntimeError(f"Sai lệch chi phí giữa vét cạn ({best_enum}) và Bitmask DP ({dp_cost}).")

        rows.append({
            "num_odd": k,
            "total_matchings": count_perfect_matchings(k),
            "exhaustive_ms": round(enum_ms, 4) if enum_ms is not None else None,
            "bitmask_dp_ms": round(dp_ms, 4),
            "speedup_ratio": round(enum_ms / dp_ms, 2) if (enum_ms is not None and dp_ms > 0) else None,
            "optimal_extra_m": round(dp_cost, 2),
        })
    return rows


def run_all_benchmarks() -> Dict[str, object]:
    """Chạy toàn bộ bộ đối chứng và đo hiệu năng thực nghiệm."""
    return {
        "naive_vs_hierholzer": compare_naive_walk_vs_hierholzer(),
        "hierholzer_scaling": benchmark_hierholzer_scaling(),
        "dijkstra_vs_floyd_warshall": benchmark_dijkstra_vs_floyd_warshall(),
        "matching_exhaustive_vs_dp": benchmark_matching_exhaustive_vs_dp(),
    }
