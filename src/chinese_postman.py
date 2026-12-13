from __future__ import annotations

import heapq
import math
import sys
from dataclasses import dataclass
from typing import Collection, Dict, List, Optional, Set, Tuple

try:
    import networkx as _nx
except ImportError:
    _nx = None

from .euler import (
    EULER_CIRCUIT,
    EULER_DISCONNECTED,
    EULER_EMPTY,
    EULER_PATH,
    EulerCheckResult,
    EulerRouteResult,
    check_euler_condition,
    hierholzer,
)
from .models import MultiGraph, RoadEdge

EPS = 1e-12
COST_ROUND_DIGITS = 9
EXACT_ENUM_MAX_ODD = 8
BITMASK_DP_MAX_ODD = 20


def _round_cost(value: float) -> float:
    """Làm tròn nhất quán chi phí đường đi để phá vỡ hòa theo `hops` không bị lệch vì sai số float."""
    return round(value, COST_ROUND_DIGITS)


def count_perfect_matchings(num_odd: int) -> int:
    """Tính số cách ghép cặp hoàn hảo (2m - 1)!! của tập `num_odd` đỉnh bậc lẻ."""
    if num_odd < 0 or num_odd % 2 != 0:
        raise ValueError(f"Số lượng đỉnh bậc lẻ phải là số nguyên chẵn không âm (nhận {num_odd}).")
    if num_odd == 0:
        return 0
    total = 1
    for factor in range(1, num_odd, 2):
        total *= factor
    return total


@dataclass(frozen=True)
class ShortestPathResult:
    """Kết quả đường đi ngắn nhất giữa hai giao lộ (khoảng cách, chuỗi đỉnh và chuỗi cạnh)."""

    source: str
    target: str
    distance: float
    node_path: List[str]
    edge_ids: List[str]
    edges: List[RoadEdge]

    @property
    def hop_count(self) -> int:
        return len(self.edge_ids)

    def reversed_path(self) -> ShortestPathResult:
        """Tạo đường đi ngược chiều (v -> u) tận dụng tính đối xứng của đồ thị vô hướng."""
        rev_edges = list(reversed(self.edges))
        return ShortestPathResult(
            source=self.target,
            target=self.source,
            distance=self.distance,
            node_path=list(reversed(self.node_path)),
            edge_ids=[edge.edge_id for edge in rev_edges],
            edges=rev_edges,
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "source": self.source,
            "target": self.target,
            "distance": self.distance,
            "hop_count": self.hop_count,
            "node_path": list(self.node_path),
            "edge_ids": list(self.edge_ids),
            "road_names": [edge.road_name for edge in self.edges],
        }


@dataclass(frozen=True)
class MatchingOption:
    """Một phương án ghép cặp hoàn hảo các đỉnh bậc lẻ kèm xếp hạng và nhãn đối chứng."""

    rank: int
    enum_index: int
    pairs: List[Tuple[str, str]]
    pair_paths: List[ShortestPathResult]
    total_extra_length: float
    total_duplicated_edges: int
    is_optimal: bool
    is_greedy: bool
    is_worst: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "rank": self.rank,
            "enum_index": self.enum_index,
            "pairs": [[u, v] for u, v in self.pairs],
            "pair_paths": [path.to_dict() for path in self.pair_paths],
            "total_extra_length": self.total_extra_length,
            "total_duplicated_edges": self.total_duplicated_edges,
            "is_optimal": self.is_optimal,
            "is_greedy": self.is_greedy,
            "is_worst": self.is_worst,
        }


@dataclass
class ChinesePostmanResult:
    """Tổng hợp toàn bộ kết quả giải bài toán Euler / Người đưa thư Trung Hoa (CPP)."""

    graph_name: str
    unit: str
    shortest_path_algo: str
    euler_check: EulerCheckResult
    needed_cpp: bool
    odd_vertices: List[str]
    odd_distance_matrix: Dict[str, Dict[str, float]]
    all_matchings: List[MatchingOption]
    optimal_matching: Optional[MatchingOption]
    greedy_matching: Optional[MatchingOption]
    worst_matching: Optional[MatchingOption]
    duplicated_edges: List[RoadEdge]
    augmented_graph: MultiGraph
    euler_route: EulerRouteResult
    ideal_length: float
    extra_length: float
    actual_length: float
    repeat_percentage: float
    matching_method: str = "none"
    total_possible_matchings: int = 0

    def to_dict(self, include_traces: bool = True) -> Dict[str, object]:
        return {
            "graph_name": self.graph_name,
            "unit": self.unit,
            "shortest_path_algo": self.shortest_path_algo,
            "euler_check": self.euler_check.to_dict(),
            "needed_cpp": self.needed_cpp,
            "matching_method": self.matching_method,
            "total_possible_matchings": self.total_possible_matchings,
            "odd_vertices": list(self.odd_vertices),
            "odd_distance_matrix": self.odd_distance_matrix,
            "num_matchings": len(self.all_matchings),
            "all_matchings": [matching.to_dict() for matching in self.all_matchings],
            "optimal_matching": self.optimal_matching.to_dict() if self.optimal_matching else None,
            "greedy_matching": self.greedy_matching.to_dict() if self.greedy_matching else None,
            "worst_matching": self.worst_matching.to_dict() if self.worst_matching else None,
            "duplicated_edges": [edge.to_dict() for edge in self.duplicated_edges],
            "augmented_graph": self.augmented_graph.to_dict(),
            "euler_route": self.euler_route.to_dict(include_traces=include_traces),
            "ideal_length": self.ideal_length,
            "extra_length": self.extra_length,
            "actual_length": self.actual_length,
            "repeat_percentage": self.repeat_percentage,
        }


def dijkstra_single_source(
    graph: MultiGraph,
    source: str,
    targets: Optional[Collection[str]] = None,
) -> Tuple[Dict[str, float], Dict[str, Optional[str]], Dict[str, Optional[RoadEdge]]]:
    """Thuật toán Dijkstra dùng Binary Min-Heap O((|V| + |E|) log |V|).

    Hỗ trợ dừng sớm (early exit) ngay khi toàn bộ đỉnh trong `targets` đã được chốt khoảng cách.
    """
    if source not in graph.nodes:
        raise KeyError(f"Đỉnh nguồn '{source}' không tồn tại trong đồ thị.")

    dist: Dict[str, float] = {nid: math.inf for nid in graph.nodes}
    parent_node: Dict[str, Optional[str]] = {nid: None for nid in graph.nodes}
    parent_edge: Dict[str, Optional[RoadEdge]] = {nid: None for nid in graph.nodes}
    dist[source] = 0.0

    remaining_targets: Optional[Set[str]] = set(targets) if targets is not None else None
    heap: List[Tuple[float, str]] = [(0.0, source)]
    settled: Set[str] = set()

    while heap:
        d_u, u = heapq.heappop(heap)
        if u in settled or d_u > dist[u] + EPS:
            continue
        settled.add(u)

        if remaining_targets is not None:
            remaining_targets.discard(u)
            if not remaining_targets:
                break

        for v, edge in graph.adj_list[u]:
            if v in settled:
                continue
            candidate = d_u + edge.length_m
            if candidate < dist[v] - EPS:
                dist[v] = candidate
                parent_node[v] = u
                parent_edge[v] = edge
                heapq.heappush(heap, (candidate, v))

    return dist, parent_node, parent_edge


def _reconstruct_dijkstra_path(
    source: str,
    target: str,
    dist: Dict[str, float],
    parent_node: Dict[str, Optional[str]],
    parent_edge: Dict[str, Optional[RoadEdge]],
) -> ShortestPathResult:
    """Truy vết chuỗi đỉnh và cạnh ngắn nhất từ bảng cha của Dijkstra."""
    if math.isinf(dist[target]):
        raise ValueError(f"Không có đường đi nối từ '{source}' đến '{target}'.")

    nodes_rev: List[str] = []
    edges_rev: List[RoadEdge] = []
    current: Optional[str] = target
    while current is not None:
        nodes_rev.append(current)
        incoming = parent_edge[current]
        if incoming is not None:
            edges_rev.append(incoming)
        current = parent_node[current]

    node_path = list(reversed(nodes_rev))
    edges = list(reversed(edges_rev))
    return ShortestPathResult(
        source=source,
        target=target,
        distance=dist[target],
        node_path=node_path,
        edge_ids=[edge.edge_id for edge in edges],
        edges=edges,
    )


def dijkstra_shortest_path(graph: MultiGraph, source: str, target: str) -> ShortestPathResult:
    """Tìm đường đi ngắn nhất giữa đúng 1 cặp đỉnh (có dừng sớm tại `target`)."""
    if target not in graph.nodes:
        raise KeyError(f"Đỉnh đích '{target}' không tồn tại trong đồ thị.")
    dist, parent_node, parent_edge = dijkstra_single_source(graph, source, targets=(target,))
    return _reconstruct_dijkstra_path(source, target, dist, parent_node, parent_edge)


def floyd_warshall_all_pairs(
    graph: MultiGraph,
    subset: Optional[Collection[str]] = None,
) -> Tuple[Dict[str, Dict[str, float]], Dict[Tuple[str, str], ShortestPathResult]]:
    """Thuật toán Floyd-Warshall O(|V|^3) tìm đường đi ngắn nhất mọi cặp đỉnh.

    Dùng mảng chỉ số nguyên 2D `0..n-1` để tránh băm dict trong vòng lặp O(|V|^3),
    và khi truy vết tận dụng tính đối xứng vô hướng (chỉ truy vết tam giác trên rồi đảo chiều).
    """
    node_ids = list(graph.nodes.keys())
    n = len(node_ids)
    idx_of: Dict[str, int] = {nid: i for i, nid in enumerate(node_ids)}

    dist_mat: List[List[float]] = [[math.inf] * n for _ in range(n)]
    next_mat: List[List[int]] = [[-1] * n for _ in range(n)]
    direct_edge: Dict[Tuple[int, int], RoadEdge] = {}

    for i in range(n):
        dist_mat[i][i] = 0.0
        next_mat[i][i] = i

    for edge in graph.edges:
        iu = idx_of[edge.u]
        iv = idx_of[edge.v]
        if edge.length_m < dist_mat[iu][iv] - EPS:
            dist_mat[iu][iv] = edge.length_m
            dist_mat[iv][iu] = edge.length_m
            next_mat[iu][iv] = iv
            next_mat[iv][iu] = iu
            direct_edge[(iu, iv)] = edge
            direct_edge[(iv, iu)] = edge

    for k in range(n):
        dist_k = dist_mat[k]
        for i in range(n):
            d_ik = dist_mat[i][k]
            if math.isinf(d_ik):
                continue
            dist_i = dist_mat[i]
            next_i = next_mat[i]
            next_ik = next_i[k]
            for j in range(n):
                candidate = d_ik + dist_k[j]
                if candidate < dist_i[j] - EPS:
                    dist_i[j] = candidate
                    next_i[j] = next_ik

    dist: Dict[str, Dict[str, float]] = {
        node_ids[i]: {node_ids[j]: dist_mat[i][j] for j in range(n)} for i in range(n)
    }

    target_ids = list(dict.fromkeys(subset)) if subset is not None else node_ids
    sp_map: Dict[Tuple[str, str], ShortestPathResult] = {}
    for a_pos in range(len(target_ids)):
        u = target_ids[a_pos]
        iu = idx_of[u]
        for b_pos in range(a_pos + 1, len(target_ids)):
            v = target_ids[b_pos]
            iv = idx_of[v]
            if math.isinf(dist_mat[iu][iv]):
                continue
            path_ids = [u]
            edges: List[RoadEdge] = []
            cur = iu
            while cur != iv:
                nxt = next_mat[cur][iv]
                if nxt == -1:
                    raise ValueError(f"Không có đường đi từ '{u}' đến '{v}'.")
                edges.append(direct_edge[(cur, nxt)])
                path_ids.append(node_ids[nxt])
                cur = nxt
            sp_uv = ShortestPathResult(
                source=u,
                target=v,
                distance=dist_mat[iu][iv],
                node_path=path_ids,
                edge_ids=[edge.edge_id for edge in edges],
                edges=edges,
            )
            sp_map[(u, v)] = sp_uv
            sp_map[(v, u)] = sp_uv.reversed_path()

    return dist, sp_map


def _normalize_algo_name(algo: str) -> str:
    algo_norm = algo.strip().lower().replace("-", "_")
    if algo_norm not in ("dijkstra", "floyd_warshall"):
        raise ValueError(f"Thuật toán tìm đường ngắn nhất không hỗ trợ: '{algo}'.")
    return algo_norm


def compute_odd_pairs_shortest_paths(
    graph: MultiGraph,
    odd_nodes: List[str],
    algo: str = "dijkstra",
) -> Tuple[Dict[str, Dict[str, float]], Dict[Tuple[str, str], ShortestPathResult]]:
    """Tính ma trận khoảng cách và đường đi ngắn nhất giữa mọi cặp đỉnh bậc lẻ.

    Với Dijkstra trên đồ thị vô hướng đối xứng d(u, v) = d(v, u), chỉ cần chạy k - 1 lần
    kèm dừng sớm theo tập đỉnh lẻ còn lại, sau đó đảo chiều đường đi cho (v, u).
    """
    algo_norm = _normalize_algo_name(algo)

    matrix: Dict[str, Dict[str, float]] = {u: {v: 0.0 for v in odd_nodes} for u in odd_nodes}
    pair_sp: Dict[Tuple[str, str], ShortestPathResult] = {}

    if algo_norm == "dijkstra":
        for i in range(len(odd_nodes) - 1):
            u = odd_nodes[i]
            remaining_targets = odd_nodes[i + 1 :]
            dist, parent_node, parent_edge = dijkstra_single_source(
                graph, u, targets=remaining_targets
            )
            for v in remaining_targets:
                sp_uv = _reconstruct_dijkstra_path(u, v, dist, parent_node, parent_edge)
                matrix[u][v] = sp_uv.distance
                matrix[v][u] = sp_uv.distance
                pair_sp[(u, v)] = sp_uv
                pair_sp[(v, u)] = sp_uv.reversed_path()
    else:
        full_dist, odd_sp = floyd_warshall_all_pairs(graph, subset=odd_nodes)
        for u in odd_nodes:
            for v in odd_nodes:
                matrix[u][v] = full_dist[u][v]
                if u != v:
                    pair_sp[(u, v)] = odd_sp[(u, v)]

    return matrix, pair_sp


def generate_perfect_matchings(odd_nodes: List[str]) -> List[List[Tuple[str, str]]]:
    """Liệt kê toàn bộ (2m - 1)!! cách ghép cặp hoàn hảo cho 2m đỉnh bậc lẻ."""
    count = len(odd_nodes)
    if count % 2 != 0:
        raise ValueError(f"Số lượng đỉnh bậc lẻ phải là số chẵn (nhận {count}).")
    if count == 0:
        return [[]]

    first = odd_nodes[0]
    matchings: List[List[Tuple[str, str]]] = []
    for i in range(1, count):
        pair = (first, odd_nodes[i])
        remaining = odd_nodes[1:i] + odd_nodes[i + 1 :]
        for sub_matching in generate_perfect_matchings(remaining):
            matchings.append([pair] + sub_matching)
    return matchings


def _canonical_matching_key(pairs: List[Tuple[str, str]]) -> Tuple[Tuple[str, str], ...]:
    """Chuẩn hóa khóa đại diện để so sánh hai phương án ghép cặp không phụ thuộc thứ tự."""
    return tuple(sorted((min(u, v), max(u, v)) for u, v in pairs))


def compute_greedy_matching_pairs(
    odd_nodes: List[str],
    pair_sp: Dict[Tuple[str, str], ShortestPathResult],
) -> List[Tuple[str, str]]:
    """Ghép cặp tham lam O(k^2 log k): sắp xếp toàn bộ cặp cạnh 1 lần rồi chọn dần các cặp rời nhau."""
    candidates: List[Tuple[float, int, int, str, str]] = []
    for i in range(len(odd_nodes)):
        u = odd_nodes[i]
        for j in range(i + 1, len(odd_nodes)):
            v = odd_nodes[j]
            candidates.append((_round_cost(pair_sp[(u, v)].distance), i, j, u, v))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    used: Set[str] = set()
    chosen: List[Tuple[str, str]] = []
    for _, _, _, u, v in candidates:
        if u not in used and v not in used:
            chosen.append((u, v))
            used.add(u)
            used.add(v)
            if len(used) == len(odd_nodes):
                break
    return chosen


def solve_mwpm_bitmask_dp(
    odd_nodes: List[str],
    pair_sp: Dict[Tuple[str, str], ShortestPathResult],
) -> List[Tuple[str, str]]:
    """Tìm ghép cặp hoàn hảo trọng số nhỏ nhất bằng Quy hoạch động Bitmask DP O(k * 2^k).

    Tối ưu bộ nhớ & tốc độ bằng song ánh mask có số bit chẵn -> chỉ số phẳng `mask & ((1 << (k - 1)) - 1)`
    (kích thước đúng 2^(k - 1), không dùng dict hay tuple) và chỉ lưu đỉnh ghép `choice_j[idx]`.
    """
    k = len(odd_nodes)
    if k % 2 != 0:
        raise ValueError(f"Số lượng đỉnh bậc lẻ phải là số chẵn (nhận {k}).")
    if k == 0:
        return []
    if k > BITMASK_DP_MAX_ODD:
        raise ValueError(
            f"Bitmask DP hỗ trợ tối đa {BITMASK_DP_MAX_ODD} đỉnh lẻ (nhận {k}); "
            "hãy dùng `solve_mwpm_blossom` (Edmonds' Blossom O(k^3)) cho quy mô lớn hơn."
        )

    dist_mat = [[0.0] * k for _ in range(k)]
    hop_mat = [[0] * k for _ in range(k)]
    for i in range(k):
        u = odd_nodes[i]
        for j in range(i + 1, k):
            sp = pair_sp[(u, odd_nodes[j])]
            dist_mat[i][j] = dist_mat[j][i] = sp.distance
            hop_mat[i][j] = hop_mat[j][i] = sp.hop_count

    full_mask = (1 << k) - 1
    low_mask = (1 << (k - 1)) - 1
    half_size = 1 << (k - 1)
    memo_dist = [-1.0] * half_size
    memo_hops = [0] * half_size
    choice_j = [-1] * half_size
    memo_dist[0] = 0.0

    def dp(mask: int) -> Tuple[float, int]:
        idx = mask & low_mask
        cached_d = memo_dist[idx]
        if cached_d >= 0.0:
            return cached_d, memo_hops[idx]

        lsb = mask & -mask
        i = lsb.bit_length() - 1
        rest = mask ^ lsb
        dist_i = dist_mat[i]
        hop_i = hop_mat[i]

        best_dist = math.inf
        best_hops = sys.maxsize
        best_j = -1

        sub = rest
        while sub:
            bit_j = sub & -sub
            j = bit_j.bit_length() - 1
            sub_dist, sub_hops = dp(rest ^ bit_j)
            cand_dist = dist_i[j] + sub_dist
            cand_hops = hop_i[j] + sub_hops
            if cand_dist < best_dist - EPS or (
                abs(cand_dist - best_dist) <= EPS and cand_hops < best_hops
            ):
                best_dist = cand_dist
                best_hops = cand_hops
                best_j = j
            sub ^= bit_j

        memo_dist[idx] = best_dist
        memo_hops[idx] = best_hops
        choice_j[idx] = best_j
        return best_dist, best_hops

    dp(full_mask)

    pairs: List[Tuple[str, str]] = []
    cur = full_mask
    while cur:
        lsb = cur & -cur
        i = lsb.bit_length() - 1
        j = choice_j[cur & low_mask]
        pairs.append((odd_nodes[i], odd_nodes[j]))
        cur ^= lsb | (1 << j)
    return pairs


def solve_mwpm_blossom(
    odd_nodes: List[str],
    pair_sp: Dict[Tuple[str, str], ShortestPathResult],
) -> List[Tuple[str, str]]:
    """Tìm ghép cặp hoàn hảo trọng số nhỏ nhất bằng thuật toán Edmonds' Blossom O(k^3).

    Cho phép mở rộng bài toán CPP vượt ngưỡng k > 20 đỉnh lẻ (thời gian đa thức).
    Sử dụng cài đặt Edmonds' Blossom của `networkx.algorithms.matching.min_weight_matching`.
    """
    k = len(odd_nodes)
    if k % 2 != 0:
        raise ValueError(f"Số lượng đỉnh bậc lẻ phải là số chẵn (nhận {k}).")
    if k == 0:
        return []
    if _nx is None:
        raise ImportError(
            f"Đồ thị có {k} đỉnh bậc lẻ (> {BITMASK_DP_MAX_ODD}): cần cài thư viện tùy chọn "
            "'networkx' (`pip install -r requirements.txt`) để chạy Edmonds' Blossom O(k^3)."
        )

    complete = _nx.Graph()
    order_idx = {nid: idx for idx, nid in enumerate(odd_nodes)}
    for i in range(k):
        u = odd_nodes[i]
        for j in range(i + 1, k):
            v = odd_nodes[j]
            complete.add_edge(u, v, weight=pair_sp[(u, v)].distance)

    raw_pairs = _nx.algorithms.matching.min_weight_matching(complete, weight="weight")
    normalized = [
        (u, v) if order_idx[u] < order_idx[v] else (v, u) for u, v in raw_pairs
    ]
    normalized.sort(key=lambda pair: (order_idx[pair[0]], order_idx[pair[1]]))
    if len(normalized) * 2 != k:
        raise RuntimeError(f"Edmonds' Blossom không tìm được ghép cặp hoàn hảo đủ {k // 2} cặp.")
    return normalized


def _build_matching_option(
    rank: int,
    enum_index: int,
    pairs: List[Tuple[str, str]],
    pair_sp: Dict[Tuple[str, str], ShortestPathResult],
    *,
    is_optimal: bool,
    is_greedy: bool,
    is_worst: bool,
) -> MatchingOption:
    pair_paths = [pair_sp[(u, v)] for u, v in pairs]
    return MatchingOption(
        rank=rank,
        enum_index=enum_index,
        pairs=pairs,
        pair_paths=pair_paths,
        total_extra_length=sum(path.distance for path in pair_paths),
        total_duplicated_edges=sum(path.hop_count for path in pair_paths),
        is_optimal=is_optimal,
        is_greedy=is_greedy,
        is_worst=is_worst,
    )


def _evaluate_all_matchings(
    odd_nodes: List[str],
    pair_sp: Dict[Tuple[str, str], ShortestPathResult],
) -> Tuple[List[MatchingOption], Optional[MatchingOption], str]:
    """Đánh giá và xếp hạng các phương án ghép cặp hoàn hảo.

    - k <= 8: liệt kê đầy đủ `(k - 1)!!` cách để lập bảng đối chiếu (`"exhaustive"`).
    - 8 < k <= 20: Quy hoạch động Bitmask DP O(k * 2^k) kèm phương án Tham lam (`"bitmask_dp"`).
    - k > 20: Edmonds' Blossom O(k^3) kèm phương án Tham lam (`"blossom"`).
    """
    greedy_pairs = compute_greedy_matching_pairs(odd_nodes, pair_sp)
    greedy_key = _canonical_matching_key(greedy_pairs)

    if len(odd_nodes) > EXACT_ENUM_MAX_ODD:
        if len(odd_nodes) > BITMASK_DP_MAX_ODD:
            opt_pairs = solve_mwpm_blossom(odd_nodes, pair_sp)
            method = "blossom"
        else:
            opt_pairs = solve_mwpm_bitmask_dp(odd_nodes, pair_sp)
            method = "bitmask_dp"

        opt_is_greedy = _canonical_matching_key(opt_pairs) == greedy_key
        opt_option = _build_matching_option(
            1, 1, opt_pairs, pair_sp, is_optimal=True, is_greedy=opt_is_greedy, is_worst=False
        )
        if opt_is_greedy:
            return [opt_option], opt_option, method

        greedy_extra = sum(pair_sp[(u, v)].distance for u, v in greedy_pairs)
        greedy_is_optimal = abs(greedy_extra - opt_option.total_extra_length) <= EPS
        greedy_option = _build_matching_option(
            2, 2, greedy_pairs, pair_sp, is_optimal=greedy_is_optimal, is_greedy=True, is_worst=False
        )
        return [opt_option, greedy_option], greedy_option, method

    raw_matchings = generate_perfect_matchings(odd_nodes)
    scored: List[Tuple[float, int, int, List[Tuple[str, str]], List[ShortestPathResult]]] = []
    for idx, pairs in enumerate(raw_matchings, start=1):
        pair_paths = [pair_sp[(u, v)] for u, v in pairs]
        total_extra = sum(path.distance for path in pair_paths)
        total_hops = sum(path.hop_count for path in pair_paths)
        scored.append((total_extra, total_hops, idx, pairs, pair_paths))

    scored.sort(key=lambda item: (_round_cost(item[0]), item[1], item[2]))
    min_extra = scored[0][0]
    max_extra = scored[-1][0]

    options: List[MatchingOption] = []
    greedy_option: Optional[MatchingOption] = None

    for rank, (total_extra, total_hops, enum_idx, pairs, pair_paths) in enumerate(scored, start=1):
        is_greedy = _canonical_matching_key(pairs) == greedy_key
        option = MatchingOption(
            rank=rank,
            enum_index=enum_idx,
            pairs=pairs,
            pair_paths=pair_paths,
            total_extra_length=total_extra,
            total_duplicated_edges=total_hops,
            is_optimal=abs(total_extra - min_extra) <= EPS,
            is_greedy=is_greedy,
            is_worst=abs(total_extra - max_extra) <= EPS,
        )
        options.append(option)
        if is_greedy:
            greedy_option = option

    return options, greedy_option, "exhaustive"


def augment_graph_with_matching(
    graph: MultiGraph,
    matching: MatchingOption,
) -> Tuple[MultiGraph, List[RoadEdge]]:
    """Nhân đôi các đoạn đường thuộc phương án ghép cặp để biến mọi đỉnh lẻ thành bậc chẵn."""
    augmented = graph.clone(new_name=f"{graph.name} [Đã nhân đôi cạnh CPP]")
    duplicated_edges: List[RoadEdge] = []
    dup_counter = 0

    for path in matching.pair_paths:
        for original in path.edges:
            dup_counter += 1
            duplicate = RoadEdge(
                edge_id=f"DUP{dup_counter:02d}_{original.edge_id}",
                u=original.u,
                v=original.v,
                road_name=f"{original.road_name} (chạy lặp)",
                road_type=original.road_type,
                length_m=original.length_m,
                is_duplicated=True,
                source_edge_id=original.edge_id,
            )
            augmented.add_edge(duplicate)
            duplicated_edges.append(duplicate)

    return augmented, duplicated_edges


def solve_chinese_postman(
    graph: MultiGraph,
    start_node: Optional[str] = None,
    shortest_path_algo: str = "dijkstra",
    force_closed_circuit: bool = False,
    record_trace: bool = False,
    include_snapshots: bool = False,
) -> ChinesePostmanResult:
    """Điều phối trọn vẹn 5 bước: Kiểm tra Euler -> (Nếu cần) CPP -> Hierholzer -> Thống kê."""
    algo_norm = _normalize_algo_name(shortest_path_algo)

    check = check_euler_condition(graph)
    if check.status in (EULER_DISCONNECTED, EULER_EMPTY):
        raise ValueError(f"Không thể lập lộ trình: {check.conclusion}")

    ideal_len = graph.original_length()
    need_cpp = (check.status not in (EULER_CIRCUIT, EULER_PATH)) or (
        force_closed_circuit and check.status == EULER_PATH
    )

    if not need_cpp:
        working_graph = graph.clone(new_name=graph.name)
        route = hierholzer(
            working_graph,
            start_node=start_node,
            record_trace=record_trace,
            include_snapshots=include_snapshots,
        )
        extra_len = route.duplicated_length
        repeat_pct = (extra_len / ideal_len) * 100.0 if ideal_len > 0 else 0.0
        return ChinesePostmanResult(
            graph_name=graph.name,
            unit=graph.unit,
            shortest_path_algo=algo_norm,
            euler_check=check,
            needed_cpp=False,
            odd_vertices=list(check.odd_vertices),
            odd_distance_matrix={},
            all_matchings=[],
            optimal_matching=None,
            greedy_matching=None,
            worst_matching=None,
            duplicated_edges=[],
            augmented_graph=working_graph,
            euler_route=route,
            ideal_length=ideal_len,
            extra_length=extra_len,
            actual_length=route.total_length,
            repeat_percentage=repeat_pct,
            matching_method="none",
            total_possible_matchings=0,
        )

    odd_nodes = list(check.odd_vertices)
    odd_matrix, pair_sp = compute_odd_pairs_shortest_paths(graph, odd_nodes, algo=algo_norm)
    all_matchings, greedy_option, matching_method = _evaluate_all_matchings(odd_nodes, pair_sp)
    optimal_option = all_matchings[0]
    worst_option = all_matchings[-1] if matching_method == "exhaustive" else None

    augmented_graph, duplicated_edges = augment_graph_with_matching(graph, optimal_option)
    post_check = check_euler_condition(augmented_graph)
    if post_check.status != EULER_CIRCUIT:
        raise RuntimeError(
            f"Lỗi bất biến CPP: sau nhân đôi cạnh đồ thị không đạt EULER_CIRCUIT (nhận {post_check.status})."
        )

    route = hierholzer(
        augmented_graph,
        start_node=start_node,
        record_trace=record_trace,
        include_snapshots=include_snapshots,
    )
    extra_len = route.duplicated_length
    actual_len = route.total_length
    repeat_pct = (extra_len / ideal_len) * 100.0 if ideal_len > 0 else 0.0

    return ChinesePostmanResult(
        graph_name=graph.name,
        unit=graph.unit,
        shortest_path_algo=algo_norm,
        euler_check=check,
        needed_cpp=True,
        odd_vertices=odd_nodes,
        odd_distance_matrix=odd_matrix,
        all_matchings=all_matchings,
        optimal_matching=optimal_option,
        greedy_matching=greedy_option,
        worst_matching=worst_option,
        duplicated_edges=duplicated_edges,
        augmented_graph=augmented_graph,
        euler_route=route,
        ideal_length=ideal_len,
        extra_length=extra_len,
        actual_length=actual_len,
        repeat_percentage=repeat_pct,
        matching_method=matching_method,
        total_possible_matchings=count_perfect_matchings(len(odd_nodes)),
    )
