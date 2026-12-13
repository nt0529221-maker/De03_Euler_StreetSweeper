from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple

from .models import MultiGraph, RoadEdge

EULER_CIRCUIT = "EULER_CIRCUIT"
EULER_PATH = "EULER_PATH"
EULER_NONE = "NONE"
EULER_DISCONNECTED = "DISCONNECTED"
EULER_EMPTY = "EMPTY"


@dataclass(frozen=True)
class EulerCheckResult:
    """Kết quả kiểm tra tính liên thông và điều kiện tồn tại đường đi/chu trình Euler."""

    status: str
    is_connected: bool
    num_components_active: int
    isolated_nodes: List[str]
    degrees: Dict[str, int]
    odd_vertices: List[str]
    even_vertices: List[str]
    valid_starts: List[str]
    conclusion: str

    @property
    def has_euler(self) -> bool:
        return self.status in (EULER_CIRCUIT, EULER_PATH)

    def to_dict(self) -> Dict[str, object]:
        return {
            "status": self.status,
            "is_connected": self.is_connected,
            "num_components_active": self.num_components_active,
            "isolated_nodes": list(self.isolated_nodes),
            "degrees": dict(self.degrees),
            "odd_vertices": list(self.odd_vertices),
            "even_vertices": list(self.even_vertices),
            "valid_starts": list(self.valid_starts),
            "conclusion": self.conclusion,
        }


@dataclass(frozen=True)
class HierholzerStep:
    """Một bước ghi vết hộp trắng của thuật toán Hierholzer (Stack & Circuit)."""

    step: int
    action: str
    current_node: str
    next_node: Optional[str]
    edge_id: Optional[str]
    edge_name: str
    edge_length: float
    is_duplicated: bool
    used_edges_count: int
    note: str
    stack_snapshot: Tuple[str, ...] = ()
    circuit_rev_snapshot: Tuple[str, ...] = ()

    def to_dict(self, include_snapshots: bool = True) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "step": self.step,
            "action": self.action,
            "current_node": self.current_node,
            "next_node": self.next_node,
            "edge_id": self.edge_id,
            "edge_name": self.edge_name,
            "edge_length": self.edge_length,
            "is_duplicated": self.is_duplicated,
            "used_edges_count": self.used_edges_count,
            "note": self.note,
        }
        if include_snapshots and (self.stack_snapshot or self.circuit_rev_snapshot):
            payload["stack_snapshot"] = list(self.stack_snapshot)
            payload["circuit_rev_snapshot"] = list(self.circuit_rev_snapshot)
        return payload


@dataclass
class EulerRouteResult:
    """Lộ trình Euler hoàn chỉnh do thuật toán Hierholzer tìm được."""

    status: str
    start_node: str
    end_node: str
    node_path: List[str]
    edge_path: List[RoadEdge]
    total_length: float
    original_length: float
    duplicated_length: float
    num_splices: int
    traces: List[HierholzerStep] = field(default_factory=list)

    @property
    def num_edges_traversed(self) -> int:
        return len(self.edge_path)

    @property
    def is_closed(self) -> bool:
        return bool(self.node_path) and self.node_path[0] == self.node_path[-1]

    def to_dict(self, include_traces: bool = True) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "status": self.status,
            "start_node": self.start_node,
            "end_node": self.end_node,
            "is_closed": self.is_closed,
            "num_edges_traversed": self.num_edges_traversed,
            "node_path": list(self.node_path),
            "edge_path": [edge.to_dict() for edge in self.edge_path],
            "total_length": self.total_length,
            "original_length": self.original_length,
            "duplicated_length": self.duplicated_length,
            "num_splices": self.num_splices,
        }
        if include_traces:
            payload["traces"] = [step.to_dict() for step in self.traces]
        return payload


def check_euler_condition(graph: MultiGraph) -> EulerCheckResult:
    """Kiểm tra liên thông BFS (bỏ qua đỉnh cô lập bậc 0) và phân loại theo số đỉnh bậc lẻ."""
    degs = graph.degrees()
    odd = [nid for nid, deg in degs.items() if deg % 2 == 1]
    even = [nid for nid, deg in degs.items() if deg % 2 == 0]
    isolated = [nid for nid, deg in degs.items() if deg == 0]
    active_nodes = [nid for nid, deg in degs.items() if deg > 0]
    active_components = graph.connected_components(ignore_isolated=True)
    num_comp = len(active_components)
    iso_note = f" (bỏ qua {len(isolated)} đỉnh cô lập bậc 0: {', '.join(isolated)})" if isolated else ""

    if graph.num_edges == 0:
        status, is_connected, valid_starts = EULER_EMPTY, True, []
        conclusion = "Đồ thị không có đoạn đường nào (|E| = 0)."
    elif num_comp != 1:
        status, is_connected, valid_starts = EULER_DISCONNECTED, False, []
        conclusion = (
            f"Đồ thị KHÔNG liên thông: tồn tại {num_comp} thành phần liên thông "
            f"có cạnh riêng biệt -> Không tồn tại đường đi hay chu trình Euler."
        )
    elif len(odd) == 0:
        status, is_connected, valid_starts = EULER_CIRCUIT, True, active_nodes
        conclusion = (
            f"Đồ thị liên thông{iso_note} và có 0 đỉnh bậc lẻ (100% đỉnh bậc chẵn) "
            f"-> Tồn tại CHU TRÌNH EULER khép kín (có thể xuất phát từ bất kỳ giao lộ nào có cạnh)."
        )
    elif len(odd) == 2:
        status, is_connected, valid_starts = EULER_PATH, True, list(odd)
        conclusion = (
            f"Đồ thị liên thông{iso_note} và có đúng 2 đỉnh bậc lẻ ({odd[0]}, {odd[1]}) "
            f"-> Tồn tại ĐƯỜNG ĐI EULER không khép kín (bắt buộc xuất phát tại {odd[0]} hoặc {odd[1]})."
        )
    else:
        status, is_connected, valid_starts = EULER_NONE, True, []
        conclusion = (
            f"Đồ thị liên thông{iso_note} nhưng có {len(odd)} đỉnh bậc lẻ ({', '.join(odd)}) > 2 "
            f"-> KHÔNG thỏa điều kiện Euler; cần mở rộng bằng bài toán Người đưa thư Trung Hoa."
        )

    return EulerCheckResult(
        status=status,
        is_connected=is_connected,
        num_components_active=num_comp,
        isolated_nodes=isolated,
        degrees=degs,
        odd_vertices=odd,
        even_vertices=even,
        valid_starts=valid_starts,
        conclusion=conclusion,
    )


def _select_start_node(graph: MultiGraph, check: EulerCheckResult, start_node: Optional[str]) -> str:
    """Chọn và kiểm tra tính hợp lệ của đỉnh xuất phát (bắt buộc đỉnh lẻ nếu là EULER_PATH)."""
    if start_node is None:
        if graph.default_start in check.valid_starts:
            return graph.default_start
        return check.valid_starts[0]

    if start_node not in graph.nodes:
        raise ValueError(f"Đỉnh xuất phát '{start_node}' không tồn tại trong đồ thị.")
    if start_node not in check.valid_starts:
        raise ValueError(
            f"Đỉnh xuất phát '{start_node}' không hợp lệ với trạng thái {check.status}. "
            f"Các đỉnh hợp lệ: {', '.join(check.valid_starts)}."
        )
    return start_node


def replay_trace_states(
    traces: Sequence[HierholzerStep],
) -> Iterator[Tuple[HierholzerStep, List[str], List[str]]]:
    """Tái dựng trạng thái Stack và Circuit_rev theo từng bước trong bộ nhớ O(|E|).

    Thay vì sao chép toàn bộ Stack/Circuit ở mỗi bước khi ghi vết (gây chi phí O(|E|^2)),
    hàm này phát lại tuần tự các sự kiện delta (INIT, TRAVERSE, SPLICE_BRANCH, BACKTRACK_COMMIT).
    """
    stack: List[str] = []
    circuit_rev: List[str] = []
    for step in traces:
        if step.action == "INIT":
            stack = [step.current_node]
            circuit_rev = []
        elif step.action in ("TRAVERSE", "SPLICE_BRANCH"):
            if step.next_node is None:
                raise ValueError(f"Bước {step.step} ({step.action}) thiếu đỉnh kế tiếp next_node.")
            stack.append(step.next_node)
        elif step.action == "BACKTRACK_COMMIT":
            if not stack:
                raise ValueError(f"Bước {step.step} (BACKTRACK_COMMIT) không thể pop khi Stack rỗng.")
            popped = stack.pop()
            circuit_rev.append(popped)
        yield step, stack, circuit_rev


def _make_trace_step(
    step: int,
    action: str,
    current_node: str,
    next_node: Optional[str],
    edge: Optional[RoadEdge],
    stack: List[Tuple[str, Optional[RoadEdge]]],
    circuit_rev: List[str],
    used_count: int,
    note: str,
    include_snapshots: bool = False,
) -> HierholzerStep:
    """Đóng gói bản ghi một bước Hierholzer (mặc định dạng delta O(1) để giữ tổng chi phí O(|E|))."""
    return HierholzerStep(
        step=step,
        action=action,
        current_node=current_node,
        next_node=next_node,
        edge_id=edge.edge_id if edge else None,
        edge_name=edge.road_name if edge else "",
        edge_length=edge.length_m if edge else 0.0,
        is_duplicated=edge.is_duplicated if edge else False,
        used_edges_count=used_count,
        note=note,
        stack_snapshot=tuple(node_id for node_id, _ in stack) if include_snapshots else (),
        circuit_rev_snapshot=tuple(circuit_rev) if include_snapshots else (),
    )


def hierholzer(
    graph: MultiGraph,
    start_node: Optional[str] = None,
    record_trace: bool = False,
    include_snapshots: bool = False,
) -> EulerRouteResult:
    """Tìm chu trình/đường đi Euler bằng thuật toán Hierholzer O(|V| + |E|).

    Dùng tập `used_edge_ids` kết hợp con trỏ `adj_ptr[u]` để hỗ trợ đa cạnh song song
    (cạnh nhân đôi CPP) mà vẫn đảm bảo mỗi cạnh chỉ duyệt đúng một lần.
    Khi `record_trace=True` và `include_snapshots=False` (mặc định), vết được ghi dạng delta
    nên vẫn giữ độ phức tạp O(|V| + |E|) cả về thời gian lẫn bộ nhớ; dùng `replay_trace_states()`
    để phát lại trạng thái Stack/Circuit theo từng bước khi cần hiển thị.
    """
    check = check_euler_condition(graph)
    if not check.has_euler:
        raise ValueError(f"Không thể chạy Hierholzer: {check.conclusion}")

    chosen_start = _select_start_node(graph, check, start_node)
    used_edge_ids: Set[str] = set()
    adj_ptr: Dict[str, int] = {nid: 0 for nid in graph.nodes}
    stack: List[Tuple[str, Optional[RoadEdge]]] = [(chosen_start, None)]
    node_circuit_rev: List[str] = []
    edge_circuit_rev: List[RoadEdge] = []
    traces: List[HierholzerStep] = []

    adj_list = graph.adj_list
    step_no = 0
    num_splices = 0
    just_popped = False

    if record_trace:
        init_note = f"Khởi tạo Stack với đỉnh xuất phát {chosen_start} ({graph.nodes[chosen_start].name})."
        traces.append(
            _make_trace_step(
                0,
                "INIT",
                chosen_start,
                None,
                None,
                stack,
                node_circuit_rev,
                0,
                init_note,
                include_snapshots=include_snapshots,
            )
        )

    while stack:
        u, _ = stack[-1]
        adj_u = adj_list[u]

        while adj_ptr[u] < len(adj_u) and adj_u[adj_ptr[u]][1].edge_id in used_edge_ids:
            adj_ptr[u] += 1

        if adj_ptr[u] < len(adj_u):
            v, edge = adj_u[adj_ptr[u]]
            adj_ptr[u] += 1
            used_edge_ids.add(edge.edge_id)

            is_splice = just_popped
            if is_splice:
                num_splices += 1
                just_popped = False

            stack.append((v, edge))
            step_no += 1

            if record_trace:
                action = "SPLICE_BRANCH" if is_splice else "TRAVERSE"
                dup_tag = " [CẠNH LẶP CPP]" if edge.is_duplicated else ""
                note = (
                    f"Rẽ nhánh ghép chu trình con từ {u} qua {edge.edge_id} ({u}->{v}, {edge.length_m:g} {graph.unit}){dup_tag}."
                    if is_splice
                    else f"Đi tiếp từ {u} qua cạnh {edge.edge_id} ({u}->{v}, {edge.length_m:g} {graph.unit}){dup_tag}, đẩy {v} vào Stack."
                )
                traces.append(
                    _make_trace_step(
                        step_no,
                        action,
                        u,
                        v,
                        edge,
                        stack,
                        node_circuit_rev,
                        len(used_edge_ids),
                        note,
                        include_snapshots=include_snapshots,
                    )
                )
        else:
            popped_u, popped_edge = stack.pop()
            node_circuit_rev.append(popped_u)
            if popped_edge is not None:
                edge_circuit_rev.append(popped_edge)
            just_popped = True
            step_no += 1

            if record_trace:
                next_top = stack[-1][0] if stack else None
                note = (
                    f"Đỉnh {popped_u} hết cạnh chưa đi -> rút {popped_u} khỏi Stack, "
                    f"chốt vào đầu lộ trình (đã chốt {len(node_circuit_rev)} đỉnh)."
                )
                traces.append(
                    _make_trace_step(
                        step_no,
                        "BACKTRACK_COMMIT",
                        popped_u,
                        next_top,
                        popped_edge,
                        stack,
                        node_circuit_rev,
                        len(used_edge_ids),
                        note,
                        include_snapshots=include_snapshots,
                    )
                )

    node_path = list(reversed(node_circuit_rev))
    edge_path = list(reversed(edge_circuit_rev))

    if len(edge_path) != graph.num_edges:
        raise RuntimeError(f"Lỗi bất biến Hierholzer: duyệt được {len(edge_path)}/{graph.num_edges} cạnh.")

    return EulerRouteResult(
        status=check.status,
        start_node=node_path[0],
        end_node=node_path[-1],
        node_path=node_path,
        edge_path=edge_path,
        total_length=sum(edge.length_m for edge in edge_path),
        original_length=sum(edge.length_m for edge in edge_path if not edge.is_duplicated),
        duplicated_length=sum(edge.length_m for edge in edge_path if edge.is_duplicated),
        num_splices=num_splices,
        traces=traces,
    )


@dataclass(frozen=True)
class NaiveWalkResult:
    """Kết quả thuật toán duyệt tham lam đơn giản (không ghép chu trình con) để đối chứng Rubric A5.4."""

    start_node: str
    end_node: str
    node_path: List[str]
    edge_path: List[RoadEdge]
    total_edges: int
    missed_edges: List[RoadEdge]

    @property
    def covered_all_edges(self) -> bool:
        return len(self.missed_edges) == 0

    @property
    def coverage_percentage(self) -> float:
        return (len(self.edge_path) / self.total_edges) * 100.0 if self.total_edges else 100.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "start_node": self.start_node,
            "end_node": self.end_node,
            "num_edges_covered": len(self.edge_path),
            "total_edges": self.total_edges,
            "num_edges_missed": len(self.missed_edges),
            "covered_all_edges": self.covered_all_edges,
            "coverage_percentage": round(self.coverage_percentage, 2),
            "node_path": list(self.node_path),
            "missed_edge_ids": [edge.edge_id for edge in self.missed_edges],
        }


def naive_greedy_walk(graph: MultiGraph, start_node: Optional[str] = None) -> NaiveWalkResult:
    """Thuật toán duyệt cạnh đơn giản (chọn cạnh chưa đi đầu tiên, dừng ngay khi kẹt).

    Dùng để đối chứng trực tiếp với Hierholzer (Rubric A5.4 & Câu hỏi vấn đáp 2):
    trên đồ thị có nhiều chu trình con (như Kịch bản 1 hoặc Bowtie), duyệt đơn giản
    quay về đỉnh xuất phát quá sớm và bỏ sót phần lớn cạnh của mạng lưới.
    """
    check = check_euler_condition(graph)
    if not check.has_euler:
        raise ValueError(f"Đồ thị không thỏa điều kiện Euler để đối chứng: {check.conclusion}")

    chosen_start = _select_start_node(graph, check, start_node)
    used_edge_ids: Set[str] = set()
    adj_ptr: Dict[str, int] = {nid: 0 for nid in graph.nodes}
    node_path: List[str] = [chosen_start]
    edge_path: List[RoadEdge] = []
    current = chosen_start

    while True:
        adj_cur = graph.adj_list[current]
        while adj_ptr[current] < len(adj_cur) and adj_cur[adj_ptr[current]][1].edge_id in used_edge_ids:
            adj_ptr[current] += 1
        if adj_ptr[current] >= len(adj_cur):
            break
        neighbor, edge = adj_cur[adj_ptr[current]]
        adj_ptr[current] += 1
        used_edge_ids.add(edge.edge_id)
        edge_path.append(edge)
        node_path.append(neighbor)
        current = neighbor

    missed = [edge for edge in graph.edges if edge.edge_id not in used_edge_ids]
    return NaiveWalkResult(
        start_node=chosen_start,
        end_node=current,
        node_path=node_path,
        edge_path=edge_path,
        total_edges=graph.num_edges,
        missed_edges=missed,
    )
