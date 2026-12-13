from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple


def format_number(value: float) -> int | float:
    return int(value) if float(value).is_integer() else value


@dataclass(frozen=True)
class Node:
    id: str
    name: str
    zone: str
    node_type: str
    x: float
    y: float

    def __post_init__(self) -> None:
        if not self.id or not self.id.strip():
            raise ValueError("Mã đỉnh (Node.id) không được để trống.")
        if not (math.isfinite(self.x) and math.isfinite(self.y)):
            raise ValueError(f"Tọa độ của đỉnh '{self.id}' phải hữu hạn, nhận: ({self.x}, {self.y}).")

    def to_dict(self) -> Dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "zone": self.zone,
            "node_type": self.node_type,
            "x": self.x,
            "y": self.y,
        }


@dataclass(frozen=True)
class RoadEdge:
    edge_id: str
    u: str
    v: str
    road_name: str
    road_type: str
    length_m: float
    is_duplicated: bool = False
    source_edge_id: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.edge_id or not self.edge_id.strip():
            raise ValueError("Mã cạnh (edge_id) không được để trống.")
        if self.u == self.v:
            raise ValueError(
                f"Đoạn đường '{self.edge_id}' không hợp lệ: đỉnh đầu và đỉnh cuối trùng nhau ({self.u})."
            )
        if not math.isfinite(self.length_m) or self.length_m <= 0:
            raise ValueError(
                f"Chiều dài đoạn đường '{self.edge_id}' ({self.u}-{self.v}) phải dương hữu hạn, nhận: {self.length_m}."
            )

    @property
    def length_km(self) -> float:
        return self.length_m / 1000.0

    def other(self, node_id: str) -> str:
        if node_id == self.u:
            return self.v
        if node_id == self.v:
            return self.u
        raise ValueError(f"Đỉnh '{node_id}' không thuộc cạnh '{self.edge_id}' ({self.u}-{self.v}).")

    def to_dict(self) -> Dict[str, object]:
        return {
            "edge_id": self.edge_id,
            "u": self.u,
            "v": self.v,
            "road_name": self.road_name,
            "road_type": self.road_type,
            "length_m": self.length_m,
            "is_duplicated": self.is_duplicated,
            "source_edge_id": self.source_edge_id,
        }


class MultiGraph:
    def __init__(
        self,
        name: str,
        description: str = "",
        unit: str = "m",
        default_start: Optional[str] = None,
    ) -> None:
        self.name = name
        self.description = description
        self.unit = unit
        self.default_start = default_start
        self.nodes: Dict[str, Node] = {}
        self.edges: List[RoadEdge] = []
        self._edge_by_id: Dict[str, RoadEdge] = {}
        self.adj_list: Dict[str, List[Tuple[str, RoadEdge]]] = {}

    def add_node(self, node: Node) -> None:
        if node.id in self.nodes:
            raise ValueError(f"Đỉnh '{node.id}' đã tồn tại trong đồ thị '{self.name}'.")
        self.nodes[node.id] = node
        self.adj_list[node.id] = []

    def add_nodes(self, nodes: Iterable[Node]) -> None:
        for node in nodes:
            self.add_node(node)

    def add_edge(self, edge: RoadEdge) -> None:
        if edge.u not in self.nodes:
            raise ValueError(f"Đỉnh đầu '{edge.u}' của cạnh '{edge.edge_id}' chưa tồn tại.")
        if edge.v not in self.nodes:
            raise ValueError(f"Đỉnh cuối '{edge.v}' của cạnh '{edge.edge_id}' chưa tồn tại.")
        if edge.edge_id in self._edge_by_id:
            raise ValueError(f"Mã cạnh '{edge.edge_id}' bị trùng trong đồ thị '{self.name}'.")

        self.edges.append(edge)
        self._edge_by_id[edge.edge_id] = edge
        self.adj_list[edge.u].append((edge.v, edge))
        self.adj_list[edge.v].append((edge.u, edge))

    def add_edges(self, edges: Iterable[RoadEdge]) -> None:
        for edge in edges:
            self.add_edge(edge)

    def get_edge(self, edge_id: str) -> RoadEdge:
        if edge_id not in self._edge_by_id:
            raise KeyError(f"Không tìm thấy cạnh '{edge_id}' trong đồ thị '{self.name}'.")
        return self._edge_by_id[edge_id]

    def edges_between(self, u: str, v: str) -> List[RoadEdge]:
        if u not in self.adj_list:
            return []
        return [edge for neighbor, edge in self.adj_list[u] if neighbor == v]

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    @property
    def num_original_edges(self) -> int:
        return sum(1 for edge in self.edges if not edge.is_duplicated)

    @property
    def num_duplicated_edges(self) -> int:
        return sum(1 for edge in self.edges if edge.is_duplicated)

    def degree(self, node_id: str) -> int:
        if node_id not in self.adj_list:
            raise KeyError(f"Đỉnh '{node_id}' không tồn tại trong đồ thị.")
        return len(self.adj_list[node_id])

    def degrees(self) -> Dict[str, int]:
        return {node_id: len(neighbors) for node_id, neighbors in self.adj_list.items()}

    def odd_vertices(self) -> List[str]:
        return [node_id for node_id, neighbors in self.adj_list.items() if len(neighbors) % 2 == 1]

    def even_vertices(self) -> List[str]:
        return [node_id for node_id, neighbors in self.adj_list.items() if len(neighbors) % 2 == 0]

    def isolated_vertices(self) -> List[str]:
        return [node_id for node_id, neighbors in self.adj_list.items() if len(neighbors) == 0]

    def total_length(self) -> float:
        return sum(edge.length_m for edge in self.edges)

    def original_length(self) -> float:
        return sum(edge.length_m for edge in self.edges if not edge.is_duplicated)

    def duplicated_length(self) -> float:
        return sum(edge.length_m for edge in self.edges if edge.is_duplicated)

    def bfs_reachable(self, start_node: str) -> Set[str]:
        if start_node not in self.nodes:
            raise KeyError(f"Đỉnh '{start_node}' không tồn tại trong đồ thị.")
        visited: Set[str] = {start_node}
        queue: deque[str] = deque([start_node])
        while queue:
            current = queue.popleft()
            for neighbor, _ in self.adj_list[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        return visited

    def connected_components(self, ignore_isolated: bool = False) -> List[List[str]]:
        comp_id: Dict[str, int] = {}
        num_comps = 0
        for node_id in self.nodes:
            if ignore_isolated and len(self.adj_list[node_id]) == 0:
                continue
            if node_id not in comp_id:
                reachable = self.bfs_reachable(node_id)
                for nid in reachable:
                    comp_id[nid] = num_comps
                num_comps += 1

        components: List[List[str]] = [[] for _ in range(num_comps)]
        for node_id in self.nodes:
            cid = comp_id.get(node_id)
            if cid is not None:
                components[cid].append(node_id)
        return components

    def is_connected(self, ignore_isolated: bool = True) -> bool:
        if not self.nodes:
            return True
        active_nodes = (
            [node_id for node_id in self.nodes if self.degree(node_id) > 0]
            if ignore_isolated
            else list(self.nodes.keys())
        )
        if not active_nodes:
            return True
        reachable = self.bfs_reachable(active_nodes[0])
        return all(node_id in reachable for node_id in active_nodes)

    def clone(self, new_name: Optional[str] = None) -> MultiGraph:
        cloned = MultiGraph(
            name=new_name or f"{self.name} (Đã nhân đôi cạnh)",
            description=self.description,
            unit=self.unit,
            default_start=self.default_start,
        )
        cloned.add_nodes(self.nodes.values())
        cloned.add_edges(self.edges)
        return cloned

    def to_dict(self) -> Dict[str, object]:
        degs = self.degrees()
        return {
            "name": self.name,
            "description": self.description,
            "unit": self.unit,
            "default_start": self.default_start,
            "num_nodes": self.num_nodes,
            "num_edges": self.num_edges,
            "total_length": self.total_length(),
            "is_connected": self.is_connected(ignore_isolated=True),
            "is_all_nodes_connected": self.is_connected(ignore_isolated=False),
            "odd_vertices": self.odd_vertices(),
            "nodes": [
                {**node.to_dict(), "degree": degs[node.id], "is_odd": degs[node.id] % 2 == 1}
                for node in self.nodes.values()
            ],
            "edges": [edge.to_dict() for edge in self.edges],
        }
