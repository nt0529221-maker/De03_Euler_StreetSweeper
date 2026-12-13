from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

from .models import MultiGraph, Node, RoadEdge, format_number

EdgeSpec = Tuple[str, str, str, str, str, float]


def _build_graph(
    name: str,
    description: str,
    unit: str,
    default_start: str,
    nodes: Sequence[Node],
    edge_specs: Sequence[EdgeSpec],
) -> MultiGraph:
    graph = MultiGraph(
        name=name,
        description=description,
        unit=unit,
        default_start=default_start,
    )
    graph.add_nodes(nodes)
    graph.add_edges(RoadEdge(*spec) for spec in edge_specs)
    return graph


def _build_urban_nodes() -> List[Node]:
    return [
        Node("N01", "Trạm tập kết xe – BXMĐ cũ", "Phường 26", "Trạm tập kết xe quét rác", 10, 86),
        Node("N02", "Ngã tư Đinh Bộ Lĩnh – Nguyễn Xí", "Phường 26", "Ngã tư chính", 30, 88),
        Node("N03", "Ngã tư Chu Văn An – Nơ Trang Long", "Phường 12", "Ngã tư chính", 50, 86),
        Node("N04", "Ngã tư Phan Văn Trị – Lê Quang Định", "Phường 11", "Ngã tư trọng điểm", 70, 88),
        Node("N05", "Vòng xoay Bình Lợi – Phạm Văn Đồng", "Phường 13", "Nút giao cửa ngõ", 90, 84),
        Node("N06", "Ngã tư Đinh Bộ Lĩnh – Bùi Đình Túy", "Phường 24", "Ngã tư chính", 10, 62),
        Node("N07", "Ngã tư Bùi Đình Túy – Phan Chu Trinh", "Phường 24", "Ngã tư nội khu", 30, 64),
        Node("N08", "Ngã tư Phan Đăng Lưu – Bạch Đằng", "Phường 14", "Ngã tư chính", 50, 62),
        Node("N09", "Ngã tư Xô Viết Nghệ Tĩnh – Bạch Đằng", "Phường 25", "Ngã tư trọng điểm", 70, 64),
        Node("N10", "Ngã tư Ung Văn Khiêm – XVNT", "Phường 25", "Ngã tư chính", 90, 60),
        Node("N11", "Ngã tư Điện Biên Phủ – Đinh Bộ Lĩnh", "Phường 15", "Ngã tư chính", 10, 38),
        Node("N12", "Vòng xoay Hàng Xanh", "Phường 21", "Vòng xoay trọng điểm", 30, 40),
        Node("N13", "Ngã tư Điện Biên Phủ – Võ Oanh (Cổng UTH)", "Phường 25", "Nút giao UTH", 50, 38),
        Node("N14", "Ngã tư Điện Biên Phủ – Nguyễn Gia Trí (D2)", "Phường 25", "Ngã tư trọng điểm", 70, 40),
        Node("N15", "Ngã tư Điện Biên Phủ – Ung Văn Khiêm", "Phường 25", "Ngã tư chính", 90, 36),
        Node("N16", "Ngã tư Trường Sa – Cầu Bông", "Phường 17", "Giao lộ ven kênh", 10, 14),
        Node("N17", "Ngã tư Trường Sa – Cầu Điện Biên Phủ", "Phường 17", "Giao lộ ven kênh", 30, 12),
        Node("N18", "Ngã tư Nguyễn Hữu Cảnh – Võ Oanh", "Phường 22", "Ngã tư nội khu", 50, 14),
        Node("N19", "Ngã tư Nguyễn Hữu Cảnh – D2 nối dài", "Phường 22", "Ngã tư chính", 70, 12),
        Node("N20", "Cầu Sài Gòn – Công viên Vinhomes", "Phường 22", "Nút giao ven sông", 90, 16),
    ]


def build_excerpt_example_graph() -> MultiGraph:
    nodes = [
        Node("A", "Ngã tư A", "Ví dụ đề bài", "Ngã tư mẫu", 22, 74),
        Node("B", "Ngã tư B", "Ví dụ đề bài", "Ngã tư mẫu", 54, 52),
        Node("C", "Ngã tư C", "Ví dụ đề bài", "Ngã tư mẫu", 22, 26),
        Node("D", "Ngã tư D", "Ví dụ đề bài", "Ngã tư mẫu", 84, 52),
    ]
    edges: List[EdgeSpec] = [
        ("E1", "A", "B", "Đoạn đường A–B", "Đoạn đường mẫu", 1.0),
        ("E2", "B", "C", "Đoạn đường B–C", "Đoạn đường mẫu", 1.0),
        ("E3", "C", "A", "Đoạn đường C–A", "Đoạn đường mẫu", 1.0),
        ("E4", "B", "D", "Đoạn đường B–D", "Đoạn đường mẫu", 1.0),
    ]
    return _build_graph(
        name="Ví dụ 1 — Trích đoạn đề bài (4 ngã tư A–D)",
        description=(
            "Ví dụ trích đoạn trong Ngân hàng đề tài BTL UTH (trang 9–10): "
            "bậc của A=2, B=3, C=2, D=1; có đúng 2 đỉnh bậc lẻ (B và D) nên chỉ tồn tại "
            "đường đi Euler không khép kín, bắt đầu tại B hoặc D."
        ),
        unit="đoạn",
        default_start="B",
        nodes=nodes,
        edge_specs=edges,
    )


def build_infographic_example_graph() -> MultiGraph:
    nodes = [
        Node("A", "Giao lộ A", "Infographic đề bài", "Giao lộ mẫu", 18, 72),
        Node("B", "Giao lộ B", "Infographic đề bài", "Giao lộ mẫu", 50, 72),
        Node("C", "Giao lộ C", "Infographic đề bài", "Giao lộ mẫu", 82, 72),
        Node("D", "Giao lộ D", "Infographic đề bài", "Giao lộ mẫu", 18, 28),
        Node("E", "Giao lộ E", "Infographic đề bài", "Giao lộ mẫu", 50, 28),
        Node("F", "Giao lộ F", "Infographic đề bài", "Giao lộ mẫu", 82, 28),
    ]
    edges: List[EdgeSpec] = [
        ("E1", "A", "B", "Tuyến A–B", "Đoạn đường mẫu", 1.0),
        ("E2", "B", "C", "Tuyến B–C", "Đoạn đường mẫu", 1.0),
        ("E3", "A", "D", "Tuyến A–D", "Đoạn đường mẫu", 1.0),
        ("E4", "A", "E", "Tuyến chéo A–E", "Đoạn đường mẫu", 1.0),
        ("E5", "B", "E", "Tuyến B–E", "Đoạn đường mẫu", 1.0),
        ("E6", "C", "E", "Tuyến chéo C–E", "Đoạn đường mẫu", 1.0),
        ("E7", "C", "F", "Tuyến C–F", "Đoạn đường mẫu", 1.0),
        ("E8", "D", "E", "Tuyến D–E", "Đoạn đường mẫu", 1.0),
        ("E9", "E", "F", "Tuyến E–F", "Đoạn đường mẫu", 1.0),
    ]
    return _build_graph(
        name="Ví dụ 2 — Hình minh họa đề bài (6 giao lộ A–F)",
        description=(
            "Đồ thị trong hình Infographic trang 9 đề bài: 6 giao lộ A–F và 9 đoạn đường "
            "hai chiều. Bậc các đỉnh: A=3, B=3, C=3, D=2, E=5, F=2 (4 đỉnh bậc lẻ: A, B, C, E) "
            "nên không tồn tại đường đi/chu trình Euler — xử lý bằng Người đưa thư Trung Hoa (3 cách ghép)."
        ),
        unit="đoạn",
        default_start="A",
        nodes=nodes,
        edge_specs=edges,
    )


def build_scenario1_euler_graph() -> MultiGraph:
    edges: List[EdgeSpec] = [
        ("E01", "N01", "N02", "Đường Nguyễn Xí (đoạn BXMĐ – ĐBL)", "Trục chính", 360.0),
        ("E02", "N03", "N04", "Đường Lê Quang Định (Chu Văn An – PVT)", "Trục chính", 380.0),
        ("E03", "N04", "N05", "Đường Phạm Văn Đồng (đoạn Bình Lợi)", "Trục chính", 420.0),
        ("E04", "N06", "N07", "Đường Bùi Đình Túy (đoạn Tây)", "Đường nội khu", 340.0),
        ("E05", "N07", "N08", "Đường Bùi Đình Túy – Bạch Đằng", "Đường nội khu", 260.0),
        ("E06", "N08", "N09", "Đường Bạch Đằng (Phan Đăng Lưu – XVNT)", "Trục chính", 350.0),
        ("E07", "N09", "N10", "Đường Xô Viết Nghệ Tĩnh (Bạch Đằng – UVK)", "Trục chính", 360.0),
        ("E08", "N11", "N12", "Đường Điện Biên Phủ (ĐBL – Hàng Xanh)", "Trục chính", 350.0),
        ("E09", "N12", "N13", "Đường Điện Biên Phủ (Hàng Xanh – Cổng UTH)", "Trục chính", 320.0),
        ("E10", "N13", "N14", "Đường Điện Biên Phủ (Cổng UTH – D2)", "Trục chính", 310.0),
        ("E11", "N14", "N15", "Đường Điện Biên Phủ (D2 – Ung Văn Khiêm)", "Trục chính", 430.0),
        ("E12", "N16", "N17", "Đường Trường Sa (Cầu Bông – Cầu ĐBP)", "Đường ven kênh", 360.0),
        ("E13", "N18", "N19", "Đường Nguyễn Hữu Cảnh (Võ Oanh – D2)", "Trục chính", 380.0),
        ("E14", "N19", "N20", "Đường Nguyễn Hữu Cảnh (D2 – Cầu Sài Gòn)", "Trục chính", 410.0),
        ("E15", "N01", "N06", "Đường Đinh Bộ Lĩnh (BXMĐ – Bùi Đình Túy)", "Trục chính", 450.0),
        ("E16", "N11", "N16", "Đường Đinh Bộ Lĩnh – Trường Sa", "Đường kết nối", 430.0),
        ("E17", "N02", "N07", "Đường Phan Chu Trinh (Nguyễn Xí – BĐT)", "Đường nội khu", 420.0),
        ("E18", "N07", "N12", "Đường Bạch Đằng nối dài – Hàng Xanh", "Đường nội khu", 460.0),
        ("E19", "N12", "N17", "Đường Xô Viết Nghệ Tĩnh (Hàng Xanh – Trường Sa)", "Trục chính", 440.0),
        ("E20", "N03", "N08", "Đường Nơ Trang Long – Phan Đăng Lưu", "Trục chính", 410.0),
        ("E21", "N08", "N13", "Đường Võ Oanh (Bạch Đằng – Cổng UTH)", "Đường nội khu", 450.0),
        ("E22", "N13", "N18", "Đường Võ Oanh (Cổng UTH – Nguyễn Hữu Cảnh)", "Đường nội khu", 430.0),
        ("E23", "N04", "N09", "Đường Đinh Bộ Lĩnh nhánh Đông – XVNT", "Đường kết nối", 440.0),
        ("E24", "N09", "N14", "Đường Nguyễn Gia Trí (D2 Bắc)", "Đường nội khu", 520.0),
        ("E25", "N14", "N19", "Đường Nguyễn Gia Trí (D2 Nam)", "Đường nội khu", 420.0),
        ("E26", "N05", "N10", "Đường Bình Quới – Ung Văn Khiêm Bắc", "Đường ven kênh", 470.0),
        ("E27", "N10", "N15", "Đường Ung Văn Khiêm (XVNT – ĐBP)", "Trục chính", 450.0),
        ("E28", "N15", "N20", "Đường Tân Cảng – Cầu Sài Gòn", "Đường ven kênh", 440.0),
        ("E29", "N04", "N10", "Đường ven rạch Xuyên Tâm Bắc", "Đường ven kênh", 560.0),
        ("E30", "N15", "N19", "Đường Tân Cảng – Nguyễn Hữu Cảnh", "Đường kết nối", 540.0),
    ]
    return _build_graph(
        name="Kịch bản 1 — Khu vực Bắc Bình Thạnh (Thỏa Euler: 0 đỉnh lẻ)",
        description=(
            "Mạng lưới đô thị mô phỏng 20 ngã tư và 30 đoạn đường quanh khu vực Trường ĐH GTVT "
            "TP.HCM (Bình Thạnh). Tất cả 20 đỉnh đều có bậc chẵn (10 đỉnh bậc 2, 10 đỉnh bậc 4), "
            "liên thông hoàn toàn -> tồn tại Chu trình Euler khép kín với 0% quãng đường đi lặp."
        ),
        unit="m",
        default_start="N01",
        nodes=_build_urban_nodes(),
        edge_specs=edges,
    )


def build_scenario2_cpp_graph() -> MultiGraph:
    edges: List[EdgeSpec] = [
        ("E01", "N01", "N02", "Đường Nguyễn Xí (đoạn BXMĐ – ĐBL)", "Trục chính", 360.0),
        ("E02", "N02", "N03", "Đường Chu Văn An (Nguyễn Xí – Nơ Trang Long)", "Đường kết nối", 350.0),
        ("E03", "N03", "N04", "Đường Lê Quang Định (Chu Văn An – PVT)", "Trục chính", 380.0),
        ("E04", "N04", "N05", "Đường Phạm Văn Đồng (đoạn Bình Lợi)", "Trục chính", 420.0),
        ("E05", "N06", "N07", "Đường Bùi Đình Túy (đoạn Tây)", "Đường nội khu", 340.0),
        ("E06", "N07", "N08", "Đường Bùi Đình Túy – Bạch Đằng", "Đường nội khu", 260.0),
        ("E07", "N08", "N09", "Đường Bạch Đằng (Phan Đăng Lưu – XVNT)", "Trục chính", 350.0),
        ("E08", "N09", "N10", "Đường Xô Viết Nghệ Tĩnh (Bạch Đằng – UVK)", "Trục chính", 360.0),
        ("E09", "N12", "N13", "Đường Điện Biên Phủ (Hàng Xanh – Cổng UTH)", "Trục chính", 320.0),
        ("E10", "N13", "N14", "Đường Điện Biên Phủ (Cổng UTH – D2)", "Trục chính", 310.0),
        ("E11", "N16", "N17", "Đường Trường Sa (Cầu Bông – Cầu ĐBP)", "Đường ven kênh", 360.0),
        ("E12", "N18", "N19", "Đường Nguyễn Hữu Cảnh (Võ Oanh – D2)", "Trục chính", 380.0),
        ("E13", "N19", "N20", "Đường Nguyễn Hữu Cảnh (D2 – Cầu Sài Gòn)", "Trục chính", 410.0),
        ("E14", "N01", "N06", "Đường Đinh Bộ Lĩnh (BXMĐ – Bùi Đình Túy)", "Trục chính", 450.0),
        ("E15", "N06", "N11", "Đường Đinh Bộ Lĩnh (Bùi Đình Túy – ĐBP)", "Trục chính", 410.0),
        ("E16", "N11", "N16", "Đường Đinh Bộ Lĩnh – Trường Sa", "Đường kết nối", 430.0),
        ("E17", "N07", "N12", "Đường Bạch Đằng nối dài – Hàng Xanh", "Đường nội khu", 460.0),
        ("E18", "N12", "N17", "Đường Xô Viết Nghệ Tĩnh (Hàng Xanh – Trường Sa)", "Trục chính", 440.0),
        ("E19", "N08", "N13", "Đường Võ Oanh (Bạch Đằng – Cổng UTH)", "Đường nội khu", 450.0),
        ("E20", "N13", "N18", "Đường Võ Oanh (Cổng UTH – Nguyễn Hữu Cảnh)", "Đường nội khu", 430.0),
        ("E21", "N04", "N09", "Đường Đinh Bộ Lĩnh nhánh Đông – XVNT", "Đường kết nối", 440.0),
        ("E22", "N09", "N14", "Đường Nguyễn Gia Trí (D2 Bắc)", "Đường nội khu", 520.0),
        ("E23", "N14", "N19", "Đường Nguyễn Gia Trí (D2 Nam)", "Đường nội khu", 420.0),
        ("E24", "N05", "N10", "Đường Bình Quới – Ung Văn Khiêm Bắc", "Đường ven kênh", 470.0),
        ("E25", "N10", "N15", "Đường Ung Văn Khiêm (XVNT – ĐBP)", "Trục chính", 450.0),
        ("E26", "N15", "N20", "Đường Tân Cảng – Cầu Sài Gòn", "Đường ven kênh", 440.0),
        ("E27", "N04", "N10", "Đường ven rạch Xuyên Tâm Bắc", "Đường ven kênh", 560.0),
        ("E28", "N09", "N15", "Đường D5 – Ung Văn Khiêm (tuyến chéo)", "Đường kết nối", 530.0),
        ("E29", "N15", "N19", "Đường Tân Cảng – Nguyễn Hữu Cảnh", "Đường kết nối", 540.0),
    ]
    return _build_graph(
        name="Kịch bản 2 — Khu vực Bắc Bình Thạnh (Không thỏa Euler: 6 đỉnh lẻ)",
        description=(
            "Mạng lưới đô thị thực tế gồm 20 ngã tư và 29 đoạn đường (đã điều chỉnh phân luồng "
            "so với Kịch bản 1). Có đúng 6 đỉnh bậc lẻ: N06(3), N07(3), N08(3), N09(5), N12(3), N14(3) "
            "-> áp dụng bài toán Người đưa thư Trung Hoa, liệt kê toàn bộ 15 cách ghép cặp tối ưu."
        ),
        unit="m",
        default_start="N01",
        nodes=_build_urban_nodes(),
        edge_specs=edges,
    )


DATASET_BUILDERS: Dict[str, Callable[[], MultiGraph]] = {
    "excerpt": build_excerpt_example_graph,
    "infographic": build_infographic_example_graph,
    "scenario1": build_scenario1_euler_graph,
    "scenario2": build_scenario2_cpp_graph,
}


def export_dataset_files(graph: MultiGraph, slug: str, data_dir: Path) -> Dict[str, Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    nodes_csv = data_dir / f"{slug}_nodes.csv"
    edges_csv = data_dir / f"{slug}_edges.csv"
    json_path = data_dir / f"{slug}.json"

    degs = graph.degrees()
    with nodes_csv.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "name", "zone", "node_type", "x", "y", "degree", "parity"])
        for node in graph.nodes.values():
            deg = degs[node.id]
            writer.writerow([node.id, node.name, node.zone, node.node_type, node.x, node.y, deg, "Lẻ" if deg % 2 else "Chẵn"])

    with edges_csv.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["edge_id", "u", "v", "road_name", "road_type", "length_m", "unit", "is_duplicated"])
        for edge in graph.edges:
            writer.writerow([
                edge.edge_id,
                edge.u,
                edge.v,
                edge.road_name,
                edge.road_type,
                format_number(edge.length_m),
                graph.unit,
                edge.is_duplicated,
            ])

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(graph.to_dict(), file, ensure_ascii=False, indent=2)

    return {"nodes_csv": nodes_csv, "edges_csv": edges_csv, "json": json_path}
