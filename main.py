from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "output"

from src.benchmark import compare_naive_walk_vs_hierholzer, run_all_benchmarks
from src.chinese_postman import ChinesePostmanResult, MatchingOption, solve_chinese_postman
from src.datasets import DATASET_BUILDERS, export_dataset_files
from src.euler import replay_trace_states
from src.models import format_number

WEB_DEMO_PATH = ROOT_DIR / "web_demo.html"
DATASETS_ASSIGN_MARKER = "const DATASETS = "


def _format_length(value: float, unit: str) -> str:
    if unit == "m":
        return f"{int(round(value)):,} m ({value / 1000.0:.2f} km)".replace(",", ".")
    return f"{format_number(value)} {unit}"


def _format_short_length(value: float, unit: str) -> str:
    if unit == "m":
        return f"{int(round(value)):,} m".replace(",", ".")
    return f"{format_number(value)} {unit}"


def _matching_tags(matching: MatchingOption) -> List[str]:
    tags: List[str] = []
    if matching.is_optimal:
        tags.append("TỐI ƯU")
    if matching.is_greedy:
        tags.append("THAM LAM")
    if matching.is_worst:
        tags.append("TỆ NHẤT")
    return tags


def _print_cpp_section(res: ChinesePostmanResult) -> None:
    if not res.needed_cpp or res.optimal_matching is None:
        print("\n3. Mở rộng Người đưa thư Trung Hoa: Không cần (đồ thị đã thỏa điều kiện Euler — 0% đi lặp).")
        return

    print(f"\n3. Mở rộng Người đưa thư Trung Hoa (Đường đi ngắn nhất: {res.shortest_path_algo}):")
    if res.matching_method == "bitmask_dp":
        print(
            f"   Phương pháp ghép cặp: Bitmask DP O(k*2^k) "
            f"(không gian lý thuyết {res.total_possible_matchings:,} cách; hiển thị {len(res.all_matchings)} phương án đối chứng)"
        )
    elif res.matching_method == "blossom":
        print(
            f"   Phương pháp ghép cặp: Edmonds' Blossom O(k^3) "
            f"(không gian lý thuyết {res.total_possible_matchings:,} cách; hiển thị {len(res.all_matchings)} phương án đối chứng)"
        )
    else:
        print(f"   Tổng số cách ghép cặp hoàn hảo liệt kê được: {len(res.all_matchings)} cách")

    print(f"   {'Hạng':<5} {'Tổng đi lặp':<14} {'Số đoạn lặp':<12} {'Chi tiết các cặp ghép & đường đi ngắn nhất'}")
    print(f"   {'-' * 78}")

    for option in res.all_matchings:
        tags = _matching_tags(option)
        tag_str = f" [{' | '.join(tags)}]" if tags else ""
        pair_desc = " + ".join(
            f"{path.source}–{path.target} ({format_number(path.distance)}"
            f"{'m' if res.unit == 'm' else ''}: {'->'.join(path.node_path)})"
            for path in option.pair_paths
        )
        len_col = _format_short_length(option.total_extra_length, res.unit)
        print(f"   #{option.rank:<4} {len_col:<14} {option.total_duplicated_edges:<12} {pair_desc}{tag_str}")

    if res.greedy_matching and not res.greedy_matching.is_optimal:
        diff = res.greedy_matching.total_extra_length - res.optimal_matching.total_extra_length
        print(
            f"\n   [!] So sánh Tối ưu vs Tham lam: Tham lam tốn "
            f"{_format_length(res.greedy_matching.total_extra_length, res.unit)}, "
            f"kém hơn tối ưu {_format_length(diff, res.unit)}!"
        )

    dup_desc = ", ".join(
        f"{edge.edge_id} ({edge.u}–{edge.v}, {_format_short_length(edge.length_m, res.unit)})"
        for edge in res.duplicated_edges
    )
    print(f"   Các đoạn đường bị nhân đôi ({len(res.duplicated_edges)} đoạn): {dup_desc}")


def _print_trace_table(res: ChinesePostmanResult) -> None:
    traces = res.euler_route.traces
    print(f"\n   [Bảng vết chạy Hierholzer — {len(traces)} bước]")
    print(f"   {'Bước':<5} {'Hành động':<17} {'Cạnh':<14} {'Stack':<28} {'Circuit (ngược)'}")
    print(f"   {'-' * 78}")
    for step, stack_view, circuit_view in replay_trace_states(traces):
        stack_str = "->".join(stack_view)
        circuit_str = ",".join(circuit_view)
        edge_id = step.edge_id or "-"
        print(f"   {step.step:<5} {step.action:<17} {edge_id:<14} {stack_str:<28} {circuit_str}")


def print_result_report(slug: str, res: ChinesePostmanResult, show_trace: bool = False) -> None:
    sep = "=" * 84
    check = res.euler_check
    route = res.euler_route

    print(f"\n{sep}")
    print(f"[{slug.upper()}] {res.graph_name}")
    print(sep)

    print(
        f"1. Cấu trúc đồ thị   : |V| = {res.augmented_graph.num_nodes} đỉnh | "
        f"|E_gốc| = {res.augmented_graph.num_original_edges} cạnh | "
        f"Liên thông (BFS) = {check.is_connected}"
    )
    deg_str = ", ".join(f"{node_id}:{deg}" for node_id, deg in check.degrees.items())
    odd_str = ", ".join(check.odd_vertices) if check.odd_vertices else "Không có (0 đỉnh lẻ)"
    print(f"2. Bậc các đỉnh      : {deg_str}")
    print(f"   Đỉnh bậc lẻ ({len(check.odd_vertices)})   : {odd_str}")
    print(f"   Kết luận Euler    : {check.conclusion}")

    _print_cpp_section(res)

    print(f"\n4. Lộ trình Hierholzer ({route.status}, xuất phát: {route.start_node} -> kết thúc: {route.end_node}):")
    print(
        f"   Số cạnh đã đi qua : {route.num_edges_traversed} cạnh "
        f"(Gốc: {res.augmented_graph.num_original_edges}, Lặp: {res.augmented_graph.num_duplicated_edges}) | "
        f"Số lần ghép chu trình con: {route.num_splices}"
    )
    print(f"   Chuỗi đỉnh ({len(route.node_path)} đỉnh): {' -> '.join(route.node_path)}")

    print("\n5. Đánh giá quãng đường thực tế so với lý tưởng:")
    print(f"   - Tổng chiều dài mạng lưới (Lý tưởng) : {_format_length(res.ideal_length, res.unit)}")
    print(f"   - Quãng đường phải đi lặp lại (CPP)   : {_format_length(res.extra_length, res.unit)}")
    print(f"   - Tổng quãng đường thực tế xe chạy    : {_format_length(res.actual_length, res.unit)}")
    print(f"   - Phần trăm quãng đường phải đi lặp   : {res.repeat_percentage:.2f}%")

    if show_trace:
        _print_trace_table(res)


def print_naive_comparison() -> None:
    rows = compare_naive_walk_vs_hierholzer()
    print(f"\n{'=' * 84}")
    print("[ĐỐI CHỨNG RUBRIC A5.4] DUYỆT THAM LAM ĐƠN GIẢN vs HIERHOLZER (GHÉP CHU TRÌNH CON)")
    print("=" * 84)
    print(f"   {'Đồ thị':<14} {'Tổng cạnh':<11} {'Duyệt đơn giản':<22} {'Hierholzer':<22}")
    print(f"   {'-' * 74}")
    for row in rows:
        naive_col = f"{row['naive_covered']}/{row['total_edges']} ({row['naive_coverage_pct']:.1f}%)"
        hier_col = f"{row['hierholzer_covered']}/{row['total_edges']} (100%, {row['hierholzer_splices']} ghép)"
        print(f"   {row['slug']:<14} {row['total_edges']:<11} {naive_col:<22} {hier_col:<22}")


def run_benchmark_suite() -> Dict[str, object]:
    bench = run_all_benchmarks()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "benchmark_results.json"
    with out_path.open("w", encoding="utf-8") as file:
        json.dump(bench, file, ensure_ascii=False, indent=2)

    print_naive_comparison()

    print(f"\n{'=' * 84}")
    print("[BENCHMARK 1] TỐC ĐỘ HIERHOLZER THEO QUY MÔ MẠNG LƯỚI O(|V| + |E|)")
    print("=" * 84)
    print(f"   {'Lưới':<10} {'|V|':<8} {'|E|':<8} {'Ghép con':<10} {'TB (ms)':<12} {'us / cạnh'}")
    print(f"   {'-' * 62}")
    for row in bench["hierholzer_scaling"]:
        print(
            f"   {row['grid']:<10} {row['num_nodes']:<8} {row['num_edges']:<8} "
            f"{row['num_splices']:<10} {row['avg_time_ms']:<12.4f} {row['us_per_edge']:.4f}"
        )

    print(f"\n{'=' * 84}")
    print("[BENCHMARK 2] DIJKSTRA MIN-HEAP vs FLOYD-WARSHALL (TRÊN 6 ĐỈNH BẬC LẺ)")
    print("=" * 84)
    print(f"   {'Lưới':<10} {'|V|':<8} {'|E|':<8} {'Dijkstra (ms)':<15} {'Floyd-W (ms)':<15} {'Tỉ số tăng tốc'}")
    print(f"   {'-' * 72}")
    for row in bench["dijkstra_vs_floyd_warshall"]:
        print(
            f"   {row['grid']:<10} {row['num_nodes']:<8} {row['num_edges']:<8} "
            f"{row['dijkstra_ms']:<15.4f} {row['floyd_warshall_ms']:<15.4f} {row['speedup_ratio']:.2f}x"
        )

    print(f"\n{'=' * 84}")
    print("[BENCHMARK 3] LIỆT KÊ VÉT CẠN (k-1)!! vs BITMASK DP O(k * 2^k)")
    print("=" * 84)
    print(f"   {'k lẻ':<8} {'(k-1)!!':<12} {'Vét cạn (ms)':<15} {'Bitmask DP (ms)':<17} {'Tỉ số tăng tốc'}")
    print(f"   {'-' * 68}")
    for row in bench["matching_exhaustive_vs_dp"]:
        enum_str = f"{row['exhaustive_ms']:.4f}" if row["exhaustive_ms"] is not None else "(bỏ qua >10)"
        ratio_str = f"{row['speedup_ratio']:.2f}x" if row["speedup_ratio"] is not None else "—"
        print(
            f"   {row['num_odd']:<8} {row['total_matchings']:<12} {enum_str:<15} "
            f"{row['bitmask_dp_ms']:<17.4f} {ratio_str}"
        )

    print(f"\n[OK] Đã lưu kết quả benchmark vào: {out_path}")
    return bench


def export_analysis_outputs(results: Dict[str, ChinesePostmanResult]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_payload = {slug: res.to_dict(include_traces=True) for slug, res in results.items()}
    with (OUTPUT_DIR / "results_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary_payload, file, ensure_ascii=False, indent=2)

    for slug, res in results.items():
        if not res.all_matchings:
            continue
        csv_path = OUTPUT_DIR / f"matchings_{slug}.csv"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([
                "Hang",
                "STT_Liet_Ke",
                "Cac_Cap_Ghep",
                "Duong_Di_Ngan_Nhat",
                "Tong_Di_Lap",
                "Don_Vi",
                "So_Doan_Nhan_Doi",
                "Phan_Tram_Di_Lap",
                "Ghi_Chu",
            ])
            for option in res.all_matchings:
                pct = (option.total_extra_length / res.ideal_length) * 100.0 if res.ideal_length else 0.0
                writer.writerow([
                    option.rank,
                    option.enum_index,
                    " ; ".join(f"({u}, {v})" for u, v in option.pairs),
                    " | ".join(
                        f"{'->'.join(path.node_path)} ({format_number(path.distance)})"
                        for path in option.pair_paths
                    ),
                    format_number(option.total_extra_length),
                    res.unit,
                    option.total_duplicated_edges,
                    f"{pct:.2f}%",
                    ", ".join(_matching_tags(option)),
                ])

    overview_csv = OUTPUT_DIR / "scenarios_overview.csv"
    with overview_csv.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Ma",
            "Ten_Bo_Du_Lieu",
            "So_Dinh",
            "So_Canh_Goc",
            "So_Dinh_Le",
            "Phan_Loai_Euler",
            "Can_CPP",
            "So_Cach_Ghep_Cap",
            "So_Canh_Nhan_Doi",
            "Chieu_Dai_Ly_Tuong",
            "Quang_Duong_Di_Lap",
            "Quang_Duong_Thuc_Te",
            "Ty_Le_Di_Lap_Pct",
            "Don_Vi",
        ])
        for slug, res in results.items():
            writer.writerow([
                slug,
                res.graph_name,
                res.augmented_graph.num_nodes,
                res.augmented_graph.num_original_edges,
                len(res.odd_vertices),
                res.euler_check.status,
                "Có" if res.needed_cpp else "Không",
                res.total_possible_matchings,
                len(res.duplicated_edges),
                format_number(res.ideal_length),
                format_number(res.extra_length),
                format_number(res.actual_length),
                f"{res.repeat_percentage:.2f}%",
                res.unit,
            ])


def extract_web_demo_datasets(html: str) -> tuple[Dict[str, object], int, int]:
    """Trích xuất đối tượng `DATASETS` và vị trí bắt đầu/kết thúc chuỗi JSON trong `web_demo.html`."""
    marker_pos = html.find(DATASETS_ASSIGN_MARKER)
    if marker_pos == -1:
        raise ValueError(f"Không tìm thấy `{DATASETS_ASSIGN_MARKER}` trong web_demo.html.")
    obj_start = marker_pos + len(DATASETS_ASSIGN_MARKER)
    while obj_start < len(html) and html[obj_start].isspace():
        obj_start += 1
    embedded, obj_end = json.JSONDecoder().raw_decode(html, obj_start)
    return embedded, obj_start, obj_end


def sync_web_demo_datasets(html_path: Path = WEB_DEMO_PATH) -> bool:
    """Đồng bộ trực tiếp 4 bộ dữ liệu chuẩn từ `src/datasets.py` vào khối `DATASETS` của `web_demo.html`.

    Trả về True nếu tệp có thay đổi, False nếu dữ liệu đã khớp sẵn.
    """
    html = html_path.read_text(encoding="utf-8")
    _, obj_start, obj_end = extract_web_demo_datasets(html)
    payload = {slug: builder().to_dict() for slug, builder in DATASET_BUILDERS.items()}
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)

    newline = "\r\n" if "\r\n" in html else "\n"
    serialized_normalized = serialized.replace("\n", newline)
    updated = html[:obj_start] + serialized_normalized + html[obj_end:]
    if updated == html:
        return False
    html_path.write_text(updated, encoding="utf-8")
    return True


def run_all_pipeline(
    algo: str = "dijkstra",
    force_closed_circuit: bool = False,
) -> Dict[str, ChinesePostmanResult]:
    results: Dict[str, ChinesePostmanResult] = {}

    for slug, builder in DATASET_BUILDERS.items():
        graph = builder()
        export_dataset_files(graph, slug, DATA_DIR)
        result = solve_chinese_postman(
            graph,
            start_node=graph.default_start,
            shortest_path_algo=algo,
            force_closed_circuit=force_closed_circuit,
            record_trace=True,
        )
        results[slug] = result
        print_result_report(slug, result, show_trace=(slug == "excerpt"))

    print_naive_comparison()
    export_analysis_outputs(results)
    print(f"\n[OK] Đã xuất dữ liệu CSV/JSON vào thư mục: {DATA_DIR}")
    print(f"[OK] Đã xuất bảng kết quả tổng hợp vào thư mục: {OUTPUT_DIR}")
    return results


def run_interactive() -> None:
    print("\n=== CHẾ ĐỘ TƯƠNG TÁC — LẬP LỘ TRÌNH XE QUÉT RÁC (EULER & CHINESE POSTMAN) ===")
    slugs = list(DATASET_BUILDERS.keys())
    for i, slug in enumerate(slugs, start=1):
        preview = DATASET_BUILDERS[slug]()
        print(f"  {i}. [{slug}] {preview.name} ({preview.num_nodes} đỉnh, {preview.num_edges} cạnh)")

    raw_choice = input(f"\nChọn bộ dữ liệu (1–{len(slugs)}, mặc định {len(slugs)} - Kịch bản 2): ").strip()
    idx = int(raw_choice) - 1 if raw_choice.isdigit() and 1 <= int(raw_choice) <= len(slugs) else len(slugs) - 1
    slug = slugs[idx]
    graph = DATASET_BUILDERS[slug]()

    algo_raw = input("Chọn thuật toán đường đi ngắn nhất [1: Dijkstra (mặc định), 2: Floyd-Warshall]: ").strip()
    algo = "floyd_warshall" if algo_raw == "2" else "dijkstra"

    force_closed = False
    if len(graph.odd_vertices()) == 2:
        closed_raw = input("Đồ thị có 2 đỉnh lẻ — bắt buộc quay về điểm xuất phát (CPP khép kín)? (y/N): ").strip().lower()
        force_closed = closed_raw in ("y", "yes", "c", "co")

    print(f"Danh sách đỉnh hợp lệ trong đồ thị: {', '.join(graph.nodes.keys())}")
    start_raw = input(f"Nhập đỉnh xuất phát (Enter để dùng mặc định '{graph.default_start}'): ").strip().upper()
    start_node = start_raw or graph.default_start

    trace_raw = input("Hiển thị chi tiết từng bước vết chạy Hierholzer? (y/N): ").strip().lower()
    show_trace = trace_raw in ("y", "yes", "c", "co")

    try:
        result = solve_chinese_postman(
            graph,
            start_node=start_node,
            shortest_path_algo=algo,
            force_closed_circuit=force_closed,
            record_trace=True,
        )
        print_result_report(slug, result, show_trace=show_trace)
    except ValueError as exc:
        print(f"\n[LỖI ĐẦU VÀO] {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Đề tài 3 (CTRR - UTH): Lập lộ trình xe quét rác đường phố (Euler & Chinese Postman)."
    )
    parser.add_argument("--all", action="store_true", help="Chạy kiểm chứng cả 4 bộ dữ liệu và xuất CSV/JSON.")
    parser.add_argument("--benchmark", action="store_true", help="Chạy đo hiệu năng Hierholzer, Dijkstra vs Floyd-Warshall và Bitmask DP.")
    parser.add_argument("--interactive", action="store_true", help="Mở chế độ tra cứu tương tác từ bàn phím.")
    parser.add_argument(
        "--sync-web",
        action="store_true",
        help="Đồng bộ trực tiếp dữ liệu `DATASETS` từ `src/datasets.py` sang `web_demo.html`.",
    )
    parser.add_argument(
        "--closed",
        action="store_true",
        help="Bắt buộc xe quay về điểm xuất phát ngay cả với đồ thị 2 đỉnh lẻ (áp dụng CPP khép kín).",
    )
    parser.add_argument(
        "--algo",
        choices=["dijkstra", "floyd_warshall"],
        default="dijkstra",
        help="Thuật toán tìm đường đi ngắn nhất cho CPP (mặc định: dijkstra).",
    )
    args = parser.parse_args()

    if args.sync_web:
        changed = sync_web_demo_datasets()
        status = "Đã cập nhật" if changed else "Đã đồng bộ sẵn (không thay đổi)"
        print(f"[SYNC] {status}: {WEB_DEMO_PATH}")
        if not (args.all or args.benchmark or args.interactive):
            return

    if args.interactive:
        run_interactive()
    elif args.benchmark and not args.all:
        run_benchmark_suite()
    else:
        run_all_pipeline(algo=args.algo, force_closed_circuit=args.closed)
        if args.benchmark:
            run_benchmark_suite()


if __name__ == "__main__":
    main()
