from pathlib import Path

OUTPUT_DIR = Path("static/generated")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_file = OUTPUT_DIR / "ml_error_dashboard.html"

zone_metrics = [
    {"zone": "A", "avg_error": 0.84, "max_error": 1.36, "std_dev": 0.21, "status": "양호"},
    {"zone": "B", "avg_error": 1.52, "max_error": 2.48, "std_dev": 0.46, "status": "보통"},
    {"zone": "C", "avg_error": 2.94, "max_error": 4.76, "std_dev": 0.88, "status": "주의"},
    {"zone": "D", "avg_error": 1.11, "max_error": 1.83, "std_dev": 0.34, "status": "양호"},
]

status_class_map = {
    "양호": "good",
    "보통": "mid",
    "주의": "bad",
}

overall_avg = sum(z["avg_error"] for z in zone_metrics) / len(zone_metrics)
min_avg = min(z["avg_error"] for z in zone_metrics)
max_error = max(z["max_error"] for z in zone_metrics)
point_count = 24

best_zone = min(zone_metrics, key=lambda z: z["avg_error"])
worst_zone = max(zone_metrics, key=lambda z: z["avg_error"])
most_unstable_zone = max(zone_metrics, key=lambda z: z["std_dev"])

max_avg_value = max(z["avg_error"] for z in zone_metrics)
max_max_value = max(z["max_error"] for z in zone_metrics)
max_std_value = max(z["std_dev"] for z in zone_metrics)


def render_table_rows():
    rows = []
    for z in zone_metrics:
        rows.append(f"""
        <tr>
            <td>{z['zone']} 구간</td>
            <td>{z['avg_error']:.2f} m</td>
            <td>{z['max_error']:.2f} m</td>
            <td>{z['std_dev']:.2f}</td>
            <td><span class="badge badge-{status_class_map[z['status']]}">{z['status']}</span></td>
        </tr>
        """)
    return "\n".join(rows)


def render_bar_rows(metric_key, max_value, unit):
    rows = []
    for z in zone_metrics:
        width = (z[metric_key] / max_value) * 100 if max_value > 0 else 0
        status_class = status_class_map[z["status"]]
        rows.append(f"""
        <div class="metric-bar-row fade-up">
            <div class="metric-bar-header">
                <span class="metric-zone">{z['zone']} 구간</span>
                <span class="metric-value">{z[metric_key]:.2f}{unit}</span>
            </div>
            <div class="metric-bar-bg">
                <div class="metric-bar-fill fill-{status_class}" data-width="{width:.1f}"></div>
            </div>
        </div>
        """)
    return "\n".join(rows)


html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ML Error Dashboard</title>
    <link rel="stylesheet" href="../css/dashboard.css">
</head>
<body>
    <div class="page">
        <section class="hero fade-up">
            <h1>ML Error Dashboard</h1>
            <p>
                위치 구간별 오차를 시각적으로 확인하기 위한 독립 대시보드입니다.
                표뿐 아니라 구간별 막대그래프로도 성능 차이를 비교할 수 있도록 구성했습니다.
            </p>
        </section>

        <h2 class="section-title fade-up">요약 지표</h2>
        <section class="summary-grid">
            <div class="card fade-up">
                <h3>전체 평균 오차</h3>
                <div class="metric">{overall_avg:.2f} m</div>
                <div class="metric-sub">구간 평균 오차 기준</div>
            </div>

            <div class="card fade-up">
                <h3>최소 평균 오차</h3>
                <div class="metric">{min_avg:.2f} m</div>
                <div class="metric-sub">{best_zone['zone']} 구간이 가장 안정적</div>
            </div>

            <div class="card fade-up">
                <h3>최대 오차</h3>
                <div class="metric">{max_error:.2f} m</div>
                <div class="metric-sub">{worst_zone['zone']} 구간에서 가장 큼</div>
            </div>

            <div class="card fade-up">
                <h3>측정 포인트 수</h3>
                <div class="metric">{point_count}</div>
                <div class="metric-sub">현재 대시보드 기준</div>
            </div>
        </section>

        <h2 class="section-title fade-up">구간별 핵심 인사이트</h2>
        <section class="insight-grid">
            <div class="card fade-up">
                <h3>가장 안정적인 구간</h3>
                <div class="insight-main">{best_zone['zone']} 구간</div>
                <div class="metric-sub">평균 오차 {best_zone['avg_error']:.2f} m</div>
            </div>
            <div class="card fade-up">
                <h3>가장 개선이 필요한 구간</h3>
                <div class="insight-main">{worst_zone['zone']} 구간</div>
                <div class="metric-sub">평균 오차 {worst_zone['avg_error']:.2f} m</div>
            </div>
            <div class="card fade-up">
                <h3>변동성이 가장 큰 구간</h3>
                <div class="insight-main">{most_unstable_zone['zone']} 구간</div>
                <div class="metric-sub">표준편차 {most_unstable_zone['std_dev']:.2f}</div>
            </div>
        </section>

        <h2 class="section-title fade-up">구간별 오차 그래프</h2>
        <section class="chart-grid">
            <div class="chart-card fade-up">
                <h3>평균 오차 비교</h3>
                <p class="chart-sub">구간별 대표 오차 수준</p>
                {render_bar_rows("avg_error", max_avg_value, " m")}
            </div>

            <div class="chart-card fade-up">
                <h3>최대 오차 비교</h3>
                <p class="chart-sub">최악의 경우 얼마나 벗어나는지</p>
                {render_bar_rows("max_error", max_max_value, " m")}
            </div>

            <div class="chart-card fade-up">
                <h3>표준편차 비교</h3>
                <p class="chart-sub">구간별 오차의 흔들림 정도</p>
                {render_bar_rows("std_dev", max_std_value, "")}
            </div>
        </section>

        <h2 class="section-title fade-up">구간별 오차 표</h2>
        <section class="table-wrap fade-up">
            <table>
                <thead>
                    <tr>
                        <th>구간</th>
                        <th>평균 오차</th>
                        <th>최대 오차</th>
                        <th>표준편차</th>
                        <th>상태</th>
                    </tr>
                </thead>
                <tbody>
                    {render_table_rows()}
                </tbody>
            </table>
        </section>
    </div>

    <script src="../js/dashboard.js"></script>
</body>
</html>
"""

with open(output_file, "w", encoding="utf-8") as f:
    f.write(html)

print(f"Dashboard generated: {output_file}")