from __future__ import annotations

from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
IN_CSV = ROOT / 'data' / 'processed' / 'gnss_features_labeled.csv'
RESULTS = ROOT / 'results'


def make_bar_chart(df: pd.DataFrame, category_col: str, out_png: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(df[category_col].astype(str), df['stable_ratio'])
    ax.set_ylim(0, 1)
    ax.set_ylabel('Stable Ratio')
    ax.set_xlabel(category_col)
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=20, ha='right')

    for i, row in df.reset_index(drop=True).iterrows():
        ax.text(
            i,
            min(row['stable_ratio'] + 0.02, 0.98),
            f"{row['stable_ratio']:.2f}\n({int(row['stable_count'])}/{int(row['n_windows'])})",
            ha='center',
            va='bottom',
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(out_png, dpi=180, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(IN_CSV)
    for col in ['session_label', 'log_id', 'quality_label']:
        if col in df.columns:
            df[col] = df[col].fillna('unknown')

    session_summary = (
        df.groupby('session_label', dropna=False)
        .agg(
            n_windows=('quality_label', 'size'),
            stable_count=('quality_label', lambda s: (s == 'stable').sum()),
            unstable_count=('quality_label', lambda s: (s == 'unstable').sum()),
        )
        .reset_index()
    )
    session_summary['stable_ratio'] = session_summary['stable_count'] / session_summary['n_windows']
    session_summary = session_summary.sort_values(['stable_ratio', 'n_windows'], ascending=[False, False])
    session_summary.to_csv(RESULTS / 'session_label_stable_ratio.csv', index=False, encoding='utf-8-sig')
    make_bar_chart(session_summary, 'session_label', RESULTS / 'session_label_stable_ratio.png', 'Stable Ratio by Session Label')

    log_summary = (
        df.groupby('log_id', dropna=False)
        .agg(
            session_label=('session_label', 'first'),
            n_windows=('quality_label', 'size'),
            stable_count=('quality_label', lambda s: (s == 'stable').sum()),
            unstable_count=('quality_label', lambda s: (s == 'unstable').sum()),
        )
        .reset_index()
    )
    log_summary['stable_ratio'] = log_summary['stable_count'] / log_summary['n_windows']
    log_summary = log_summary.sort_values(['stable_ratio', 'n_windows'], ascending=[False, False])
    log_summary.to_csv(RESULTS / 'log_id_stable_ratio.csv', index=False, encoding='utf-8-sig')
    make_bar_chart(log_summary, 'log_id', RESULTS / 'log_id_stable_ratio.png', 'Stable Ratio by Log ID')

    map_cols = [
        'log_id',
        'session_label',
        'window_id',
        'quality_label',
        'fix_accuracy_median_m',
        'cn0_mean',
        'latitude_mean',
        'longitude_mean',
    ]
    map_df = df[map_cols].dropna(subset=['latitude_mean', 'longitude_mean']).reset_index(drop=True)
    map_df.to_csv(RESULTS / 'gnss_window_points_for_map.csv', index=False, encoding='utf-8-sig')

    points = []
    for _, row in map_df.iterrows():
        points.append({
            'log_id': str(row['log_id']),
            'session_label': str(row['session_label']),
            'window_id': int(row['window_id']) if pd.notna(row['window_id']) else None,
            'quality_label': str(row['quality_label']),
            'fix_accuracy_median_m': None if pd.isna(row['fix_accuracy_median_m']) else float(row['fix_accuracy_median_m']),
            'cn0_mean': None if pd.isna(row['cn0_mean']) else float(row['cn0_mean']),
            'lat': float(row['latitude_mean']),
            'lng': float(row['longitude_mean']),
        })

    (RESULTS / 'gnss_window_points_for_map.json').write_text(
        json.dumps(points, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    center_lat = map_df['latitude_mean'].mean() if len(map_df) else 37.5665
    center_lng = map_df['longitude_mean'].mean() if len(map_df) else 126.9780

    html_text = f"""<!DOCTYPE html>
<html lang="ko"> 
<head>
  <meta charset="UTF-8"> 
  <meta http-equiv="X-UA-Compatible" content="IE=edge"> 
  <meta name="viewport" content="width=device-width, initial-scale=1.0"> 
  <title>GNSS Window Map</title>
  <script type="text/javascript" src="https://oapi.map.naver.com/openapi/v3/maps.js?ncpClientId=YOUR_CLIENT_ID"></script>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 0; }}
    #topbar {{ padding: 12px 16px; border-bottom: 1px solid #ddd; background: #fafafa; }}
    #map {{ width: 100%; height: calc(100vh - 86px); }}
    .legend {{ display: inline-flex; gap: 14px; align-items: center; margin-left: 8px; flex-wrap: wrap; }}
    .dot {{ width: 12px; height: 12px; border-radius: 999px; display: inline-block; border: 1px solid #333; }}
    .stable {{ background: #2ecc71; }}
    .unstable {{ background: #e74c3c; }}
    .marker-dot {{ width: 14px; height: 14px; border-radius: 999px; border: 2px solid white; box-shadow: 0 0 0 1px rgba(0,0,0,0.35); }}
    .marker-stable {{ background: #2ecc71; }}
    .marker-unstable {{ background: #e74c3c; }}
    .note {{ color: #555; font-size: 13px; line-height: 1.45; }}
    code {{ background:#f3f3f3; padding: 1px 5px; border-radius: 4px; }}
  </style>
</head>
<body>
  <div id="topbar"> 
    <div><strong>GNSS Window Map</strong></div>
    <div class="note">이 파일을 쓰려면 <code>YOUR_CLIENT_ID</code>를 네이버 지도 API의 <code>ncpClientId</code>로 바꾸고, 해당 HTML을 여는 URL 또는 파일 경로가 등록 조건에 맞아야 합니다.</div>
    <div class="legend"> 
      <span><span class="dot stable"></span> stable</span>
      <span><span class="dot unstable"></span> unstable</span>
    </div>
  </div>
  <div id="map"></div>
  <script>
    const points = {json.dumps(points, ensure_ascii=False)};
    const center = new naver.maps.LatLng({center_lat:.7f}, {center_lng:.7f});
    const map = new naver.maps.Map('map', {{ center, zoom: 17 }});
    const bounds = new naver.maps.LatLngBounds();
    const infoWindow = new naver.maps.InfoWindow({{ borderWidth: 1, anchorSize: new naver.maps.Size(10, 10) }});

    function markerHtml(label) {{
      const cls = label === 'stable' ? 'marker-stable' : 'marker-unstable';
      return `<div class="marker-dot ${{cls}}"></div>`;
    }}

    points.forEach((p) => {{
      const pos = new naver.maps.LatLng(p.lat, p.lng);
      bounds.extend(pos);
      const marker = new naver.maps.Marker({{
        map: map,
        position: pos,
        title: `${{p.log_id}} / window ${{p.window_id}}`,
        icon: {{ content: markerHtml(p.quality_label) }}
      }});
      const content = `
        <div style="padding:10px;min-width:220px;line-height:1.45;"> 
          <div><strong>${{p.log_id}}</strong></div>
          <div>session: ${{p.session_label}}</div>
          <div>window_id: ${{p.window_id}}</div>
          <div>quality: ${{p.quality_label}}</div>
          <div>fix_accuracy_median_m: ${{p.fix_accuracy_median_m ?? 'NaN'}}</div>
          <div>cn0_mean: ${{p.cn0_mean ?? 'NaN'}}</div>
          <div>lat,lng: ${{p.lat.toFixed(6)}}, ${{p.lng.toFixed(6)}}</div>
        </div>`;
      naver.maps.Event.addListener(marker, 'click', function() {{
        infoWindow.setContent(content);
        infoWindow.open(map, marker);
      }});
    }});

    if (points.length > 1) {{
      map.fitBounds(bounds, {{ top: 40, right: 40, bottom: 40, left: 40 }});
    }}
  </script>
</body>
</html>
"""
    (RESULTS / 'naver_gnss_windows_map.html').write_text(html_text, encoding='utf-8')

    print('Saved:', RESULTS / 'session_label_stable_ratio.csv')
    print('Saved:', RESULTS / 'session_label_stable_ratio.png')
    print('Saved:', RESULTS / 'log_id_stable_ratio.csv')
    print('Saved:', RESULTS / 'log_id_stable_ratio.png')
    print('Saved:', RESULTS / 'gnss_window_points_for_map.csv')
    print('Saved:', RESULTS / 'gnss_window_points_for_map.json')
    print('Saved:', RESULTS / 'naver_gnss_windows_map.html')


if __name__ == '__main__':
    main()
