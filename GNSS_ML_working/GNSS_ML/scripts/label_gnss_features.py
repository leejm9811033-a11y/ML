from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN_CSV = ROOT / 'data' / 'interim' / 'raw_gnss_windows.csv'
OUT_CSV = ROOT / 'data' / 'processed' / 'gnss_features_labeled.csv'


def main() -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(IN_CSV)

    # 임시 라벨 규칙:
    # - Fix 정확도 중앙값 <= 8m
    # - 같은 윈도우 내 평균 위치 점프량 <= 10m
    # 추후 ground truth 또는 실험 조건 기반 라벨로 교체하는 것을 권장
    df['quality_label'] = np.where(
        (df['fix_accuracy_median_m'].fillna(999) <= 8) &
        (df['pos_jump_mean_m'].fillna(999) <= 10),
        'stable',
        'unstable'
    )

    df.to_csv(OUT_CSV, index=False)
    print(f'Saved: {OUT_CSV}')
    print(df['quality_label'].value_counts(dropna=False))


if __name__ == '__main__':
    main()
