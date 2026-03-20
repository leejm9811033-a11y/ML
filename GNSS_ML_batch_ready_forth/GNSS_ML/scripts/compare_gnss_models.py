from __future__ import annotations

from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
IN_CSV = ROOT / 'data' / 'processed' / 'gnss_features_labeled.csv'
OUT_CSV = ROOT / 'results' / 'model_comparison.csv'
OUT_SUMMARY = ROOT / 'results' / 'model_comparison_summary.txt'

FEATURE_COLS = [
    'visible_sat_count',
    'used_sat_count',
    'strongest4_cn0_mean',
    'cn0_mean',
    'cn0_std',
    'valid_measurements',
    'pos_jump_mean_m',
]


def main() -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(IN_CSV)
    model_df = df[FEATURE_COLS + ['quality_label']].dropna().copy()

    X = model_df[FEATURE_COLS]
    y = model_df['quality_label']

    models = {
        'logreg': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(max_iter=3000, random_state=42)),
        ]),
        'svc': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', SVC(kernel='rbf', random_state=42)),
        ]),
        'rf': RandomForestClassifier(n_estimators=300, random_state=42),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []

    for name, model in models.items():
        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring=['accuracy', 'f1_macro'],
        )
        rows.append({
            'model': name,
            'accuracy_mean': scores['test_accuracy'].mean(),
            'accuracy_std': scores['test_accuracy'].std(),
            'f1_macro_mean': scores['test_f1_macro'].mean(),
            'f1_macro_std': scores['test_f1_macro'].std(),
            'n_samples': len(model_df),
            'class_balance': y.value_counts().to_dict(),
        })

    result_df = pd.DataFrame(rows).sort_values(['f1_macro_mean', 'accuracy_mean'], ascending=False)
    result_df.to_csv(OUT_CSV, index=False)

    best = result_df.iloc[0]
    summary = []
    summary.append('GNSSLogger 기반 1차 모델 비교 결과')
    summary.append(f'- 입력 샘플 수: {len(model_df)}')
    summary.append(f"- 클래스 분포: {y.value_counts().to_dict()}")
    summary.append(f"- 최고 모델: {best['model']}")
    summary.append(f"- Accuracy(mean±std): {best['accuracy_mean']:.4f} ± {best['accuracy_std']:.4f}")
    summary.append(f"- F1-macro(mean±std): {best['f1_macro_mean']:.4f} ± {best['f1_macro_std']:.4f}")
    summary.append('')
    summary.append('[주의] 현재 라벨은 Fix 정확도/점프량 기반 임시 라벨이며,')
    summary.append('실제 프로젝트 단계에서는 실험 환경/ground truth 기반 라벨로 교체하는 것이 바람직합니다.')

    OUT_SUMMARY.write_text('\n'.join(summary), encoding='utf-8')
    print(result_df)
    print('\n'.join(summary))


if __name__ == '__main__':
    main()
