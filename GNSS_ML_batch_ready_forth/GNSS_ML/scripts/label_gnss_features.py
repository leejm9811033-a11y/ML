from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN_CSV = ROOT / 'data' / 'interim' / 'raw_gnss_windows.csv'
OUT_CSV = ROOT / 'data' / 'processed' / 'gnss_features_labeled.csv'
SESSION_SUMMARY_CSV = ROOT / 'results' / 'quality_by_session_label.csv'
CONDITION_SUMMARY_CSV = ROOT / 'results' / 'quality_by_condition.csv'
OUT_SUMMARY = ROOT / 'results' / 'condition_comparison_summary.txt'

STABLE_FIX_ACC_THRESHOLD_M = 8.0
STABLE_POS_JUMP_THRESHOLD_M = 10.0


def attach_quality_labels(df: pd.DataFrame) -> pd.DataFrame:
    labeled = df.copy()

    labeled['quality_label'] = np.where(
        (labeled['fix_accuracy_median_m'].fillna(999) <= STABLE_FIX_ACC_THRESHOLD_M) &
        (labeled['pos_jump_mean_m'].fillna(999) <= STABLE_POS_JUMP_THRESHOLD_M),
        'stable',
        'unstable'
    )

    labeled['quality_rule_fix_ok'] = labeled['fix_accuracy_median_m'].fillna(999) <= STABLE_FIX_ACC_THRESHOLD_M
    labeled['quality_rule_jump_ok'] = labeled['pos_jump_mean_m'].fillna(999) <= STABLE_POS_JUMP_THRESHOLD_M

    labeled['quality_reason'] = np.select(
        [
            labeled['quality_rule_fix_ok'] & labeled['quality_rule_jump_ok'],
            (~labeled['quality_rule_fix_ok']) & labeled['quality_rule_jump_ok'],
            labeled['quality_rule_fix_ok'] & (~labeled['quality_rule_jump_ok']),
        ],
        [
            'good_fix_and_jump',
            'poor_fix_accuracy',
            'large_position_jump',
        ],
        default='poor_fix_and_jump'
    )

    labeled['condition_label'] = labeled['session_label'].fillna('unknown')
    labeled['condition_key'] = (
        labeled['session_label'].fillna('unknown').astype(str)
        + ' | pos=' + labeled.get('device_position', pd.Series(index=labeled.index, dtype=object)).fillna('unknown').astype(str)
        + ' | cover=' + labeled.get('cover_condition', pd.Series(index=labeled.index, dtype=object)).fillna('unknown').astype(str)
        + ' | motion=' + labeled.get('motion', pd.Series(index=labeled.index, dtype=object)).fillna('unknown').astype(str)
    )

    return labeled


def build_group_summary(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    if group_col not in df.columns:
        return pd.DataFrame()

    grouped = df.groupby(group_col, dropna=False)
    summary = grouped.agg(
        n_windows=('window_id', 'count'),
        n_logs=('log_id', 'nunique'),
        stable_count=('quality_label', lambda s: int((s == 'stable').sum())),
        unstable_count=('quality_label', lambda s: int((s == 'unstable').sum())),
        stable_ratio=('quality_label', lambda s: float((s == 'stable').mean())),
        mean_fix_accuracy_m=('fix_accuracy_median_m', 'mean'),
        mean_pos_jump_m=('pos_jump_mean_m', 'mean'),
        mean_cn0=('cn0_mean', 'mean'),
        mean_top4_cn0=('strongest4_cn0_mean', 'mean'),
        mean_visible_sat=('visible_sat_count', 'mean'),
        mean_used_sat=('used_sat_count', 'mean'),
    ).reset_index()

    summary = summary.sort_values(
        by=['stable_ratio', 'mean_fix_accuracy_m', 'mean_cn0'],
        ascending=[False, True, False],
        na_position='last'
    )
    return summary


def build_text_summary(session_summary: pd.DataFrame, condition_summary: pd.DataFrame, total_df: pd.DataFrame) -> str:
    lines: list[str] = []
    lines.append('GNSSLogger 품질 라벨링 및 조건 비교 요약')
    lines.append(f"- 전체 윈도우 수: {len(total_df)}")
    lines.append(f"- quality_label 분포: {total_df['quality_label'].value_counts().to_dict()}")
    lines.append(f"- session_label 종류 수: {total_df['session_label'].nunique(dropna=True)}")
    lines.append('')
    lines.append('[라벨 규칙]')
    lines.append(f'- stable 조건: fix_accuracy_median_m <= {STABLE_FIX_ACC_THRESHOLD_M:.1f}m AND pos_jump_mean_m <= {STABLE_POS_JUMP_THRESHOLD_M:.1f}m')
    lines.append('')

    if not session_summary.empty:
        best_session = session_summary.iloc[0]
        worst_session = session_summary.sort_values(
            by=['stable_ratio', 'mean_fix_accuracy_m', 'mean_cn0'],
            ascending=[True, False, True],
            na_position='last'
        ).iloc[0]
        lines.append('[session_label 기준 비교]')
        lines.append(
            f"- 가장 안정적인 session: {best_session['session_label']} "
            f"(stable_ratio={best_session['stable_ratio']:.3f}, n_windows={int(best_session['n_windows'])})"
        )
        lines.append(
            f"- 가장 불안정한 session: {worst_session['session_label']} "
            f"(stable_ratio={worst_session['stable_ratio']:.3f}, n_windows={int(worst_session['n_windows'])})"
        )
        lines.append('')

    if not condition_summary.empty:
        top_n = min(5, len(condition_summary))
        lines.append('[condition_key 상위 요약]')
        for _, row in condition_summary.head(top_n).iterrows():
            lines.append(
                f"- {row['condition_key']}: stable_ratio={row['stable_ratio']:.3f}, "
                f"mean_fix_accuracy_m={row['mean_fix_accuracy_m']:.2f}, mean_cn0={row['mean_cn0']:.2f}"
            )
        lines.append('')

    lines.append('[주의]')
    lines.append('- quality_label은 아직 임시 규칙 기반 라벨이다.')
    lines.append('- session_label은 실험자가 부여한 조건 라벨이므로, manifest.csv를 일관되게 작성해야 비교가 의미 있다.')
    return '\n'.join(lines)


def main() -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    SESSION_SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(IN_CSV)
    labeled_df = attach_quality_labels(df)

    labeled_df.to_csv(OUT_CSV, index=False)

    session_summary = build_group_summary(labeled_df, 'session_label')
    if not session_summary.empty:
        session_summary.to_csv(SESSION_SUMMARY_CSV, index=False)

    condition_summary = build_group_summary(labeled_df, 'condition_key')
    if not condition_summary.empty:
        condition_summary.to_csv(CONDITION_SUMMARY_CSV, index=False)

    summary_text = build_text_summary(session_summary, condition_summary, labeled_df)
    OUT_SUMMARY.write_text(summary_text, encoding='utf-8')

    print(f'Saved: {OUT_CSV}')
    print(labeled_df['quality_label'].value_counts(dropna=False))
    if not session_summary.empty:
        print('\n[session_label summary]')
        print(session_summary.head())
    if not condition_summary.empty:
        print('\n[condition_key summary]')
        print(condition_summary.head())
    print('\n' + summary_text)


if __name__ == '__main__':
    main()
