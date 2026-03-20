from __future__ import annotations

from pathlib import Path
import math
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_LOG_DIR = ROOT / 'data' / 'raw_logs'
MANIFEST_CSV = ROOT / 'data' / 'metadata' / 'log_manifest.csv'
OUT_CSV = ROOT / 'data' / 'interim' / 'raw_gnss_windows.csv'
WINDOW_MS = 5000

RAW_COLS = [
    'Record','utcTimeMillis','TimeNanos','LeapSecond','TimeUncertaintyNanos','FullBiasNanos',
    'BiasNanos','BiasUncertaintyNanos','DriftNanosPerSecond','DriftUncertaintyNanosPerSecond',
    'HardwareClockDiscontinuityCount','Svid','TimeOffsetNanos','State','ReceivedSvTimeNanos',
    'ReceivedSvTimeUncertaintyNanos','Cn0DbHz','PseudorangeRateMetersPerSecond',
    'PseudorangeRateUncertaintyMetersPerSecond','AccumulatedDeltaRangeState',
    'AccumulatedDeltaRangeMeters','AccumulatedDeltaRangeUncertaintyMeters','CarrierFrequencyHz',
    'CarrierCycles','CarrierPhase','CarrierPhaseUncertainty','MultipathIndicator','SnrInDb',
    'ConstellationType','AgcDb','BasebandCn0DbHz','FullInterSignalBiasNanos',
    'FullInterSignalBiasUncertaintyNanos','SatelliteInterSignalBiasNanos',
    'SatelliteInterSignalBiasUncertaintyNanos','CodeType','ChipsetElapsedRealtimeNanos',
    'IsFullTracking','SvPositionEcefXMeters','SvPositionEcefYMeters','SvPositionEcefZMeters',
    'SvVelocityEcefXMetersPerSecond','SvVelocityEcefYMetersPerSecond',
    'SvVelocityEcefZMetersPerSecond','SvClockBiasMeters','SvClockDriftMetersPerSecond',
    'KlobucharAlpha0','KlobucharAlpha1','KlobucharAlpha2','KlobucharAlpha3','KlobucharBeta0',
    'KlobucharBeta1','KlobucharBeta2','KlobucharBeta3'
]

FIX_COLS = [
    'Record','Provider','LatitudeDegrees','LongitudeDegrees','AltitudeMeters','SpeedMps',
    'AccuracyMeters','BearingDegrees','UnixTimeMillis','SpeedAccuracyMps',
    'BearingAccuracyDegrees','elapsedRealtimeNanos','VerticalAccuracyMeters','MockLocation',
    'NumberOfUsedSignals','VerticalSpeedAccuracyMps','SolutionType'
]


def top4_mean(series: pd.Series) -> float:
    values = series.dropna().sort_values(ascending=False).head(4)
    return float(values.mean()) if len(values) else np.nan


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def parse_gnsslogger(log_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_rows: list[list[str]] = []
    fix_rows: list[list[str]] = []

    with log_path.open('r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split(',')
            if parts[0] == 'Raw':
                raw_rows.append(parts)
            elif parts[0] == 'Fix':
                fix_rows.append(parts)

    raw_df = pd.DataFrame(raw_rows, columns=RAW_COLS)
    fix_df = pd.DataFrame(fix_rows, columns=FIX_COLS)

    numeric_raw_cols = ['utcTimeMillis', 'Svid', 'Cn0DbHz', 'BasebandCn0DbHz', 'State', 'ConstellationType']
    numeric_fix_cols = ['UnixTimeMillis', 'LatitudeDegrees', 'LongitudeDegrees', 'AccuracyMeters']

    for col in numeric_raw_cols:
        raw_df[col] = pd.to_numeric(raw_df[col], errors='coerce')
    for col in numeric_fix_cols:
        fix_df[col] = pd.to_numeric(fix_df[col], errors='coerce')

    raw_df = raw_df.dropna(subset=['utcTimeMillis'])
    fix_df = fix_df.dropna(subset=['UnixTimeMillis', 'LatitudeDegrees', 'LongitudeDegrees'])
    return raw_df, fix_df


def build_windows(raw_df: pd.DataFrame, fix_df: pd.DataFrame, window_ms: int = WINDOW_MS) -> pd.DataFrame:
    start_ms = int(raw_df['utcTimeMillis'].min())

    epoch_df = raw_df.groupby('utcTimeMillis').agg(
        visible_sat_count=('Svid', lambda s: int(s.nunique())),
        cn0_mean=('Cn0DbHz', 'mean'),
        cn0_std=('Cn0DbHz', 'std'),
        strongest4_cn0_mean=('Cn0DbHz', top4_mean),
        valid_measurements=('Cn0DbHz', lambda s: int(s.notna().sum())),
        used_sat_count=('Cn0DbHz', lambda s: int((s.fillna(-1) >= 18).sum())),
    ).reset_index()
    epoch_df['window_id'] = ((epoch_df['utcTimeMillis'] - start_ms) // window_ms).astype(int)

    window_df = epoch_df.groupby('window_id').agg(
        window_start_utc_ms=('utcTimeMillis', 'min'),
        window_end_utc_ms=('utcTimeMillis', 'max'),
        visible_sat_count=('visible_sat_count', 'mean'),
        used_sat_count=('used_sat_count', 'mean'),
        strongest4_cn0_mean=('strongest4_cn0_mean', 'mean'),
        cn0_mean=('cn0_mean', 'mean'),
        cn0_std=('cn0_std', 'mean'),
        valid_measurements=('valid_measurements', 'mean'),
        epoch_count=('utcTimeMillis', 'count'),
    ).reset_index()

    fix_df = fix_df.sort_values('UnixTimeMillis').copy()
    jumps = [np.nan]
    for i in range(1, len(fix_df)):
        jumps.append(
            haversine_m(
                float(fix_df.iloc[i - 1]['LatitudeDegrees']),
                float(fix_df.iloc[i - 1]['LongitudeDegrees']),
                float(fix_df.iloc[i]['LatitudeDegrees']),
                float(fix_df.iloc[i]['LongitudeDegrees']),
            )
        )
    fix_df['pos_jump_m'] = jumps
    fix_df['window_id'] = ((fix_df['UnixTimeMillis'] - start_ms) // window_ms).astype(int)

    fix_window_df = fix_df.groupby('window_id').agg(
        fix_count=('UnixTimeMillis', 'count'),
        fix_accuracy_mean_m=('AccuracyMeters', 'mean'),
        fix_accuracy_median_m=('AccuracyMeters', 'median'),
        pos_jump_mean_m=('pos_jump_m', 'mean'),
        latitude_mean=('LatitudeDegrees', 'mean'),
        longitude_mean=('LongitudeDegrees', 'mean'),
    ).reset_index()

    merged = window_df.merge(fix_window_df, on='window_id', how='left')
    return merged


def load_manifest() -> pd.DataFrame:
    if not MANIFEST_CSV.exists():
        raise FileNotFoundError(f'Manifest not found: {MANIFEST_CSV}')

    manifest_df = pd.read_csv(MANIFEST_CSV)
    required_cols = ['log_id', 'txt_file', 'session_label']
    missing = [c for c in required_cols if c not in manifest_df.columns]
    if missing:
        raise ValueError(f'Manifest is missing required columns: {missing}')

    if 'use_for_training' not in manifest_df.columns:
        manifest_df['use_for_training'] = 1

    manifest_df = manifest_df[manifest_df['use_for_training'].fillna(1).astype(int) == 1].copy()
    if manifest_df.empty:
        raise ValueError('No rows enabled for training in log_manifest.csv')
    return manifest_df


def build_all_logs() -> pd.DataFrame:
    manifest_df = load_manifest()
    all_windows: list[pd.DataFrame] = []

    for _, row in manifest_df.iterrows():
        log_path = RAW_LOG_DIR / str(row['txt_file'])
        if not log_path.exists():
            print(f'[WARN] missing raw log: {log_path.name}')
            continue

        raw_df, fix_df = parse_gnsslogger(log_path)
        if raw_df.empty:
            print(f'[WARN] empty raw data: {log_path.name}')
            continue

        window_df = build_windows(raw_df, fix_df, WINDOW_MS)
        window_df.insert(0, 'log_id', row['log_id'])
        window_df.insert(1, 'txt_file', row['txt_file'])
        window_df.insert(2, 'session_label', row.get('session_label', 'unknown'))
        window_df.insert(3, 'device_position', row.get('device_position', 'unknown'))
        window_df.insert(4, 'cover_condition', row.get('cover_condition', 'unknown'))
        window_df.insert(5, 'motion', row.get('motion', 'unknown'))
        window_df.insert(6, 'note', row.get('note', ''))
        all_windows.append(window_df)
        print(f'[OK] {log_path.name}: {len(window_df)} windows')

    if not all_windows:
        raise ValueError('No usable logs were processed.')

    return pd.concat(all_windows, ignore_index=True)


def main() -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    window_df = build_all_logs()
    window_df.to_csv(OUT_CSV, index=False)
    print(f'Saved: {OUT_CSV}')
    print(window_df[['log_id', 'session_label', 'window_id']].head())


if __name__ == '__main__':
    main()
