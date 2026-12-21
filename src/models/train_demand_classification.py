# -*- coding: UTF-8 -*-

"""
3時間区分・2,000mグリッド単位の救急需要発生分類モデルを学習する。
"""

import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from pyproj import Transformer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.constants import OUTPUT_DIRECTORY_PATH


# ============================================================
# 定数
# ============================================================

INPUT_FILE_PATH = OUTPUT_DIRECTORY_PATH / 'data/dispatches.csv'
AVM_DIRECTORY_PATH = OUTPUT_DIRECTORY_PATH / 'data/avm/normalized'
MODEL_OUTPUT_DIRECTORY_PATH = (
    OUTPUT_DIRECTORY_PATH / 'models/demand_occurrence_3h_2000m'
)

ENCODING = 'utf-8-sig'

RECEIVED_AT = '通報時刻'
LATITUDE = '緯度'
LONGITUDE = '経度'

GRID_SIZE = 2000
TIME_PERIOD_HOURS = 3
PERIODS_PER_DAY = 24 // TIME_PERIOD_HOURS

GEOGRAPHIC_CRS = 'EPSG:4326'
PROJECTED_CRS = 'EPSG:6675'

TEST_RATIO = 0.2
RANDOM_STATE = 42
CLASSIFICATION_THRESHOLD = 0.5


# ============================================================
# AVMデータ収集日の取得
# ============================================================

def get_available_dates(
    avm_directory_path: Path,
) -> set:
    """
    正規化済みAVM CSVファイルのファイル名から収集日を取得する。

    :param avm_directory_path: 正規化済みAVMデータのディレクトリ
    :return: AVMデータが存在する日付の集合
    """

    available_dates = set()

    for file_path in avm_directory_path.rglob('*.csv'):
        match = re.search(r'(\d{8})', file_path.stem)

        if match is None:
            continue

        try:
            date = pd.to_datetime(
                match.group(1),
                format='%Y%m%d',
                errors='raise',
            ).date()
        except ValueError:
            continue

        available_dates.add(date)

    if not available_dates:
        raise ValueError(
            f'AVMデータの日付を取得できません: {avm_directory_path}'
        )

    return available_dates


# ============================================================
# 学習データ作成
# ============================================================

def create_demand_dataset(
    input_file_path: Path,
    avm_directory_path: Path,
) -> pd.DataFrame:
    """
    3時間区分・2,000mグリッド単位の分類用データセットを作成する。

    AVMファイルが存在する日のみを有効な観測日として扱う。
    観測日に出動がなかったグリッド・時間帯は0件で補完する。

    :param input_file_path: 救急出動データのCSVファイルパス
    :param avm_directory_path: 正規化済みAVMデータのディレクトリ
    :return: 分類モデル用データセット
    """

    print('AVMデータの収集日を確認しています...')

    available_dates = get_available_dates(avm_directory_path)

    print(f'AVM収集日数: {len(available_dates):,}日')
    print('救急出動データを読み込んでいます...')

    dispatches = pd.read_csv(
        input_file_path,
        encoding=ENCODING,
    )

    required_columns = [
        RECEIVED_AT,
        LATITUDE,
        LONGITUDE,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in dispatches.columns
    ]

    if missing_columns:
        raise ValueError(
            f'必要なカラムが存在しません: {missing_columns}'
        )

    dispatches[RECEIVED_AT] = pd.to_datetime(
        dispatches[RECEIVED_AT],
        errors='coerce',
    )

    dispatches[LATITUDE] = pd.to_numeric(
        dispatches[LATITUDE],
        errors='coerce',
    )

    dispatches[LONGITUDE] = pd.to_numeric(
        dispatches[LONGITUDE],
        errors='coerce',
    )

    dispatches = dispatches.dropna(
        subset=[
            RECEIVED_AT,
            LATITUDE,
            LONGITUDE,
        ]
    ).copy()

    dispatches = dispatches[
        dispatches[RECEIVED_AT].dt.date.isin(available_dates)
    ].copy()

    if dispatches.empty:
        raise ValueError(
            'AVM収集日と一致する有効な救急出動データがありません。'
        )

    print(f'有効な救急出動件数: {len(dispatches):,}件')

    transformer = Transformer.from_crs(
        GEOGRAPHIC_CRS,
        PROJECTED_CRS,
        always_xy=True,
    )

    x_coordinates, y_coordinates = transformer.transform(
        dispatches[LONGITUDE].to_numpy(),
        dispatches[LATITUDE].to_numpy(),
    )

    grid_x = np.floor(
        np.asarray(x_coordinates) / GRID_SIZE
    ).astype('int64')

    grid_y = np.floor(
        np.asarray(y_coordinates) / GRID_SIZE
    ).astype('int64')

    dispatches['グリッドID'] = [
        f'G_{x}_{y}'
        for x, y in zip(grid_x, grid_y)
    ]

    dispatches['時間区分'] = (
        dispatches[RECEIVED_AT]
        .dt.floor(f'{TIME_PERIOD_HOURS}h')
    )

    demand = (
        dispatches
        .groupby(
            ['グリッドID', '時間区分'],
            observed=True,
        )
        .size()
        .rename('出動件数')
        .reset_index()
    )

    grid_ids = sorted(
        dispatches['グリッドID'].unique().tolist()
    )

    first_date = min(available_dates)
    last_date = max(available_dates)

    all_periods = pd.date_range(
        start=pd.Timestamp(first_date),
        end=(
            pd.Timestamp(last_date)
            + pd.Timedelta(hours=24 - TIME_PERIOD_HOURS)
        ),
        freq=f'{TIME_PERIOD_HOURS}h',
    )

    print('グリッド・時間区分のデータを作成しています...')

    panel = pd.MultiIndex.from_product(
        [grid_ids, all_periods],
        names=['グリッドID', '時間区分'],
    ).to_frame(index=False)

    panel = panel.merge(
        demand,
        on=['グリッドID', '時間区分'],
        how='left',
    )

    observed_mask = panel['時間区分'].dt.date.isin(
        available_dates
    )

    panel.loc[observed_mask, '出動件数'] = (
        panel.loc[observed_mask, '出動件数'].fillna(0)
    )

    panel['観測可能'] = observed_mask

    panel = panel.sort_values(
        ['グリッドID', '時間区分']
    ).reset_index(drop=True)

    # 時間に関する特徴量
    timestamps = panel['時間区分']

    panel['月'] = timestamps.dt.month
    panel['曜日'] = timestamps.dt.dayofweek
    panel['時間'] = timestamps.dt.hour
    panel['土日'] = (
        timestamps.dt.dayofweek >= 5
    ).astype('int8')

    panel['月_sin'] = np.sin(
        2 * np.pi * (panel['月'] - 1) / 12
    )
    panel['月_cos'] = np.cos(
        2 * np.pi * (panel['月'] - 1) / 12
    )

    panel['曜日_sin'] = np.sin(
        2 * np.pi * panel['曜日'] / 7
    )
    panel['曜日_cos'] = np.cos(
        2 * np.pi * panel['曜日'] / 7
    )

    period_number = (
        panel['時間'] // TIME_PERIOD_HOURS
    )

    panel['時間区分_sin'] = np.sin(
        2 * np.pi * period_number / PERIODS_PER_DAY
    )
    panel['時間区分_cos'] = np.cos(
        2 * np.pi * period_number / PERIODS_PER_DAY
    )

    # 過去の出動件数に関する特徴量
    grouped_demand = panel.groupby(
        'グリッドID',
        sort=False,
    )['出動件数']

    panel['出動件数_lag_1'] = grouped_demand.shift(1)
    panel['出動件数_lag_8'] = grouped_demand.shift(8)
    panel['出動件数_lag_56'] = grouped_demand.shift(56)

    panel['出動件数_mean_8'] = (
        panel
        .groupby('グリッドID', sort=False)['出動件数']
        .transform(
            lambda values: (
                values
                .shift(1)
                .rolling(
                    window=8,
                    min_periods=8,
                )
                .mean()
            )
        )
    )

    dataset = panel.loc[
        panel['観測可能']
    ].copy()

    dataset = dataset.dropna(
        subset=['出動件数']
    )

    dataset['需要発生'] = (
        dataset['出動件数'] > 0
    ).astype('int8')

    dataset['グリッドID'] = (
        dataset['グリッドID'].astype('category')
    )

    dataset = dataset.reset_index(drop=True)

    if dataset.empty:
        raise ValueError('学習データを作成できませんでした。')

    positive_count = int(dataset['需要発生'].sum())
    negative_count = int(len(dataset) - positive_count)

    print(f'学習データ件数: {len(dataset):,}件')
    print(f'グリッド数: {len(grid_ids):,}個')
    print(f'需要発生あり: {positive_count:,}件')
    print(f'需要発生なし: {negative_count:,}件')
    print(f'需要発生率: {positive_count / len(dataset):.2%}')

    return dataset


# ============================================================
# 学習・評価
# ============================================================

def train_demand_model(
    dataset: pd.DataFrame,
    output_directory_path: Path,
) -> None:
    """
    LightGBMで救急需要発生分類モデルを学習・評価する。

    時系列順に学習データとテストデータを分割する。
    分類しきい値はテストデータで調整せず、0.5に固定する。

    :param dataset: 学習用データ
    :param output_directory_path: モデル出力ディレクトリ
    """

    feature_columns = [
        'グリッドID',
        '月',
        '曜日',
        '時間',
        '土日',
        '月_sin',
        '月_cos',
        '曜日_sin',
        '曜日_cos',
        '時間区分_sin',
        '時間区分_cos',
        '出動件数_lag_1',
        '出動件数_lag_8',
        '出動件数_lag_56',
        '出動件数_mean_8',
    ]

    target_column = '需要発生'

    unique_periods = np.sort(
        dataset['時間区分'].unique()
    )

    if len(unique_periods) < 2:
        raise ValueError(
            '学習・テストに分割できるだけの期間がありません。'
        )

    split_index = int(
        len(unique_periods) * (1 - TEST_RATIO)
    )

    split_index = min(
        max(split_index, 1),
        len(unique_periods) - 1,
    )

    split_time = unique_periods[split_index]

    train_data = dataset[
        dataset['時間区分'] < split_time
    ].copy()

    test_data = dataset[
        dataset['時間区分'] >= split_time
    ].copy()

    if train_data.empty or test_data.empty:
        raise ValueError(
            '学習データまたはテストデータが空です。'
        )

    if train_data[target_column].nunique() < 2:
        raise ValueError(
            '学習データに需要発生あり・なしの両クラスが必要です。'
        )

    x_train = train_data[feature_columns]
    y_train = train_data[target_column]

    x_test = test_data[feature_columns]
    y_test = test_data[target_column]

    print('\n学習データ:')
    print(f'  件数: {len(train_data):,}件')
    print(
        f'  期間: {train_data["時間区分"].min()} ～ '
        f'{train_data["時間区分"].max()}'
    )
    print(f'  需要発生率: {y_train.mean():.2%}')

    print('\nテストデータ:')
    print(f'  件数: {len(test_data):,}件')
    print(
        f'  期間: {test_data["時間区分"].min()} ～ '
        f'{test_data["時間区分"].max()}'
    )
    print(f'  需要発生率: {y_test.mean():.2%}')

    print('\nLightGBM分類モデルを学習しています...')

    model = LGBMClassifier(
        objective='binary',
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )

    model.fit(
        x_train,
        y_train,
        categorical_feature=['グリッドID'],
    )

    probabilities = model.predict_proba(x_test)[:, 1]

    predictions = (
        probabilities >= CLASSIFICATION_THRESHOLD
    ).astype('int8')

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0,
    )
    recall = recall_score(
        y_test,
        predictions,
        zero_division=0,
    )
    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0,
    )
    accuracy = accuracy_score(
        y_test,
        predictions,
    )
    pr_auc = average_precision_score(
        y_test,
        probabilities,
    )

    if y_test.nunique() == 2:
        roc_auc = roc_auc_score(
            y_test,
            probabilities,
        )
    else:
        roc_auc = None

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    ).ravel()

    print('\n評価結果:')
    print(f'  Threshold : {CLASSIFICATION_THRESHOLD:.2f}')
    print(f'  Accuracy  : {accuracy:.4f}')
    print(f'  Precision : {precision:.4f}')
    print(f'  Recall    : {recall:.4f}')
    print(f'  F1-score  : {f1:.4f}')
    print(f'  PR-AUC    : {pr_auc:.4f}')
    print(
        f'  ROC-AUC   : {roc_auc:.4f}'
        if roc_auc is not None
        else '  ROC-AUC   : 算出不可'
    )

    print('\n混同行列:')
    print(f'  True Negative : {tn:,}')
    print(f'  False Positive: {fp:,}')
    print(f'  False Negative: {fn:,}')
    print(f'  True Positive : {tp:,}')

    # 24時間前の同じ時間区分を使った単純な分類基準
    baseline_mask = test_data['出動件数_lag_8'].notna()

    if baseline_mask.any():
        baseline_actual = y_test.loc[baseline_mask]
        baseline_predictions = (
            test_data.loc[
                baseline_mask,
                '出動件数_lag_8',
            ] > 0
        ).astype('int8')

        baseline_precision = precision_score(
            baseline_actual,
            baseline_predictions,
            zero_division=0,
        )
        baseline_recall = recall_score(
            baseline_actual,
            baseline_predictions,
            zero_division=0,
        )
        baseline_f1 = f1_score(
            baseline_actual,
            baseline_predictions,
            zero_division=0,
        )

        print('\n24時間前を使った単純基準:')
        print(f'  Precision: {baseline_precision:.4f}')
        print(f'  Recall   : {baseline_recall:.4f}')
        print(f'  F1-score : {baseline_f1:.4f}')
    else:
        baseline_precision = None
        baseline_recall = None
        baseline_f1 = None
        print('\n24時間前を使った単純基準: 算出できません')

    output_directory_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        model,
        output_directory_path / 'classification_model.joblib',
    )

    feature_importance = pd.DataFrame({
        '特徴量': feature_columns,
        '重要度': model.feature_importances_,
    }).sort_values(
        '重要度',
        ascending=False,
    )

    feature_importance.to_csv(
        output_directory_path / 'feature_importance.csv',
        index=False,
        encoding=ENCODING,
    )

    predictions_data = test_data[
        ['時間区分', 'グリッドID', '出動件数', target_column]
    ].copy()

    predictions_data = predictions_data.rename(
        columns={
            '出動件数': '実測出動件数',
            target_column: '実測需要発生',
        }
    )

    predictions_data['需要発生確率'] = probabilities
    predictions_data['需要発生予測'] = predictions

    predictions_data.to_csv(
        output_directory_path / 'predictions.csv',
        index=False,
        encoding=ENCODING,
    )

    confusion_data = pd.DataFrame(
        [
            [tn, fp],
            [fn, tp],
        ],
        index=['実測なし', '実測あり'],
        columns=['予測なし', '予測あり'],
    )

    confusion_data.to_csv(
        output_directory_path / 'confusion_matrix.csv',
        encoding=ENCODING,
    )

    metrics = {
        'model': 'LightGBM',
        'objective': 'binary',
        'grid_size_m': GRID_SIZE,
        'time_period_hours': TIME_PERIOD_HOURS,
        'classification_threshold': CLASSIFICATION_THRESHOLD,
        'train_rows': int(len(train_data)),
        'test_rows': int(len(test_data)),
        'split_time': str(split_time),
        'train_positive_rate': float(y_train.mean()),
        'test_positive_rate': float(y_test.mean()),
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'pr_auc': float(pr_auc),
        'roc_auc': (
            float(roc_auc)
            if roc_auc is not None
            else None
        ),
        'confusion_matrix': {
            'true_negative': int(tn),
            'false_positive': int(fp),
            'false_negative': int(fn),
            'true_positive': int(tp),
        },
        'baseline_lag_8': {
            'precision': (
                float(baseline_precision)
                if baseline_precision is not None
                else None
            ),
            'recall': (
                float(baseline_recall)
                if baseline_recall is not None
                else None
            ),
            'f1_score': (
                float(baseline_f1)
                if baseline_f1 is not None
                else None
            ),
        },
        'features': feature_columns,
    }

    with open(
        output_directory_path / 'metrics.json',
        'w',
        encoding='utf-8',
    ) as file:
        json.dump(
            metrics,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print('\n特徴量重要度:')
    print(feature_importance.to_string(index=False))

    print('\n学習が完了しました。')
    print(f'出力先: {output_directory_path}')


# ============================================================
# メイン処理
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            '3時間区分・2,000mグリッド単位の'
            '救急需要発生分類モデルを学習します。'
        )
    )

    parser.add_argument(
        '--input-file-path',
        type=Path,
        default=INPUT_FILE_PATH,
        help='救急出動データCSVファイルパス',
    )

    parser.add_argument(
        '--avm-directory-path',
        type=Path,
        default=AVM_DIRECTORY_PATH,
        help='正規化済みAVMデータのディレクトリ',
    )

    parser.add_argument(
        '--output-directory-path',
        type=Path,
        default=MODEL_OUTPUT_DIRECTORY_PATH,
        help='モデル出力ディレクトリ',
    )

    args = parser.parse_args()

    if not args.input_file_path.is_file():
        parser.error(
            f'入力ファイルが存在しません: {args.input_file_path}'
        )

    if not args.avm_directory_path.is_dir():
        parser.error(
            f'AVMデータのディレクトリが存在しません: '
            f'{args.avm_directory_path}'
        )

    dataset = create_demand_dataset(
        input_file_path=args.input_file_path,
        avm_directory_path=args.avm_directory_path,
    )

    train_demand_model(
        dataset=dataset,
        output_directory_path=args.output_directory_path,
    )


if __name__ == '__main__':
    main()
