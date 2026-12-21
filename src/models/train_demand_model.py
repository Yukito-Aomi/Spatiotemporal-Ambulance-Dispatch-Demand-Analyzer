# -*- coding: UTF-8 -*-

"""
3時間区分・2,000mグリッド単位の救急需要予測モデルを学習する。

予測対象:
    各グリッドにおける、各3時間区分の救急出動件数

入力:
    output/data/dispatches.csv
    output/data/avm/normalized/ 以下の日別AVM CSVファイル
"""

import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from pyproj import Transformer
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.constants import OUTPUT_DIRECTORY_PATH


# ============================================================
# 定数
# ============================================================

INPUT_FILE_PATH = OUTPUT_DIRECTORY_PATH / 'data/dispatches.csv'
AVM_DIRECTORY_PATH = OUTPUT_DIRECTORY_PATH / 'data/avm/normalized'
MODEL_OUTPUT_DIRECTORY_PATH = (
    OUTPUT_DIRECTORY_PATH / 'models/demand_3h_2000m'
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


# ============================================================
# AVMデータ収集日の取得
# ============================================================

def get_available_dates(
    avm_directory_path: Path,
) -> set:
    """
    正規化済みAVM CSVファイルのファイル名から収集日を取得する。

    ファイル名に含まれる8桁の日付（YYYYMMDD）を使用する。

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
    3時間区分・2,000mグリッド単位の学習データを作成する。

    AVMファイルが存在する日のみを有効な観測日として扱う。
    観測日に出動がなかったグリッド・時間帯は0件で補完する。

    :param input_file_path: 救急出動データのCSVファイルパス
    :param avm_directory_path: 正規化済みAVMデータのディレクトリ
    :return: 学習用データ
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

    # 日時・座標を変換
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

    # AVMデータが存在する日の出動記録だけを使用
    dispatches = dispatches[
        dispatches[RECEIVED_AT].dt.date.isin(available_dates)
    ].copy()

    if dispatches.empty:
        raise ValueError(
            'AVM収集日と一致する有効な救急出動データがありません。'
        )

    print(f'有効な救急出動件数: {len(dispatches):,}件')

    # 緯度・経度を平面直角座標系に変換
    transformer = Transformer.from_crs(
        GEOGRAPHIC_CRS,
        PROJECTED_CRS,
        always_xy=True,
    )

    x_coordinates, y_coordinates = transformer.transform(
        dispatches[LONGITUDE].to_numpy(),
        dispatches[LATITUDE].to_numpy(),
    )

    # 2,000mグリッドに割り当て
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

    # 3時間区分の開始時刻に丸める
    dispatches['時間区分'] = (
        dispatches[RECEIVED_AT]
        .dt.floor(f'{TIME_PERIOD_HOURS}h')
    )

    # グリッド・時間区分ごとの出動件数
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

    # 出動記録が存在するグリッドを予測対象とする
    grid_ids = sorted(
        dispatches['グリッドID'].unique().tolist()
    )

    # 欠損日も含めた連続した3時間区分を作成する。
    # 欠損日は後段で無効化し、0件として扱わない。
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

    # 全グリッド × 全時間区分の組み合わせ
    panel = pd.MultiIndex.from_product(
        [grid_ids, all_periods],
        names=['グリッドID', '時間区分'],
    ).to_frame(index=False)

    panel = panel.merge(
        demand,
        on=['グリッドID', '時間区分'],
        how='left',
    )

    # AVMファイルが存在する日かどうか
    observed_mask = panel['時間区分'].dt.date.isin(
        available_dates
    )

    # 観測日についてのみ、出動記録がない組み合わせを0件にする
    panel.loc[observed_mask, '出動件数'] = (
        panel.loc[observed_mask, '出動件数'].fillna(0)
    )

    # 欠損日はNaNのまま保持する
    panel['観測可能'] = observed_mask

    panel = panel.sort_values(
        ['グリッドID', '時間区分']
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # 時間に関する特徴量
    # --------------------------------------------------------

    timestamps = panel['時間区分']

    panel['月'] = timestamps.dt.month
    panel['曜日'] = timestamps.dt.dayofweek
    panel['時間'] = timestamps.dt.hour
    panel['土日'] = (
        timestamps.dt.dayofweek >= 5
    ).astype('int8')

    # 周期性を表現する特徴量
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

    # --------------------------------------------------------
    # 過去の出動件数に関する特徴量
    # --------------------------------------------------------

    grouped_demand = panel.groupby(
        'グリッドID',
        sort=False,
    )['出動件数']

    # 直前の3時間
    panel['出動件数_lag_1'] = grouped_demand.shift(1)

    # 24時間前の同じ時間区分
    panel['出動件数_lag_8'] = grouped_demand.shift(8)

    # 7日前の同じ時間区分
    panel['出動件数_lag_56'] = grouped_demand.shift(56)

    # 直前24時間（8区分）の平均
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

    # AVMデータが存在する時間区分のみを学習対象にする
    dataset = panel.loc[
        panel['観測可能']
    ].copy()

    dataset = dataset.dropna(
        subset=['出動件数']
    )

    # LightGBMでカテゴリ特徴量として扱う
    dataset['グリッドID'] = (
        dataset['グリッドID'].astype('category')
    )

    dataset = dataset.reset_index(drop=True)

    if dataset.empty:
        raise ValueError('学習データを作成できませんでした。')

    print(f'学習データ件数: {len(dataset):,}件')
    print(f'グリッド数: {len(grid_ids):,}個')

    return dataset


# ============================================================
# 学習・評価
# ============================================================

def train_demand_model(
    dataset: pd.DataFrame,
    output_directory_path: Path,
) -> None:
    """
    LightGBMで救急需要予測モデルを学習・評価する。

    時系列順に学習データとテストデータを分割する。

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

    target_column = '出動件数'

    # 時系列順に分割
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

    print('\nテストデータ:')
    print(f'  件数: {len(test_data):,}件')
    print(
        f'  期間: {test_data["時間区分"].min()} ～ '
        f'{test_data["時間区分"].max()}'
    )

    print('\nLightGBMモデルを学習しています...')

    model = LGBMRegressor(
        objective='poisson',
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

    # 予測
    predictions = model.predict(x_test)

    predictions = np.maximum(
        predictions,
        0,
    )

    # 評価指標
    mae = mean_absolute_error(
        y_test,
        predictions,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions,
        )
    )

    print('\n評価結果:')
    print(f'  MAE : {mae:.4f}')
    print(f'  RMSE: {rmse:.4f}')

    # 24時間前の同じ時間区分を単純予測の基準にする
    baseline_mask = test_data['出動件数_lag_8'].notna()

    if baseline_mask.any():
        baseline_mae = mean_absolute_error(
            y_test.loc[baseline_mask],
            test_data.loc[
                baseline_mask,
                '出動件数_lag_8',
            ],
        )

        print(f'  24時間前を使った基準MAE: {baseline_mae:.4f}')
    else:
        baseline_mae = None
        print('  24時間前を使った基準MAE: 算出できません')

    # 出力先を作成
    output_directory_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    # モデル保存
    joblib.dump(
        model,
        output_directory_path / 'demand_model.joblib',
    )

    # 特徴量重要度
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

    # テストデータの予測結果
    predictions_data = test_data[
        ['時間区分', 'グリッドID', target_column]
    ].copy()

    predictions_data['予測出動件数'] = predictions
    predictions_data['予測出動件数_整数'] = np.rint(
        predictions
    ).astype(int)

    predictions_data.to_csv(
        output_directory_path / 'test_predictions.csv',
        index=False,
        encoding=ENCODING,
    )

    # 評価結果
    metrics = {
        'model': 'LightGBM',
        'objective': 'poisson',
        'grid_size_m': GRID_SIZE,
        'time_period_hours': TIME_PERIOD_HOURS,
        'train_rows': int(len(train_data)),
        'test_rows': int(len(test_data)),
        'split_time': str(split_time),
        'mae': float(mae),
        'rmse': float(rmse),
        'baseline_lag_8_mae': (
            float(baseline_mae)
            if baseline_mae is not None
            else None
        ),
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
            '救急需要予測モデルを学習します。'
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
