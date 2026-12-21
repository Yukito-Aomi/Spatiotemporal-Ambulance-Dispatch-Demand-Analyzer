
# -*- coding: UTF-8 -*-

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_FILE_PATH = Path(
    'output/models/demand_3h_2000m/test_predictions.csv'
)

OUTPUT_DIRECTORY_PATH = Path(
    'output/models/demand_3h_2000m/grid_analysis'
)



def analyze_grid_predictions(
    input_file_path: Path,
    output_directory_path: Path,
) -> None:
    """グリッドIDごとに予測精度を分析する．"""

    data = pd.read_csv(input_file_path)

    required_columns = [
        '時間区分',
        'グリッドID',
        '出動件数',
        '予測出動件数',
    ]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f'必要な列がありません: {missing_columns}'
        )

    # 誤差を計算
    data['絶対誤差'] = (
        data['出動件数'] - data['予測出動件数']
    ).abs()

    data['二乗誤差'] = (
        data['出動件数'] - data['予測出動件数']
    ) ** 2

    data['実測出動あり'] = data['出動件数'] > 0
    data['予測出動あり'] = data['予測出動件数'] >= 0.5

    # グリッドIDごとに集計
    result = data.groupby('グリッドID').agg(
        評価件数=('出動件数', 'count'),
        実測出動件数=('出動件数', 'sum'),
        予測出動件数=('予測出動件数', 'sum'),
        MAE=('絶対誤差', 'mean'),
        RMSE=(
            '二乗誤差',
            lambda x: np.sqrt(x.mean()),
        ),
        実測出動発生率=('実測出動あり', 'mean'),
        予測出動発生率=('予測出動あり', 'mean'),
        実測0件数=(
            '実測出動あり',
            lambda x: (~x).sum(),
        ),
        予測0件数=(
            '予測出動あり',
            lambda x: (~x).sum(),
        ),
    ).reset_index()

    # 実測出動があったのに予測出動がなかった割合
    missed = (
        data[data['実測出動あり']]
        .groupby('グリッドID')['予測出動あり']
        .apply(lambda x: (~x).mean())
        .rename('出動見逃し率')
    )

    result = result.merge(
        missed,
        on='グリッドID',
        how='left',
    )

    result['出動見逃し率'] = (
        result['出動見逃し率'].fillna(0)
    )

    output_directory_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        output_directory_path / 'grid_metrics.csv',
        index=False,
        encoding='utf-8-sig',
    )

    print(
        result.sort_values(
            '実測出動件数',
            ascending=False,
        ).head(20).to_string(index=False)
    )



def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--input-file-path',
        type=Path,
        default=INPUT_FILE_PATH,
    )

    parser.add_argument(
        '--output-directory-path',
        type=Path,
        default=OUTPUT_DIRECTORY_PATH,
    )

    args = parser.parse_args()

    analyze_grid_predictions(
        args.input_file_path,
        args.output_directory_path,
    )


if __name__ == '__main__':
    main()
