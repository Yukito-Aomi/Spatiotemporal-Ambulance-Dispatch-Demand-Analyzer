# -*- coding: UTF-8 -*-


import argparse
import json
from pathlib import Path

import pandas as pd
from pyproj import Transformer
from shapely.geometry import Polygon, mapping
from shapely.ops import transform as transform_geometry

from src.constants import (
    OUTPUT_DIRECTORY_PATH,
)


# ============================================================
# 定数
# ============================================================

# 入力CSVのカラム名
RECEIVED_AT = '通報時刻'
LATITUDE = '緯度'
LONGITUDE = '経度'

# グリッドの一辺の長さ（m）
GRID_SIZE = 500

# 平面直角座標系第VII系（名古屋周辺）
PROJECTED_CRS = 'EPSG:6675'

# 座標系
GEOGRAPHIC_CRS = 'EPSG:4326'

# 出力ファイル
OUTPUT_STATISTICS_FILE_PATH = 'data/grid_statistics.csv'
OUTPUT_GEOJSON_FILE_PATH = 'data/grid_coordinates.geojson'

ENCODING = 'utf-8-sig'


def create_time_periods(hours: int) -> list[str]:
    """
    指定した時間間隔で時間帯を生成する。

    :param hours: 時間帯の間隔（時間）
    :return: 時間帯のリスト
    """
    return [
        f'{hour:02d}:00〜{hour + hours:02d}:00'
        for hour in range(0, 24, hours)
    ]


# ============================================================
# グリッド集計
# ============================================================

def create_grid_statistics(
    input_file_path: Path,
    output_statistics_file_path: Path,
    output_geojson_file_path: Path,
    grid_size: int = GRID_SIZE,
    projected_crs: str = PROJECTED_CRS,
    time_period_hours: int = 3,
):
    """
    救急出動データを500mグリッド・時間帯ごとに集計する。

    :param input_file_path: 入力CSVファイルのパス
    :param output_statistics_file_path: 集計CSVの出力先
    :param output_geojson_file_path: GeoJSONの出力先
    :param grid_size: グリッドの一辺の長さ（m）
    :param projected_crs: 使用する平面直角座標系
    :param time_period_hours: 時間帯の間隔（時間）
    """

    print('救急需要のグリッド集計を開始します．')

    # --------------------------------------------------------
    # 1. CSV読み込み
    # --------------------------------------------------------

    print('CSVファイルを読み込んでいます．')

    df = pd.read_csv(
        input_file_path,
        encoding=ENCODING,
    )

    time_periods = create_time_periods(time_period_hours)

    required_columns = [
        RECEIVED_AT,
        LATITUDE,
        LONGITUDE,
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f'必要なカラムが存在しません: {missing_columns}'
        )

    original_count = len(df)

    # --------------------------------------------------------
    # 2. データの前処理
    # --------------------------------------------------------

    print('データを前処理しています．')

    df[RECEIVED_AT] = pd.to_datetime(
        df[RECEIVED_AT],
        errors='coerce',
    )

    df[LATITUDE] = pd.to_numeric(
        df[LATITUDE],
        errors='coerce',
    )

    df[LONGITUDE] = pd.to_numeric(
        df[LONGITUDE],
        errors='coerce',
    )

    # 必要な値が存在しないレコードを除外
    df = df.dropna(
        subset=[
            RECEIVED_AT,
            LATITUDE,
            LONGITUDE,
        ]
    ).copy()

    # 緯度・経度の有効範囲を確認
    df = df[
        df[LATITUDE].between(-90, 90)
        & df[LONGITUDE].between(-180, 180)
    ].copy()

    if df.empty:
        raise ValueError('集計対象となる有効なデータがありません．')

    print(f'入力件数: {original_count:,}件')
    print(f'有効件数: {len(df):,}件')
    print(f'除外件数: {original_count - len(df):,}件')

    # --------------------------------------------------------
    # 3. 緯度・経度を平面直角座標系に変換
    # --------------------------------------------------------

    print('座標を変換しています．')

    to_projected = Transformer.from_crs(
        GEOGRAPHIC_CRS,
        projected_crs,
        always_xy=True,
    )

    x, y = to_projected.transform(
        df[LONGITUDE].to_numpy(),
        df[LATITUDE].to_numpy(),
    )

    # --------------------------------------------------------
    # 4. グリッドIDを付与
    # --------------------------------------------------------

    print('グリッドIDを付与しています．')

    # 座標を500m単位の整数インデックスに変換
    df['grid_x'] = (
        pd.Series(x, index=df.index) // grid_size
    ).astype('int64')

    df['grid_y'] = (
        pd.Series(y, index=df.index) // grid_size
    ).astype('int64')

    # グリッドID
    df['グリッドID'] = (
        'G_'
        + df['grid_x'].astype(str)
        + '_'
        + df['grid_y'].astype(str)
    )

    # --------------------------------------------------------
    # 5. 時間帯を付与
    # --------------------------------------------------------

    print('時間帯を分類しています．')

    hours = df[RECEIVED_AT].dt.hour

    period_indices = (
        hours // time_period_hours
    ).astype('int64')

    df['時間帯'] = period_indices.map(
        lambda index: time_periods[index]
    )

    # --------------------------------------------------------
    # 6. グリッド・時間帯ごとに件数を集計
    # --------------------------------------------------------

    print('グリッドごとの件数を集計しています．')

    statistics = (
        df.groupby(
            ['グリッドID', '時間帯'],
            observed=True,
        )
        .size()
        .rename('件数')
        .reset_index()
    )

    # --------------------------------------------------------
    # 7. 0件の時間帯を補完
    # --------------------------------------------------------

    print('0件の時間帯を補完しています．')

    grid_ids = df[
        ['グリッドID']
    ].drop_duplicates()

    all_combinations = grid_ids.merge(
        pd.DataFrame({'時間帯': time_periods}),
        how='cross',
    )

    statistics = all_combinations.merge(
        statistics,
        on=['グリッドID', '時間帯'],
        how='left',
    )

    statistics['件数'] = (
        statistics['件数']
        .fillna(0)
        .astype('int64')
    )

    statistics = statistics.sort_values(
        ['グリッドID', '時間帯']
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # 8. 集計CSVを出力
    # --------------------------------------------------------

    print('集計CSVを出力しています．')

    output_statistics_file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    statistics.to_csv(
        output_statistics_file_path,
        index=False,
        encoding=ENCODING,
    )

    # --------------------------------------------------------
    # 9. グリッドポリゴンをGeoJSONとして出力
    # --------------------------------------------------------

    print('グリッドのGeoJSONを生成しています．')

    to_geographic = Transformer.from_crs(
        projected_crs,
        GEOGRAPHIC_CRS,
        always_xy=True,
    )

    grids = df[
        ['グリッドID', 'grid_x', 'grid_y']
    ].drop_duplicates()

    features = []

    for row in grids.itertuples(index=False):

        grid_id = row[0]
        grid_x = row[1]
        grid_y = row[2]

        # グリッドの境界座標
        min_x = grid_x * grid_size
        min_y = grid_y * grid_size
        max_x = min_x + grid_size
        max_y = min_y + grid_size

        # 平面直角座標系で500m四方のポリゴンを生成
        polygon = Polygon([
            (min_x, min_y),
            (max_x, min_y),
            (max_x, max_y),
            (min_x, max_y),
            (min_x, min_y),
        ])

        # GeoJSON用に緯度・経度へ変換
        polygon = transform_geometry(
            to_geographic.transform,
            polygon,
        )

        features.append({
            'type': 'Feature',
            'properties': {
                'グリッドID': grid_id,
            },
            'geometry': mapping(polygon),
        })

    geojson = {
        'type': 'FeatureCollection',
        # 後続の到着時間集計・地図生成で同じ設定を再利用する。
        'grid_size': int(grid_size),
        'projected_crs': str(projected_crs),
        'geographic_crs': GEOGRAPHIC_CRS,
        'features': features,
    }

    output_geojson_file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_geojson_file_path,
        'w',
        encoding='utf-8',
    ) as file:
        json.dump(
            geojson,
            file,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # 10. 処理結果
    # --------------------------------------------------------

    print()
    print('===== グリッド集計完了 =====')
    print(f'有効レコード数: {len(df):,}件')
    print(f'グリッド数: {len(grids):,}個')
    print(f'時間帯数: {len(time_periods)}区分')
    print(f'集計レコード数: {len(statistics):,}件')
    print(f'集計CSV: {output_statistics_file_path}')
    print(f'GeoJSON: {output_geojson_file_path}')


# ============================================================
# メイン処理
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description='救急出動データを500mグリッド・時間帯ごとに集計します．'
    )

    parser.add_argument(
        '--input-file-path',
        type=str,
        required=True,
        help='入力CSVファイルのパス',
    )

    parser.add_argument(
        '--output-statistics-file-path',
        type=str,
        default=OUTPUT_STATISTICS_FILE_PATH,
        help='集計CSVの出力先',
    )

    parser.add_argument(
        '--output-geojson-file-path',
        type=str,
        default=OUTPUT_GEOJSON_FILE_PATH,
        help='GeoJSONの出力先',
    )

    parser.add_argument(
        '--grid-size',
        type=int,
        default=GRID_SIZE,
        help='グリッドの一辺の長さ（m）',
    )

    parser.add_argument(
        '--projected-crs',
        type=str,
        default=PROJECTED_CRS,
        help='平面直角座標系のEPSGコード',
    )

    parser.add_argument(
        '--time-period-hours',
        type=int,
        default=3,
        help='時間帯の間隔（時間、24の約数）',
    )

    args = parser.parse_args()

    if (
        args.time_period_hours <= 0
        or 24 % args.time_period_hours != 0
    ):
        parser.error(
            '--time-period-hoursは24の約数を指定してください．'
        )

    if args.grid_size <= 0:
        parser.error('--grid-sizeは1以上を指定してください．')

    input_file_path = Path(args.input_file_path)

    output_statistics_file_path = (
        OUTPUT_DIRECTORY_PATH
        / args.output_statistics_file_path
    )

    output_geojson_file_path = (
        OUTPUT_DIRECTORY_PATH
        / args.output_geojson_file_path
    )

    create_grid_statistics(
        input_file_path=input_file_path,
        output_statistics_file_path=output_statistics_file_path,
        output_geojson_file_path=output_geojson_file_path,
        grid_size=args.grid_size,
        projected_crs=args.projected_crs,
        time_period_hours=args.time_period_hours,
    )


if __name__ == '__main__':
    # `python -m src.preprocessing.create_grid_statistics --input-file-path output/data/dispatches.csv --time-period-hours 6 --grid-size 1000`
    main()
