# -*- coding: UTF-8 -*-

import argparse
import html
import json
import math
from pathlib import Path

import folium
import pandas as pd
from branca.colormap import linear

from src.constants import (
    CENTER_POINT_NAGOYA,
    OUTPUT_DIRECTORY_PATH,
    ZOOM_START,
)


# ============================================================
# 定数
# ============================================================

INPUT_DISPATCHES_FILE_PATH = 'data/dispatches.csv'
INPUT_GEOJSON_FILE_PATH = 'data/grid_coordinates.geojson'
INPUT_HOSPITAL_FILE_PATH = 'resources/data/hospital_list.csv'
OUTPUT_STATISTICS_FILE_PATH = 'data/grid_arrival_time_statistics.csv'
OUTPUT_MAP_FILE_PATH = 'maps/average_arrival_time_map.html'

# dispatches.csv のカラム名
DISPATCHED_AT = '通報時刻'
ARRIVED_AT = '現場到着時刻'
DURATION = '現場到着所要時間'
LATITUDE = '緯度'
LONGITUDE = '経度'

# GeoJSON / 集計データのカラム名
GRID_ID = 'グリッドID'
AVERAGE_DURATION = '平均現場到着所要時間（秒）'
MEDIAN_DURATION = '中央値現場到着所要時間（秒）'
DISPATCH_COUNT = '対象出動件数'

# グリッドID生成に使用する設定
# 既存の grid_coordinates.geojson を生成したときの値と必ず一致させること
GRID_SIZE = 500
PROJECTED_CRS = 'EPSG:6675'
GEOGRAPHIC_CRS = 'EPSG:4326'

ENCODING = 'utf-8-sig'

# カラースケールの上限に使用するパーセンタイル
# 95なら、上位5%のグリッドを最も濃い色で表示する
COLOR_SCALE_PERCENTILE = 95


# ============================================================
# データ集計
# ============================================================

def create_grid_statistics(
    dispatches_file_path: Path,
    output_file_path: Path,
    grid_size: int = GRID_SIZE,
):
    """
    現場到着位置のグリッドごとに、出動開始から現場到着までの時間を集計する。

    :param dispatches_file_path: dispatches.csv のパス
    :param output_file_path: 集計CSVの出力先
    :param grid_size: グリッドの一辺の長さ（m）
    """

    print('出動データを読み込んでいます．')

    dispatches = pd.read_csv(
        dispatches_file_path,
        encoding=ENCODING,
    )

    required_columns = [
        DISPATCHED_AT,
        ARRIVED_AT,
        LATITUDE,
        LONGITUDE,
    ]

    missing_columns = [
        column for column in required_columns
        if column not in dispatches.columns
    ]

    if missing_columns:
        raise ValueError(
            f'出動データに必要なカラムがありません: {missing_columns}'
        )

    # 時刻・座標を変換
    dispatches[DISPATCHED_AT] = pd.to_datetime(
        dispatches[DISPATCHED_AT],
        errors='coerce',
    )
    dispatches[ARRIVED_AT] = pd.to_datetime(
        dispatches[ARRIVED_AT],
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

    # 所要時間列が存在すれば利用し、なければ時刻差から計算
    duration_column = next(
        (
            column for column in (
                '現場到着所要時間（秒）',
                '現場到着所要時間(秒)',
                DURATION,
            )
            if column in dispatches.columns
        ),
        None,
    )

    if duration_column is not None:
        # 数値として保存された秒数を利用
        dispatches['_所要時間秒'] = pd.to_numeric(
            dispatches[duration_column],
            errors='coerce',
        )
    else:
        # 所要時間列がなければ時刻差から秒数を計算
        dispatches['_所要時間秒'] = (
            dispatches[ARRIVED_AT] - dispatches[DISPATCHED_AT]
        ).dt.total_seconds()

    # 座標と所要時間の有効な行だけを残す
    valid = dispatches.dropna(
        subset=[
            LATITUDE,
            LONGITUDE,
            '_所要時間秒',
        ],
    ).copy()

    valid = valid[
        valid[LATITUDE].between(-90, 90)
        & valid[LONGITUDE].between(-180, 180)
        & (valid['_所要時間秒'] >= 0)
    ].copy()

    if valid.empty:
        raise ValueError(
            '有効な座標・現場到着所要時間を持つ出動データがありません．'
        )

    print(f'有効な出動データ: {len(valid):,}件')
    print('座標を投影座標系に変換しています．')

    # pyproj を利用して EPSG:6675 に変換
    try:
        from pyproj import Transformer
    except ImportError as error:
        raise ImportError(
            '座標変換に pyproj が必要です．pip install pyproj を実行してください．'
        ) from error

    transformer = Transformer.from_crs(
        GEOGRAPHIC_CRS,
        PROJECTED_CRS,
        always_xy=True,
    )

    x_coordinates, y_coordinates = transformer.transform(
        valid[LONGITUDE].to_numpy(),
        valid[LATITUDE].to_numpy(),
    )

    # 既存GeoJSONと同じグリッドID規則で割り当て
    valid[GRID_ID] = [
        f'G_{math.floor(x / grid_size)}_{math.floor(y / grid_size)}'
        for x, y in zip(x_coordinates, y_coordinates)
    ]

    print('グリッドごとに平均所要時間を集計しています．')

    statistics = (
        valid.groupby(GRID_ID)['_所要時間秒']
        .agg(
            **{
                AVERAGE_DURATION: 'mean',
                MEDIAN_DURATION: 'median',
                DISPATCH_COUNT: 'count',
            }
        )
        .reset_index()
    )

    statistics[AVERAGE_DURATION] = statistics[AVERAGE_DURATION].round(1)
    statistics[MEDIAN_DURATION] = statistics[MEDIAN_DURATION].round(1)
    statistics[DISPATCH_COUNT] = statistics[DISPATCH_COUNT].astype(int)

    output_file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    statistics.to_csv(
        output_file_path,
        index=False,
        encoding=ENCODING,
    )

    print(f'集計グリッド数: {len(statistics):,}個')
    print(f'集計対象出動件数: {int(statistics[DISPATCH_COUNT].sum()):,}件')
    print(f'集計CSV: {output_file_path}')

    return statistics


# ============================================================
# 病院マーカー
# ============================================================

def add_hospitals_to_map(
    map_object: folium.Map,
    hospital_file_path: Path,
):
    """病院一覧CSVの病院を個別マーカーで地図に追加する．"""

    if not hospital_file_path.exists():
        print(f'病院CSVが見つからないため、病院表示を省略します: {hospital_file_path}')
        return

    hospitals = pd.read_csv(
        hospital_file_path,
        encoding=ENCODING,
        dtype={
            'id': str,
            '郵便番号': str,
            '電話番号': str,
        },
    )

    required_columns = [
        '病院名', '所在地', '郵便番号', '診療科名',
        '電話番号', '緯度', '経度', '医療機関',
    ]
    missing = [column for column in required_columns if column not in hospitals.columns]
    if missing:
        raise ValueError(f'病院CSVに必要なカラムがありません: {missing}')

    hospitals['緯度'] = pd.to_numeric(hospitals['緯度'], errors='coerce')
    hospitals['経度'] = pd.to_numeric(hospitals['経度'], errors='coerce')
    hospitals = hospitals.dropna(subset=['緯度', '経度'])

    group = folium.FeatureGroup(name='病院', show=True)

    for _, hospital in hospitals.iterrows():
        def value(column):
            item = hospital.get(column)
            return '—' if pd.isna(item) else html.escape(str(item))

        popup = f"""
        <div style="width: 280px;">
            <h4>{value('病院名')}</h4>
            <table style="width:100%;font-size:13px;">
                <tr><th align="left">所在地</th><td>{value('所在地')}</td></tr>
                <tr><th align="left">郵便番号</th><td>{value('郵便番号')}</td></tr>
                <tr><th align="left">診療科名</th><td>{value('診療科名')}</td></tr>
                <tr><th align="left">電話番号</th><td>{value('電話番号')}</td></tr>
                <tr><th align="left">医療機関</th><td>{value('医療機関')}</td></tr>
            </table>
        </div>
        """

        folium.Marker(
            location=[hospital['緯度'], hospital['経度']],
            tooltip=value('病院名'),
            popup=folium.Popup(popup, max_width=350),
            icon=folium.Icon(
                color='red',
                icon='plus-sign',
                prefix='glyphicon',
            ),
        ).add_to(group)

    group.add_to(map_object)
    print(f'病院マーカー: {len(hospitals):,}件')


# ============================================================
# ヒートマップ生成
# ============================================================

def create_arrival_time_map(
    statistics_file_path: Path,
    geojson_file_path: Path,
    hospital_file_path: Path,
    output_file_path: Path,
    zoom_start: int = ZOOM_START,
    minimum_dispatch_count: int = 1,
):
    """
    グリッドごとの平均現場到着所要時間を地図に表示する。

    :param statistics_file_path: グリッド集計CSV
    :param geojson_file_path: グリッドGeoJSON
    :param hospital_file_path: 病院一覧CSV
    :param output_file_path: 地図HTMLの出力先
    :param zoom_start: 初期ズーム倍率
    :param minimum_dispatch_count: 表示対象とする最低出動件数
    """

    print('集計データとGeoJSONを読み込んでいます．')

    statistics = pd.read_csv(statistics_file_path, encoding=ENCODING)

    with open(geojson_file_path, 'r', encoding='utf-8') as file:
        geojson = json.load(file)

    required_columns = [
        GRID_ID,
        AVERAGE_DURATION,
        MEDIAN_DURATION,
        DISPATCH_COUNT,
    ]
    missing = [column for column in required_columns if column not in statistics.columns]
    if missing:
        raise ValueError(f'集計CSVに必要なカラムがありません: {missing}')

    statistics = statistics[
        statistics[DISPATCH_COUNT] >= minimum_dispatch_count
    ].copy()

    if statistics.empty:
        raise ValueError('表示対象のグリッドがありません．')

    max_duration = float(statistics[AVERAGE_DURATION].max())
    min_duration = float(statistics[AVERAGE_DURATION].min())

    # 色の偏りを抑えるため、色スケールの上限を平均所要時間の
    # 95パーセンタイルに設定する。
    # 95パーセンタイルを超えるグリッド（最大値を含む）は最も濃い色で表示する。
    color_scale_max = float(
        statistics[AVERAGE_DURATION].quantile(COLOR_SCALE_PERCENTILE / 100)
    )

    # 全グリッド共通の色スケール
    color_map = linear.YlOrRd_09.scale(
        min_duration,
        max(color_scale_max, min_duration + 1),
    )
    color_map.caption = (
        '平均現場到着所要時間（秒）'
        f'（{COLOR_SCALE_PERCENTILE:g}パーセンタイル以上は同色）'
    )

    duration_lookup = statistics.set_index(GRID_ID).to_dict('index')

    map_object = folium.Map(
        location=CENTER_POINT_NAGOYA,
        zoom_start=zoom_start,
        tiles='OpenStreetMap',
    )

    # 病院はグリッドと独立したレイヤーとして追加
    add_hospitals_to_map(map_object, hospital_file_path)

    # 平均時間のヒートマップ
    heat_group = folium.FeatureGroup(
        name='平均現場到着所要時間',
        show=True,
    )

    features = []

    for feature in geojson['features']:
        grid_id = feature.get('properties', {}).get(GRID_ID)
        datum = duration_lookup.get(grid_id)

        # 対象出動がないグリッドは未集計として表示しない
        if datum is None:
            continue

        properties = {
            **feature.get('properties', {}),
            AVERAGE_DURATION: float(datum[AVERAGE_DURATION]),
            MEDIAN_DURATION: float(datum[MEDIAN_DURATION]),
            DISPATCH_COUNT: int(datum[DISPATCH_COUNT]),
        }

        features.append({
            **feature,
            'properties': properties,
        })

    heat_geojson = {
        'type': 'FeatureCollection',
        'features': features,
    }

    def style_function(feature):
        duration = feature['properties'][AVERAGE_DURATION]

        # 上限を超えた値も最も濃い色に収める
        duration_for_color = min(duration, color_scale_max)

        return {
            'fillColor': color_map(duration_for_color),
            'color': '#555555',
            'weight': 0.4,
            'fillOpacity': 0.72,
        }

    folium.GeoJson(
        data=heat_geojson,
        style_function=style_function,
        tooltip=folium.GeoJsonTooltip(
            fields=[
                GRID_ID,
                AVERAGE_DURATION,
                MEDIAN_DURATION,
                DISPATCH_COUNT,
            ],
            aliases=[
                'グリッドID:',
                '平均現場到着所要時間（秒）:',
                '中央値（秒）:',
                '対象出動件数:',
            ],
            localize=True,
            sticky=True,
        ),
    ).add_to(heat_group)

    heat_group.add_to(map_object)
    color_map.add_to(map_object)

    folium.LayerControl(collapsed=False).add_to(map_object)

    output_file_path.parent.mkdir(parents=True, exist_ok=True)
    map_object.save(str(output_file_path))

    print()
    print('===== 平均現場到着所要時間マップの生成完了 =====')
    print(f'表示グリッド数: {len(features):,}個')
    print(f'最短の平均所要時間: {min_duration:.1f}秒')
    print(f'最長の平均所要時間: {max_duration:.1f}秒')
    print(f'出力先: {output_file_path}')


# ============================================================
# メイン処理
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='グリッドごとの平均現場到着所要時間を地図に可視化します．'
    )

    parser.add_argument(
        '--dispatches-file-path',
        type=str,
        default=INPUT_DISPATCHES_FILE_PATH,
        help='出動データCSVのパス',
    )
    parser.add_argument(
        '--geojson-file-path',
        type=str,
        default=INPUT_GEOJSON_FILE_PATH,
        help='グリッドGeoJSONのパス',
    )
    parser.add_argument(
        '--hospital-file-path',
        type=str,
        default=INPUT_HOSPITAL_FILE_PATH,
        help='病院一覧CSVのパス',
    )
    parser.add_argument(
        '--statistics-file-path',
        type=str,
        default=OUTPUT_STATISTICS_FILE_PATH,
        help='集計CSVの出力先',
    )
    parser.add_argument(
        '--output-file-path',
        type=str,
        default=OUTPUT_MAP_FILE_PATH,
        help='地図HTMLの出力先',
    )
    parser.add_argument(
        '--zoom-start',
        type=int,
        default=ZOOM_START,
        help='地図の初期ズーム倍率',
    )
    parser.add_argument(
        '--minimum-dispatch-count',
        type=int,
        default=1,
        help='表示するグリッドの最低出動件数',
    )
    parser.add_argument(
        '--grid-size',
        type=int,
        default=GRID_SIZE,
        help='グリッドの一辺の長さ（m）',
    )

    args = parser.parse_args()

    dispatches_file_path = OUTPUT_DIRECTORY_PATH / args.dispatches_file_path
    geojson_file_path = OUTPUT_DIRECTORY_PATH / args.geojson_file_path
    statistics_file_path = OUTPUT_DIRECTORY_PATH / args.statistics_file_path
    output_file_path = OUTPUT_DIRECTORY_PATH / args.output_file_path
    hospital_file_path = Path(args.hospital_file_path)

    statistics = create_grid_statistics(
        dispatches_file_path=dispatches_file_path,
        output_file_path=statistics_file_path,
        grid_size=args.grid_size,
    )

    create_arrival_time_map(
        statistics_file_path=statistics_file_path,
        geojson_file_path=geojson_file_path,
        hospital_file_path=hospital_file_path,
        output_file_path=output_file_path,
        zoom_start=args.zoom_start,
        minimum_dispatch_count=args.minimum_dispatch_count,
    )


if __name__ == '__main__':
    main()
