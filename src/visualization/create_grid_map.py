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

# 入力ファイル（OUTPUT_DIRECTORY_PATH 基準）
INPUT_DISPATCHES_FILE_PATH = 'data/dispatches.csv'
INPUT_DEMAND_STATISTICS_FILE_PATH = 'data/grid_statistics.csv'
INPUT_GEOJSON_FILE_PATH = 'data/grid_coordinates.geojson'

# プロジェクトルート基準
INPUT_HOSPITAL_FILE_PATH = 'resources/data/hospital_list.csv'

# 出力ファイル（OUTPUT_DIRECTORY_PATH 基準）
OUTPUT_ARRIVAL_STATISTICS_FILE_PATH = 'data/grid_arrival_time_statistics.csv'
OUTPUT_MAP_FILE_PATH = 'maps/grid_analysis_map.html'

# dispatches.csv のカラム名
DISPATCHED_AT = '通報時刻'
ARRIVED_AT = '現場到着時刻'
DURATION = '現場到着所要時間'
LATITUDE = '緯度'
LONGITUDE = '経度'
DESTINATION_ID = '搬送先'

# 需要集計CSVのカラム名
GRID_ID = 'グリッドID'
TIME_PERIOD = '時間帯'
COUNT = '件数'

# 到着所要時間集計CSVのカラム名
AVERAGE_DURATION = '平均現場到着所要時間（秒）'
MEDIAN_DURATION = '中央値現場到着所要時間（秒）'
DISPATCH_COUNT = '対象出動件数'

# グリッドID生成設定
# grid_coordinates.geojson を作成したときの値と一致させること
GRID_SIZE = 500
PROJECTED_CRS = 'EPSG:6675'
GEOGRAPHIC_CRS = 'EPSG:4326'

# 平均所要時間の色スケール上限に使うパーセンタイル
COLOR_SCALE_PERCENTILE = 95

ENCODING = 'utf-8-sig'


# ============================================================
# 平均現場到着所要時間の集計
# ============================================================

def create_arrival_time_statistics(
    dispatches_file_path: Path,
    output_file_path: Path,
    grid_size: int = GRID_SIZE,
    projected_crs: str = PROJECTED_CRS,
) -> pd.DataFrame:
    """現場到着位置のグリッドごとに現場到着所要時間を集計する。"""

    print('出動データを読み込んでいます．')
    dispatches = pd.read_csv(dispatches_file_path, encoding=ENCODING)

    required_columns = [LATITUDE, LONGITUDE]
    missing_columns = [
        column for column in required_columns
        if column not in dispatches.columns
    ]
    if missing_columns:
        raise ValueError(
            f'出動データに必要なカラムがありません: {missing_columns}'
        )

    dispatches[LATITUDE] = pd.to_numeric(
        dispatches[LATITUDE], errors='coerce'
    )
    dispatches[LONGITUDE] = pd.to_numeric(
        dispatches[LONGITUDE], errors='coerce'
    )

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
        dispatches['_所要時間秒'] = pd.to_numeric(
            dispatches[duration_column], errors='coerce'
        )
    else:
        timestamp_columns = [DISPATCHED_AT, ARRIVED_AT]
        missing_columns = [
            column for column in timestamp_columns
            if column not in dispatches.columns
        ]
        if missing_columns:
            raise ValueError(
                '所要時間の列がないため、時刻から計算する必要があります。'
                f'不足カラム: {missing_columns}'
            )

        dispatched_at = pd.to_datetime(
            dispatches[DISPATCHED_AT], errors='coerce'
        )
        arrived_at = pd.to_datetime(
            dispatches[ARRIVED_AT], errors='coerce'
        )
        dispatches['_所要時間秒'] = (
            arrived_at - dispatched_at
        ).dt.total_seconds()

    valid = dispatches.dropna(
        subset=[LATITUDE, LONGITUDE, '_所要時間秒']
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

    try:
        from pyproj import Transformer
    except ImportError as error:
        raise ImportError(
            '座標変換に pyproj が必要です．pip install pyproj を実行してください．'
        ) from error

    transformer = Transformer.from_crs(
        GEOGRAPHIC_CRS,
        projected_crs,
        always_xy=True,
    )
    x_coordinates, y_coordinates = transformer.transform(
        valid[LONGITUDE].to_numpy(),
        valid[LATITUDE].to_numpy(),
    )

    # create_grid_statistics.py と同じPandasの床除算でグリッド番号を計算する。
    # 両プログラムで計算方法を統一し、境界付近のID不一致を防ぐ。
    valid['grid_x'] = (
        pd.Series(x_coordinates, index=valid.index) // grid_size
    ).astype('int64')
    valid['grid_y'] = (
        pd.Series(y_coordinates, index=valid.index) // grid_size
    ).astype('int64')
    valid[GRID_ID] = (
        'G_' + valid['grid_x'].astype(str)
        + '_' + valid['grid_y'].astype(str)
    )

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

    output_file_path.parent.mkdir(parents=True, exist_ok=True)
    statistics.to_csv(
        output_file_path,
        index=False,
        encoding=ENCODING,
    )

    print(f'到着時間の集計グリッド数: {len(statistics):,}個')
    print(f'集計対象出動件数: {int(statistics[DISPATCH_COUNT].sum()):,}件')
    print(f'集計CSV: {output_file_path}')
    return statistics


# ============================================================
# GeoJSONのグリッドID補完
# ============================================================

def add_grid_ids_to_geojson(
    geojson: dict,
    grid_size: int,
    projected_crs: str = PROJECTED_CRS,
) -> dict:
    """
    GeoJSONの各FeatureにグリッドIDを付与する。

    GeoJSONのpropertiesが空、またはグリッドIDが存在しない場合は、
    Polygonの外周座標から投影座標上の中心位置を求めてIDを再構成する。
    """
    from pyproj import Transformer

    transformer = Transformer.from_crs(
        GEOGRAPHIC_CRS,
        projected_crs,
        always_xy=True,
    )

    features = geojson.get('features')
    if not isinstance(features, list) or not features:
        raise ValueError('GeoJSONにfeaturesが存在しないか、空です。')

    recovered_count = 0
    invalid_count = 0

    for index, feature in enumerate(features):
        properties = feature.setdefault('properties', {})
        grid_id = properties.get(GRID_ID)

        if grid_id is not None and str(grid_id).strip():
            properties[GRID_ID] = str(grid_id).strip()
            continue

        geometry = feature.get('geometry') or {}
        geometry_type = geometry.get('type')
        coordinates = geometry.get('coordinates') or []

        # Polygonは外周リング、MultiPolygonは最初のPolygonの外周リングを使う。
        if geometry_type == 'Polygon':
            outer_ring = coordinates[0] if coordinates else []
        elif geometry_type == 'MultiPolygon':
            outer_ring = (
                coordinates[0][0]
                if coordinates and coordinates[0]
                else []
            )
        else:
            outer_ring = []

        if len(outer_ring) < 3:
            invalid_count += 1
            continue

        try:
            longitudes = [float(point[0]) for point in outer_ring]
            latitudes = [float(point[1]) for point in outer_ring]
            xs, ys = transformer.transform(longitudes, latitudes)

            # 外周頂点の平均ではなく、投影座標上の境界ボックス中心を使う。
            # 閉じたリングでは始点が重複するため、単純平均だと中心がずれる。
            center_x = (min(xs) + max(xs)) / 2
            center_y = (min(ys) + max(ys)) / 2

            properties[GRID_ID] = (
                f'G_{math.floor(center_x / grid_size)}_'
                f'{math.floor(center_y / grid_size)}'
            )
            recovered_count += 1
        except (TypeError, ValueError, IndexError):
            invalid_count += 1

    print(
        f'GeoJSONのグリッドID: 既存 {len(features) - recovered_count - invalid_count:,}件、'
        f'座標から補完 {recovered_count:,}件、'
        f'補完失敗 {invalid_count:,}件'
    )

    if invalid_count:
        raise ValueError(
            f'{invalid_count}件のGeoJSON FeatureからグリッドIDを取得できません。'
            'GeoJSONのgeometryがPolygonまたはMultiPolygonか確認してください。'
        )

    return geojson


# ============================================================
# グリッドごとの搬送先集計
# ============================================================

def create_destination_statistics(
    dispatches_file_path: Path,
    hospital_file_path: Path,
    grid_size: int = GRID_SIZE,
    projected_crs: str = PROJECTED_CRS,
) -> dict[str, list[dict[str, object]]]:
    """出動データからグリッドごとの搬送先件数を集計する。"""

    dispatches = pd.read_csv(
        dispatches_file_path,
        encoding=ENCODING,
        dtype={DESTINATION_ID: 'string'},
    )

    required_columns = [LATITUDE, LONGITUDE, DESTINATION_ID]
    missing = [column for column in required_columns if column not in dispatches.columns]
    if missing:
        print(
            f'搬送先集計を省略します。dispatches.csvに必要なカラムがありません: {missing}'
        )
        return {}

    dispatches[LATITUDE] = pd.to_numeric(dispatches[LATITUDE], errors='coerce')
    dispatches[LONGITUDE] = pd.to_numeric(dispatches[LONGITUDE], errors='coerce')
    dispatches[DESTINATION_ID] = dispatches[DESTINATION_ID].astype('string').str.strip()

    valid = dispatches.dropna(
        subset=[LATITUDE, LONGITUDE, DESTINATION_ID]
    ).copy()
    valid = valid[
        valid[LATITUDE].between(-90, 90)
        & valid[LONGITUDE].between(-180, 180)
        & valid[DESTINATION_ID].ne('')
    ].copy()

    if valid.empty:
        print('搬送先が設定された有効な出動データがありません。')
        return {}

    from pyproj import Transformer

    transformer = Transformer.from_crs(
        GEOGRAPHIC_CRS,
        projected_crs,
        always_xy=True,
    )
    x_coordinates, y_coordinates = transformer.transform(
        valid[LONGITUDE].to_numpy(),
        valid[LATITUDE].to_numpy(),
    )

    # 到着時間集計と同じ座標系・床除算でグリッドIDを生成する。
    valid['grid_x'] = (
        pd.Series(x_coordinates, index=valid.index) // grid_size
    ).astype('int64')
    valid['grid_y'] = (
        pd.Series(y_coordinates, index=valid.index) // grid_size
    ).astype('int64')
    valid[GRID_ID] = (
        'G_' + valid['grid_x'].astype(str)
        + '_' + valid['grid_y'].astype(str)
    )

    hospital_names: dict[str, str] = {}
    if hospital_file_path.exists():
        hospitals = pd.read_csv(
            hospital_file_path,
            encoding=ENCODING,
            dtype={'id': 'string'},
        )
        if {'id', '病院名'}.issubset(hospitals.columns):
            hospitals['id'] = hospitals['id'].astype('string').str.strip()
            hospital_names = {
                str(row['id']): str(row['病院名'])
                for _, row in hospitals.dropna(subset=['id', '病院名']).iterrows()
            }

    counts = (
        valid.groupby([GRID_ID, DESTINATION_ID])
        .size()
        .rename('count')
        .reset_index()
        .sort_values(
            [GRID_ID, 'count', DESTINATION_ID],
            ascending=[True, False, True],
            kind='stable',
        )
    )

    destination_lookup: dict[str, list[dict[str, object]]] = {}
    for grid_id, group in counts.groupby(GRID_ID, sort=False):
        destination_lookup[str(grid_id)] = [
            {
                'id': str(row[DESTINATION_ID]),
                'name': hospital_names.get(
                    str(row[DESTINATION_ID]),
                    f"病院ID: {row[DESTINATION_ID]}",
                ),
                'count': int(row['count']),
            }
            for _, row in group.iterrows()
        ]

    total = int(counts['count'].sum())
    print(
        f'搬送先集計: {len(destination_lookup):,}グリッド、'
        f'{total:,}件、{counts[DESTINATION_ID].nunique():,}病院'
    )
    return destination_lookup


# ============================================================
# 病院マーカー
# ============================================================

def add_hospitals_to_map(
    map_object: folium.Map,
    hospital_file_path: Path,
) -> tuple[folium.FeatureGroup | None, dict[str, str]]:
    """病院一覧CSVの病院を個別マーカーで地図に追加する。"""

    if not hospital_file_path.exists():
        print(
            '病院CSVが見つからないため、病院表示を省略します: '
            f'{hospital_file_path}'
        )
        return None, {}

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
        'id',
        '病院名',
        '所在地',
        '郵便番号',
        '診療科名',
        '電話番号',
        '緯度',
        '経度',
        '医療機関',
    ]
    missing = [
        column for column in required_columns
        if column not in hospitals.columns
    ]
    if missing:
        raise ValueError(f'病院CSVに必要なカラムがありません: {missing}')

    hospitals['緯度'] = pd.to_numeric(hospitals['緯度'], errors='coerce')
    hospitals['経度'] = pd.to_numeric(hospitals['経度'], errors='coerce')
    hospitals = hospitals.dropna(subset=['緯度', '経度'])
    hospitals = hospitals[
        hospitals['緯度'].between(-90, 90)
        & hospitals['経度'].between(-180, 180)
    ]

    group = folium.FeatureGroup(name='病院', show=True)
    hospital_marker_names: dict[str, str] = {}

    for _, hospital in hospitals.iterrows():

        def display_value(column: str) -> str:
            value = hospital.get(column)
            return '—' if pd.isna(value) else html.escape(str(value))

        popup = f"""
        <div style="width: 280px;">
            <h4>{display_value('病院名')}</h4>
            <table style="width:100%;font-size:13px;">
                <tr><th align="left">所在地</th><td>{display_value('所在地')}</td></tr>
                <tr><th align="left">郵便番号</th><td>{display_value('郵便番号')}</td></tr>
                <tr><th align="left">診療科名</th><td>{display_value('診療科名')}</td></tr>
                <tr><th align="left">電話番号</th><td>{display_value('電話番号')}</td></tr>
                <tr><th align="left">医療機関</th><td>{display_value('医療機関')}</td></tr>
            </table>
        </div>
        """

        marker = folium.Marker(
            location=[hospital['緯度'], hospital['経度']],
            tooltip=display_value('病院名'),
            popup=folium.Popup(popup, max_width=350),
            icon=folium.Icon(
                color='red',
                icon='plus-sign',
                prefix='glyphicon',
            ),
        ).add_to(group)

        hospital_id = hospital.get('id')
        if pd.notna(hospital_id):
            hospital_marker_names[str(hospital_id).strip()] = marker.get_name()

    group.add_to(map_object)
    print(f'病院マーカー: {len(hospitals):,}件')
    return group, hospital_marker_names


# ============================================================
# 地図生成
# ============================================================

def create_grid_analysis_map(
    dispatches_file_path: Path,
    demand_statistics_file_path: Path,
    arrival_statistics_file_path: Path,
    geojson_file_path: Path,
    hospital_file_path: Path,
    output_file_path: Path,
    zoom_start: int = ZOOM_START,
    minimum_dispatch_count: int = 1,
    grid_size: int = GRID_SIZE,
    projected_crs: str = PROJECTED_CRS,
) -> None:
    """
    救急出動件数と平均現場到着所要時間を切り替え表示する地図を生成する。

    出動件数は時間帯別に切り替え、平均所要時間は全期間のグリッド平均を表示する。\n    GeoJSONにグリッドIDがない場合は、ポリゴン座標から補完する。
    """

    print('集計データとGeoJSONを読み込んでいます．')
    demand_statistics = pd.read_csv(
        demand_statistics_file_path,
        encoding=ENCODING,
    )
    arrival_statistics = pd.read_csv(
        arrival_statistics_file_path,
        encoding=ENCODING,
    )

    with open(geojson_file_path, 'r', encoding='utf-8') as file:
        geojson = json.load(file)

    # create_grid_statistics.py がGeoJSONに保存した設定を優先する。
    geojson_grid_size = geojson.get('grid_size')
    geojson_projected_crs = geojson.get('projected_crs')
    if geojson_grid_size is not None:
        grid_size = int(geojson_grid_size)
    if geojson_projected_crs:
        projected_crs = str(geojson_projected_crs)

    # GeoJSONのpropertiesが空でも、ポリゴン座標からグリッドIDを補完する。
    geojson = add_grid_ids_to_geojson(
        geojson=geojson,
        grid_size=grid_size,
        projected_crs=projected_crs,
    )

    demand_required = [GRID_ID, TIME_PERIOD, COUNT]
    arrival_required = [
        GRID_ID,
        AVERAGE_DURATION,
        MEDIAN_DURATION,
        DISPATCH_COUNT,
    ]

    missing = [
        column for column in demand_required
        if column not in demand_statistics.columns
    ]
    if missing:
        raise ValueError(f'需要集計CSVに必要なカラムがありません: {missing}')

    missing = [
        column for column in arrival_required
        if column not in arrival_statistics.columns
    ]
    if missing:
        raise ValueError(f'到着時間集計CSVに必要なカラムがありません: {missing}')

    demand_statistics[COUNT] = pd.to_numeric(
        demand_statistics[COUNT], errors='coerce'
    ).fillna(0)
    arrival_statistics[AVERAGE_DURATION] = pd.to_numeric(
        arrival_statistics[AVERAGE_DURATION], errors='coerce'
    )
    arrival_statistics[MEDIAN_DURATION] = pd.to_numeric(
        arrival_statistics[MEDIAN_DURATION], errors='coerce'
    )
    arrival_statistics[DISPATCH_COUNT] = pd.to_numeric(
        arrival_statistics[DISPATCH_COUNT], errors='coerce'
    )

    arrival_statistics = arrival_statistics.dropna(
        subset=[AVERAGE_DURATION, MEDIAN_DURATION, DISPATCH_COUNT]
    )
    arrival_statistics = arrival_statistics[
        arrival_statistics[DISPATCH_COUNT] >= minimum_dispatch_count
    ].copy()

    if arrival_statistics.empty:
        raise ValueError('表示対象の到着時間グリッドがありません．')
    if demand_statistics.empty:
        raise ValueError('需要集計CSVにデータがありません．')

    # 出動件数は全時間帯・全グリッド共通のスケール
    max_count = float(demand_statistics[COUNT].max())
    demand_color_map = linear.YlOrRd_09.scale(0, max(max_count, 1))
    demand_color_map.caption = f'救急出動件数（最大: {max_count:,.0f}件）'

    # 平均所要時間の色スケール上限は95パーセンタイルに固定する。
    # 95パーセンタイルを超えるグリッドは、すべて最も濃い色で表示する。
    min_duration = float(arrival_statistics[AVERAGE_DURATION].min())
    max_duration = float(arrival_statistics[AVERAGE_DURATION].max())
    percentile = float(
        arrival_statistics[AVERAGE_DURATION].quantile(
            COLOR_SCALE_PERCENTILE / 100
        )
    )
    average_color_map = linear.YlOrRd_09.scale(
        min_duration,
        max(percentile, min_duration + 1),
    )
    average_color_map.caption = (
        '平均現場到着所要時間（秒・'
        f'{COLOR_SCALE_PERCENTILE}パーセンタイル基準）'
    )

    arrival_lookup = arrival_statistics.set_index(GRID_ID).to_dict('index')

    destination_lookup = create_destination_statistics(
        dispatches_file_path=dispatches_file_path,
        hospital_file_path=hospital_file_path,
        grid_size=grid_size,
        projected_crs=projected_crs,
    )

    geojson_grid_ids = {
        feature.get('properties', {}).get(GRID_ID)
        for feature in geojson['features']
    }
    demand_grid_ids = set(demand_statistics[GRID_ID].astype(str))
    arrival_grid_ids = set(arrival_statistics[GRID_ID].astype(str))

    demand_overlap = len(geojson_grid_ids & demand_grid_ids)
    arrival_overlap = len(geojson_grid_ids & arrival_grid_ids)

    print(
        f'GeoJSONと出動件数CSVのグリッドID一致数: '
        f'{demand_overlap:,}件'
    )
    print(
        f'GeoJSONと到着時間CSVのグリッドID一致数: '
        f'{arrival_overlap:,}件'
    )

    if demand_overlap == 0:
        raise ValueError(
            'GeoJSONと出動件数CSVのグリッドIDが一致しません。'
            'GRID_SIZE、投影座標系、グリッドIDの生成方法を確認してください。'
        )
    if arrival_overlap == 0:
        geojson_samples = sorted(
            str(value) for value in geojson_grid_ids if value is not None
        )[:5]
        arrival_samples = sorted(str(value) for value in arrival_grid_ids)[:5]
        raise ValueError(
            'GeoJSONと到着時間CSVのグリッドIDが一致しません。'
            f' GeoJSON側の例: {geojson_samples}。'
            f' 到着時間側の例: {arrival_samples}。'
            f' 使用設定: grid_size={grid_size}, projected_crs={projected_crs}。'
            '需要集計と同じ入力CSV・--grid-size・--projected-crsで '
            'create_grid_statistics.pyを再実行してください。'
        )

    map_object = folium.Map(
        location=CENTER_POINT_NAGOYA,
        zoom_start=zoom_start,
        tiles='OpenStreetMap',
    )

    hospital_layer, hospital_marker_names = add_hospitals_to_map(
        map_object,
        hospital_file_path,
    )
    hospital_layer_name = (
        hospital_layer.get_name()
        if hospital_layer is not None
        else 'null'
    )
    hospital_checkbox_disabled = (
        '' if hospital_layer is not None else 'disabled'
    )
    hospital_marker_names_json = json.dumps(
        hospital_marker_names,
        ensure_ascii=False,
    )

    # --------------------------------------------------------
    # 出動件数レイヤー（時間帯別）
    # --------------------------------------------------------

    time_periods = demand_statistics[TIME_PERIOD].drop_duplicates().tolist()
    demand_layers = []
    clickable_geojson_layers = []

    print('時間帯別の出動件数レイヤーを作成しています．')

    for index, period in enumerate(time_periods):
        period_statistics = demand_statistics[
            demand_statistics[TIME_PERIOD] == period
        ]
        count_lookup = dict(
            zip(period_statistics[GRID_ID], period_statistics[COUNT])
        )

        feature_group = folium.FeatureGroup(
            name=f'出動件数 {period}',
            show=False,
        )

        features = []
        for feature in geojson['features']:
            grid_id = feature.get('properties', {}).get(GRID_ID)
            count = int(count_lookup.get(grid_id, 0))
            features.append({
                **feature,
                'properties': {
                    **feature.get('properties', {}),
                    GRID_ID: grid_id,
                    COUNT: count,
                },
            })

        period_geojson = {
            'type': 'FeatureCollection',
            'features': features,
        }

        def demand_style(feature):
            count = feature['properties'][COUNT]
            return {
                'fillColor': (
                    '#f5f5f5' if count == 0 else demand_color_map(count)
                ),
                'color': '#555555',
                'weight': 0.4,
                'fillOpacity': 0.7,
            }

        demand_geojson_layer = folium.GeoJson(
            data=period_geojson,
            style_function=demand_style,
            tooltip=folium.GeoJsonTooltip(
                fields=[GRID_ID, COUNT],
                aliases=['グリッドID:', '救急出動件数:'],
                localize=True,
                sticky=True,
            ),
        )
        demand_geojson_layer.add_to(feature_group)
        clickable_geojson_layers.append(demand_geojson_layer.get_name())

        feature_group.add_to(map_object)
        demand_layers.append({
            'name': str(period),
            'layer': feature_group.get_name(),
        })

    # --------------------------------------------------------
    # 平均現場到着所要時間レイヤー
    # --------------------------------------------------------

    print('平均現場到着所要時間レイヤーを作成しています．')

    arrival_features = []
    for feature in geojson['features']:
        grid_id = feature.get('properties', {}).get(GRID_ID)
        datum = arrival_lookup.get(grid_id)
        if datum is None:
            continue

        arrival_features.append({
            **feature,
            'properties': {
                **feature.get('properties', {}),
                GRID_ID: grid_id,
                AVERAGE_DURATION: float(datum[AVERAGE_DURATION]),
                MEDIAN_DURATION: float(datum[MEDIAN_DURATION]),
                DISPATCH_COUNT: int(datum[DISPATCH_COUNT]),
            },
        })

    arrival_geojson = {
        'type': 'FeatureCollection',
        'features': arrival_features,
    }

    def arrival_style(feature):
        duration = feature['properties'][AVERAGE_DURATION]
        # 95パーセンタイルを上限として、それ以上の値は同じ色にする。
        duration_for_color = min(duration, percentile)
        return {
            'fillColor': average_color_map(duration_for_color),
            'color': '#555555',
            'weight': 0.4,
            'fillOpacity': 0.72,
        }

    arrival_layer = folium.FeatureGroup(
        name=(
            '平均現場到着所要時間'
            f'（{COLOR_SCALE_PERCENTILE}パーセンタイル基準）'
        ),
        show=False,
    )
    arrival_geojson_layer = folium.GeoJson(
        data=arrival_geojson,
        style_function=arrival_style,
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
    )
    arrival_geojson_layer.add_to(arrival_layer)
    clickable_geojson_layers.append(arrival_geojson_layer.get_name())
    arrival_layer.add_to(map_object)

    # --------------------------------------------------------
    # カスタム切り替えUI
    # --------------------------------------------------------

    map_name = map_object.get_name()
    demand_layers_json = json.dumps(demand_layers, ensure_ascii=False)
    arrival_layer_name = arrival_layer.get_name()

    control_html = f"""
    <script>
    document.addEventListener('DOMContentLoaded', function() {{
        const map = {map_name};
        const demandLayers = {demand_layers_json};
        const arrivalLayer = {arrival_layer_name};
        const hospitalLayer = {hospital_layer_name};

        const control = L.control({{ position: 'topright' }});

        control.onAdd = function() {{
            const container = L.DomUtil.create(
                'div',
                'leaflet-control'
            );

            container.style.background = 'white';
            container.style.padding = '12px';
            container.style.borderRadius = '6px';
            container.style.boxShadow = '0 1px 5px rgba(0,0,0,0.35)';
            container.style.maxHeight = '75vh';
            container.style.overflowY = 'auto';
            container.style.minWidth = '190px';
            container.style.fontSize = '13px';

            container.innerHTML = `
                <strong>表示する情報</strong>
                <label style="display:block;margin-top:8px;">
                    <input type="radio" name="map-mode" value="demand" checked>
                    救急出動件数
                </label>
                <label style="display:block;margin-top:5px;">
                    <input type="radio" name="map-mode" value="arrival">
                    平均現場到着所要時間
                </label>
                <hr style="margin:10px 0;">
                <strong>地図上の施設</strong>
                <label style="display:block;margin-top:8px;">
                    <input
                        type="checkbox"
                        id="hospital-visibility"
                        checked
                        {hospital_checkbox_disabled}
                    >
                    病院の位置を表示
                </label>
                <hr style="margin:10px 0;">
                <div id="demand-options">
                    <strong>時間帯</strong>
                    <div id="time-period-options"></div>
                </div>
            `;

            const timeOptions = container.querySelector('#time-period-options');

            demandLayers.forEach(function(item, index) {{
                const label = document.createElement('label');
                label.style.display = 'block';
                label.style.margin = '5px 0';
                label.style.cursor = 'pointer';

                const radio = document.createElement('input');
                radio.type = 'radio';
                radio.name = 'time-period';
                radio.value = String(index);
                radio.checked = index === 0;

                radio.addEventListener('change', function() {{
                    showDemandLayer(index);
                }});

                label.appendChild(radio);
                label.appendChild(document.createTextNode(' ' + item.name));
                timeOptions.appendChild(label);
            }});

            function removeDataLayers() {{
                demandLayers.forEach(function(item) {{
                    const layer = window[item.layer];
                    if (layer && map.hasLayer(layer)) {{
                        map.removeLayer(layer);
                    }}
                }});

                if (map.hasLayer(arrivalLayer)) {{
                    map.removeLayer(arrivalLayer);
                }}
            }}

            function showDemandLayer(index) {{
                removeDataLayers();
                const item = demandLayers[index];
                if (item && window[item.layer]) {{
                    map.addLayer(window[item.layer]);
                }}
            }}

            function showArrivalLayer() {{
                removeDataLayers();
                map.addLayer(arrivalLayer);
            }}

            container.querySelectorAll('input[name="map-mode"]').forEach(
                function(radio) {{
                    radio.addEventListener('change', function() {{
                        const isDemand = radio.value === 'demand';
                        if (!radio.checked) return;

                        container.querySelector('#demand-options').style.display =
                            isDemand ? 'block' : 'none';
                        if (isDemand) {{
                            const selected = container.querySelector(
                                'input[name="time-period"]:checked'
                            );
                            showDemandLayer(selected ? Number(selected.value) : 0);
                        }} else {{
                            showArrivalLayer();
                        }}
                    }});
                }}
            );

            // 病院レイヤーの表示切り替えは、ポップアップ表示中の絞り込み状態も考慮する。
            const hospitalCheckbox = container.querySelector(
                '#hospital-visibility'
            );
            if (hospitalLayer) {{
                hospitalCheckbox.addEventListener('change', function() {{
                    map.fire('hospitalvisibilitychange');
                }});
            }}

            L.DomEvent.disableClickPropagation(container);
            L.DomEvent.disableScrollPropagation(container);
            return container;
        }};

        control.addTo(map);
        if (demandLayers.length > 0) {{
            showInitialLayer();
        }}

        function showInitialLayer() {{
            const first = demandLayers[0];
            if (first && window[first.layer]) {{
                map.addLayer(window[first.layer]);
            }}
        }}
    }});
    </script>
    """

    map_object.get_root().html.add_child(folium.Element(control_html))

    # --------------------------------------------------------
    # グリッドクリック時の詳細ポップアップ
    # --------------------------------------------------------

    # 時間帯×グリッドの出動件数を辞書化する。
    demand_pivot = (
        demand_statistics
        .groupby([GRID_ID, TIME_PERIOD], dropna=False)[COUNT]
        .sum()
        .unstack(TIME_PERIOD, fill_value=0)
    )

    popup_details = {}
    for grid_id in geojson_grid_ids:
        if grid_id is None:
            continue

        demand_detail = {}
        if grid_id in demand_pivot.index:
            row = demand_pivot.loc[grid_id]
            demand_detail = {
                str(period): int(value)
                for period, value in row.items()
            }
        else:
            demand_detail = {str(period): 0 for period in time_periods}

        arrival = arrival_lookup.get(grid_id)
        arrival_detail = None
        if arrival is not None:
            arrival_detail = {
                'average': float(arrival[AVERAGE_DURATION]),
                'median': float(arrival[MEDIAN_DURATION]),
                'count': int(arrival[DISPATCH_COUNT]),
            }

        popup_details[str(grid_id)] = {
            'demand': demand_detail,
            'arrival': arrival_detail,
            'destinations': destination_lookup.get(str(grid_id), []),
        }

    popup_details_json = json.dumps(
        popup_details,
        ensure_ascii=False,
        allow_nan=False,
    ).replace('</', '<\\/')
    clickable_layers_json = json.dumps(clickable_geojson_layers)

    popup_script = f"""
    <script>
    document.addEventListener('DOMContentLoaded', function() {{
        const map = {map_name};
        const popupDetails = {popup_details_json};
        const clickableLayers = {clickable_layers_json};
        const hospitalLayer = {hospital_layer_name};
        const hospitalMarkers = {hospital_marker_names_json};

        let activeDestinationGridId = null;

        function getHospitalCheckbox() {{
            return document.getElementById('hospital-visibility');
        }}

        function removeAllHospitalMarkers() {{
            Object.values(hospitalMarkers).forEach(function(markerName) {{
                const marker = window[markerName];
                if (marker && map.hasLayer(marker)) {{
                    map.removeLayer(marker);
                }}
            }});
        }}

        function syncHospitalVisibility() {{
            if (!hospitalLayer) return;

            const checkbox = getHospitalCheckbox();
            const shouldShow = checkbox ? checkbox.checked : true;

            if (activeDestinationGridId !== null) {{
                if (map.hasLayer(hospitalLayer)) {{
                    map.removeLayer(hospitalLayer);
                }}
                removeAllHospitalMarkers();

                if (!shouldShow) return;

                const detail = popupDetails[activeDestinationGridId];
                const destinations = detail ? (detail.destinations || []) : [];
                destinations.forEach(function(destination) {{
                    const markerName = hospitalMarkers[String(destination.id)];
                    const marker = markerName ? window[markerName] : null;
                    if (marker && !map.hasLayer(marker)) {{
                        map.addLayer(marker);
                    }}
                }});
                return;
            }}

            removeAllHospitalMarkers();
            if (shouldShow) {{
                if (!map.hasLayer(hospitalLayer)) map.addLayer(hospitalLayer);
            }} else if (map.hasLayer(hospitalLayer)) {{
                map.removeLayer(hospitalLayer);
            }}
        }}

        map.on('popupopen', function(event) {{
            const gridId = event.popup && event.popup._destinationGridId;
            activeDestinationGridId = gridId ? String(gridId) : null;
            syncHospitalVisibility();
        }});

        map.on('popupclose', function() {{
            activeDestinationGridId = null;
            syncHospitalVisibility();
        }});

        map.on('hospitalvisibilitychange', syncHospitalVisibility);

        function escapeHtml(value) {{
            return String(value).replace(/[&<>\"']/g, function(character) {{
                return {{
                    '&': '&amp;',
                    '<': '&lt;',
                    '>': '&gt;',
                    '\"': '&quot;',
                    "'": '&#39;'
                }}[character];
            }});
        }}

        function formatSeconds(seconds) {{
            return `${{Number(seconds).toLocaleString(undefined, {{
                maximumFractionDigits: 1
            }})}}秒（${{(Number(seconds) / 60).toFixed(1)}}分）`;
        }}

        function createPopupContent(gridId) {{
            const detail = popupDetails[gridId];
            if (!detail) {{
                return '<div style="padding:10px;">統計データがありません。</div>';
            }}

            const demandEntries = Object.entries(detail.demand || {{}});
            const maxDemand = Math.max(
                1,
                ...demandEntries.map(function(entry) {{ return Number(entry[1]); }})
            );

            let content = `
                <div style="width:340px;max-width:100%;font-family:sans-serif;">
                    <h3 style="margin:0 0 12px;font-size:17px;">
                        ${{escapeHtml(gridId)}}
                    </h3>
                    <h4 style="margin:8px 0;font-size:14px;">
                        時間帯別の救急出動件数
                    </h4>
            `;

            if (demandEntries.length === 0) {{
                content += '<p>出動件数データがありません。</p>';
            }} else {{
                demandEntries.forEach(function(entry) {{
                    const period = entry[0];
                    const count = Number(entry[1]);
                    const width = Math.max(0, count / maxDemand * 100);
                    content += `
                        <div style="margin:8px 0;">
                            <div style="display:flex;justify-content:space-between;gap:8px;font-size:12px;margin-bottom:3px;">
                                <span>${{escapeHtml(period)}}</span>
                                <strong>${{count.toLocaleString()}}件</strong>
                            </div>
                            <div style="height:13px;background:#eeeeee;border-radius:3px;overflow:hidden;">
                                <div style="height:13px;width:${{width}}%;background:#e76f51;"></div>
                            </div>
                        </div>
                    `;
                }});
            }}

            content += '<hr style="margin:14px 0;"><h4 style="margin:8px 0;font-size:14px;">現場到着所要時間</h4>';

            if (detail.arrival) {{
                const arrival = detail.arrival;
                const maxDuration = Math.max(
                    Number(arrival.average), Number(arrival.median), 1
                );
                const averageWidth = Number(arrival.average) / maxDuration * 100;
                const medianWidth = Number(arrival.median) / maxDuration * 100;

                content += `
                    <table style="width:100%;border-collapse:collapse;font-size:12px;">
                        <tr>
                            <th style="text-align:left;padding:5px 2px;">平均</th>
                            <td style="text-align:right;padding:5px 2px;">${{formatSeconds(arrival.average)}}</td>
                        </tr>
                        <tr>
                            <th style="text-align:left;padding:5px 2px;">中央値</th>
                            <td style="text-align:right;padding:5px 2px;">${{formatSeconds(arrival.median)}}</td>
                        </tr>
                        <tr>
                            <th style="text-align:left;padding:5px 2px;">対象出動件数</th>
                            <td style="text-align:right;padding:5px 2px;">${{Number(arrival.count).toLocaleString()}}件</td>
                        </tr>
                    </table>
                    <div style="margin-top:10px;font-size:12px;">
                        <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
                            <span>平均</span><strong>${{formatSeconds(arrival.average)}}</strong>
                        </div>
                        <div style="height:12px;background:#eeeeee;border-radius:3px;overflow:hidden;margin-bottom:8px;">
                            <div style="height:12px;width:${{averageWidth}}%;background:#457b9d;"></div>
                        </div>
                        <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
                            <span>中央値</span><strong>${{formatSeconds(arrival.median)}}</strong>
                        </div>
                        <div style="height:12px;background:#eeeeee;border-radius:3px;overflow:hidden;">
                            <div style="height:12px;width:${{medianWidth}}%;background:#2a9d8f;"></div>
                        </div>
                    </div>
                `;
            }} else {{
                content += '<p style="font-size:12px;">このグリッドには到着時間の統計データがありません。</p>';
            }}

            content += '<hr style="margin:14px 0;"><h4 style="margin:8px 0;font-size:14px;">主な搬送先</h4>';

            const destinations = detail.destinations || [];
            if (destinations.length === 0) {{
                content += '<p style="font-size:12px;">搬送先の記録がありません。</p>';
            }} else {{
                const maxDestinationCount = Math.max(
                    1,
                    ...destinations.map(function(destination) {{
                        return Number(destination.count);
                    }})
                );
                content += '<ol style="padding-left:22px;margin:6px 0;font-size:12px;">';
                destinations.forEach(function(destination) {{
                    const count = Number(destination.count);
                    const width = Math.max(0, count / maxDestinationCount * 100);
                    content += `
                        <li style="margin:7px 0;">
                            <div style="display:flex;justify-content:space-between;gap:8px;">
                                <span>${{escapeHtml(destination.name)}} <small>(ID: ${{escapeHtml(destination.id)}})</small></span>
                                <strong>${{count.toLocaleString()}}件</strong>
                            </div>
                            <div style="height:9px;background:#eeeeee;border-radius:3px;overflow:hidden;margin-top:3px;">
                                <div style="height:9px;width:${{width}}%;background:#e76f51;"></div>
                            </div>
                        </li>
                    `;
                }});
                content += '</ol>';
            }}

            content += '</div>';
            return content;
        }}

        function bindGridClickEvents(geoJsonLayer) {{
            if (!geoJsonLayer || typeof geoJsonLayer.eachLayer !== 'function') {{
                console.error('グリッドレイヤーを取得できません:', geoJsonLayer);
                return;
            }}

            geoJsonLayer.eachLayer(function(featureLayer) {{
                featureLayer.on('click', function(event) {{
                    const properties = featureLayer.feature && featureLayer.feature.properties;
                    const gridId = properties && properties['グリッドID'];
                    if (!gridId) {{
                        console.warn('クリックしたグリッドにグリッドIDがありません。', properties);
                        return;
                    }}

                    const popup = L.popup({{ maxWidth: 380, maxHeight: 560 }});
                    popup._destinationGridId = String(gridId);
                    popup
                        .setLatLng(event.latlng)
                        .setContent(createPopupContent(String(gridId)))
                        .openOn(map);
                }});
            }});
        }}

        clickableLayers.forEach(function(layerName) {{
            const layer = window[layerName];
            if (layer) {{
                bindGridClickEvents(layer);
            }} else {{
                console.error('クリック対象レイヤーが見つかりません:', layerName);
            }}
        }});
    }});
    </script>
    """

    map_object.get_root().html.add_child(folium.Element(popup_script))

    # 凡例は切り替えに合わせてJavaScript側で表示するため、個別に追加しない。
    output_file_path.parent.mkdir(parents=True, exist_ok=True)
    map_object.save(str(output_file_path))

    print()
    print('===== 統合グリッド分析マップの生成完了 =====')
    print(f'出動件数の時間帯数: {len(time_periods)}区分')
    print(f'平均所要時間の表示グリッド数: {len(arrival_features):,}個')
    print(f'平均所要時間の最小値: {min_duration:.1f}秒')
    print(f'平均所要時間の最大値: {max_duration:.1f}秒')
    print(
        f'{COLOR_SCALE_PERCENTILE}パーセンタイル: {percentile:.1f}秒'
    )
    print(f'出力先: {output_file_path}')


# ============================================================
# メイン処理
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description='救急出動件数と平均現場到着所要時間を切り替え表示します．'
    )
    parser.add_argument(
        '--dispatches-file-path',
        type=str,
        default=INPUT_DISPATCHES_FILE_PATH,
        help='出動データCSVのパス',
    )
    parser.add_argument(
        '--demand-statistics-file-path',
        type=str,
        default=INPUT_DEMAND_STATISTICS_FILE_PATH,
        help='救急出動件数のグリッド集計CSVのパス',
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
        '--arrival-statistics-file-path',
        type=str,
        default=OUTPUT_ARRIVAL_STATISTICS_FILE_PATH,
        help='平均所要時間のグリッド集計CSVの出力先',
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
        help='平均所要時間を表示するグリッドの最低出動件数',
    )
    parser.add_argument(
        '--grid-size',
        type=int,
        default=GRID_SIZE,
        help='グリッドの一辺の長さ（m）',
    )
    args = parser.parse_args()

    if args.minimum_dispatch_count < 1:
        parser.error('--minimum-dispatch-count は1以上にしてください．')
    if args.grid_size <= 0:
        parser.error('--grid-size は1以上にしてください．')

    dispatches_file_path = OUTPUT_DIRECTORY_PATH / args.dispatches_file_path
    demand_statistics_file_path = (
        OUTPUT_DIRECTORY_PATH / args.demand_statistics_file_path
    )
    geojson_file_path = OUTPUT_DIRECTORY_PATH / args.geojson_file_path
    arrival_statistics_file_path = (
        OUTPUT_DIRECTORY_PATH / args.arrival_statistics_file_path
    )
    output_file_path = OUTPUT_DIRECTORY_PATH / args.output_file_path
    hospital_file_path = Path(args.hospital_file_path)

    # GeoJSONに保存されたグリッド設定を到着時間集計にも適用する。
    # 古いGeoJSON（メタデータなし）の場合は定数/CLIの設定を使う。
    projected_crs = PROJECTED_CRS
    effective_grid_size = args.grid_size
    if geojson_file_path.exists():
        with open(geojson_file_path, 'r', encoding='utf-8') as file:
            geojson_metadata = json.load(file)
        if geojson_metadata.get('grid_size') is not None:
            effective_grid_size = int(geojson_metadata['grid_size'])
        if geojson_metadata.get('projected_crs'):
            projected_crs = str(geojson_metadata['projected_crs'])

    create_arrival_time_statistics(
        dispatches_file_path=dispatches_file_path,
        output_file_path=arrival_statistics_file_path,
        grid_size=effective_grid_size,
        projected_crs=projected_crs,
    )

    create_grid_analysis_map(
        dispatches_file_path=dispatches_file_path,
        demand_statistics_file_path=demand_statistics_file_path,
        arrival_statistics_file_path=arrival_statistics_file_path,
        geojson_file_path=geojson_file_path,
        hospital_file_path=hospital_file_path,
        output_file_path=output_file_path,
        zoom_start=args.zoom_start,
        minimum_dispatch_count=args.minimum_dispatch_count,
        grid_size=effective_grid_size,
        projected_crs=projected_crs,
    )


if __name__ == '__main__':
    main()
