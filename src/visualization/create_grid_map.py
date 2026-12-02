# -*- coding: UTF-8 -*-


import argparse
import json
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

# 入力ファイル
INPUT_STATISTICS_FILE_PATH = 'data/grid_statistics.csv'
INPUT_GEOJSON_FILE_PATH = 'data/grid_coordinates.geojson'

# 出力ファイル
OUTPUT_FILE_PATH = 'maps/grid_map.html'

# CSVのカラム名
GRID_ID = 'グリッドID'
TIME_PERIOD = '時間帯'
COUNT = '件数'

ENCODING = 'utf-8-sig'


# ============================================================
# 地図生成
# ============================================================

def create_grid_map(
    statistics_file_path: Path,
    geojson_file_path: Path,
    output_file_path: Path,
    zoom_start: int = ZOOM_START,
):
    """
    救急需要を500mグリッド単位で地図上に可視化する。

    :param statistics_file_path: グリッド集計CSVのパス
    :param geojson_file_path: グリッドGeoJSONのパス
    :param output_file_path: 地図HTMLの出力先
    :param zoom_start: 地図の初期ズーム倍率
    """

    print('グリッド地図の生成を開始します．')

    # --------------------------------------------------------
    # 1. データ読み込み
    # --------------------------------------------------------

    print('集計データを読み込んでいます．')

    statistics = pd.read_csv(
        statistics_file_path,
        encoding=ENCODING,
    )

    with open(
        geojson_file_path,
        'r',
        encoding='utf-8',
    ) as file:
        geojson = json.load(file)

    # 必要なカラムを確認
    required_columns = [
        GRID_ID,
        TIME_PERIOD,
        COUNT,
    ]

    missing_columns = [
        column for column in required_columns
        if column not in statistics.columns
    ]

    if missing_columns:
        raise ValueError(
            f'必要なカラムが存在しません: {missing_columns}'
        )

    # --------------------------------------------------------
    # 2. 件数の最大値を取得
    # --------------------------------------------------------

    # 全時間帯・全グリッドにおける最大出動件数
    max_count = int(statistics[COUNT].max())

    # 全時間帯で共通のカラースケール
    color_map = linear.YlOrRd_09.scale(
        0,
        max(max_count, 1),
    )

    color_map.caption = f'救急出動件数（最大: {max_count:,}件）'

    # --------------------------------------------------------
    # 3. 地図を生成
    # --------------------------------------------------------

    print('地図を生成しています．')

    map_object = folium.Map(
        location=CENTER_POINT_NAGOYA,
        zoom_start=zoom_start,
        tiles='OpenStreetMap',
    )

    # --------------------------------------------------------
    # 4. 時間帯ごとのグリッドを描画
    # --------------------------------------------------------

    print('グリッドを描画しています．')

    time_periods = statistics[TIME_PERIOD].drop_duplicates().tolist()

    feature_groups = []

    for index, period in enumerate(time_periods):

        print(f'  {period} を描画しています．')

        # グリッドIDと件数の対応表
        period_statistics = statistics[
            statistics[TIME_PERIOD] == period
        ]

        count_lookup = dict(
            zip(
                period_statistics[GRID_ID],
                period_statistics[COUNT],
            )
        )

        # 時間帯ごとのレイヤー
        feature_group = folium.FeatureGroup(
            name=period,
            show=(index == 0),
        )

        # GeoJSONの各グリッドに件数を追加
        features = []

        for feature in geojson['features']:

            grid_id = feature['properties'][GRID_ID]

            feature_copy = {
                **feature,
                'properties': {
                    **feature['properties'],
                    COUNT: int(count_lookup.get(grid_id, 0)),
                },
            }

            features.append(feature_copy)

        period_geojson = {
            'type': 'FeatureCollection',
            'features': features,
        }

        # グリッドの色を設定
        def style_function(feature):

            count = feature['properties'][COUNT]

            if count == 0:
                fill_color = '#f5f5f5'
            else:
                fill_color = color_map(count)

            return {
                'fillColor': fill_color,
                'color': '#555555',
                'weight': 0.4,
                'fillOpacity': 0.7,
            }

        # GeoJSONを地図に追加
        folium.GeoJson(
            data=period_geojson,
            style_function=style_function,
            tooltip=folium.GeoJsonTooltip(
                fields=[GRID_ID, COUNT],
                aliases=['グリッドID:', '救急出動件数:'],
                localize=True,
                sticky=True,
            ),
        ).add_to(feature_group)

        feature_group.add_to(map_object)

        feature_groups.append(feature_group)

    # --------------------------------------------------------
    # 5. 凡例・レイヤー切り替え
    # --------------------------------------------------------

    color_map.add_to(map_object)

    # folium.LayerControl(
    #     collapsed=False,
    # ).add_to(map_object)

    # --------------------------------------------------------
    # 5. ラジオボタン形式の時間帯切り替え
    # --------------------------------------------------------

    print('時間帯切り替えを設定しています．')

    # 地図のJavaScript変数名を取得
    map_name = map_object.get_name()

    # 時間帯ごとのFeatureGroupのJavaScript変数名を取得
    layer_names = [
        feature_group.get_name()
        for feature_group in feature_groups
    ]

    # JavaScriptに渡すデータ
    layers_json = json.dumps(
        [
            {
                'name': period,
                'layer': layer_name,
            }
            for period, layer_name in zip(
                time_periods,
                layer_names,
            )
        ],
        ensure_ascii=False,
    )

    # ラジオボタン形式のコントロール
    radio_control = f"""
    <script>
    document.addEventListener('DOMContentLoaded', function() {{

        const map = {map_name};
        const layers = {layers_json};

        const control = L.control({{
            position: 'topright'
        }});

        control.onAdd = function(map) {{

            const container = L.DomUtil.create(
                'div',
                'leaflet-control-layers leaflet-control'
            );

            container.style.background = 'white';
            container.style.padding = '10px';
            container.style.borderRadius = '5px';
            container.style.maxHeight = '300px';
            container.style.overflowY = 'auto';

            let html = '<strong>時間帯</strong><br>';

            layers.forEach(function(item, index) {{

                html += `
                    <label style="
                        display: block;
                        margin: 5px 0;
                        cursor: pointer;
                    ">
                        <input
                            type="radio"
                            name="time-period"
                            value="${{index}}"
                            ${{index === 0 ? 'checked' : ''}}
                        >
                        ${{item.name}}
                    </label>
                `;
            }});

            container.innerHTML = html;

            L.DomEvent.disableClickPropagation(container);

            container.querySelectorAll(
                'input[name="time-period"]'
            ).forEach(function(radio) {{

                radio.addEventListener('change', function() {{

                    layers.forEach(function(item, index) {{

                        if (map.hasLayer(window[item.layer])) {{
                            map.removeLayer(window[item.layer]);
                        }}

                        if (index === Number(radio.value)) {{
                            map.addLayer(window[item.layer]);
                        }}
                    }});
                }});
            }});

            return container;
        }};

        control.addTo(map);

    }});
    </script>
    """

    map_object.get_root().html.add_child(
        folium.Element(radio_control)
    )

    # --------------------------------------------------------
    # 6. HTML出力
    # --------------------------------------------------------

    output_file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    map_object.save(str(output_file_path))

    print()
    print('===== グリッド地図の生成完了 =====')
    print(f'グリッド数: {len(geojson["features"]):,}個')
    print(f'時間帯数: {len(time_periods)}区分')
    print(f'最大出動件数: {max_count:,}件')
    print(f'出力先: {output_file_path}')


# ============================================================
# メイン処理
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description='500mグリッド単位の救急需要を地図上に可視化します．'
    )

    parser.add_argument(
        '--statistics-file-path',
        type=str,
        default=INPUT_STATISTICS_FILE_PATH,
        help='グリッド集計CSVのパス',
    )

    parser.add_argument(
        '--geojson-file-path',
        type=str,
        default=INPUT_GEOJSON_FILE_PATH,
        help='グリッドGeoJSONのパス',
    )

    parser.add_argument(
        '--output-file-path',
        type=str,
        default=OUTPUT_FILE_PATH,
        help='地図HTMLの出力先',
    )

    parser.add_argument(
        '--zoom-start',
        type=int,
        default=ZOOM_START,
        help='地図の初期ズーム倍率',
    )

    args = parser.parse_args()

    statistics_file_path = (
        OUTPUT_DIRECTORY_PATH / args.statistics_file_path
    )

    geojson_file_path = (
        OUTPUT_DIRECTORY_PATH / args.geojson_file_path
    )

    output_file_path = (
        OUTPUT_DIRECTORY_PATH / args.output_file_path
    )

    create_grid_map(
        statistics_file_path=statistics_file_path,
        geojson_file_path=geojson_file_path,
        output_file_path=output_file_path,
        zoom_start=args.zoom_start,
    )


if __name__ == '__main__':
    # `python -m src.visualization.create_grid_map`
    main()
