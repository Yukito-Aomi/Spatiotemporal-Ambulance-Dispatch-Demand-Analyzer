# -*- coding: UTF-8 -*-


import argparse
from pathlib import Path

import folium

from src.constants import (
    CENTER_POINT_NAGOYA,
    DISPATCHES_COLUMNS,
    OUTPUT_DIRECTORY_PATH,
    ZOOM_START,
)


import argparse
import html
from pathlib import Path

import folium
import pandas as pd
from folium.plugins import MarkerCluster


OUTPUT_FILE_PATH = 'maps/dispatch_map.html'


def generate_dispatch_map(
    input_file_path,
    output_file_path: str = str(OUTPUT_DIRECTORY_PATH / OUTPUT_FILE_PATH),
    zoom_start: int = ZOOM_START,
    limit: int = 0,
) -> None:
    """
    救急出動履歴がプロットされた地図を生成する関数．

    :param input_file_path:
        入力元となる救急出動データのパス．

    :param output_file_path:
        出力先となる地図データのパス．

    :param zoom_start:
        地図の初期ズームレベル．
    """

    # 救急出動データを読み込む
    df = pd.read_csv(
        input_file_path,
        dtype={DISPATCHES_COLUMNS[0]: 'string'},
    )

    # 描画対象のデータ件数を制限する
    if limit > 0:
        df = df.head(limit)

    # 緯度・経度を数値型に変換する
    df[DISPATCHES_COLUMNS[4]] = pd.to_numeric(
        df[DISPATCHES_COLUMNS[4]],
        errors='coerce',
    )
    df[DISPATCHES_COLUMNS[5]] = pd.to_numeric(
        df[DISPATCHES_COLUMNS[5]],
        errors='coerce',
    )
    # 緯度・経度が欠損しているデータを除外する
    df = df.dropna(
        subset=[
            DISPATCHES_COLUMNS[4],
            DISPATCHES_COLUMNS[5],
        ]
    )
    # 緯度・経度の有効範囲を確認する
    df = df[
        df[DISPATCHES_COLUMNS[4]].between(-90, 90)
        & df[DISPATCHES_COLUMNS[5]].between(-180, 180)
    ]
    if df.empty:
        print('⚠️ 地図にプロットできる救急出動データがありません．')
        return

    # 地図オブジェクトを生成する
    map = folium.Map(location=CENTER_POINT_NAGOYA, zoom_start=zoom_start)

    # マーカーをグループ化する
    marker_cluster = MarkerCluster(name='通報現場').add_to(map)

    # 救急出動データを１件ずつプロットする
    for _, row in df.iterrows():
        # ポップアップに表示する情報
        popup_html = f"""
            <div style="width: 220px;">
                <b>車両コード：</b>{html.escape(str(row[DISPATCHES_COLUMNS[0]]))}<br>
                <b>通報時刻：</b>{html.escape(str(row[DISPATCHES_COLUMNS[1]]))}<br>
                <b>現場到着時刻：</b>{html.escape(str(row[DISPATCHES_COLUMNS[2]]))}<br>
                <b>現場到着所要時間：</b>{html.escape(str(row[DISPATCHES_COLUMNS[3]]))} 秒
            </div>
        """

        # マーカーを追加する
        folium.CircleMarker(
            location=[
                row[DISPATCHES_COLUMNS[4]],
                row[DISPATCHES_COLUMNS[5]],
            ],
            radius=5,
            color='red',
            fill=True,
            fill_color='red',
            fill_opacity=0.7,
            tooltip=f'車両コード: {html.escape(str(row[DISPATCHES_COLUMNS[0]]))}',
            popup=folium.Popup(popup_html, max_width=300),
        ).add_to(marker_cluster)

    # レイヤーコントロールを追加する
    folium.LayerControl().add_to(map)

    # 地図オブジェクトを書き出す
    output_path = Path(output_file_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    map.save(output_path)

    print(f'✅ {len(df):,}件の救急出動データがプロットされた地図データ（{output_path}）を保存しました．')


def main() -> None:

    # コマンドライン引数を設定する
    parser = argparse.ArgumentParser(
        description='救急出動履歴がプロットされた地図を生成します．'
    )
    parser.add_argument(
        '--input-file-path',
        type=str,
        required=True,
        help='入力元となる救急出動データのパス',
    )
    parser.add_argument(
        '--output-file-path',
        type=str,
        default=OUTPUT_FILE_PATH,
        help='出力される地図のファイル名',
    )
    parser.add_argument(
        '--zoom-start',
        type=int,
        default=int(ZOOM_START),
        help='地図の初期ズームレベル',
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=0,
        help='地図に描画するデータ件数（0の場合は全件）',
    )
    args = parser.parse_args()
    
    # 入力元および出力先のパスを設定する
    input_file_path = Path(args.input_file_path)
    output_file_path = OUTPUT_DIRECTORY_PATH / Path(args.output_file_path)
    
    # 入力元となるファイルの存在を確認する
    if not input_file_path.is_file():
        print(f'⚠️ 入力元となるファイル（{input_file_path}）が存在しません．')
        return
    
    # 地図を生成する
    generate_dispatch_map(str(input_file_path), str(output_file_path), args.zoom_start, args.limit)


if __name__ == '__main__':
    # `python -m src.visualization.create_dispatch_map --input-file-path output/data/dispatches.csv --limit 100`
    main()
