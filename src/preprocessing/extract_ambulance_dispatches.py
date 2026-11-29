# -*- coding: UTF-8 -*-


import argparse
from pathlib import Path

import pandas as pd

from src.constants import (
    AVM_DATA_COLUMNS,
    DISPATCHES_COLUMNS,
    OUTPUT_DIRECTORY_PATH,
    STATUSES,
)


def extract_dispatches(df: pd.DataFrame) -> pd.DataFrame:
    """
    AVMシステムデータの動態から救急出動履歴を抽出する関数．

    :param df:
        AVMシステムデータ．

    :return:
        救急出動データ．
    """

    # データをコピーする
    df = df.copy()

    # 受信時刻を日時型に変換する
    df[AVM_DATA_COLUMNS[3]] = pd.to_datetime(
        df[AVM_DATA_COLUMNS[3]],
        errors='coerce',
    )

    # 必要なデータが欠損している行を除外する
    df = df.dropna(
        subset=[
            AVM_DATA_COLUMNS[1],  # 車両コード
            AVM_DATA_COLUMNS[3],  # 受信時刻
            AVM_DATA_COLUMNS[4],  # 緯度
            AVM_DATA_COLUMNS[5],  # 経度
            AVM_DATA_COLUMNS[6],  # 動態
        ]
    )

    # 車両コードごとに時系列順にソートする
    df = df.sort_values(
        by=[AVM_DATA_COLUMNS[1], AVM_DATA_COLUMNS[3]],
        kind='stable',
    )

    dispatches = []

    # 車両コードごとに処理する
    for vehicle_code, vehicle_df in df.groupby(AVM_DATA_COLUMNS[1], sort=False):
        dispatch = None

        # 時系列順に処理する
        for _, row in vehicle_df.iterrows():
            status = str(row[AVM_DATA_COLUMNS[6]]).strip()

            # 出動状態を検出する
            if status.startswith(list(STATUSES.keys())[0]):
                # 最初の出動状態だけを記録する
                if dispatch is None:
                    dispatch = {
                        DISPATCHES_COLUMNS[0]: vehicle_code,              # 車両コード
                        DISPATCHES_COLUMNS[1]: row[AVM_DATA_COLUMNS[3]],  # 通報時刻
                    }

            # 現場到着状態を検出する
            elif status.startswith(list(STATUSES.keys())[1]):
                # 対応する出動状態が存在する場合
                if dispatch is not None:

                    # 現場到着所要時間を算出する
                    arrival_time = int(
                        (row[AVM_DATA_COLUMNS[3]] - dispatch[DISPATCHES_COLUMNS[1]]).total_seconds()
                    )

                    # １件の救急出動履歴を確定する
                    dispatches.append({
                        **dispatch,
                        DISPATCHES_COLUMNS[2]: row[AVM_DATA_COLUMNS[3]],  # 車両コード
                        DISPATCHES_COLUMNS[3]: arrival_time,              # 現場到着所要時間
                        DISPATCHES_COLUMNS[4]: row[AVM_DATA_COLUMNS[4]],  # 緯度
                        DISPATCHES_COLUMNS[5]: row[AVM_DATA_COLUMNS[5]],  # 経度
                    })

                    dispatch = None

    return pd.DataFrame(
        dispatches,
        columns=DISPATCHES_COLUMNS,
    )


def main() -> None:

    # コマンドライン引数を設定する
    parser = argparse.ArgumentParser(
        description='AVMシステムデータから救急出動履歴を抽出します．'
    )
    parser.add_argument(
        '--input-directory-path',
        type=str,
        required=True,
        help='入力先となるディレクトリのパス',
    )
    parser.add_argument(
        '--output-file-path',
        type=str,
        default='dispatches.csv',
        help='出力先となるファイルのパス',
    )
    args = parser.parse_args()

    # 入出力先のパスを設定する
    input_directory_path = Path(args.input_directory_path)
    output_file_path = OUTPUT_DIRECTORY_PATH / Path(args.output_file_path)

    # 入力先となるディレクトリの存在を確認する
    if not input_directory_path.is_dir():
        print(f'⚠️ 入力先となるディレクトリ（{input_directory_path}）が存在しません．')
        return

    # 入力先となるディレクトリ内から全CSVファイルを取得する
    files = sorted(
        file for file in input_directory_path.rglob('*')
        if file.is_file() and file.suffix.lower() == '.csv'
    )
    # CSVファイルの存在を確認する
    if not files:
        print(f'⚠️ 入力先となるディレクトリ（{str(input_directory_path)}）内にCSVファイルが存在しません．')
        return

    # 出力先ディレクトリを作成する
    output_file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 既存の救急出動データを削除する
    if output_file_path.exists():
        output_file_path.unlink()

    total = len(files)
    digit = len(str(total))

    print('> AVMシステムデータから救急出動履歴を抽出します．')

    # 全AVMシステムデータを処理する
    for current, file in enumerate(files, start=1):
        print(f'\t> [{current:0{digit}d}/{total}] ', end='')

        try:
            # AVMシステムデータを読み込む
            df = pd.read_csv(
                file,
                dtype={AVM_DATA_COLUMNS[1]: 'string'},
            )

            # 救急出動データを取得する
            df = extract_dispatches(df)

            # 救急出動データを保存する
            df.to_csv(
                output_file_path,
                mode='a',
                header=not output_file_path.exists() or output_file_path.stat().st_size == 0,
                index=False,
            )

            print(f'✅ {len(df)}件の救急出動履歴を抽出しました．')

        except Exception as error:
            print(f'⚠️ 救急出動履歴の抽出に失敗しました（{error}）．')

    print(f'> 救急出動データ（{output_file_path}）を保存しました．')


if __name__ == '__main__':
    # `python -m src.preprocessing.extract_ambulance_dispatches --input-directory-path output/data/avm/normalized --output-file-path data/dispatches.csv`
    main()
