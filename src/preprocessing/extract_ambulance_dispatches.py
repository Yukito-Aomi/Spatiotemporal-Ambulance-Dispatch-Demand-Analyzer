# -*- coding: UTF-8 -*-

"""AVMシステムデータから救急出動履歴を抽出する。"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.constants import (
    AVM_DATA_COLUMNS,
    DISPATCHES_COLUMNS,
    OUTPUT_DIRECTORY_PATH,
    STATUSES,
)


# 同一車両でこの時間以内に発生した出動確認は、同一出動の重複記録として扱う。
DUPLICATE_DISPATCH_INTERVAL = pd.Timedelta(minutes=10)
HOSPITAL_COLUMNS = ['id', '緯度', '経度']
DESTINATION_COLUMN = '搬送先'


def load_hospitals(file_path: Path) -> pd.DataFrame:
    """病院一覧を読み込み、距離計算に必要な列を整える。"""

    if not file_path.is_file():
        print(f'⚠️ 病院一覧（{file_path}）が存在しません。搬送先は空欄になります。')
        return pd.DataFrame(columns=HOSPITAL_COLUMNS)

    last_error = None
    for encoding in ('utf-8-sig', 'cp932'):
        try:
            hospitals = pd.read_csv(
                file_path,
                encoding=encoding,
                dtype={'id': 'string'},
            )
            break
        except UnicodeDecodeError as error:
            last_error = error
    else:
        raise last_error

    missing_columns = [column for column in HOSPITAL_COLUMNS if column not in hospitals.columns]
    if missing_columns:
        raise ValueError(f'病院一覧に必要なカラムがありません: {missing_columns}')

    hospitals = hospitals[HOSPITAL_COLUMNS].copy()
    hospitals['緯度'] = pd.to_numeric(hospitals['緯度'], errors='coerce')
    hospitals['経度'] = pd.to_numeric(hospitals['経度'], errors='coerce')
    hospitals = hospitals.dropna(subset=HOSPITAL_COLUMNS).reset_index(drop=True)

    return hospitals


def find_nearest_hospital_id(
    latitude: object,
    longitude: object,
    hospitals: pd.DataFrame,
) -> object:
    """病院到着時の座標に最も近い病院のidを返す。距離はハaversine距離で計算する。"""

    if hospitals.empty or pd.isna(latitude) or pd.isna(longitude):
        return pd.NA

    latitude = pd.to_numeric(latitude, errors='coerce')
    longitude = pd.to_numeric(longitude, errors='coerce')
    if pd.isna(latitude) or pd.isna(longitude):
        return pd.NA

    earth_radius_km = 6371.0088
    lat1 = np.radians(float(latitude))
    lon1 = np.radians(float(longitude))
    lat2 = np.radians(hospitals['緯度'].to_numpy(dtype=float))
    lon2 = np.radians(hospitals['経度'].to_numpy(dtype=float))

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1
    haversine = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2
    )
    distances = 2 * earth_radius_km * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))
    nearest_index = int(np.argmin(distances))

    return hospitals.iloc[nearest_index]['id']


def get_status_type(status: object) -> object:
    """動態文字列からSTATUSESに定義された状態種別を取得する。"""

    status = str(status).strip()
    for status_type in STATUSES:
        if status.startswith(status_type):
            return status_type
    return None


def extract_dispatches(
    df: pd.DataFrame,
    hospitals: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """AVMデータから出動履歴を抽出し、条件を満たす場合は搬送先を付与する。

    同一車両の出動確認が直前の採用出動から10分以内に複数回記録されている場合、
    最初の出動確認と、その後最初に現れる現場到着を採用する。
    搬送先は「現場到着」→「現場出発」→「病院到着」の順に遷移した場合のみ付与する。
    """

    if hospitals is None:
        hospitals = pd.DataFrame(columns=HOSPITAL_COLUMNS)

    df = df.copy()
    vehicle_column = AVM_DATA_COLUMNS[1]
    timestamp_column = AVM_DATA_COLUMNS[3]
    latitude_column = AVM_DATA_COLUMNS[4]
    longitude_column = AVM_DATA_COLUMNS[5]
    status_column = AVM_DATA_COLUMNS[6]

    df[timestamp_column] = pd.to_datetime(df[timestamp_column], errors='coerce')
    df = df.dropna(subset=[vehicle_column, timestamp_column, status_column])
    df = df.sort_values(
        by=[vehicle_column, timestamp_column],
        kind='stable',
    )

    status_types = list(STATUSES.keys())
    if len(status_types) < 4:
        raise ValueError(
            'STATUSESには少なくとも「出動確認」「現場到着」「現場出発」「病院到着」の'
            '4種類をこの順番で定義してください。'
        )

    dispatch_status, scene_arrival_status, scene_departure_status, hospital_arrival_status = status_types[:4]
    output_columns = [*DISPATCHES_COLUMNS, DESTINATION_COLUMN]
    dispatches = []

    for vehicle_code, vehicle_df in df.groupby(vehicle_column, sort=False):
        # 現在処理中の出動・搬送状態
        current_dispatch = None
        # 直近に採用した出動確認時刻（現場到着後も10分間の重複判定に利用）
        last_accepted_dispatch_time = None
        # 現場到着後、現場出発を確認したか
        scene_departure_confirmed = False

        for _, row in vehicle_df.iterrows():
            timestamp = row[timestamp_column]
            status_type = get_status_type(row[status_column])

            if status_type == dispatch_status:
                # 直近の採用出動確認から10分以内なら重複として無視する。
                if (
                    last_accepted_dispatch_time is not None
                    and timestamp - last_accepted_dispatch_time <= DUPLICATE_DISPATCH_INTERVAL
                ):
                    continue

                # 前の出動が病院到着まで完了していない場合でも、10分を超えた新しい
                # 出動確認が来た場合は、前の搬送先を未確定のまま次の出動に移る。
                current_dispatch = {
                    DISPATCHES_COLUMNS[0]: vehicle_code,
                    DISPATCHES_COLUMNS[1]: timestamp,
                    'scene_arrived': False,
                    'output_index': None,
                }
                last_accepted_dispatch_time = timestamp
                scene_departure_confirmed = False
                continue

            if current_dispatch is None:
                continue

            if status_type == scene_arrival_status and not current_dispatch['scene_arrived']:
                arrival_time = int((timestamp - current_dispatch[DISPATCHES_COLUMNS[1]]).total_seconds())
                dispatch_record = {
                    DISPATCHES_COLUMNS[0]: vehicle_code,
                    DISPATCHES_COLUMNS[1]: current_dispatch[DISPATCHES_COLUMNS[1]],
                    DISPATCHES_COLUMNS[2]: timestamp,
                    DISPATCHES_COLUMNS[3]: arrival_time,
                    DISPATCHES_COLUMNS[4]: row[latitude_column],
                    DISPATCHES_COLUMNS[5]: row[longitude_column],
                    DESTINATION_COLUMN: pd.NA,
                }
                dispatches.append(dispatch_record)
                current_dispatch['scene_arrived'] = True
                current_dispatch['output_index'] = len(dispatches) - 1
                scene_departure_confirmed = False
                continue

            if (
                status_type == scene_departure_status
                and current_dispatch['scene_arrived']
                and not scene_departure_confirmed
            ):
                scene_departure_confirmed = True
                continue

            if (
                status_type == hospital_arrival_status
                and current_dispatch['scene_arrived']
                and scene_departure_confirmed
            ):
                destination_id = find_nearest_hospital_id(
                    row[latitude_column],
                    row[longitude_column],
                    hospitals,
                )
                dispatches[current_dispatch['output_index']][DESTINATION_COLUMN] = destination_id
                current_dispatch = None
                scene_departure_confirmed = False

    return pd.DataFrame(dispatches, columns=output_columns)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='AVMシステムデータから救急出動履歴を抽出します。'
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
    parser.add_argument(
        '--hospital-file-path',
        type=str,
        default='resources/data/hospital_list.csv',
        help='病院一覧CSVファイルのパス',
    )
    args = parser.parse_args()

    input_directory_path = Path(args.input_directory_path)
    output_file_path = OUTPUT_DIRECTORY_PATH / Path(args.output_file_path)
    hospital_file_path = Path(args.hospital_file_path)

    if not input_directory_path.is_dir():
        print(f'⚠️ 入力先となるディレクトリ（{input_directory_path}）が存在しません。')
        return

    files = sorted(
        file for file in input_directory_path.rglob('*')
        if file.is_file() and file.suffix.lower() == '.csv'
    )
    if not files:
        print(f'⚠️ 入力先となるディレクトリ（{input_directory_path}）内にCSVファイルが存在しません。')
        return

    try:
        hospitals = load_hospitals(hospital_file_path)
    except Exception as error:
        print(f'⚠️ 病院一覧の読み込みに失敗しました（{error}）。')
        return

    output_file_path.parent.mkdir(parents=True, exist_ok=True)
    if output_file_path.exists():
        output_file_path.unlink()

    total = len(files)
    digit = len(str(total))
    print('> AVMシステムデータから救急出動履歴を抽出します。')
    print(f'\t> 病院一覧: {len(hospitals)}件')

    for current, file in enumerate(files, start=1):
        print(f'\t> [{current:0{digit}d}/{total}] ', end='')

        try:
            avm_df = pd.read_csv(
                file,
                dtype={AVM_DATA_COLUMNS[1]: 'string'},
            )
            dispatch_df = extract_dispatches(avm_df, hospitals)
            dispatch_df.to_csv(
                output_file_path,
                mode='a',
                header=not output_file_path.exists() or output_file_path.stat().st_size == 0,
                index=False,
                encoding='utf-8-sig',
            )
            destination_count = dispatch_df[DESTINATION_COLUMN].notna().sum()
            print(
                f'✅ {len(dispatch_df)}件の救急出動履歴を抽出しました '
                f'（搬送先特定: {destination_count}件）。'
            )
        except Exception as error:
            print(f'⚠️ 救急出動履歴の抽出に失敗しました（{error}）。')

    print(f'> 救急出動データ（{output_file_path}）を保存しました。')


if __name__ == '__main__':
    # python -m src.preprocessing.extract_ambulance_dispatches --input-directory-path output/data/avm/normalized --output-file-path data/dispatches.csv
    main()
