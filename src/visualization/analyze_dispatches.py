
# -*- coding: UTF-8 -*-


import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.constants import OUTPUT_DIRECTORY_PATH


# ============================================================
# 定数
# ============================================================

INPUT_FILE_PATH = OUTPUT_DIRECTORY_PATH / 'data/dispatches.csv'

OUTPUT_DIRECTORY_PATH_DEFAULT = (
    OUTPUT_DIRECTORY_PATH / 'figures/dispatches'
)

RECEIVED_AT = '通報時刻'

ENCODING = 'utf-8-sig'

# 曜日（月曜日始まり）
WEEKDAYS = [
    '月曜日',
    '火曜日',
    '水曜日',
    '木曜日',
    '金曜日',
    '土曜日',
    '日曜日',
]

# グラフの設定
FIGURE_SIZE = (12, 6)
DPI = 300


# ============================================================
# 集計処理
# ============================================================

def aggregate_hourly_dispatches(
    dispatches: pd.DataFrame,
) -> pd.DataFrame:
    """
    時間帯別の1日あたり平均救急出動件数を集計する。

    :param dispatches: 救急出動データ
    :return: 時間帯別の集計結果
    """

    # 日付単位の出動件数
    daily_dispatches = (
        dispatches
        .groupby(dispatches[RECEIVED_AT].dt.normalize())
        .size()
    )

    # 記録日数
    recorded_days = len(daily_dispatches)

    # 時間帯別の出動件数
    hourly_dispatches = (
        dispatches[RECEIVED_AT]
        .dt.hour
        .value_counts()
        .reindex(range(24), fill_value=0)
        .sort_index()
    )

    # 時間帯別集計
    statistics = pd.DataFrame({
        '時間': range(24),
        '時間帯': [
            f'{hour:02d}:00'
            for hour in range(24)
        ],
        '出動件数': hourly_dispatches.values,
    })

    # 1日あたり平均出動件数
    statistics['1日平均出動件数'] = (
        statistics['出動件数'] / recorded_days
    )

    return statistics


def aggregate_monthly_dispatches(
    dispatches: pd.DataFrame,
) -> pd.DataFrame:
    """
    月別の1日あたり平均救急出動件数を集計する。

    :param dispatches: 救急出動データ
    :return: 月別の集計結果
    """

    # 日付単位の出動件数
    daily_dispatches = (
        dispatches
        .groupby(dispatches[RECEIVED_AT].dt.normalize())
        .size()
    )

    # 月別の出動件数
    monthly_dispatches = (
        daily_dispatches
        .groupby(daily_dispatches.index.to_period('M'))
        .sum()
    )

    # 月別の記録日数
    monthly_days = (
        daily_dispatches
        .groupby(daily_dispatches.index.to_period('M'))
        .size()
    )

    # 月別集計
    statistics = pd.DataFrame({
        '年月': monthly_dispatches.index.astype(str),
        '出動件数': monthly_dispatches.values,
        '記録日数': monthly_days.values,
    })

    # 1日あたり平均出動件数
    statistics['1日平均出動件数'] = (
        statistics['出動件数']
        / statistics['記録日数']
    )

    return statistics


def aggregate_weekly_dispatches(
    dispatches: pd.DataFrame,
) -> pd.DataFrame:
    """
    曜日別の1日あたり平均救急出動件数を集計する。

    :param dispatches: 救急出動データ
    :return: 曜日別の集計結果
    """

    # 日付単位の出動件数
    daily_dispatches = (
        dispatches
        .groupby(dispatches[RECEIVED_AT].dt.normalize())
        .size()
    )

    # 曜日別の出動件数
    weekly_dispatches = (
        daily_dispatches
        .groupby(daily_dispatches.index.dayofweek)
        .sum()
        .reindex(range(7), fill_value=0)
    )

    # 曜日別の記録日数
    weekly_days = (
        daily_dispatches
        .groupby(daily_dispatches.index.dayofweek)
        .size()
        .reindex(range(7), fill_value=0)
    )

    # 曜日別集計
    statistics = pd.DataFrame({
        '曜日': WEEKDAYS,
        '出動件数': weekly_dispatches.values,
        '記録日数': weekly_days.values,
    })

    # 1日あたり平均出動件数
    statistics['1日平均出動件数'] = (
        statistics['出動件数']
        / statistics['記録日数'].replace(0, float('nan'))
    )

    return statistics


# ============================================================
# 可視化処理
# ============================================================

def create_hourly_dispatches_chart(
    statistics: pd.DataFrame,
    output_file_path: Path,
) -> None:
    """
    時間帯別の1日あたり平均救急出動件数を棒グラフで可視化する。

    :param statistics: 時間帯別の集計結果
    :param output_file_path: 出力ファイルパス
    """

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    ax.bar(
        statistics['時間帯'],
        statistics['1日平均出動件数'],
        width=0.7,
    )

    ax.set_title('時間帯別1日平均救急出動件数')
    ax.set_xlabel('時間帯')
    ax.set_ylabel('1日平均出動件数（件/日）')

    ax.set_xticks(range(24))
    ax.tick_params(axis='x', rotation=45)

    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(
        output_file_path,
        dpi=DPI,
        bbox_inches='tight',
    )

    plt.close(fig)


def create_monthly_dispatches_chart(
    statistics: pd.DataFrame,
    output_file_path: Path,
) -> None:
    """
    月別の1日あたり平均救急出動件数を折れ線グラフで可視化する。

    :param statistics: 月別の集計結果
    :param output_file_path: 出力ファイルパス
    """

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    ax.plot(
        statistics['年月'],
        statistics['1日平均出動件数'],
        marker='o',
        linewidth=2,
    )

    ax.set_title('月別1日平均救急出動件数')
    ax.set_xlabel('月')
    ax.set_ylabel('1日平均出動件数（件/日）')

    ax.tick_params(axis='x', rotation=45)

    ax.grid(axis='both', linestyle='--', alpha=0.5)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(
        output_file_path,
        dpi=DPI,
        bbox_inches='tight',
    )

    plt.close(fig)


def create_weekly_dispatches_chart(
    statistics: pd.DataFrame,
    output_file_path: Path,
) -> None:
    """
    曜日別の1日あたり平均救急出動件数を棒グラフで可視化する。

    :param statistics: 曜日別の集計結果
    :param output_file_path: 出力ファイルパス
    """

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    ax.bar(
        statistics['曜日'],
        statistics['1日平均出動件数'],
        width=0.6,
    )

    ax.set_title('曜日別1日平均救急出動件数')
    ax.set_xlabel('曜日')
    ax.set_ylabel('1日平均出動件数（件/日）')

    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(
        output_file_path,
        dpi=DPI,
        bbox_inches='tight',
    )

    plt.close(fig)


# ============================================================
# メイン処理
# ============================================================

def analyze_dispatches(
    input_file_path: Path,
    output_directory_path: Path,
) -> None:
    """
    救急出動データを集計・可視化する。

    :param input_file_path: 入力CSVファイルパス
    :param output_directory_path: 出力ディレクトリパス
    """

    print('救急出動データを読み込んでいます...')

    dispatches = pd.read_csv(
        input_file_path,
        encoding=ENCODING,
        dtype={'車両コード': str},
    )

    if RECEIVED_AT not in dispatches.columns:
        raise ValueError(
            f'必要なカラムが存在しません: {RECEIVED_AT}'
        )

    # 通報時刻を日時型に変換
    dispatches[RECEIVED_AT] = pd.to_datetime(
        dispatches[RECEIVED_AT],
        errors='coerce',
    )

    # 日時が不正なデータを除外
    invalid_count = dispatches[RECEIVED_AT].isna().sum()

    dispatches = dispatches.dropna(
        subset=[RECEIVED_AT]
    ).copy()

    if dispatches.empty:
        raise ValueError('有効な通報時刻データがありません。')

    print(f'有効な出動件数: {len(dispatches):,}件')

    if invalid_count:
        print(f'除外したデータ: {invalid_count:,}件')

    # ========================================================
    # 集計
    # ========================================================

    hourly_statistics = aggregate_hourly_dispatches(
        dispatches
    )

    monthly_statistics = aggregate_monthly_dispatches(
        dispatches
    )

    weekly_statistics = aggregate_weekly_dispatches(
        dispatches
    )

    # ========================================================
    # 出力ディレクトリ作成
    # ========================================================

    output_directory_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # CSV出力
    # ========================================================

    hourly_statistics.to_csv(
        output_directory_path / 'hourly_dispatches.csv',
        index=False,
        encoding=ENCODING,
    )

    monthly_statistics.to_csv(
        output_directory_path / 'monthly_dispatches.csv',
        index=False,
        encoding=ENCODING,
    )

    weekly_statistics.to_csv(
        output_directory_path / 'weekly_dispatches.csv',
        index=False,
        encoding=ENCODING,
    )

    # ========================================================
    # グラフ生成
    # ========================================================

    create_hourly_dispatches_chart(
        hourly_statistics,
        output_directory_path / 'hourly_dispatches.png',
    )

    create_monthly_dispatches_chart(
        monthly_statistics,
        output_directory_path / 'monthly_dispatches.png',
    )

    create_weekly_dispatches_chart(
        weekly_statistics,
        output_directory_path / 'weekly_dispatches.png',
    )

    # ========================================================
    # 分析結果表示
    # ========================================================

    print('\n分析が完了しました。')
    print(f'出力先: {output_directory_path}')

    print(f'\n総出動件数: {len(dispatches):,}件')

    print(
        f'分析期間: {dispatches[RECEIVED_AT].min()} ～ '
        f'{dispatches[RECEIVED_AT].max()}'
    )

    print('\n時間帯別1日平均出動件数:')
    print(
        hourly_statistics[
            ['時間帯', '出動件数', '1日平均出動件数']
        ].to_string(index=False)
    )

    print('\n月別1日平均出動件数:')
    print(
        monthly_statistics.to_string(index=False)
    )

    print('\n曜日別1日平均出動件数:')
    print(
        weekly_statistics.to_string(index=False)
    )


# ============================================================
# コマンドライン引数
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description='救急出動データの基礎統計分析を行います。'
    )

    parser.add_argument(
        '--input-file-path',
        type=Path,
        default=INPUT_FILE_PATH,
        help='入力CSVファイルパス',
    )

    parser.add_argument(
        '--output-directory-path',
        type=Path,
        default=OUTPUT_DIRECTORY_PATH_DEFAULT,
        help='出力ディレクトリパス',
    )

    args = parser.parse_args()

    if not args.input_file_path.is_file():
        parser.error(
            f'入力ファイルが存在しません: {args.input_file_path}'
        )

    analyze_dispatches(
        input_file_path=args.input_file_path,
        output_directory_path=args.output_directory_path,
    )


if __name__ == '__main__':
    # python -m src.visualization.analyze_dispatches
    #
    # python -m src.visualization.analyze_dispatches \
    #     --input-file-path output/data/dispatches.csv \
    #     --output-directory-path output/data/figures/dispatches

    main()
