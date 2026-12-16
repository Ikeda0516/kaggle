# docs/results

コンペの終わり（12-16）に、結果の置き場 `oof/`（分子ごとの予測があるので公開しない）と DL-BoxII から、集計だけの表と報告を写したもの。中身は元のまま。

| ファイル | 中身 |
|---|---|
| [auto_submissions.csv](auto_submissions.csv) | 提出の一覧（Kaggle の ref・説明・Public・Private） |
| [autojudge.tsv](autojudge.tsv) | 部品の実験の自動の判定（tools/autojudge.py。相手・規則・A/B/C の組の数・差と SE・採否） |
| [ranklab_runs.csv](ranklab_runs.csv) | RankLab（DL-BoxII で GPU の部品を学習し続けた仕組み）の全実行（種類・段・seed・tune の差・秒） |
| [ranklab_report_1207.md](ranklab_report_1207.md) | RankLab の最後の報告（12-07） |
| [stack1_report.md](stack1_report.md) | H-STACK1（12-04）の積み重ねの報告 |
| [agentlab.tsv](agentlab.tsv) | 無人の調査が書いた実験コードの判定（tools/agentjudge.py） |
| [auto_report_1215.md](auto_report_1215.md) | 最終の候補の Trust CV v4（CV の組ごと、12-15） |

過去の類似コンペのまとめと、そこから組んだ実験計画は [../past_competitions/](../past_competitions/)。
