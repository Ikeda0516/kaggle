# CASMI 2026 — MS/MS スペクトルから分子の構造を当てる（Kaggle）

![Kaggle Bronze Medal (solo)](https://img.shields.io/badge/Kaggle-Bronze%20Medal%20%C2%B7%20Solo-cd7f32?logo=kaggle&logoColor=white)

> 🥉 **銅メダル（ソロ参加）** — Private **685 位 / 7,276 チーム**（上位 9.4%）。2026-12-18 確定。

Kaggle のコードコンペ [Enveda CASMI 2026 - Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)（2026-11〜12-14）に **1 人で** 参加したときのコードと記録。チーム名は Ikeda0516（メンバーは本人だけ）。

## 結果

| 最終に選んだ提出 | Public | Private | 順位（Private） |
|---|---|---|---|
| 1 件目（s531 の系統） | 0.536 | **0.375** | **685 位 / 7,276 チーム → 銅メダル**（銅の線は 727 位） |
| 2 件目（nostrat の系統） | 0.529 | 0.371 | （995 位相当） |

- 順位は 2026-12-18 に確定したもの（Kaggle の検証の後）。締切直後の暫定は 715 位 / 7,425 チームで、検証で除かれたチームの分だけ上がった。Public は 319 位（0.536）。
- 取り方は [exp/2026-12-18/final_now.py](exp/2026-12-18/final_now.py)（Kaggle の API で順位表を全部読む）。

## 課題と評価
- 約 400 分子・約 1,500 本の MS/MS スペクトル（Bruker timsTOF、付加イオン 10 種）について、分子ごとに候補の構造（SMILES）を 25 個まで、良い順に出す。
- 評価は分子ごとの MRR@25（立体と互変異性は問わず、InChIKey の先頭 14 文字で照合）。
- 提出は Notebook のみ（9 時間以内、インターネットなし）。

## 解法の要点
ほかの参加者が公開したノートの鎖（候補づくり・照合・神経網による採点）を土台にし、その出力の 25 個の一覧を並べ替える**小さな後処理を 4 段**足した。

```
公開ノートの鎖 → neon17（2〜25 位の融合、公開の段）
  → ① pcfwd  : 3D 点群の順方向モデルで予測したスペクトルとのコサインを足して並べ替え   tools/pcfwd.py
  → ② netlib : テスト内の分子ネットワークと、ライブラリの類似体の合意で上位 5 個を並べ替え tools/netprop_cell.py・tools/netlib_cell.py
  → ③ extd   : 土台にない 14 万構造のライブラリと一致したら足す                          tools/extd.py
  → ④ pubex  : 主催者が例として公開した 250 構造を一覧の最後へ                           tools/pubex.py
  → submission.csv
```

- 採否は、Public ではなく、構造でまとめて分けた検証用の組（Trust CV）と、分子単位のブートストラップの SE で決めた。比べる相手と合否の規則は、結果を見る前に計画に書いた（事前登録。記録した実験は 250 件あまり）。
- 詳しくは [docs/solution_writeup.md](docs/solution_writeup.md)。終わった後の振り返り（上位の解法との比較）は [docs/postmortem_1215.md](docs/postmortem_1215.md)。

## 読む順番

| 文書 | 中身 |
|---|---|
| [docs/solution_writeup.md](docs/solution_writeup.md) | 解法のまとめ（段ごとの効き目、効かなかったもの、謝辞） |
| [EXP_SUMMARY.md](EXP_SUMMARY.md) | 実験と提出の系譜（EXP-001〜249。各行に日時・中身・結果・判断） |
| [docs/final_pick.md](docs/final_pick.md) | 最終 2 件の選び方と、締切後の結果 |
| [docs/postmortem_1215.md](docs/postmortem_1215.md) | 振り返り（1 位・18 位の解法との比較と、足りなかったこと） |
| [docs/trust_cv_audit.md](docs/trust_cv_audit.md) | 検証用の組（Trust CV）の点検 |
| [PLAN.md](PLAN.md) → [docs/plan/](docs/plan/) | 日ごとの計画と事前登録（元の PLAN.md を日付ごとに分けたもの） |
| [AGENTS.md](AGENTS.md)・[CLAUDE.md](CLAUDE.md) | 実装・実験・記録に使った AI エージェント（Claude Code）への指示書と、検証の罠の一覧 |
| [docs/session.md](docs/session.md)・[docs/tooling.md](docs/tooling.md) | 作業の環境と道具の説明 |
| [docs/results/](docs/results/) | 集計の表と報告（提出の一覧、部品の自動の判定、RankLab、最終の候補の Trust CV） |
| [docs/past_competitions/](docs/past_competitions/) | 過去の類似コンペのまとめ（11-16）と、そこから組んだ実験計画 |

## フォルダ

| フォルダ | 中身 |
|---|---|
| `src/casmi/` | 共通の部品（データの読み込み、構造のキー、採点、検証の組、実験の記録） |
| `tools/` | 実験・Kaggle への組み込み・提出・自動化の道具 |
| `tests/` | pytest のテスト（`tools/dock.sh run python -m pytest tests`） |
| `exp/2026-MM-DD/` | 日ごとの実験スクリプト。各フォルダの `README.md` に、ファイルごとの 1 行の説明がある |
| `docs/` | 解法・選び方・振り返り・点検・環境の文書。`docs/plan/` は日ごとの計画 |
| `research/` | 調査の索引（`INDEX.md`）とモデルの候補の台帳 |
| `conf/` | 実験の設定（Hydra） |
| `docker/` | 実行環境の Dockerfile（イメージ `casmi:cu128`） |

## 動かし方
- 手元の実行はすべて Docker: `tools/dock.sh build` でイメージを作り、`tools/dock.sh run <コマンド>` で動かす。
- データ（コンペの train/test と外部のライブラリ）は、リポジトリの外（`/home/yuma/kg/casmi/data` など）に置く前提で、ここには含まない。
- テスト: `tools/dock.sh run python -m pytest tests`。
- 多くの道具は、作業した機械の決まった場所（`/mnt/c/Users/xlq/large/kg/casmi`、`/home/yuma/kg/casmi`、GPU の機械の `~/casmi`）を前提にしている。ほかの環境では、パスを読み替える必要がある。

## 名前の付け方（12-16 に整理）
- 日ごとのフォルダは `exp/dayMMDD` から `exp/2026-MM-DD` に変えた。文書とコードの中の参照も、すべて書き換えた。
- `PLAN.md` は 3,383 行あったので、日付ごとのファイル（`docs/plan/2026-MM-DD.md`）に分けた。中身は元のままで、つなげると元に戻る。
- 道具とスクリプトのファイル名は、記録（EXP_SUMMARY.md など）が名前で参照しているので変えていない。代わりに各フォルダの `README.md` に説明を付けた。
- 古い名前と新しい名前の対応は [RENAMES.tsv](RENAMES.tsv)。

## 公開版で省いたもの・置き換えたもの
このフォルダは、作業したリポジトリから書き出した（`tools/tidy_publish.py export`。この道具は置き換えの規則そのものを含むので省いた）。
- コンペのデータ・学習済みの重み・実行の記録（`logs/`・`oof/`・作業場所）: 規則（データの利用は CC BY-NC 4.0）と大きさのため、もとから git に入れていない。
- ほかの参加者の公開ノートの写し 5 本（下の表）。どれも Kaggle の Code で公開されている。
- 論文の PDF、Web・Discussion・論文の要約（`research/papers`・`research/kaggle`・`research/web`）、作業の設定（`.claude/`）と個人のメモ。
- 研究室のネットワークの範囲は `198.51.100.0/24`（文書用のアドレス）に、計算サーバの保存先のグループ名は `GROUP` に置き換えた。
- 進行中の別のコンペの計画（`docs/postmortem_1215.md` の 1 節）と、コンペと関係のない個人のデータの話（1 か所）は省いた。

| 省いた公開ノートの写し | 元 |
|---|---|
| `exp/2026-11-21/trainret.ipynb` | Public 0.510 を狙った版（analyticaobscura の casmi-2026 の系統） |
| `exp/2026-11-22/r498.ipynb` | ozertuu / 0-498-casmi26-dual-neural-physical-isomer（Public 0.498） |
| `exp/2026-11-23/r505.ipynb` | kozykappa / casmi26-lb-0-505（Public 0.505） |
| `exp/2026-11-24/r506.ipynb` | Public 0.506 の公開ノート（Dual-Neural Ensemble v30） |
| `exp/2026-11-25/r509.ipynb` | ishankarnick / casmi26-lb-0-509-47-7m-virtual-natural-products（Public 0.509） |
