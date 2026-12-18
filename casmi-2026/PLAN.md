# PLAN — CASMI 2026（進めていること・これからのこと）

> **12-16 に日付ごとのファイルへ分けた**（中身は元のまま。つなげると元の PLAN.md に戻る: tools/tidy_publish.py plan）。
> コンペは 12-14 23:59 UTC に終わった。最終結果は EXP_SUMMARY.md の EXP-249 と docs/final_pick.md の最後。
> 12-15 21:14 から CASMI では GPU を使わない（CLAUDE.md の冒頭）。

| 日付 | 節の数 | 最初の節 |
|---|---|---|
| [2026-11-16](docs/plan/2026-11-16.md) | 33 | いまの状態と引き継ぎ（11-16 22:00 書き直し。ここを読んでから始める。前の版は `bak_md/PLAN_1116_*.md`） |
| [2026-11-17](docs/plan/2026-11-17.md) | 9 | 登録 H-COMBO3（11-17 13:30、組み合わせのどの結果も見る前。見たのは EXP-024・025 の単独の結果: fr10k_wide_nobce_e8 A 0.6… |
| [2026-11-18](docs/plan/2026-11-18.md) | 30 | 登録 H-SWAP（11-18 02:00、差し替えた鎖のどの数字も見る前。見たのは EXP-022・024（cv2a・cv2b の公開の鎖そのまま）と EXP-025・027（… |
| [2026-11-19](docs/plan/2026-11-19.md) | 30 | 登録 H-495b（11-19 00:21、どの新しい数字も見る前。ユーザー 11-18「trust cvで … 0.495 … 負けていないか確認してください。」の続き） |
| [2026-11-20](docs/plan/2026-11-20.md) | 15 | 11-20 00:34 H-NP2b の判定（EXP-059）: 鎖は覚えのない天然物でも強い → H-C2MIX は不採用（提出のノート H-C2SUB は作らない） |
| [2026-11-21](docs/plan/2026-11-21.md) | 7 | 登録 H-NPFIRST（past_comp E-06「天然物の DB を先に」、11-21 00:20、どの結果も見る前。CPU） |
| [2026-11-22](docs/plan/2026-11-22.md) | 2 | 登録 H-NPLAST（11-22 14:20、結果を見る前。Public で判定） |
| [2026-11-23](docs/plan/2026-11-23.md) | 2 | 登録 H-505（11-23 18:02、どの数字も見る前） |
| [2026-11-24](docs/plan/2026-11-24.md) | 10 | 登録 H-506（11-24 10:49、どの数字も見る前。ユーザー 11-24「他のGPUの実験を行ってください。」） |
| [2026-11-25](docs/plan/2026-11-25.md) | 3 | H-509（11-25 15:22 登録。ユーザー 11-24「常に4つのGPUが有効活用できるように」） |
| [2026-11-27](docs/plan/2026-11-27.md) | 11 | 登録 H-AI1127（11-27 13:06、無人の調査の提案を tools/idea_gate.py が通したもの。どの結果も見る前。判定は tools/autojudge.… |
| [2026-11-28](docs/plan/2026-11-28.md) | 20 | 登録 Trust CV v3 (3b) H-NK2（11-28 00:42、nk2 の数字を見る前） |
| [2026-11-29](docs/plan/2026-11-29.md) | 12 | 登録 H-AI1129（11-29 01:57、無人の調査の提案を tools/idea_gate.py が通したもの。どの結果も見る前。判定は tools/autojudge.… |
| [2026-11-30](docs/plan/2026-11-30.md) | 6 | 登録 H-AI1130（11-30 01:14、無人の調査の提案を tools/idea_gate.py が通したもの。どの結果も見る前。判定は tools/autojudge.… |
| [2026-12-01](docs/plan/2026-12-01.md) | 3 | 登録 H-AI1201（12-01 01:56、無人の調査の提案を tools/idea_gate.py が通したもの。どの結果も見る前。判定は tools/autojudge.… |
| [2026-12-02](docs/plan/2026-12-02.md) | 4 | 登録 H-AI1202（12-02 01:12、無人の調査の提案を tools/idea_gate.py が通したもの。どの結果も見る前。判定は tools/autojudge.… |
| [2026-12-03](docs/plan/2026-12-03.md) | 7 | 登録 H-AI1203（12-03 01:07、無人の調査の提案を tools/idea_gate.py が通したもの。どの結果も見る前。判定は tools/autojudge.… |
| [2026-12-04](docs/plan/2026-12-04.md) | 7 | 登録 H-AI1204（12-04 01:19、無人の調査の提案を tools/idea_gate.py が通したもの。どの結果も見る前。判定は tools/autojudge.… |
| [2026-12-05](docs/plan/2026-12-05.md) | 2 | 登録 H-AI1205（12-05 01:58、無人の調査の提案を tools/idea_gate.py が通したもの。どの結果も見る前。判定は tools/autojudge.… |
| [2026-12-06](docs/plan/2026-12-06.md) | 3 | 登録 H-AI1206（12-06 01:07、無人の調査の提案を tools/idea_gate.py が通したもの。どの結果も見る前。判定は tools/autojudge.… |
| [2026-12-07](docs/plan/2026-12-07.md) | 5 | 登録 H-AI1207（12-07 01:59、無人の調査の提案を tools/idea_gate.py が通したもの。どの結果も見る前。判定は tools/autojudge.… |
| [2026-12-08](docs/plan/2026-12-08.md) | 14 | 登録 H-AI1208（12-08 01:08、無人の調査の提案を tools/idea_gate.py が通したもの。どの結果も見る前。判定は tools/autojudge.… |
| [2026-12-09](docs/plan/2026-12-09.md) | 12 | 登録 H-AI1209（12-09 01:56、無人の調査の提案を tools/idea_gate.py が通したもの。どの結果も見る前。判定は tools/autojudge.… |
| [2026-12-10](docs/plan/2026-12-10.md) | 9 | 登録 H-AI1210（12-10 01:07、無人の調査の提案を tools/idea_gate.py が通したもの。どの結果も見る前。判定は tools/autojudge.… |
| [2026-12-11](docs/plan/2026-12-11.md) | 11 | 登録 H-AI1211（12-11 01:57、無人の調査の提案を tools/idea_gate.py が通したもの。どの結果も見る前。判定は tools/autojudge.… |
| [2026-12-12](docs/plan/2026-12-12.md) | 6 | 登録 H-AI1212（12-12 01:07、無人の調査の提案を tools/idea_gate.py が通したもの。どの結果も見る前。判定は tools/autojudge.… |
| [2026-12-13](docs/plan/2026-12-13.md) | 5 | 12-13 00:05 登録 H-FINE（どの数も見る前）: 精密質量の順方向モデル |
| [2026-12-14](docs/plan/2026-12-14.md) | 6 | 登録 H-AI1214（12-14 01:08、無人の調査の提案を tools/idea_gate.py が通したもの。どの結果も見る前。判定は tools/autojudge.… |
| [2026-12-15](docs/plan/2026-12-15.md) | 6 | 登録 H-AI1215（12-15 01:04、無人の調査の提案を tools/idea_gate.py が通したもの。どの結果も見る前。判定は tools/autojudge.… |

## これから書き足すもの（12-16 以降）
- **12-16 00:51 整理と公開版**（ユーザー 12-16「https://github.com/Ikeda0516/kaggle にcasmiのソースコードをpushして…」）: exp/2026-MM-DD・docs/plan/・README.md・RENAMES.tsv（コミット e222783 → 509ef0c → b2e876e）。公開版は /home/yuma/kg/casmi/publish/kaggle の clone にコミットずみ（658 ファイル、scan 0 件）。**push は、ユーザーが deploy key（~/.ssh/github_kaggle_deploy.pub）を repo の Settings → Deploy keys に「Allow write access」つきで登録するまで待つ**。セッションの cron が毎時 17 分に試す。
- （公開版では省略: アカウントの設定の話）
- **12-16 10:06 push できた**: ユーザーが deploy key を登録した（「Add keyを行いました。」）→ 14708c9 を Ikeda0516/kaggle の main へ（59b3d03..14708c9）。API で casmi-2026/ の 19 項目が見えた。毎時の cron（de29d99e）は消した。
- **12-16 15:52 サーバの CASMI のファイルを取り出して消した**（ユーザー「mdx-cpuやdlboxにあるcasmi関連のファイルを取り出して、削除または見栄えが良さそうなものはgitにpushしてください。」）: 漏れていた常駐コンテナ casmi-dlrt を止めて消した。結果・ログ・自分の重みと予測・古い記録（約 25 GB）を /home/yuma/kg/casmi/from_servers/ に写し、大きさを一覧と照らし合わせてから、DL-BoxII（約 97 GB。/home の空き 47 → 78 GB）と mdx（約 178 GB、mm は空）を消した。取り直せるもの（Kaggle と PubChem の取得物・環境・特徴量）は写していない。止めるスイッチは残した。DL-BoxII にしかなかったスクリプト 9 本は exp/ に足し（29203b9）、最後の報告 2 つを docs/results/ に置いて公開版に入れた。
- **12-16 18:07 CASMI を終いにする**（ユーザー「casmiはそろそろ終いにしましょう。mdx-cpuやdlboxや手元のhomeなどにあるcasmiに関するファイルをすべて削除し、削除にたえないものは必要に応じてgitにpushしてください。」）: 最後の push で、集計だけの表（提出の一覧・自動の判定・RankLab の全実行・積み重ねと無人の調査の判定）を docs/results/ に、過去の類似コンペのまとめと実験計画を docs/past_competitions/ に足した。分子ごとの予測、学習した重み、ダウンロードした Discussion・ノート・論文の要約、作業のログ、手元の git の履歴は公開しない（公開できない、または取り直せる）。この版を push した後に、DL-BoxII に残した止めるスイッチと crontab の行、手元の CASMI の Docker（コンテナ・イメージ・ネットワーク）、/home/yuma/kg/casmi（約 110 GB）、このリポジトリを消す。
- **12-18 順位の確定**（ユーザー「銅メダル獲得および順位が確定したので、pushしてください。」）: Private 685 位 / 7,276 チーム（0.375）、ソロで銅メダル。README・docs/solution_writeup.md・docs/final_pick.md・EXP-250 を確定の数に直した。
