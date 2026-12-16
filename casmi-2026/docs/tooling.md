# 道具の使い方（H-TOOLING、11-29）
- `make help` で一覧。Python は必ず像 `casmi:cu128` の中で動く（`tools/dock.sh run`）。
- **uv**: 開発の道具の版は `pyproject.toml` の `[dependency-groups] tools` と `uv.lock` が決める。重い計算の部品（torch・pandas・RDKit）は像が持ち、ここには書かない。
  - 変えるとき: pyproject を直す → `tools/dock.sh run bash -c 'UV_CACHE_DIR=/home/yuma/kg/casmi/work/uv_cache uv lock && uv export --only-group tools --no-hashes --no-header --frozen -o docker/casmi/requirements-tools.txt'` → `bash tools/image_next.sh build`（足しただけでなければ断る）→ `test`（全テスト）→ `adopt`（前の像は casmi:cu128-prev に残る）。
- **Ruff**: PEP 8（79 字、注釈と docstring は 72 字、E/W/N/F/I、外す規則なし）。`make lint`・`make format`。
  - 対象の文法は py310（動かす Python は全部 3.13。f-string の引用符を書き換えさせないため）。
  - 整形は構文木が前後で同じことを `tools/format_check.py` で確かめてから入れる。
- （12-16: mdx の offload・archive と DL-BoxII の CASMI のファイルは消したので、下の戻し方はもう使えない。残したものは /home/yuma/kg/casmi/from_servers/、一覧は logs/cleanup_1216_servers.txt）
- **空きを作る**: `tools/offload_mm.sh`（mdx の /large/GROUP/aaa/mm/offload へ送り、読み戻して照合してから消す）、`tools/vdfree.py`（DL-BoxII に同じ sha256 があるものだけ消す）。戻し方:
  - リポジトリのファイル: `make restore NAME=... FILE=...`
  - /home/yuma/kg/casmi のファイル: `bash tools/offload_mm.sh restore-data NAME PATH`
  - 手元の鎖の入力と環境（casmi_base/in・env）: `bash exp/2026-11-28/restore_local_in.sh DIR...`（env は `rsync -a dlbox:/var/tmp/casmi_base/env/ /home/yuma/kg/casmi/casmi_base/env/`）
  - 像 casmi-dreams:1: `ssh mdx-cpu 'cat /large/GROUP/aaa/mm/offload/img_dr_1129.tar' | docker load`
- **DL-BoxII の様子**: `make tmux-status`、`make dlbox-logs G=0`（読むだけ）。

## データ（src/casmi/data、Phase 2）
- `io.scan(path, columns)`（遅延・列を絞る）、`io.row_group`、`keys.add_key(df, keys.load_canon())`（公式の鍵 ik14c。鍵の無い構造はエラー）、`folds.assign(df, n, seed, np_examples="exclude"|"own")`（ik14c でまとめ、np-examples の構造は全ライブラリの分を除く / 専用の組にする）、`folds.leak_check`、`folds.split`、`duck.connect`（一時ファイルは work/duckdb_tmp、上限 20 GB、終わったら消える）。
- 生の inchikey14 で分けると、train では 1,245 構造が 2 つの fold にまたがる（互変異性体）。必ず ik14c を使う。
- CV の約束（CLAUDE.md の Trust CV）は変わらない。既存の道具はまだ移し替えていない。

## Hydra と MLflow（Phase 3）
- 手元: `make train EXP=contrast_smoke ARGS="seed=1"`（conf/exp/<EXP>.yaml）。組み合わせは `tools/dock.sh run env PYTHONPATH=src python src/casmi/run.py model=contrast data=evx eval=ct_decomp seed=2`。
- 予定表（DL-BoxII）: `bash tools/hrun.sh model=contrast data=evx eval=ct_decomp seed=2` を 1 行に書く。補給が src/ と conf/ も送る。
- 出力は /home/yuma/kg/casmi/work/hydra（リポジトリには書かない）。
- 結果の取り込み（11-29 夜）: `make mlflow-sync` が RankLab の全実行（DL-BoxII の result.json だけを写す）・部品の判定（oof/autojudge.tsv）・公開ノートのふるい（oof/allnb.tsv）も入れる（src/casmi/track_import.py。何度流しても 1 回）。見かた: **常駐の casmi-mlflow（tools/mlflow_up.sh up / down / status）が http://localhost:5000 をいつも開けている**（この PC の中だけ。別の機械の Cursor からは PORTS のタブで 5000 を転送、ふつうの SSH なら `ssh -L 5000:127.0.0.1:5000`）。中身は `make mlflow-sync` で最新になる。
- 記録: 手元は MLflow（/home/yuma/kg/casmi/work/mlflow/mlflow.db）、DL-BoxII は oof/mlflow_pending/<id>.json → 補給が持ち帰る → `make mlflow-sync`（何度流しても 1 回だけ入る）。`make mlflow-ui` で http://127.0.0.1:5000（この機械だけ）。
- 100 MB を超えるファイルは MLflow に入れず、場所と sha256 だけを記録する（退避は tools/offload_mm.sh）。
- MLflow は既定で利用状況を外部へ送るので、src/casmi/track.py と Makefile で止めている（MLFLOW_DISABLE_TELEMETRY）。直接 `mlflow` を使うときも同じ変数を付ける。
- 12-04（ユーザー「MLFlowで実験管理できていますか。」→「お願いいたします。」）: 実験 **submissions**（自分の提出と Public・Private。tools/fetch_subs.py が Kaggle API で K/work/kaggle_subs.csv に書く）と **exp**（EXP_SUMMARY.md の各行。判定の列は tag verdict）を足した。どちらも行が変われば同じ run を更新する（track_import.upsert）。**1 時間ごとの自動の取り込み** tools/mlflow_hourly.sh を casmi-runtime が呼ぶ（ログ logs/mlflow_hourly.log、止めるときは logs/MLFLOW_HOURLY_STOP）。書き手は K/work/mlflow/.write.lock で 1 つずつ（make mlflow-sync も同じ鍵）。ページは `make mlflow-ui` → http://localhost:5000。MLflow 3.18 の job runner がスレッドを使い切ってページが出なかったので、tools/mlflow_up.sh で止めた（pids 1024）。
- SE は分子の引き直しだけ（docs/final_pick.md の訂正を読む）。採否は PLAN.md の登録の規則で決める。oof/autojudge.tsv と EXP_SUMMARY.md はこれまでどおり。

## RankLab（src/casmi/lab、H-RANKLAB、11-29）
- DL-BoxII の横の流れで動く、尽きない実験の流れ。規則と弱点は PLAN.md の「登録 H-RANKLAB」。
- 置き場: 包み /var/tmp/casmi_base/in/ranklab（手元の写し /home/yuma/kg/casmi/work/lab2）、実行 /var/tmp/casmi_base/ranklab（runs・freeze）、報告 oof/ranklab_report.md・oof/ranklab_runs.csv、作業者のログ logs/jobs_gside/z*_ranklab.log。
- 止める: `ssh dlbox touch /var/tmp/casmi_base/ranklab/STOP`（次の実験の前で止まる）。予約の一覧は DL-BoxII の jobq/gside/z*_ranklab.sh。
- 作業者は途中保存（10 分ごと）を持ち、時間切れ・停止・GPU の誤りでは実験を返して次の作業者が続ける。
- 凍結した重みを提出に使う: 重みと pkg/（casmi/lab/{chem,net,apply}.py）と casmi_ranklab.json（lam・drop）をデータセット casmi-ranklab に入れ、`tools/mknb.py --post ranklab_ext`。
- 包みを作り直す: `python -m casmi.lab.pack base OUT`・`cv OUT SRC SET...`（SRC = work/labsrc）。あとから来る組は、作業者が 1 時間ごとに自分で包む（`pack new`）。

## 常駐コンテナ casmi-dlrt（DL-BoxII、H-DLRT、11-29）
- `ssh dlbox 'bash ~/casmi/tools/dlrt_up.sh status'`（様子）・`up`（作り直して起動）・`down`（止める）。像は `build`。
- 役割と止め方は PLAN.md の登録 H-DLRT。記録は logs/dlrt_status.json（1 分ごと）と logs/AUTO_ALERT。
- ドライバを更新したら `up` をやり直す（ドライバのライブラリを 1 つずつマウントしているため）。
