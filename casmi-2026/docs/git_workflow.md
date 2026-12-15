# git の使い方（H-TOOLING、11-29）
- 置き場: リポジトリの中身は `/home/yuma/kg/casmi/git/casmi.git`（`.git` は 1 行のファイル）。無人の調査の容器（リポジトリを読み取り専用でマウントする）から、隠してある oof/agentlab.tsv が git の中身として読めないようにするため。外の置き場（GitHub など）には送らない。
- 実行: `bash tools/dock.sh run git ...`（名前とメールはこのリポジトリだけの中立なもの。ユーザーのメールアドレスは入れない）。
- 追うもの: コード（tools・tests・exp のスクリプト・src・conf・docker）、文書（*.md・docs・research）、oof/ の小さな判定の TSV。
- 追わないもの: 状態（jobq・logs）、分子ごとの結果（oof の TSV 以外）、取得物（competition・past_comp）、無人の実行が書いたコード（exp/ideas）、データと重み、設定と鍵。決まりは `.gitignore`、テストは tests/test_tooling_phase1.py。
- 1 つの登録（PLAN.md の H-ID）= 1 つのコミット。コードと Hydra の YAML は同じコミットに入れる。件名は `H-ID: 何をしたか`。
- 提出したら札を付ける: `git tag sub/<slug>-v<N>`。
- 整形だけの変更は、別のコミットにする（中身の変更と混ぜない）。
- bak_md/ のバックアップの決まりはそのまま続ける。
