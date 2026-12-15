# CASMI 用の Claude Code セッションの開き方（11-16）

## 1. 新しいセッションを開く
1. WSL のターミナルを開く。Cursor の新しいターミナルか、Windows Terminal の「Ubuntu」のタブ。
2. 次を打つ。
   ```bash
   cd /mnt/c/Users/xlq/large/kg/casmi
   claude
   ```
3. 初めてのフォルダなので「このフォルダを信頼しますか」と聞かれる。**Yes** を選ぶ。
4. `Shift+Tab` を何度か押して、画面の下に **auto mode** が出る状態にする（いまの NTL のセッションと同じ）。
5. 最初の指示の例:
   > CLAUDE.md・PLAN.md・EXP_SUMMARY.md・research/INDEX.md を読んで、PLAN.md の続きを進めてください。

- `casmi/CLAUDE.md` は自動で読まれる。
- メモリ（`~/.claude/projects/-mnt-c-Users-xlq-large-kg-casmi/memory/`）は空から始まる。覚えてほしいことは、そのセッションで「覚えておいて」と言う。
- NTL のセッション（`/mnt/c/Users/xlq/large/kg/ntl`）は、そのまま並べて使える。CASMI の自動の仕組み（casmi-runtime）は、どちらのセッションとも関係なく動く。

## 2. 権限とフック（ユーザーが行う。Claude は自分の設定を書き換えない決まり）
CASMI のフォルダには、まだ設定がない。NTL と同じように使うなら、新しいセッションの外で（ふつうのターミナルで）次を作る。

`/mnt/c/Users/xlq/large/kg/casmi/.claude/settings.local.json`
```json
{
  "permissions": {
    "allow": [
      "Bash(ssh dlbox:*)",
      "Bash(bash tools/dock.sh:*)"
    ]
  },
  "hooks": {
    "SessionStart": [
      {
        "matcher": "startup|resume|clear|compact",
        "hooks": [{"type": "command", "command": "bash /mnt/c/Users/xlq/large/kg/casmi/tools/session_status.sh 2>/dev/null || true"}]
      }
    ],
    "PreToolUse": [
      {
        "matcher": "Bash",
        "hooks": [{"type": "command", "command": "python3 /mnt/c/Users/xlq/large/kg/ntl/tools/hooks/md_bak_guard.py"}]
      }
    ]
  }
}
```
- **SessionStart**: セッションを開くたびに `tools/session_status.sh` が状態を出す。中身は、常駐の心拍・4 枚の GPU・待ち行列・/pub の最後・ALERT・最新の EXP。
- **PreToolUse**: `*.md` のバックアップを `bak_md/` 以外に作らせない見張り（NTL と同じ）。
- 作ったあと、セッションの中で `/hooks` を一度開くと読み込まれる。
- 権限の自動判定で止められた操作は、そのとき画面に出る案内に従って許可を足す（`/permissions`）。

## 3. コマンド
- `/pub`: 自分の最高 Public より 0.001 以上高い公開ノートを、そのまま提出する（`.claude/skills/pub/SKILL.md`）。自動では 12 時間に 1 回、常駐のコンテナが動かしている。
- 状態を見る: `bash tools/session_status.sh`
- テスト: `bash tools/dock.sh run python -m pytest -q tests`

## 4. 自動で動いているもの（casmi-runtime、2 分ごと）
- /pub: 日本時間 9:10 から 2 時間ごとの 12 の窓に 1 回ずつ（12-04 から）。止めるときは `logs/pub_runs/STOP`。
- GPU 4 枚の補給（`tools/casmi_feed.py`）: `jobq/backlog.tsv` の仕事を、手元に 1 つ、DL-BoxII に 3 つ、いつも待たせておく。
  - 予定表が尽きると `logs/ALERT` に書く。止めるときは `jobq/FEED_STOP`。
- 作業者: 手元は casmi-runtime の中、DL-BoxII は tmux の `casmi_g0`〜`casmi_g2`。止めるときは `jobq/STOP`。
- 常駐のコンテナ自体は、NTL の keepalive（Windows のタスク）が 2 分ごとに確かめて起こし直す。
