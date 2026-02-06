# third_party policy

- 外部コードは `third_party/sources.lock` で取得元と commit を固定します。
- 取得後に `third_party/<name>/.git` は削除し、入れ子リポジトリを残しません。
- ライセンス原文は `third_party/licenses/` に保存します。
- 取得スクリプトは `scripts/setup_third_party.ps1` を使います。

