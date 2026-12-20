# 週足パターン判定（Web版）

仕組み：GitHubが週1回、Yahoo Financeから週足を取得して判定を計算し（make_data.py）、
結果を data/*.json に保存します。タブレットは index.html を開いて結果を表示するだけです。

## 公開の手順（初回のみ）
1. GitHubでアカウントを作り、新しいリポジトリを作る（Public）。
2. このフォルダの中身をすべてリポジトリにアップロードする。
   ※ `.github/workflows/update.yml` は、アップロードで抜けることがあります。抜けた場合は
   「Add file → Create new file」で、ファイル名に `.github/workflows/update.yml` と入力し、中身を貼り付けてください。
3. Settings → Pages で、Branch を main / (root) にして保存する。
4. Actions タブ → update-data → Run workflow を押して、初回のデータを作る（1〜2分）。
5. 表示されたURL（https://ユーザー名.github.io/リポジトリ名/）をタブレットで開く。
   Chromeなら「︙→ホーム画面に追加」、Safariなら「共有→ホーム画面に追加」で、アプリのように起動できます。

## 運用
- 毎週土曜・日曜の昼に自動更新されます。手動更新は Actions → Run workflow。
- 取得に失敗した市場は、前回のデータがそのまま残ります。
- 重み・判定条件は analysis.py の先頭（WEIGHTS など）で変更できます。変更後に Run workflow で再計算。
- Publicリポジトリなので、コードと結果は誰でも見られます。

※学習・実験用です。売買の推奨ではありません。
