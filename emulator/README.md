# AWS Emulator 版デモ（旧版）

このディレクトリで実行します。

周期流路を流れるトレーサーの濃度を、直近4フレームから20ステップ先まで予測するデモ。公式 AWS Emulator の HTTPS エンドポイントを使い、実 AWS の認証情報は不要です。

## 起動

macOS または Linux、Docker、Python 3.10 以降、Node.js 22.13 以降、uv または pip が必要です。Linux では AutoSim 用に bubblewrap もインストールします。

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
npm install -g @sakana-ai/autosim@0.1.1
autosim setup
./start.sh
```

Colima の専用プロファイルを使う場合は、起動前に `export DOCKER_CONTEXT=colima-autosim-demo` を設定します。公式 Linux RPM でコンテナを作成し、127.0.0.1:9297 だけにポートを公開します。初回は依存パッケージのダウンロードが必要です。

別のターミナルでプロジェクトに移動し、次を実行します。

```sh
. .venv/bin/activate
python demo.py
```

## デモで確認できること

1. SDK がエミュレータの Batch API に配列サイズ30のジョブを登録・投入します。API が返すエラーまたはジョブ ID を記録します。濃度の数値計算はホストの4並列プロセスで実行します。
2. 初期濃度の位置・幅・振幅を変えた30本の軌跡を NPZ にまとめ、エミュレータの S3 に保存し、読み戻します。AutoSim が軌跡単位で訓練18、検証6、テスト6に分割します。
3. エミュレータの Bedrock Runtime Converse に、独立した校正軌跡の4フレームと Python 関数の仕様を渡します。応答に rollout 関数があれば AutoSim の評価器に渡します。未対応 API やコードを含まない応答の場合は、校正データから最小二乗法で移流・拡散の係数を推定し、ローカルで候補プログラムを生成します。
4. AutoSim が候補の検証 RMSE を計算します。各実行の `runs/tracer-*/` に入力、分割情報、候補コード、生成元を示す `report.json`、採点結果 `evaluation.json` が残ります。最後の観測値を繰り返すベースラインの検証 RMSE は約 0.105 です。

エミュレータはメモリ上に AWS リソースを保持します。終了は起動ターミナルで Ctrl-C。Colima の専用 VM は `colima stop --profile autosim-demo` で停止できます。

[公式 AWS Emulator の Docker 手順](https://docs.aws.amazon.com/emulator/latest/userguide/getting-started-docker.html) · [AutoSim のデータ仕様](https://github.com/SakanaAI/AutoSim/blob/main/docs/applications.md)
