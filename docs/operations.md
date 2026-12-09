# 運用手順

## 1. デプロイ

```sh
aws sts get-caller-identity                     # 対象アカウントを確認
cd infra
npm ci
npx jest                                        # セキュリティ設定のテスト
npx cdk deploy                                  # 初回は約 10 分（イメージのビルドを含む）
```

- Bedrock で Claude Opus 5.5 が使えることを先に確かめます。

```sh
aws bedrock-runtime converse --region ap-northeast-1 --model-id global.anthropic.claude-opus-5-5 \
  --messages '[{"role":"user","content":[{"text":"OK と返して"}]}]' --query 'output.message.content[0].text'
```

- `sim/` か `containers/` を変えると、次の `cdk deploy` でイメージが新しいタグで再ビルドされます。

## 2. 実行

```sh
scripts/run-pipeline.sh 64 10 high 17
```

| 引数 | 既定値 | 範囲 | 意味 |
|---|---|---|---|
| 条件数 | 48 | 5–512 | CFD の配列ジョブのサイズ |
| 反復回数 | 4 | 0–50 | AutoSim の探索の回数（1 回で Claude を最大 3 回呼ぶ） |
| effort | high | low / medium / high / xhigh | Claude Code の推論の深さ |
| seed | 17 | 0 以上 | 条件の組み合わせを決める乱数の種 |

まずは `scripts/run-pipeline.sh 8 1` で動作を確かめ、次に条件と反復を増やします。

## 3. 監視

```sh
scripts/fetch-results.sh <run-id> --status                       # AutoSim の進み具合
aws logs tail /autosim-aero/batch --follow --log-stream-name-prefix autosim
aws logs tail /autosim-aero/batch --follow --log-stream-name-prefix cfd-solver
```

AWS コンソールでは Step Functions の `autosim-aero-pipeline` で実行の流れが見えます。

## 4. 結果の確認

```sh
scripts/fetch-results.sh <run-id>
npm install -g @sakana-ai/autosim@0.1.1 && autosim setup
autosim viz ui results/<run-id>/autosim/run
```

| ファイル | 内容 |
|---|---|
| `summary.md` | 選ばれた版、検証・テストの RMSE、persistence との比較、トークン数 |
| `attempts/<uuid>/candidate.py` | 各版のシミュレータのコード |
| `attempts/<uuid>/reply_summary.md` | 各版で何を変え、評価がどうだったか |
| `analysis-content/plain-summary.md` | 探索全体のやさしい要約 |
| `job-manifest.json` | モデル、effort、反復回数、終了コード、探索時間、エージェントの分離状態 |

続けて探索するときは、AutoSim の `--previous-kb` を使います（[AutoSim の実行オプション](https://github.com/SakanaAI/AutoSim/blob/main/docs/run-options.md#continuing-a-run)）。

## 5. 片付け

```sh
cd infra && npx cdk destroy
```

`retainData=true`（既定）では、データバケット・アクセスログバケット・KMS キーが残ります。

## トラブルシューティング

| 症状 | 原因 | 対処 |
|---|---|---|
| `Images` カスタムリソースが失敗する | CodeBuild のビルド失敗 | `/autosim-aero/codebuild/images` のログを見る。`cdk deploy --no-rollback` にすると、ログが消えずに調べられる |
| ステートマシンの作成で `not authorized to create managed-rule` | KMS で暗号化したステートマシンは `StepFunctionsGetEventsForBatchJobsRuleRedacted` というルールを使う | スタックはこのルールへの権限を付けている。古い版を使っているなら更新する |
| CFD の子ジョブが `invalid density` で失敗する | 格子ボルツマン法の数値不安定 | Re を下げる（`sim/cfd/scenarios.py` の `RE_PER_SPEED`）。現在の範囲は 64 条件 × 2 seed で安定を確認済み |
| AutoSim が終了コード 26 | Bedrock の認証・モデル ID の誤り | モデルへのアクセス許可と `bedrockInferenceProfileId` を確かめる |
| AutoSim が終了コード 75 | Bedrock のクォータ超過 | Service Quotas でトークン数の上限を上げるか、反復回数を減らす |
| ジョブが `RUNNABLE` のまま | Fargate の vCPU 上限 | `maxSolverVcpus` と、アカウントの Fargate クォータを確かめる |
