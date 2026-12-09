# アーキテクチャー

![AWS アーキテクチャー図](architecture/architecture.png)

図の元データは draw.io 形式の [`architecture/architecture.drawio`](architecture/architecture.drawio) です（AWS 公式アイコン `mxgraph.aws4`）。
[draw.io](https://app.diagrams.net/) か draw.io Desktop でそのまま開いて編集できます。

| ファイル | 役割 |
|---|---|
| `architecture/architecture.drawio` | 図の本体（編集はこれを開く） |
| `architecture/architecture.png` / `.svg` | README などに載せる画像 |
| `architecture/build_drawio.py` | `.drawio` を座標つきで生成するスクリプト（任意） |
| `architecture/render.mjs` | draw.io ビューアーで PNG と SVG に書き出すスクリプト（任意） |

draw.io で直接編集した場合は、`build_drawio.py` を再実行すると上書きされます。どちらか一方で管理してください。
画像は draw.io の「ファイル → エクスポート」でも書き出せます。スクリプトで書き出すときは次を実行します。

```sh
python3 docs/architecture/build_drawio.py
npm i playwright && npx playwright install chromium
node docs/architecture/render.mjs
```

## 構成要素

| 構成要素 | 役割 | 主な設定 |
|---|---|---|
| AWS Step Functions | パイプラインの制御（入力検証 → CFD スイープ → AutoSim 探索） | Batch `.sync` 連携、X-Ray、実行ログ ALL、KMS 暗号化、全体タイムアウト 16 時間 |
| AWS Batch（CFD） | 1 条件 = 1 子ジョブの配列ジョブ | Fargate Spot、Graviton（ARM64）、2 vCPU / 4 GiB、最大 64 vCPU、30 分で打ち切り、Spot 中断時は再試行 |
| AWS Batch（AutoSim） | 探索ジョブ 1 本 | Fargate（オンデマンド）、Graviton、8 vCPU / 16 GiB、一時ストレージ 60 GiB、12 時間で打ち切り |
| Amazon Bedrock | Claude Opus 5.5（global 推論プロファイル） | VPC エンドポイント経由のみ。IAM とエンドポイントポリシーで 1 プロファイルに限定 |
| Amazon S3 | 計算結果・データセット・探索結果 | SSE-KMS、バージョニング、TLS 強制、アクセスログ |
| Amazon ECR | 2 つのコンテナイメージ | KMS 暗号化、不変タグ、プッシュ時スキャン、最新 10 個を保持 |
| AWS CodeBuild + Lambda | `cdk deploy` 中にイメージをビルド | カスタムリソースが完了を待つ。タグはソースのハッシュ |
| AWS KMS | カスタマーマネージドキー 1 本 | 自動ローテーション。S3・ECR・Logs・Step Functions・CodeBuild で共用 |
| Amazon CloudWatch Logs | ジョブ・ビルド・パイプライン・VPC Flow Logs | KMS 暗号化、保持 3 か月 |

## 処理の順序

```mermaid
sequenceDiagram
    actor E as 空力エンジニア
    participant SF as Step Functions
    participant BA as Batch: CFD 配列ジョブ
    participant S3 as S3 (SSE-KMS)
    participant AS as Batch: AutoSim ジョブ
    participant BR as Bedrock (Claude Opus 5.5)
    E->>SF: start-execution {scenarios, iterations, effort, seed}
    SF->>SF: 既定値の結合と入力検証
    SF->>BA: SubmitJob(arraySize=N) .sync
    par 子ジョブ 0..N-1
        BA->>BA: 2D 風洞 LBM（条件 i）
        BA->>S3: runs/<id>/scenarios/scenario_i.npz
    end
    SF->>AS: SubmitJob .sync
    AS->>S3: 全条件を取得
    AS->>AS: 結合・分割（学習/検証/テスト）
    loop 反復ごと
        AS->>BR: 候補プログラムの選択・生成・解説（Claude Code）
        AS->>AS: 候補を評価（検証 RMSE、persistence との比較）
    end
    AS->>AS: 選んだ版をテスト分割で評価
    AS->>S3: runs/<id>/autosim/
    E->>S3: scripts/fetch-results.sh
```

## データの置き場所

| プレフィックス | 書き込むロール | 内容 |
|---|---|---|
| `runs/<run-id>/scenarios/` | CFD ジョブ | `scenario_NNNN.npz`（速度場 40 フレーム、車体マスク、Cd・Cl 時系列）と `.json`（条件、計算時間、平均 Cd） |
| `runs/<run-id>/dataset/` | AutoSim ジョブ | `trajectories.npz`（全条件の結合）、`draft.json`（AutoSim の問題定義） |
| `runs/<run-id>/autosim/run/` | AutoSim ジョブ | `summary.md`、`metrics.json`、`attempts/*/candidate.py`、`kb.sqlite`、`job-manifest.json` |
| `runs/<run-id>/autosim/app/` | AutoSim ジョブ | AutoSim のアプリケーション（説明、分割情報、指標） |
| `runs/<run-id>/autosim/status.json` | AutoSim ジョブ | 探索中の進み具合（60 秒ごとに更新） |

`<run-id>` は Step Functions の実行名です。

## 設計上の選択

| 論点 | 選んだもの | 理由 |
|---|---|---|
| 計算基盤 | Batch on Fargate | サーバー管理と AMI のパッチ当てが不要。配列ジョブで条件数に合わせて広げられる |
| CPU | Graviton（ARM64） | numpy の LBM は ARM64 でそのまま動き、x86 より安い |
| CFD の購入形態 | Fargate Spot | 1 条件が約 1 分で終わり、中断しても再試行で済む |
| AutoSim の購入形態 | Fargate オンデマンド | 探索は数十分〜数時間かかり、中断のやり直しが高くつく |
| ネットワーク | NAT なしの隔離 VPC + VPC エンドポイント | 外部への通信経路を持たない。AWS API もエンドポイントポリシーで絞れる |
| イメージビルド | CodeBuild（デプロイ時） | 手元に Docker が不要。ソースのハッシュをタグにして、変更時だけ再ビルド |
| 制御 | Step Functions | `.sync` で Batch の完了を待てる。失敗時の扱いと実行履歴が残る |
| コーディングエージェント | Claude Code（Bedrock） | AutoSim が対応するエージェントで、Bedrock の IAM 認証をそのまま使える |

## Claude Code と AutoSim の接続

AutoSim はエージェントへ渡す環境変数を許可リストで絞ります。そのため、次のように設定しています。

| 設定 | 場所 | 内容 |
|---|---|---|
| モデル・effort | `autosim/agent.yaml` | `harness: claude`、`model: <推論プロファイル ID>`、`effort` |
| 認証情報 | `agent.yaml` の `secret_env` | `AWS_CONTAINER_CREDENTIALS_RELATIVE_URI` を転送（Fargate のタスクロール） |
| Bedrock 利用 | `~/.claude/settings.json` の `env` | `CLAUDE_CODE_USE_BEDROCK=1`、リージョン、全モデル枠を同じプロファイルに固定 |
| 外部通信の停止 | 同上 | `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`、自動更新・テレメトリー・エラー報告を無効化、WebFetch/WebSearch を禁止 |
