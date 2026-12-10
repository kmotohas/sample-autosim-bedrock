# セキュリティ設計

自動車開発の CFD データ（車体形状・空力特性）は機密情報です。このサンプルは「データを外に出さない」「権限を最小にする」「記録を残す」の 3 点で設計しています。
特定の認証（TISAX、ISO/SAE 21434 など）への適合を保証するものではありません。導入時は各社の基準で評価してください。

## 守る対象と脅威

| 守る対象 | 想定する脅威 | 主な対策 |
|---|---|---|
| CFD 結果・データセット | 外部への流出、誤公開 | 隔離 VPC、S3 パブリックアクセス全ブロック、エンドポイントポリシー、SSE-KMS |
| 生成されたシミュレータ | 改ざん | S3 バージョニング、IAM で書き込み先を限定 |
| AWS 認証情報 | 生成コードやエージェントによる悪用 | ジョブ別の最小権限ロール、Bedrock は 1 プロファイルだけ |
| コンテナイメージ | 脆弱性、すり替え | ECR プッシュ時スキャン、不変タグ、ソースハッシュのタグ |
| 操作の記録 | 追跡不能 | CloudWatch Logs（KMS）、VPC Flow Logs、Step Functions 実行履歴、S3 アクセスログ |

## 対策の一覧

### ネットワーク

- サブネットは `PRIVATE_ISOLATED` だけです。NAT ゲートウェイとインターネットゲートウェイはありません。
- 通信先は VPC エンドポイントだけです：S3（ゲートウェイ）、`ecr.api`、`ecr.dkr`、`logs`、`bedrock-runtime`。
- ジョブのセキュリティグループは送信を 2 つに限ります：エンドポイントの SG への TCP 443、S3 プレフィックスリストへの TCP 443。
- エンドポイントの SG は、ジョブの SG からの TCP 443 だけを受け付けます。
- VPC の既定 SG はルールを空にします（`restrictDefaultSecurityGroup`）。
- VPC Flow Logs は全トラフィックを KMS 暗号化したロググループに残します。

### エンドポイントポリシー

| エンドポイント | 許可 |
|---|---|
| S3 | 本プロジェクトのデータバケットへの Get/Put/List と、ECR のイメージレイヤー用バケットの GetObject |
| Bedrock Runtime | 指定した推論プロファイルと、その転送先のモデルへの InvokeModel 系だけ |

### IAM

| ロール | 許可 |
|---|---|
| CFD ジョブ | `runs/*/scenarios/*` への PutObject と KMS の暗号化 |
| AutoSim ジョブ | `runs/*` の読み取り、`runs/*/dataset/*` と `runs/*/autosim/*` への書き込み、Bedrock 推論 |
| Batch 実行ロール | 2 つの ECR リポジトリからの取得、ジョブのロググループへの書き込み |
| Step Functions | 2 つのジョブキューへの投入、ジョブの状態確認と停止、`.sync` 用マネージドルール |
| CodeBuild | 2 つのリポジトリへの push、ソースアセットの読み取り |

Bedrock の許可は次の 3 つです。どれも `bedrock:InferenceProfileArn` 条件で、指定したプロファイル経由の呼び出しに限ります。

1. 推論プロファイル `arn:aws:bedrock:<region>:<account>:inference-profile/global.anthropic.claude-opus-5-5`
2. 呼び出し元リージョンのモデル `arn:aws:bedrock:<region>::foundation-model/anthropic.claude-opus-5-5`
3. リージョンを持たない global モデル `arn:aws:bedrock:::foundation-model/anthropic.claude-opus-5-5`（`aws:RequestedRegion = unspecified`）

### 暗号化

- KMS カスタマーマネージドキーを 1 本作り、自動ローテーションを有効にします。
- データバケットは SSE-KMS（バケットキー有効）です。アクセスログ用バケットは、S3 の仕様で SSE-S3 です。
- ECR、CloudWatch Logs、Step Functions、CodeBuild も同じキーで暗号化します。
- S3 への通信は TLS 1.2 以上に限ります。

### コンテナと実行

- 両イメージとも UID 1001 の非 root ユーザーで動きます。
- タスクに公開 IP は付きません。
- 入力値は Step Functions とジョブの両方で検証します（条件数 5–512、反復 0–50、effort は 4 値、RUN_ID とモデル ID は正規表現）。
- ジョブには打ち切り時間があります（CFD 30 分、AutoSim 12 時間、パイプライン全体 16 時間）。

### 構成チェック

- `cdk synth` のたびに cdk-nag（AwsSolutions パック）が動きます。指摘が残ると synth が失敗します。
- 許容した指摘は、対象の構成要素ごとに理由を付けて acknowledge しています（`infra/lib/autosim-aero-stack.ts` の末尾）。
- `infra/test/stack.test.ts` が、NAT なし、ARM64 Fargate、公開 IP なし、S3 暗号化、Bedrock の限定、SG の送信制限、ECR 設定を確かめます。

## 残るリスク

| リスク | 内容 | 対策・代替案 |
|---|---|---|
| エージェントのサンドボックスなし | Fargate では bubblewrap が動きません（非特権ユーザー名前空間が無効）。Claude Code はコンテナ内の検証・テストデータを読めます。結果の `job-manifest.json` に `agentIsolation: container-only` と記録します | データ境界ごとにスタックを分けます。カーネル分離が必要なら、bubblewrap が動く EC2 の Batch 環境に切り替えます |
| 生成コードの実行 | 候補プログラムは AutoSim の Python 監査フックの下で動きます。カーネル分離ではありません | 外部への経路がないこと、IAM の範囲が限られることで被害を抑えます。採用前に `candidate.py` を人が読みます |
| global 推論プロファイル | 推論が世界中の商用リージョンへ転送される場合があります | `-c bedrockInferenceProfileId=jp.anthropic.claude-opus-5-5` で国内だけのプロファイルに切り替えます |
| イメージの取得元 | CodeBuild は VPC 外で public.ecr.aws・ghcr.io・npm・PyPI・Debian から取得します | 社内ミラーやプライベートレジストリに差し替えます。必要ならバージョンをハッシュで固定します |
| Claude Fable 5.2（実験の候補） | AWS がプロンプトと応答を最大 30 日保持し、審査することがある（データ保持モード `aws_review` 系）。US プロファイルでのみ使い、東京の設定は変えていない | 機密データを使う場合は Fable を候補から外すか、EFS などの契約を確認する |
| Bedrock の呼び出し記録 | アカウント単位の設定のため、このスタックでは有効にしていません | Bedrock のモデル呼び出しログを、アカウントの方針に合わせて有効にします |
| データの残存 | `retainData=true` のとき、スタック削除後もバケットとキーが残ります | 不要になったら手動で削除します |
