# sample-autosim-bedrock

車両開発の空力検討を題材に、**AWS Batch で CFD（流体シミュレーション）を並列実行**し、その結果から
**AutoSim + Claude Code（Amazon Bedrock の Claude Opus 5.5, global 推論プロファイル）がシミュレーションモデル（サロゲート）を Python コードとして自動生成**するサンプルです。
インフラはすべて AWS CDK（TypeScript）で構築し、自動車業界で求められる機密データの扱いを想定したセキュアな設定にしています。

詳しい資料：[アーキテクチャー](docs/architecture.md) ・ [セキュリティ設計](docs/security.md) ・ [運用手順](docs/operations.md) ・ [実行結果](docs/results.md)

以前の AWS Emulator 版は [`emulator/`](emulator/) に残しています。

![AWS アーキテクチャー図](docs/architecture/architecture.png)

図は draw.io で描いています。元データ [`docs/architecture/architecture.drawio`](docs/architecture/architecture.drawio) を [draw.io](https://app.diagrams.net/) で開くと編集できます。

## 実行結果の例

64 条件・10 反復の実行で、Claude が 2D Navier–Stokes ソルバーに渦粘性モデルを加えたシミュレータを書きました。
検証 RMSE は 0.988 m/s で、persistence（1.289 m/s）の 0.77 倍です。
条件は、検証 13 条件、20 フレーム先まで、両速度成分の平均です。

| 段階 | 実測時間 |
|---|---|
| CFD スイープ（64 条件） | 2 分 25 秒 |
| AutoSim 探索（10 反復） | 1 時間 49 分 |
| パイプライン全体 | 1 時間 52 分 |

詳しくは [実行結果](docs/results.md) を見てください。

![検証 RMSE の推移](docs/results/val_rmse.png)

### AutoSim と NN サロゲートの比較実験（v1）

[実験計画](docs/experiment-plan.md) に沿って、XLB（GPU）で作った 544 条件の後流データで、AutoSim（Claude Fable 5.2）を NN 4 種・低次元モデル・粗い LBM と比べました。結果は [実験 v1 の結果](docs/exp/results-v1.md) にあります。

![学習データ数と誤差](docs/exp/v1/data_size_log.png)

## 処理の流れ

| # | 処理 | AWS サービス |
|---|---|---|
| ① | `scripts/run-pipeline.sh` が実行を開始 | AWS Step Functions |
| ② | N 個の風洞条件を配列ジョブとして投入（`.sync` で完了待ち） | AWS Batch（Fargate Spot, Graviton） |
| ③ | 各子ジョブが 2D 風洞 CFD を 1 条件ずつ計算し、NPZ を保存 | Amazon S3（SSE-KMS） |
| ④ | 全条件の完了後、AutoSim ジョブを投入 | AWS Batch（Fargate, Graviton） |
| ⑤ | 全条件を 1 つのデータセットに結合し、学習・検証・テストに分割 | Amazon S3 |
| ⑥ | Claude Code がシミュレータのプログラムを書き、AutoSim が採点し、改良を繰り返す | Amazon Bedrock（VPC エンドポイント経由） |
| ⑦ | 最良プログラム・スコア・解説を取得し、`autosim viz ui` で確認 | Amazon S3 |

デプロイ時には CodeBuild がコンテナイメージ（arm64）をビルドして ECR に登録します。手元に Docker は不要です。

## シナリオ：縮小風洞モデルの後流予測

`sim/cfd/` は格子ボルツマン法（D2Q9, 正則化衝突）による 2D 風洞です。Ahmed body 風の簡易車体の側面形状を置き、ムービンググラウンド（路面移動）付きで流します。

| パラメータ | 範囲 | 説明 |
|---|---|---|
| 流入速度 | 10–40 m/s | 縮小風洞の風速 |
| 後面傾斜角 | 0–40° | ファストバック〜ノッチバック相当（Ahmed body の slant angle） |
| 最低地上高 | 0.10–0.25 m | 床下流れと地面効果 |
| レイノルズ数 | 120–480 | 車体長 1.8 m 基準。Re = 12 × 流入速度（流体と車体は固定） |

条件はラテン超方格法で決まり、`seed` が同じなら同じ条件になります。各条件で助走後に速度場 `velocity_x`, `velocity_y`（128 × 48 格子、0.05 m 間隔）を 40 フレーム保存します。抗力係数・揚力係数の時系列も残します。

AutoSim には「4 フレームから 20 フレーム先までの後流を、未知の車体形状で予測する」問題として渡します。車体形状は `solid_mask`（静的フィールド）、条件はスカラー値として与えます。比較基準は最後のフレームをそのまま使う予測（persistence）です。

> 注意：低レイノルズ数の 2D 縮小モデルです。実車の Re（10⁷ 程度）、3 次元乱流、タイヤ、横風は扱いません。抗力係数は閉塞率が高い 2D 計算の値で、実車の Cd とは比較できません。RANS/LES による設計評価の代わりではありません。

## セキュリティ設計

| 対象 | 設定 |
|---|---|
| ネットワーク | 隔離サブネットのみ（NAT・IGW なし）。VPC Flow Logs を KMS 暗号化して保存 |
| 外部通信 | VPC エンドポイントのみ：S3（ゲートウェイ）、ECR API/DKR、CloudWatch Logs、Bedrock Runtime |
| エンドポイントポリシー | S3 は本プロジェクトのバケットと ECR レイヤー用バケットだけ。Bedrock は 1 つの推論プロファイルだけ |
| セキュリティグループ | ジョブは「エンドポイントへの 443」と「S3 プレフィックスリストへの 443」だけ許可。エンドポイントはジョブの SG からの 443 だけ受け付け |
| 暗号化 | KMS カスタマーマネージドキー（自動ローテーション）で S3・ECR・CloudWatch Logs・Step Functions・CodeBuild を暗号化 |
| S3 | パブリックアクセス全ブロック、TLS 1.2 以上を強制、バージョニング、サーバーアクセスログ、所有者強制 |
| IAM | ジョブごとに別ロール。CFD ジョブは `runs/*/scenarios/*` への書き込みだけ。AutoSim ジョブは読み取りと結果の書き込み、Bedrock は 1 プロファイルだけ |
| Bedrock | `bedrock:InferenceProfileArn` 条件で、推論プロファイル経由の呼び出しだけ許可。Claude Code の全モデル枠を同じプロファイルに固定 |
| コンテナ | 非 root（UID 1001）で実行、公開 IP なし、ECR はプッシュ時スキャン・不変タグ |
| 構成チェック | cdk-nag（AwsSolutions）を synth 時に実行。許容した指摘は理由付きで個別に acknowledge |
| 入力検証 | Step Functions で条件数・反復回数・effort を検証。ジョブ側でも RUN_ID・モデル ID を正規表現で検証 |

### 残るリスクと対策

- **Fargate では bubblewrap が使えません**（非特権ユーザー名前空間が無効）。そのため AutoSim のエージェント用サンドボックスは働かず、Claude Code はコンテナ内のファイル（検証・テストデータを含む）を読めます。ジョブは `agentIsolation: container-only` を記録します。境界はコンテナ・IAM・ネットワークで作っています。
  - 対策：1 つのデータ境界（車種・プロジェクト）ごとに 1 スタックをデプロイします。カーネル分離が必要なら、bubblewrap が動く EC2 コンピューティング環境に切り替えます。
- CodeBuild はイメージ取得のため VPC 外で動き、public.ecr.aws・ghcr.io・npm・PyPI・Debian から取得します。社内ミラーを使う場合は Dockerfile のベースイメージと取得元を差し替えます。

## 前提

- AWS アカウントで Amazon Bedrock の Claude Opus 5.5 が使えること
- Node.js 22 以降、AWS CLI v2、`ap-northeast-1` で `cdk bootstrap` 済み
- 手元での CFD テスト用に [uv](https://docs.astral.sh/uv/)

## デプロイ

```sh
cd infra
npm ci
npx jest                    # スタックのセキュリティ設定のテスト
npx cdk deploy              # 初回は CodeBuild によるイメージビルドを含めて約 10 分
```

設定は `infra/cdk.json` の `context` で変えられます。

| キー | 既定値 | 意味 |
|---|---|---|
| `bedrockInferenceProfileId` | `global.anthropic.claude-opus-5-5` | Claude Code が使う推論プロファイル |
| `maxSolverVcpus` | `64` | CFD スイープの最大 vCPU（2 vCPU/条件 なので 32 条件を同時実行） |
| `retainData` | `true` | スタック削除時にデータバケットと KMS キーを残す |

## 実行

```sh
scripts/run-pipeline.sh 64 10 high 17   # 条件数 反復回数 effort seed
scripts/fetch-results.sh <run-id> --status
scripts/fetch-results.sh <run-id>      # results/<run-id>/ にダウンロードして summary.md を表示
autosim viz ui results/<run-id>/autosim/run
```

S3 の配置は次のとおりです。

| プレフィックス | 内容 |
|---|---|
| `runs/<run-id>/scenarios/` | 条件ごとの CFD 結果（NPZ）と条件・計算時間（JSON） |
| `runs/<run-id>/dataset/` | AutoSim 用に結合したデータセットと `draft.json` |
| `runs/<run-id>/autosim/run/` | AutoSim の実行結果（`summary.md`、候補プログラム、スコア、解説、`kb.sqlite`） |
| `runs/<run-id>/autosim/app/` | AutoSim のアプリケーション定義（分割情報を含む） |

## 手元での CFD テスト

```sh
cd sim
uv run pytest -q
uv run python -m cfd.run_scenario --index 0 --n-scenarios 8 --seed 17 --out cases/scenario_0000.npz
```

## 費用の目安

- 常時かかる費用：インターフェース型 VPC エンドポイント 4 種 × 2 AZ、KMS キー。使わないときはスタックを削除します。
- 実行ごとの費用：Fargate（CFD は 2 vCPU/4 GiB × 条件数 × 1 条件あたり数十秒（計算は平均 4.5 秒、残りはコンテナ起動）、AutoSim は 8 vCPU/16 GiB × 探索時間）、Bedrock のトークン。10 反復の実行では、入力約 990 万トークン（88% がキャッシュ）、出力約 27 万トークンでした。
- 料金は各サービスの料金ページで確認してください。

## 片付け

```sh
cd infra && npx cdk destroy
```

`retainData=true` のときは、データバケット・アクセスログバケット・KMS キーが残ります。不要なら手動で削除します。

## ディレクトリ

| パス | 内容 |
|---|---|
| `infra/` | AWS CDK（TypeScript）。スタック、イメージビルド用 Lambda、テスト |
| `containers/cfd-solver/` | CFD 配列ジョブのイメージ |
| `containers/autosim-runner/` | AutoSim + Claude Code のイメージと実行スクリプト |
| `sim/` | 2D 風洞 CFD、条件生成、データセット結合 |
| `scripts/` | 実行開始と結果取得 |
| `docs/` | アーキテクチャー、セキュリティ設計、運用手順、実行結果 |
| `docs/architecture/` | 構成図（draw.io の `.drawio`、PNG、SVG）と生成・書き出しスクリプト |
| `docs/results/` | 実行結果のグラフと、Claude が書いた最良のシミュレータ |
| `emulator/` | 以前の AWS Emulator 版デモ |

ライセンス：[MIT](LICENSE)

参考：[AutoSim](https://github.com/SakanaAI/AutoSim) ・ [AWS Batch on Fargate](https://docs.aws.amazon.com/batch/latest/userguide/fargate.html) ・ [Bedrock の global クロスリージョン推論](https://docs.aws.amazon.com/bedrock/latest/userguide/global-cross-region-inference.html)
