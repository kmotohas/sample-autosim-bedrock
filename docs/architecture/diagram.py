# /// script
# requires-python = ">=3.12"
# dependencies = ["diagrams==0.25.1"]
# ///
"""AWS architecture diagram (AWS icons). Needs Graphviz `dot` and a CJK font.

Run: uv run docs/architecture/diagram.py   (writes docs/architecture/architecture.png/.svg)
"""
from pathlib import Path

from diagrams import Cluster, Diagram, Edge
from diagrams.aws.compute import Batch, ECR, Fargate, Lambda
from diagrams.aws.devtools import Codebuild
from diagrams.aws.integration import StepFunctions
from diagrams.aws.management import Cloudformation, Cloudwatch
from diagrams.aws.ml import Bedrock
from diagrams.aws.network import Endpoint
from diagrams.aws.security import IAM, KMS
from diagrams.aws.storage import S3
from diagrams.onprem.client import User

OUT = Path(__file__).resolve().parent / "architecture"
FONT = "Noto Sans CJK JP"
graph = {"fontname": FONT, "fontsize": "22", "pad": "0.6", "nodesep": "0.7", "ranksep": "1.0",
         "labelloc": "t", "splines": "spline"}
node = {"fontname": FONT, "fontsize": "13"}
edge = {"fontname": FONT, "fontsize": "13"}


def step(n, text, color="#232F3E", style="bold"):
    return Edge(label=f"{n} {text}", color=color, style=style, fontcolor=color)


for fmt in ("png", "svg"):
    with Diagram("車両空力 CFD スイープ × AutoSim サロゲート生成（AWS Batch + Amazon Bedrock）",
                 filename=str(OUT), outformat=fmt, show=False, direction="LR",
                 graph_attr=graph, node_attr=node, edge_attr=edge):
        engineer = User("空力エンジニア\nscripts/run-pipeline.sh")

        with Cluster("デプロイ時（cdk deploy）", graph_attr={"bgcolor": "#F4F6F8", "fontname": FONT}):
            cfn = Cloudformation("AWS CDK\n(TypeScript)")
            build_fn = Lambda("イメージビルド\nカスタムリソース")
            codebuild = Codebuild("AWS CodeBuild\narm64 docker build")
            ecr = ECR("Amazon ECR\nKMS 暗号化・不変タグ\nプッシュ時スキャン")
            cfn >> build_fn >> codebuild >> Edge(label="push") >> ecr

        with Cluster("AWS アカウント（ap-northeast-1）", graph_attr={"fontname": FONT}):
            sfn = StepFunctions("AWS Step Functions\nパイプライン")
            with Cluster("VPC（隔離サブネットのみ・NAT/IGW なし・Flow Logs）",
                         graph_attr={"bgcolor": "#EAF3FB", "fontname": FONT}):
                with Cluster("AWS Batch: CFD スイープ（Fargate Spot, Graviton）",
                             graph_attr={"bgcolor": "#FFF4E5", "fontname": FONT}):
                    sweep = Batch("配列ジョブ\nN シナリオ")
                    solvers = [Fargate(f"LBM 風洞 #{i}") for i in ("N-1", "…", "1", "0")]
                with Cluster("AWS Batch: サロゲート探索（Fargate, Graviton）",
                             graph_attr={"bgcolor": "#EEF8EE", "fontname": FONT}):
                    autosim = Fargate("AutoSim\n+ Claude Code")
                with Cluster("VPC エンドポイント（エンドポイントポリシーで制限）",
                             graph_attr={"bgcolor": "#FFFFFF", "fontname": FONT}):
                    s3_gw = Endpoint("S3\nゲートウェイ")
                    bedrock_ep = Endpoint("bedrock-runtime")
                    other_ep = Endpoint("ecr.api / ecr.dkr\nlogs")
            s3 = S3("Amazon S3\nSSE-KMS・バージョニング\nTLS 強制・アクセスログ")
            bedrock = Bedrock("Amazon Bedrock\nClaude Opus 5.5\n(global 推論プロファイル)")
            kms = KMS("AWS KMS\nCMK（自動ローテーション）")
            logs = Cloudwatch("CloudWatch Logs\nKMS 暗号化")
            iam = IAM("IAM ジョブロール\n最小権限")

        engineer >> step("①", "実行開始") >> sfn
        sfn >> step("②", "配列ジョブ投入 (.sync)", "#D86613") >> sweep
        for solver in solvers:
            sweep >> Edge(color="#D86613") >> solver
        solvers[0] >> step("③", "シナリオ結果 NPZ", "#D86613") >> s3_gw
        sfn >> step("④", "AutoSim ジョブ投入 (.sync)", "#1E8900") >> autosim
        autosim >> step("⑤", "データ取得・結果保存", "#1E8900") >> s3_gw
        s3_gw >> Edge(color="#3F8624") >> s3
        autosim >> step("⑥", "シミュレータ候補の生成と改良", "#7B2FBE") >> bedrock_ep
        bedrock_ep >> Edge(color="#7B2FBE", style="bold") >> bedrock
        s3 >> step("⑦", "結果・最良プログラム取得\nautosim viz ui", "#232F3E", "dashed") >> engineer
        ecr >> Edge(label="イメージ取得", style="dashed", color="#6B7280") >> other_ep
        other_ep >> Edge(style="dashed", color="#6B7280") >> autosim
        kms - Edge(style="dotted", color="#BF0816") - s3
        logs - Edge(style="dotted", color="#6B7280") - other_ep
        iam - Edge(style="dotted", color="#6B7280") - autosim
