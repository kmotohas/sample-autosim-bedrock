"""Write architecture.drawio (draw.io, AWS 2021+ icons `mxgraph.aws4`).

Run: python3 docs/architecture/build_drawio.py
Then open docs/architecture/architecture.drawio in draw.io (desktop or app.diagrams.net) to edit,
or render PNG/SVG with: node docs/architecture/render.mjs
"""
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).with_name("architecture.drawio")
FONT = ""  # draw.io default font; viewers fall back to their own Japanese font

# AWS category colours (AWS Architecture Icons)
COMPUTE, APPINT, STORAGE, ML, SECURITY, MGMT, DEVTOOLS, NETWORK = (
    "#ED7100", "#E7157B", "#7AA116", "#01A88D", "#DD344C", "#E7157B", "#C925D1", "#8C4FFF")

cells = []
_id = [1]


def nid():
    _id[0] += 1
    return f"n{_id[0]}"


def add(value, style, x, y, w, h, parent="1"):
    i = nid()
    cells.append(f'<mxCell id="{i}" value="{escape(value, {chr(34): "&quot;"})}" style="{style}" vertex="1" parent="{parent}">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return i


def icon(label, res, color, x, y, size=64):
    style = (f"sketch=0;outlineConnect=0;fontColor=#232F3E;gradientColor=none;fillColor={color};strokeColor=#ffffff;"
             "dashed=0;verticalLabelPosition=bottom;verticalAlign=top;align=center;html=1;fontSize=13;"
             f"fontStyle=0;aspect=fixed;shape=mxgraph.aws4.resourceIcon;resIcon=mxgraph.aws4.{res};{FONT}")
    return add(label, style, x, y, size, size)


def endpoint(label, x, y):
    style = (f"sketch=0;outlineConnect=0;fontColor=#232F3E;gradientColor=none;fillColor={NETWORK};strokeColor=none;"
             "dashed=0;verticalLabelPosition=bottom;verticalAlign=top;align=center;html=1;fontSize=13;aspect=fixed;"
             f"pointerEvents=1;shape=mxgraph.aws4.endpoints;{FONT}")
    return add(label, style, x, y, 48, 48)


def group(label, gr_icon, stroke, fill, x, y, w, h, dashed=0, font_color=None):
    style = (f"points=[];outlineConnect=0;gradientColor=none;html=1;whiteSpace=wrap;fontSize=13;fontStyle=1;"
             f"container=0;pointerEvents=0;collapsible=0;recursiveResize=0;shape=mxgraph.aws4.group;"
             f"grIcon=mxgraph.aws4.{gr_icon};strokeColor={stroke};fillColor={fill};verticalAlign=top;align=left;"
             f"spacingLeft=30;fontColor={font_color or stroke};dashed={dashed};{FONT}")
    return add(label, style, x, y, w, h)


def box(label, stroke, fill, x, y, w, h, dashed=1, align="left", font_color="#232F3E"):
    style = (f"rounded=1;arcSize=3;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};dashed={dashed};"
             f"verticalAlign=top;align={align};spacingLeft=10;spacingTop=4;fontSize=13;fontStyle=1;"
             f"fontColor={font_color};{FONT}")
    return add(label, style, x, y, w, h)


def text(label, x, y, w, h, size=13, style_extra=""):
    style = f"text;html=1;whiteSpace=wrap;align=left;verticalAlign=top;fontSize={size};fontColor=#232F3E;{FONT}{style_extra}"
    return add(label, style, x, y, w, h)


def edge(src, dst, label="", color="#232F3E", dashed=0, width=2, points=(), exit=None, entry=None, arrow="block"):
    i = nid()
    style = (f"edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeColor={color};strokeWidth={width};dashed={dashed};"
             f"endArrow={arrow};endFill=1;fontSize=13;fontColor={color};fontStyle=1;labelBackgroundColor=#FFFFFF;{FONT}")
    if exit:
        style += f"exitX={exit[0]};exitY={exit[1]};exitDx=0;exitDy=0;"
    if entry:
        style += f"entryX={entry[0]};entryY={entry[1]};entryDx=0;entryDy=0;"
    pts = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in points)
    array = f'<Array as="points">{pts}</Array>' if pts else ""
    geometry = f'<mxGeometry relative="1" as="geometry">{array}</mxGeometry>'
    cells.append(f'<mxCell id="{i}" value="{escape(label)}" style="{style}" edge="1" parent="1" source="{src}" target="{dst}">'
                 f"{geometry}</mxCell>")
    return i


# ------------------------------------------------------------------ layout (px)
text("<b>車両空力 CFD スイープ × AutoSim サロゲート生成</b>　AWS Batch + Amazon Bedrock（Claude Opus 5.5）",
     160, 14, 1500, 30, size=22)

user = add("空力エンジニア<br><font style=\"font-size:11px\">scripts/run-pipeline.sh<br>scripts/fetch-results.sh</font>",
           f"sketch=0;outlineConnect=0;fontColor=#232F3E;gradientColor=none;fillColor=#232F3E;strokeColor=none;dashed=0;"
           f"verticalLabelPosition=bottom;verticalAlign=top;align=center;html=1;fontSize=13;aspect=fixed;pointerEvents=1;"
           f"shape=mxgraph.aws4.user;{FONT}", 40, 400, 64, 64)

group("AWS Cloud", "group_aws_cloud_alt", "#232F3E", "none", 170, 60, 1700, 1130)
group("ap-northeast-1（東京リージョン）", "group_region", "#00A4A6", "none", 190, 100, 1660, 1070, dashed=1)

sfn = icon("AWS Step Functions<br>パイプライン", "step_functions", APPINT, 230, 400)

group("VPC 10.40.0.0/16（Flow Logs 有効）", "group_vpc2", "#8C4FFF", "none", 370, 150, 990, 690)
group("隔離サブネット × 2 AZ（NAT / IGW なし）", "group_security_group", "#00A4A6", "#E6F6F7", 390, 190, 640, 630)

box("AWS Batch：CFD スイープ（配列ジョブ）", COMPUTE, "#FFF8F0", 410, 230, 600, 300, font_color=COMPUTE)
cfd_batch = icon("配列ジョブ<br>サイズ N", "batch", COMPUTE, 440, 340)
tasks = box("Fargate Spot タスク × N　Graviton / 2 vCPU / 4 GiB", COMPUTE, "#FFFFFF", 580, 280, 410, 220, dashed=0,
            font_color="#232F3E")
for lab, x in (("LBM 風洞<br>#0", 600), ("LBM 風洞<br>#1", 700), ("LBM 風洞<br>#N-1", 900)):
    icon(lab, "fargate", COMPUTE, x, 340, 56)
text("<font style=\"font-size:28px\">…</font>", 812, 345, 60, 40)
text("<font style=\"font-size:11px\">1 タスク = 1 風洞条件<br>速度・傾斜角・地上高をラテン超方格で決定</font>", 600, 440, 380, 40)

box("AWS Batch：サロゲート探索", COMPUTE, "#F3FAF0", 410, 560, 600, 240, font_color=COMPUTE)
as_batch = icon("探索ジョブ<br>×1", "batch", COMPUTE, 440, 640)
autosim = icon("AutoSim + Claude Code<br><font style=\"font-size:11px\">Fargate / Graviton<br>8 vCPU / 16 GiB</font>",
               "fargate", COMPUTE, 700, 640)
text("<font style=\"font-size:11px\">反復ごと：候補の選択 → コード生成 →<br>評価（検証 RMSE）→ 解説</font>",
     640, 755, 300, 40)

box("VPC エンドポイント<br><font style=\"font-size:11px\">エンドポイントポリシーで限定</font>", NETWORK, "#FFFFFF", 1050, 190, 290, 630, dashed=0, font_color=NETWORK)
ep_s3 = endpoint("S3 ゲートウェイ", 1170, 360)
ep_ecr = endpoint("ecr.api / ecr.dkr", 1240, 480)
ep_br = endpoint("bedrock-runtime", 1170, 650)
ep_logs = endpoint("logs", 1100, 750)

s3 = icon("Amazon S3<br><font style=\"font-size:11px\">SSE-KMS・バージョニング<br>TLS 強制・アクセスログ</font>",
          "s3", STORAGE, 1440, 352)
bedrock = icon("Amazon Bedrock<br><font style=\"font-size:11px\">Claude Opus 5.5<br>global 推論プロファイル</font>",
               "bedrock", ML, 1440, 642)

box("セキュリティ・監査", SECURITY, "#FFFFFF", 1400, 860, 430, 250, dashed=1, font_color=SECURITY)
kms = icon("AWS KMS<br><font style=\"font-size:11px\">CMK・自動ローテーション</font>", "key_management_service",
           SECURITY, 1430, 910)
iam = icon("IAM<br><font style=\"font-size:11px\">ジョブ別の最小権限</font>", "identity_and_access_management",
           SECURITY, 1580, 910)
cw = icon("CloudWatch Logs<br><font style=\"font-size:11px\">KMS 暗号化・3 か月</font>", "cloudwatch_2", MGMT,
          1720, 910)
text("<font style=\"font-size:11px\">cdk-nag（AwsSolutions）を synth ごとに実行</font>", 1420, 1060, 400, 30)

box("デプロイ時（cdk deploy）", "#545B64", "#F4F6F8", 370, 870, 990, 280, font_color="#545B64")
cdk = icon("AWS CDK（TypeScript）<br>CloudFormation", "cloudformation", MGMT, 420, 960)
lam = icon("AWS Lambda<br><font style=\"font-size:11px\">イメージビルドの<br>カスタムリソース</font>", "lambda", COMPUTE, 650, 960)
cb = icon("AWS CodeBuild<br><font style=\"font-size:11px\">arm64 docker build</font>", "codebuild", DEVTOOLS, 880, 960)

ecr = icon("Amazon ECR<br><font style=\"font-size:11px\">KMS・不変タグ・スキャン</font>",
           "ecr", COMPUTE, 1232, 960)

# ------------------------------------------------------------------ flows
edge(user, sfn, "① 実行開始")
edge(sfn, cfd_batch, "② 配列ジョブ投入（.sync）", COMPUTE, exit=(0.5, 0), entry=(0, 0.5), points=((262, 372),))
edge(cfd_batch, tasks, "", COMPUTE, entry=(0, 0.5))
edge(tasks, ep_s3, "③ シナリオ NPZ", COMPUTE, exit=(1, 0.45), entry=(0, 0.5))
edge(sfn, as_batch, "④ 探索ジョブ投入（.sync）", "#3F8624", exit=(0.5, 1), entry=(0, 0.5), points=((262, 672),))
edge(as_batch, autosim, "", "#3F8624")
edge(autosim, ep_s3, "⑤ データ取得 / 結果保存", "#3F8624", exit=(0.5, 0), entry=(0.5, 1), points=((732, 545), (1194, 545)))
edge(autosim, ep_br, "⑥ シミュレータ候補の生成・改良", "#7B2FBE", exit=(1, 0.5), entry=(0, 0.5))
edge(ep_s3, s3, "", STORAGE)
edge(ep_br, bedrock, "", "#7B2FBE")
edge(s3, user, "⑦ 結果・最良プログラム（autosim viz ui）", "#232F3E", dashed=1,
     exit=(0.5, 0), entry=(0.5, 0), points=((1472, 84), (72, 84)))
edge(ecr, ep_ecr, "イメージ取得", "#6B7280", dashed=1, width=1.5, exit=(0.5, 0), entry=(0.5, 1))
edge(ep_ecr, tasks, "", "#6B7280", dashed=1, width=1.5, entry=(1, 0.75), exit=(0.5, 0), points=((1264, 445),))
edge(ep_logs, cw, "ログ", "#6B7280", dashed=1, width=1.5, exit=(1, 0.5), entry=(0.5, 0), points=((1752, 774),))
edge(cdk, lam, "", "#545B64", width=1.5)
edge(lam, cb, "", "#545B64", width=1.5)
edge(cb, ecr, "push", "#545B64", width=1.5)

xml = ('<mxfile host="build_drawio.py"><diagram id="architecture" name="AWS アーキテクチャー">'
       '<mxGraphModel dx="1900" dy="1220" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" '
       'fold="1" page="1" pageScale="1" pageWidth="1900" pageHeight="1220" math="0" shadow="0" background="#FFFFFF">'
       '<root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>\n")
OUT.write_text(xml, encoding="utf-8")
print(OUT)
