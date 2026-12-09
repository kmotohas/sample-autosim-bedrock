# 2 次元車体まわりの風洞データ

`uv run python -m cfd.run_scenario --index 0 --n-scenarios 8 --seed 17 --out cases/scenario_000.npz` で 1 条件を生成する。AWS Batch では `--index` の代わりに `AWS_BATCH_JOB_ARRAY_INDEX` を使える。全条件の生成後、`uv run python -m cfd.assemble --in-dir cases --out-npz trajectories.npz --out-draft draft.json` で結合する。

格子中心間隔 0.05 m、128 × 48 点。D2Q9 正則化衝突法（非平衡応力から再構成）、固定速度の入口、ゼロ勾配の出口、移動路面、滑り天井、静止車体面は halfway bounce-back。速度 10–40 m/s、後面角 0–40 度、地上高 0.10–0.25 m、車体長 1.8 m 基準の Re 220–650 を Latin hypercube で抽出する。各条件の動粘性は Re に合わせた仮想値で、実車・実空気の予測ではない。格子流入速度 0.054（入口 Mach 約 0.094）。

3,200 ステップの助走後、60 ステップ間隔で 40 枚を保存。速度 2 成分は m/s、配列順は時刻・高さ・流れ方向。マスクは車体内が真。フレーム間隔は条件別に秒で保存する。運動量交換法による Cd、Cl は車高 0.60 m、単位奥行き、基準密度 1 の動圧で無次元化。結合後は平均 Cd のみ補助変数に残す。JSON には実行時間と車高基準の揚力スペクトルのピーク推定値を記録し、2 周期未満・ナイキスト端のピークは null とする。

粗い階段状境界で地上高・角度は離散化される。短い観測窓の周波数推定は参考値。横流れ、タイヤ、三次元乱流、実車 Re は再現しない。RANS/LES や設計用の抗力評価に代わるものではない。予測の比較基準は最終速度場の持続予測。`uv run pytest -q` で確認できる。
