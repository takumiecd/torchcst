# rational CST の形状を固定した分類向け振幅再調整

rational cell-mass 層のデコード後の半径・中心と、fit 特徴、
ReLU 後の affine head を固定する。隠れ層の重みは

\[
 W(a)=\sum_i a_i\,u_i v_i^\top
\]

と書ける。\(u_i,v_i\) は routing 後のセル質量なので、
活性化前の \(z=W(a)x\) は振幅ベクトル \(a\) に対してアフィン。
正解ラベル \(y\) と比較クラス \(c\) のマージンは
\(h_c^\top[z]_+ + b_c-b_y\)。\(h_c=H_c-H_y\) は head の行の差。
\(h_+=\max(h,0)\)、\(h_-=\min(h,0)\)、
基準の活性化前出力で \(G_0=\operatorname{diag}(1[z_0>0])\) と置くと

\[
 h^\top[z]_+ \ \le\ h_+^\top[z]_+ + h_-^\top G_0z.
\]

\([z]_+\ge G_0z\) が各要素で成り立ち、\(h_-\le0\) を掛けると
不等号が反転する。上界マージンに log-sum-exp を取ると、正解
ラベルの分類CEの凸上界になる。基準点とReLUゲートが維持される
範囲では等号。振幅の符号と半径 \(R_i\) を固定すると、
\(L(a_i)\le R_i\) と振幅上限から許される絶対値の区間が求まる。
\(\|W(a)-W(a_0)\|_F\le\delta\) も凸な制約になる。

オフラインの参照実装はこの集合内で fit データのみを使って
線探索する。提案した振幅で FP32 の \(q\) を探索し、エンコード
半径を厳密に再現できない行は元の値を残す。修復後の物理移動量と、
選択された forward 経路での fit CE を確認し、独立した行テンソルを
返す。この判定で開始時の値をそのまま返す場合がある。

## 学習済み層での使用例

```python
import torch

from benchmarks.training.rational_amplitude_ce_refit import refit_amplitudes

# 凍結済み分類器は head(relu(cst(features)))。
# fit_features と fit_labels は学習データから用意する。
result = refit_amplitudes(
    cst, head, fit_features, fit_labels, motion_cap=physical_radius
)
with torch.no_grad():
    cst.atoms.p.copy_(result.rows)
```

適用した候補は別の split で評価する。
移動量の検査には密行列を使うため、オフライン測定用。

## 既存のRTX 3090実測

別の研究用ハーネスでは半径を合わせたチェックポイントから開始し、
学習画像2,048件、凍結したstem/head、ウォーム6回と追加6回の
最適化を使った。修復した行を実際の native forward で評価し、
元の CST チェックポイントと比較した。各行は seed 67、71、73 の平均。

| データ・隠れ層の幅 | 公式テストCE、元 → 再調整 | テスト正解率、元 → 再調整 |
| --- | ---: | ---: |
| Fashion-MNIST 512 | .48192 → .42683 | 83.95% → 84.96% |
| Fashion-MNIST 1024 | .49073 → .43605 | 83.95% → 85.31% |
| MNIST 512 | .33546 → .22988 | 92.06% → 94.72% |
| MNIST 1024 | .37635 → .26393 | 91.82% → 94.58% |
| 全体 | .42112 → .33917 | 87.95% → 89.89% |

全12条件で両指標が改善した。数値は独自の開始点と対照を持つ
既存ハーネスでの結果。この参照実装は CPU で数学・実装の契約を
検証した。同じチェックポイントでの参照実装の全再実行と、
学習中に適用したときの効果は未検証。fit での等号と改善条件が
独立評価での改善を保証するわけではない。

既存ハーネスのソース SHA-256 は `b52fb39f430e5769648bb5239099eeb74de8029f0e3fb5eea38594d918868b4c`。
証拠アーカイブは `native-margin-majorizer-evidence.tar.gz`、SHA-256 は `0b21c8c9747723c37c520dcec1333208c9ac4e1223ec6ada955e157d1bf91a2d`。
