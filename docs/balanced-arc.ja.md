# CSTLinear向けBalanced arc参照実装

[English](balanced-arc.md) | **日本語**

## 層

[使用例](../README.ja.md#balanced-arcとブロック別adam) · [Issue #182](https://github.com/takumiecd/torchcst/issues/182)

`kernels.balanced_arc()` と2個の `chart_presets.regular_grid(n)` を使います。
指定順は出力、入力です。各軸は原点0、間隔1の独立した1次元ユークリッド格子で、
長さは32以上の偶数です。参照実装はFP32とFP64に対応します。
幅128で設計した周波数の位置を他の長さに合わせて変更し、直交基底を再構成します。
他の長さでの学習性能は未検証です。

各行は `[amplitude, output_center, output_shape, input_center, input_shape]` です。
符号付き振幅が両軸の位相に影響します。軸長を $N$、特徴の添字を $j$ とすると、
各軸の実数の単位ノルム因子は次の式になります。

$$
W = \sum_i a_i f_o(p_i) f_i(p_i)^\top,\qquad
f_j(p) = \frac{2}{N} \sum_{k=0}^{N/2-1}
\cos\!\left(\phi_k(p)-\frac{\pi(2k+1)j}{N}\right).
$$

中心、周期的な補正、振幅と形状から決まる円断面で位相を構成します。
固定基底、減衰関数、数値定数は[Torch実装](../src/torchcst/_backends/torch/kernels/balanced_arc.py)で定義しています。
中心の単位は位相の二乗平均平方根です。$|a|\ge 0.1$ のとき、その軸の
`center = j * speed - SHIFT`、`shape = -OFFSET / SLOPE` で位置 $j$ のワンホットになります。
振幅ゼロでは一次微分で動ける方向は一つです。実数演算では同一Atomのヤコビアンの5列は
互いに直交します。異なるAtomは重なり得ます。

既定の初期化では各中心を最大半セルずらし、形状をゼロにします。Atom数を $A$ として、
振幅の大きさを $\sqrt{N_{out}/A}$、符号をランダムに設定します。
既定の因子計算は2回のFFTと2回の行列積を使います。軸の因子を保持し、密な重み勾配は作りません。
`dense_weight()` と `materialized_atoms()` を明示的に呼ぶと、要求した出力を確保します。

## オプティマイザー

`BalancedArcAdam(model, lr=1e-3, betas=(0.9, 0.999), cooperation="none", check_finite=True)`
はモジュール内のbalanced arcのAtom表だけを更新します。Denseのヘッドなど残りのパラメータには
別のオプティマイザーを使い、両方で勾配のクリアと更新を1回ずつ実行してください。
勾配がない表の更新はスキップします。学習率ゼロでも履歴は進みます。

Atomごとに、振幅ブロック（$\lambda_b=0$）と中心・形状4座標のブロック（$\lambda_b=1/7$）に分け、
それぞれの重みヤコビアンを $J_b$ とします。[更新案の計算](../src/torchcst/_backends/torch/updates/arc_adam.py)では
二つの軸上の内積からグラム行列を求めます。

$$
R_b = (J_b^\top J_b + \lambda_b I)^{-1/2},\qquad
T_b = R_b(J_b^\top J_b^{\mathrm{old}}+\lambda_b I)R_b^{\mathrm{old}} .
$$

$$
g_b=R_b\nabla_b L,\quad
m_b\gets\beta_1 T_b m_b+(1-\beta_1)g_b,\quad
V_b\gets\beta_2 T_b V_b T_b^\top+(1-\beta_2)g_b g_b^\top .
$$

$$
d_b=\eta R_b
\left(\widehat V_b+
\left(0.05\,\mathrm{tr}(\widehat V_b)/\dim b+10^{-16}\right) I
\right)^{-1/2}\widehat m_b .
$$

ハットはAdamのバイアス補正を表します。行列の逆平方根はトレースで正規化した
Newton–Schulz反復を10回実行して求めます。現在の座標から $d$ を引きます。
`smooth` と `pair` は履歴の更新後に一つまたは二つの連続係数で振幅と形状を補正する
オプションです。中心の更新量は変えません。Atomごとに線形化した重み変位のノルムで、
補正量を元の更新量の12.5%以下に制限します。Atomの総和や実際の損失変化に対する保証はありません。

履歴はAtomあたり27個のスカラー（前回の座標5個、一次モーメント5個、二次モーメント17個）と
表ごとの整数カウンタ1個を使います。[Atom状態](atom-state.ja.md)がテンソルを所有し、行の対応を保ちます。
モデルとオプティマイザーの状態辞書を一緒に保存してください。復元時は使用するデバイスでモデルを復元し、
オプティマイザーを構築して状態辞書を読み込みます。軸長、パラメータ順、履歴の形状を検証します。

## 検証と制約

テストではFFTの出力と勾配を、余弦の直接和と自動微分の結果に照らして確認します。
小さな密ヤコビアンと固有値分解を使って3回分の更新を独立に検証します。
幅128・896 Atomで共通の勾配から6回更新し、研究版 `e6a485f1` とCPUで比較しました。
全3方式で座標の最大絶対差はFP64で $2.85\times10^{-14}$ 以下、
FP32で $3.06\times10^{-5}$ 以下でした。

GeForce RTX 3070、PyTorch 2.6.0+cu126、CUDA 12.6、Triton 3.6.0で各行を別プロセスで1回ずつ実行しました。
FP32、TF32無効、128×128、896 Atom、バッチ64、学習率0.01で、合成回帰データと初期作用素を揃えました。
通常実行で任意の有限値チェックを無効にし、10回のウォームアップ後、10ステップごとに同期して5区間の中央値を計測しました。
時間には勾配クリア、順伝播、平均二乗誤差、入力とパラメータの勾配計算、更新を含みます。
PyTorchの最大メモリはウォームアップ後に計測しました。CUDA Graphキャプチャは使っていません。
小規模な参照実装での値であり、学習性能やメモリの優位性は確認していません。

| 方式 | ms/step | 最大割当バイト | 最大予約バイト |
|---|---:|---:|---:|
| Dense + Adam | 0.833 | 17,530,880 | 23,068,672 |
| Arc + Adam | 10.520 | 22,141,440 | 29,360,128 |
| Arc + BalancedArcAdam | 31.339 | 22,782,976 | 29,360,128 |
| Arc + smooth | 39.867 | 22,782,976 | 29,360,128 |
| Arc + pair | 31.774 | 22,782,976 | 29,360,128 |

~~~sh
export PYTHONPATH=src:.
python -m pytest -q tests/test_balanced_arc.py
for mode in dense adam none smooth pair
do
  python -m benchmarks.training.balanced_arc_step "$mode"
done
~~~

- `balanced-arc-cce0878e-1220`
- Git `cce0878e90de71c06ed54b551d6367c61acdf227`
- `git archive --format=tar.gz` SHA-256 `f76cc116afb8d7b7145779dd913c0f72a0db914a578384b21001568ed6cc2251`
