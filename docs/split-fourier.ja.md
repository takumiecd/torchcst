# Split Fourier で Power が更新方向を変える仕組み

[English](split-fourier.md) | **日本語** | [使用例](training-examples.ja.md#split-フーリエ射影と任意の-qk-補正)

カーネルとオプティマイザーは別々に選べる。長方形の Split Fourier 層は通常の Adam で学習できる。任意指定の Power 補正は条件の揃った正方射影2つに適用し、Q/K の組ごとに係数を共有する。他の層には別のオプティマイザーを使う。

## 混合比の決め方

各 Atom は符号付き振幅と、各軸の中心および形状角を持つ。2つのフーリエ因子はどの中心と角度でも単位ノルムになる。幅 $n$ の射影で、$\epsilon_i$ を独立に等確率で正負を取る符号とする。二乗を展開すると次式を得る。

$$
E_X=\frac{1}{n}\mathbb E_\epsilon
\left\|\sum_i\epsilon_i a_{Xi} u_{Xi}v_{Xi}^{\top}\right\|_F^2
=\frac{1}{n}\sum_i a_{Xi}^2,\qquad P=E_Q E_K .
$$

符号平均で交差項が消え、実装で乱数を引く必要はない。平均ゼロ、共分散が単位行列の入力なら、この符号平均の下での出力1成分あたりの二乗平均になる。実際に学習した射影では強め合いや打ち消しが起こり得る。射影後のクエリとキーが独立、平均ゼロで、共分散が $E_Q I$ と $E_K I$ なら、内積をヘッド幅の平方根で割った値の分散は $P$ になる。この仮定が混合比の根拠で、実際の Attention で常に成り立つ保証はない。

## 実際の更新に残る履歴

両テーブルをまとめて考える。Adam 案を $p$、そのバイアス補正済み一次モーメントを現在の勾配で置き換えた案を $r$ とする。学習率と更新済み二次モーメントによる分母は共通。更新前の Q/K 重みのヤコビアンのグラム行列の対角を $D$ とする。長さを $L=\|p\|_D$、$R=\|r\|_D$、単位方向を $u=p/L$、$v=r/R$ とし、導出では各分母を正とする。[方向の重み付き最小化](research-history/split-fourier-qk-20261223.ja.md)の解は次式になる。

$$
d=L\frac{u+Pv}{\|u+Pv\|_D},\qquad
u+Pv=\frac1L\left(p+P\frac{L}{R}r\right).
$$

両テーブルが同じ更新回数 $t$ で、ベータ値が一定とする。前回までのバイアス補正済み一次モーメントと今回の分母から作る案を $h$ とすると、Adam では $p=b h+(1-b)r$。代入すると $d$ は $\lambda h+(1-\lambda)r$ と同じ方向になる。

$$
b=\frac{\beta_1(1-\beta_1^{t-1})}{1-\beta_1^t},\qquad
\boxed{\lambda=\frac{b}{1+P L/R}} .
$$

例えば $b=0.9$、$P=5$、$R/L=5$ なら $\lambda=0.45$。単位方向を混ぜるときの現在方向の係数は $5/6$ だが、分母で調整した履歴にはまだ大きな重みがある。それぞれ違うベクトルに掛かる係数である。Adam のモーメントは通常どおり保存し、Power は今回の更新での使い方だけを変える。初回は実数演算で $p=r$。片方だけに勾配がある場合、その側は通常の Adam 更新を行う。

## どんなときに Power が局所的に Adam を上回るか

他の層を固定し、更新前のパラメータで評価損失の勾配 $g$ を取る。$s_u=-g^\top u$、$s_v=-g^\top v$、$c=u^\top Dv$、$Z=\sqrt{1+2Pc+P^2}$ とおく。Power から Adam を引いた一次の損失予測差は

$$
g^\top(d-p)=-\frac{LP}{Z}\left(s_v-s_u\frac{2c+P}{1+Z}\right).
$$

$P>0$ で括弧内が正なら、かつそのときに限り一次予測が改善する。歩幅を揃えることで、方向の変更と現在勾配案の歩幅が大きすぎるリスクを切り分ける。曲率、他の層、その後の更新で順位は変わり得る。この比較でのみ評価勾配を使い、学習には検証データを使わない。この条件と分散の計算から、将来の損失に対する $P$ の最適性までは言えない。

[6シードの学習比較](research-history/split-fourier-qk-20261223.ja.md)と[現在の勾配だけで方向を決める実験](research-history/split-fourier-current-20261223.ja.md)を参照。後者の選択肢は長さの計量も異なる。Power 補正の計算量と一時領域は Atom 数に比例する。因子の計算と活性には幅とバッチサイズも影響する。

## 参照実装の確認

Power のバイアス補正には $0<\beta<1$ で安定な式 $1-\beta^t=-\operatorname{expm1}(t\log\beta)$ を使う。テストには、カウンタの float32 型で直接べき乗すると補正量がゼロになり得る $\beta_2=1-10^{-9}$ を含めた。CPU と CUDA の対象テストは合わせて30件通過。手元の CPU スイート全体では2,246件通過、2,650件スキップ。

A100 80 GB PCIe MIG 3g.40gb、torch 2.6.0+cu126、CUDA 12.6、TF32 無効で全12条件の CUDA Graph 再生が通常実行の4更新と一致。各条件1回の計時で、ウォームアップ後に Q/K の学習ステップ全体を100回測定した。24 × 64 トークン、4ヘッド、学習率0.01、各 Split 射影の Atom 数は幅の7倍。下表は幅128で、PyTorch のアロケータのピークにはグラフキャプチャを含む。FFT の作業領域や因子を使う今回の参照経路のピークは Dense より大きい。

| 幅128 | ms/更新 | 割り当て MiB | 予約 MiB |
|---|---:|---:|---:|
| Dense Adam | 0.393 | 27.24 | 52 |
| Split Adam | 1.572 | 71.15 | 98 |
| Split Power | 1.695 | 71.15 | 96 |
| Split Current | 1.646 | 71.15 | 96 |

~~~bash
export PYTHONPATH=src:.
python -m pytest -q tests/test_split_fourier.py
python -m benchmarks.training.split_fourier_qk
~~~

~~~text
331e55ff1bc281873e240298807d1574683c13a4  source
srv11/cst-lab/split-power-pr-ghtB5CJK
84c64db47502e092a87901aa4ae6dcc9f5542492afb836f7ba580bf8ad59b2ae  snapshot.tar.gz
f539d1b8268194a88bb0600c67cb8bdf1c31bee317ae7e8521cf2d67b6386864  gpu.jsonl
2a516fe9b3c967ac98b2ae52c5fa2472c8850db2d51bc91ab0d1810f239d6402  checks.txt
~~~
