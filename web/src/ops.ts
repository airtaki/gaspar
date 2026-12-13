// Az előre-számítás (forward) építőkövei, egyszerű ciklusokkal.
// Minden mátrix egy hosszú Float32Array, soronként egymás után („row-major”): az [R × C] mátrix
// (r, c) eleme az r * C + c helyen van. A PyTorch is így tárolja a tenzorokat.

/** Lineáris réteg, mint a PyTorch nn.Linear: y = x · Wᵀ + b.
 *  x: [T × inDim], W: [outDim × inDim] (a PyTorch sorrendjében), b: [outDim] → y: [T × outDim].
 *  W egy sora egy kimeneti neuron súlyai, ezért a belső ciklus két folytonos tömbrészlet skaláris
 *  szorzata – ez a gyorsítótárnak kedvez. Az összeget a JS 64 bites számként gyűjti. */
export function linear(
  x: Float32Array, T: number, inDim: number,
  W: Float32Array, outDim: number, b?: Float32Array,
): Float32Array {
  const y = new Float32Array(T * outDim);
  for (let t = 0; t < T; t++) {
    const xo = t * inDim;
    const yo = t * outDim;
    for (let o = 0; o < outDim; o++) {
      const wo = o * inDim;
      let s = b ? b[o] : 0;
      for (let i = 0; i < inDim; i++) s += x[xo + i] * W[wo + i];
      y[yo + o] = s;
    }
  }
  return y;
}

/** LayerNorm soronként: (x − átlag) / √(szórásnégyzet + ε) · γ + β, mint a PyTorch nn.LayerNorm. */
export function layerNorm(
  x: Float32Array, T: number, C: number,
  gamma: Float32Array, beta: Float32Array, eps = 1e-5,
): Float32Array {
  const y = new Float32Array(T * C);
  for (let t = 0; t < T; t++) {
    const o = t * C;
    let mean = 0;
    for (let i = 0; i < C; i++) mean += x[o + i];
    mean /= C;
    let variance = 0;
    for (let i = 0; i < C; i++) variance += (x[o + i] - mean) ** 2;
    variance /= C; // torzított becslés (N-nel osztva), ahogy a PyTorch is számolja
    const inv = 1 / Math.sqrt(variance + eps);
    for (let i = 0; i < C; i++) y[o + i] = (x[o + i] - mean) * inv * gamma[i] + beta[i];
  }
  return y;
}

/** Softmax helyben, egy tömbrészleten: a legnagyobb értéket levonjuk, hogy az exp ne csorduljon túl. */
export function softmaxInPlace(a: Float32Array | Float64Array, start = 0, end = a.length): void {
  let max = -Infinity;
  for (let i = start; i < end; i++) if (a[i] > max) max = a[i];
  let sum = 0;
  for (let i = start; i < end; i++) {
    a[i] = Math.exp(a[i] - max);
    sum += a[i];
  }
  for (let i = start; i < end; i++) a[i] /= sum;
}

export function reluInPlace(a: Float32Array): void {
  for (let i = 0; i < a.length; i++) if (a[i] < 0) a[i] = 0;
}

/** A hibafüggvény (erf) közelítése – a JS-ben nincs beépítve. Abramowitz–Stegun 7.1.26, hiba < 1,5·10⁻⁷. */
function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  return sign * (1 - poly * Math.exp(-ax * ax));
}

/** GELU, a PyTorch nn.GELU pontos (erf-es) alakja: x · Φ(x) = ½ x (1 + erf(x / √2)). */
export function geluInPlace(a: Float32Array): void {
  for (let i = 0; i < a.length; i++) a[i] = 0.5 * a[i] * (1 + erf(a[i] / Math.SQRT2));
}

/** Két azonos alakú tömb összege az elsőbe (a maradék kapcsolat: x = x + f(x)). */
export function addInPlace(a: Float32Array, b: Float32Array): void {
  for (let i = 0; i < a.length; i++) a[i] += b[i];
}
