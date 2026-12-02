// Checks the JavaScript core against PyTorch and the C solver (web/referencia.json).
// Usage:  node web/prueba_nucleo.js
const path = require('path');
const N = require('./nucleo.js');
const { RED_META, RED_B64 } = require('./red.js');
const { APERTURAS } = require('./aperturas.js');
const casos = require('./referencia.json');

const red = N.cargarRed(RED_META, RED_B64);
N.prepararSim(RED_META.simetrias);
let maxP = 0, maxV = 0, malJug = 0, malWdl = 0, nWdl = 0, malTabla = 0, nTabla = 0;
const t0 = Date.now();
for (const c of casos) {
  for (const [modo, sim] of [['pura', false], ['sim', true]]) {
    const r = N.jugadaRed(red, c.board, c.player, sim);
    if (r.jugada !== c[modo].jugada) malJug++;
    maxV = Math.max(maxV, Math.abs(r.valor - c[modo].valor));
    r.probs.forEach((p, i) => { maxP = Math.max(maxP, Math.abs(p - c[modo].probs[i])); });
  }
  if (c.wdl) {
    nWdl++;
    const w = N.jugadasExactas(c.board, c.player);
    if (w.some((v, i) => (v === null ? -9 : v) !== c.wdl[i])) malWdl++;
    if (c.board.filter(x => x).length <= 4) {
      nTabla++;
      const t = N.veredicto(c.board, c.player, APERTURAS, RED_META.simetrias);
      if (t.some((v, i) => v !== w[i])) malTabla++;
    }
  }
}
const t1 = Date.now();
const f0 = Date.now();
for (let i = 0; i < 20; i++) N.jugadaRed(red, casos[0].board, casos[0].player, false);
console.log(`posiciones ${casos.length}: jugadas distintas ${malJug}, max |dif prob| ${maxP.toExponential(2)}, max |dif valor| ${maxV.toExponential(2)}`);
console.log(`solver: ${nWdl} posiciones, discrepancias ${malWdl}; tabla de aperturas: ${nTabla} posiciones, discrepancias ${malTabla}`);
console.log(`forward: ${((Date.now() - f0) / 20).toFixed(1)} ms; total ${((t1 - t0) / 1000).toFixed(1)} s`);
process.exit(malJug || malWdl || malTabla || maxP > 1e-3 || maxV > 1e-3 ? 1 : 0);
