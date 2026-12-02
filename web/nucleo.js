// Core of the web demo: the policy-value network (plain JavaScript forward pass, no libraries),
// the D4 symmetry averaging, and an exact solver used ONLY to grade moves on screen.
// The network never sees the solver: jugadaRed() is one forward pass (or eight, with symmetries).
// Works in the browser (globals) and in Node (module.exports) so that prueba_nucleo.js can check it
// against PyTorch and the C solver.
var NUCLEO_FUENTE = function (root) {
  'use strict';
  var N = 5, CELLS = 25, K = 4;

  // ------------------------------------------------------------------ network
  function cargarRed(meta, b64) {
    var bin = typeof atob === 'function' ? atob(b64) : Buffer.from(b64, 'base64').toString('binary');
    var bytes = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    var todo = new Float32Array(bytes.buffer), t = {};
    Object.keys(meta.tensores).forEach(function (k) {
      var f = meta.tensores[k], n = f.forma.reduce(function (a, b) { return a * b; }, 1);
      t[k] = todo.subarray(f.inicio, f.inicio + n);
    });
    return { t: t, canales: meta.canales, bloques: meta.bloques, sim: meta.simetrias };
  }

  function conv3(x, cin, cout, w) {            // 3x3, padding 1, no bias; x is (cin, 5, 5)
    var y = new Float32Array(cout * CELLS);
    for (var o = 0; o < cout; o++) {
      for (var c = 0; c < cin; c++) {
        var wb = (o * cin + c) * 9, xb = c * CELLS, yb = o * CELLS;
        for (var dr = -1; dr <= 1; dr++) for (var dc = -1; dc <= 1; dc++) {
          var k = w[wb + (dr + 1) * 3 + dc + 1];
          if (k === 0) continue;
          var r0 = Math.max(0, -dr), r1 = Math.min(N, N - dr), c0 = Math.max(0, -dc), c1 = Math.min(N, N - dc);
          for (var r = r0; r < r1; r++) for (var q = c0; q < c1; q++)
            y[yb + r * N + q] += k * x[xb + (r + dr) * N + q + dc];
        }
      }
    }
    return y;
  }

  function conv1(x, cin, cout, w, b) {         // 1x1 with bias
    var y = new Float32Array(cout * CELLS);
    for (var o = 0; o < cout; o++) for (var i = 0; i < CELLS; i++) {
      var s = b ? b[o] : 0;
      for (var c = 0; c < cin; c++) s += w[o * cin + c] * x[c * CELLS + i];
      y[o * CELLS + i] = s;
    }
    return y;
  }

  function groupNorm(x, ch, grupos, g, b) {    // in place
    var por = ch / grupos, n = por * CELLS;
    for (var G = 0; G < grupos; G++) {
      var ini = G * n, m = 0, v = 0, i;
      for (i = 0; i < n; i++) m += x[ini + i];
      m /= n;
      for (i = 0; i < n; i++) { var d = x[ini + i] - m; v += d * d; }
      var inv = 1 / Math.sqrt(v / n + 1e-5);
      for (i = 0; i < n; i++) {
        var c = G * por + Math.floor(i / CELLS);
        x[ini + i] = (x[ini + i] - m) * inv * g[c] + b[c];
      }
    }
    return x;
  }

  function relu(x) { for (var i = 0; i < x.length; i++) if (x[i] < 0) x[i] = 0; return x; }

  // x: Float32Array(3*25) = planes [mine, theirs, empty]  ->  {logits: 25, valor: number}
  function forward(red, x) {
    var t = red.t, C = red.canales, i;
    var z = relu(groupNorm(conv3(x, 3, C, t['stem.0.weight']), C, 8, t['stem.1.weight'], t['stem.1.bias']));
    for (var b = 0; b < red.bloques; b++) {
      var p = 'blocks.' + b + '.';
      var y = relu(groupNorm(conv3(z, C, C, t[p + 'c1.weight']), C, 8, t[p + 'n1.weight'], t[p + 'n1.bias']));
      y = groupNorm(conv3(y, C, C, t[p + 'c2.weight']), C, 8, t[p + 'n2.weight'], t[p + 'n2.bias']);
      for (i = 0; i < y.length; i++) y[i] += z[i];
      z = relu(y);
    }
    var mid = t['policy_norm.weight'].length;
    var ph = relu(groupNorm(conv3(z, C, mid, t['policy_conv.weight']), mid, 8, t['policy_norm.weight'], t['policy_norm.bias']));
    var logits = conv1(ph, mid, 1, t['policy_out.weight'], t['policy_out.bias']);
    for (i = 0; i < CELLS; i++) logits[i] += t['policy_cell_bias'][i];
    var v = relu(groupNorm(conv1(z, C, 1, t['value_conv.weight'], t['value_conv.bias']), 1, 1, t['value_norm.weight'], t['value_norm.bias']));
    var w1 = t['value_fc1.weight'], b1 = t['value_fc1.bias'], w2 = t['value_fc2.weight'], s = t['value_fc2.bias'][0];
    for (var h = 0; h < b1.length; h++) {
      var a = b1[h];
      for (i = 0; i < CELLS; i++) a += w1[h * CELLS + i] * v[i];
      if (a > 0) s += w2[h] * a;
    }
    return { logits: logits, valor: Math.tanh(s) };
  }

  function codificar(board, player) {
    var x = new Float32Array(3 * CELLS);
    for (var i = 0; i < CELLS; i++) {
      if (board[i] === player) x[i] = 1; else if (board[i] === 0) x[2 * CELLS + i] = 1; else x[CELLS + i] = 1;
    }
    return x;
  }

  // Same computation as app/inferencia.py::analizar. Returns {jugada, probs[25], valor}.
  function jugadaRed(red, board, player, simetrias) {
    var punt = new Float64Array(CELLS), valor = 0, i;
    if (!simetrias) {
      var r = forward(red, codificar(board, player));
      for (i = 0; i < CELLS; i++) punt[i] = r.logits[i];
      valor = r.valor;
    } else {
      red.sim.forEach(function (s) {
        var vista = s.map(function (c) { return board[c]; });
        var r = forward(red, codificar(vista, player)), mx = -Infinity, z = 0;
        for (i = 0; i < CELLS; i++) if (r.logits[i] > mx) mx = r.logits[i];
        for (i = 0; i < CELLS; i++) z += Math.exp(r.logits[i] - mx);
        var lz = mx + Math.log(z);
        for (i = 0; i < CELLS; i++) punt[s[i]] += r.logits[i] - lz;       // back to the real orientation
        valor += r.valor / 8;
      });
    }
    var mejor = -1, probs = new Array(CELLS).fill(0), suma = 0;
    for (i = 0; i < CELLS; i++) if (board[i] === 0 && (mejor < 0 || punt[i] > punt[mejor])) mejor = i;
    if (mejor >= 0) {
      for (i = 0; i < CELLS; i++) if (board[i] === 0) {
        probs[i] = Math.exp((punt[i] - punt[mejor]) / (simetrias ? 8 : 1)); suma += probs[i];
      }
      for (i = 0; i < CELLS; i++) probs[i] /= suma;
    }
    return { jugada: mejor, probs: probs, valor: valor };
  }

  // ------------------------------------------------------------------ rules
  var LINEAS = [], MASCARAS = [], POR_CELDA = [];
  (function () {
    var d = [[0, 1], [1, 0], [1, 1], [1, -1]], i;
    for (i = 0; i < CELLS; i++) POR_CELDA.push([]);
    for (var r = 0; r < N; r++) for (var c = 0; c < N; c++) d.forEach(function (v) {
      var rr = r + v[0] * (K - 1), cc = c + v[1] * (K - 1);
      if (rr < 0 || rr >= N || cc < 0 || cc >= N) return;
      var l = [], m = 0;
      for (var j = 0; j < K; j++) { var cel = (r + v[0] * j) * N + c + v[1] * j; l.push(cel); m |= 1 << cel; }
      LINEAS.push(l); MASCARAS.push(m);
      l.forEach(function (cel) { POR_CELDA[cel].push(m); });
    });
  })();

  function lineaGanadora(board, p) {
    for (var i = 0; i < LINEAS.length; i++) {
      var l = LINEAS[i];
      if (board[l[0]] === p && board[l[1]] === p && board[l[2]] === p && board[l[3]] === p) return l;
    }
    return null;
  }

  function estado(board) {                      // {fin, ganador (0 = draw), linea}
    for (var p = 1; p <= 2; p++) { var l = lineaGanadora(board, p); if (l) return { fin: true, ganador: p, linea: l }; }
    return { fin: board.indexOf(0) < 0, ganador: 0, linea: null };
  }

  // ------------------------------------------------------------------ exact solver (port of analisis/solver.c)
  var FULL = (1 << CELLS) - 1, TT = new Map(), SYMTAB = null, nodos = 0;

  function prepararSim(sim) {                   // row tables, as in solver.c
    SYMTAB = sim.map(function (s) {
      var inv = new Array(CELLS);
      s.forEach(function (c, i) { inv[c] = i; });          // real cell c appears at position i of the view
      var filas = [];
      for (var r = 0; r < N; r++) {
        var t = new Int32Array(1 << N);
        for (var v = 0; v < (1 << N); v++) {
          var o = 0;
          for (var c = 0; c < N; c++) if ((v >> c) & 1) o |= 1 << inv[r * N + c];
          t[v] = o;
        }
        filas.push(t);
      }
      return filas;
    });
  }

  function popc(x) { x -= (x >> 1) & 0x55555555; x = (x & 0x33333333) + ((x >> 2) & 0x33333333); return (((x + (x >> 4)) & 0x0F0F0F0F) * 0x01010101) >> 24; }
  function gana(b, m) { var l = POR_CELDA[m]; for (var i = 0; i < l.length; i++) if ((b & l[i]) === l[i]) return true; return false; }
  function tr(f, b) { return f[0][b & 31] | f[1][(b >> 5) & 31] | f[2][(b >> 10) & 31] | f[3][(b >> 15) & 31] | f[4][(b >> 20) & 31]; }
  function clave(me, op) {
    var best = Infinity;
    for (var s = 0; s < 8; s++) { var k = tr(SYMTAB[s], me) * 33554432 + tr(SYMTAB[s], op); if (k < best) best = k; }
    return best;
  }

  function negamax(me, op, alpha, beta) {
    nodos++;
    var occ = me | op, emp = FULL & ~occ, n = popc(occ), m, i;
    if (!emp) return 0;
    for (m = 0; m < CELLS; m++) if (((emp >> m) & 1) && gana(me | (1 << m), m)) return 100 - (n + 1);
    var thr = -1, nthr = 0;
    for (m = 0; m < CELLS; m++) if (((emp >> m) & 1) && gana(op | (1 << m), m)) { if (!nthr) thr = m; nthr++; }
    if (nthr >= 2) return popc(emp) >= 2 ? -(100 - (n + 2)) : 0;
    if (nthr === 1) { if (popc(emp) === 1) return 0; return -negamax(op, me | (1 << thr), -beta, -alpha); }
    var viva = false;
    for (i = 0; i < MASCARAS.length; i++) { var mk = MASCARAS[i]; if (!(mk & op) || !(mk & me)) { viva = true; break; } }
    if (!viva) return 0;
    var maxv = 100 - (n + 3); if (beta > maxv) { beta = maxv; if (alpha >= beta) return beta; }
    var minv = -(100 - (n + 4)); if (alpha < minv) { alpha = minv; if (alpha >= beta) return alpha; }
    var key = clave(me, op), e = TT.get(key);
    if (e !== undefined) {
      var ev = (e >> 2) - 128, fl = e & 3;
      if (fl === 0) return ev; if (fl === 1 && ev >= beta) return ev; if (fl === 2 && ev <= alpha) return ev;
    }
    var mv = [], sc = [];
    for (m = 0; m < CELLS; m++) if ((emp >> m) & 1) {
      var s = 0, l = POR_CELDA[m];
      for (i = 0; i < l.length; i++) {
        if (!(l[i] & op)) s += 1 << (3 * popc(l[i] & me));
        if (!(l[i] & me)) s += ((1 << (3 * popc(l[i] & op))) * 3) >> 2;
      }
      var j = mv.length - 1; mv.push(m); sc.push(s);
      while (j >= 0 && sc[j] < s) { mv[j + 1] = mv[j]; sc[j + 1] = sc[j]; j--; }
      mv[j + 1] = m; sc[j + 1] = s;
    }
    var a0 = alpha, bv = -1000;
    for (i = 0; i < mv.length; i++) {
      var v = -negamax(op, me | (1 << mv[i]), -beta, -alpha);
      if (v > bv) bv = v; if (v > alpha) alpha = v; if (alpha >= beta) break;
    }
    if (TT.size > 6000000) TT.clear();
    TT.set(key, ((bv + 128) << 2) | (bv <= a0 ? 2 : (bv >= beta ? 1 : 0)));
    return bv;
  }

  function bits(board, p) { var b = 0; for (var i = 0; i < CELLS; i++) if (board[i] === p) b |= 1 << i; return b; }

  // Exact value of every move for `player`: 1 win, 0 draw, -1 loss, null on occupied cells.
  function jugadasExactas(board, player) {
    var me = bits(board, player), op = bits(board, 3 - player), out = new Array(CELLS).fill(null);
    for (var m = 0; m < CELLS; m++) if (board[m] === 0) {
      var nm = me | (1 << m);
      if (gana(nm, m)) { out[m] = 1; continue; }
      var v = -negamax(op, nm, -1, 1);
      out[m] = v > 0 ? 1 : (v < 0 ? -1 : 0);
    }
    return out;
  }

  // Opening table (0-4 stones) if available, otherwise the solver.
  function veredicto(board, player, aperturas, sim) {
    var fichas = 0, i;
    for (i = 0; i < CELLS; i++) if (board[i] !== 0) fichas++;
    if (aperturas && fichas <= 4) {
      for (var s = 0; s < sim.length; s++) {
        var fila = aperturas[sim[s].map(function (c) { return board[c]; }).join('')];
        if (!fila) continue;
        var out = new Array(CELLS).fill(null), val = { w: 1, d: 0, l: -1 };
        for (i = 0; i < CELLS; i++) if (fila[i] !== '-') out[sim[s][i]] = val[fila[i]];
        return out;
      }
    }
    return jugadasExactas(board, player);
  }

  var api = { N: N, CELLS: CELLS, cargarRed: cargarRed, forward: forward, jugadaRed: jugadaRed, estado: estado,
              prepararSim: prepararSim, jugadasExactas: jugadasExactas, veredicto: veredicto,
              nodos: function () { return nodos; } };
  root.Nucleo = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
};
// Kept as a named function so the page can also start it inside a Web Worker (Blob URL), which works
// even when index.html is opened directly from disk.
NUCLEO_FUENTE(typeof self !== 'undefined' ? self : this);

