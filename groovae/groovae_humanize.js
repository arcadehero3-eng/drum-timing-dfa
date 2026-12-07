// GrooVAE "humanize" (Magenta, Gillick et al. 2019) run in Node with magenta.js.
// Reads windows.json (written by run_groovae.py), humanizes every 2-bar window independently,
// writes humanized.json. Each window is encoded and decoded on its own, exactly as the model is meant to be used.
//
// Usage: node groovae_humanize.js windows.json humanized.json [temperature]
const fs = require('fs');
const path = require('path');

// magenta.js expects some browser globals
globalThis.performance = globalThis.performance || require('perf_hooks').performance;
// magenta.js imports Tone.js (audio playback only). It does not load in Node, and we do not need it: stub it.
const Module = require('module');
const origLoad = Module._load;
Module._load = function (request, ...rest) {
  if (request === 'tone') return { Frequency: () => ({}), now: () => 0 };
  return origLoad.call(this, request, ...rest);
};
const mm = require('@magenta/music/node/music_vae');
const core = require('@magenta/music/node/core');

async function main() {
  const [inFile, outFile, tempArg] = process.argv.slice(2);
  const temperature = tempArg ? parseFloat(tempArg) : 1.0;
  const ckpt = process.env.GROOVAE_CKPT ||
    'https://storage.googleapis.com/magentadata/js/checkpoints/music_vae/groovae_2bar_humanize';
  const model = new mm.MusicVAE(ckpt);
  await model.initialize();
  const pieces = JSON.parse(fs.readFileSync(inFile, 'utf8'));
  const out = [];
  for (const piece of pieces) {
    const res = { id: piece.id, windows: [] };
    for (const w of piece.windows) {
      const ns = core.sequences.createQuantizedNoteSequence(4); // 4 steps per quarter = 16ths
      ns.totalQuantizedSteps = 32;
      ns.tempos = [{ time: 0, qpm: piece.qpm }];
      ns.notes = w.map(n => ({
        pitch: n.pitch, velocity: n.velocity, isDrum: true,
        quantizedStartStep: n.step, quantizedEndStep: n.step + 1,
      }));
      if (ns.notes.length === 0) { res.windows.push([]); continue; }
      const z = await model.encode([ns]);
      const [dec] = await model.decode(z, temperature, undefined, 4, piece.qpm);
      z.dispose();
      res.windows.push(dec.notes.map(n => ({ pitch: n.pitch, velocity: n.velocity || 80, start: n.startTime })));
    }
    out.push(res);
    console.log(`${piece.id}: ${piece.windows.length} windows`);
  }
  fs.writeFileSync(outFile, JSON.stringify(out));
  model.dispose();
}

main().catch(e => { console.error(e); process.exit(1); });
