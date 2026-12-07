// Convert Robot.step -> per-part meshes and print the assembly tree.
const fs = require('fs');
const path = require('path');
const occt = require('occt-import-js')();

const src = process.argv[2];
const outDir = process.argv[3];

occt.then((o) => {
  const buf = new Uint8Array(fs.readFileSync(src));
  const res = o.ReadStepFile(buf, { linearUnit: 'millimeter', linearDeflectionType: 'bounding_box_ratio', linearDeflection: 0.002, angularDeflection: 0.5 });
  if (!res.success) throw new Error('STEP read failed');
  console.log('meshes:', res.meshes.length);
  const walk = (n, d) => {
    console.log('  '.repeat(d) + (n.name || '(noname)') + (n.meshes.length ? '  meshes=' + n.meshes.join(',') : ''));
    n.children.forEach((c) => walk(c, d + 1));
  };
  walk(res.root, 0);
  res.meshes.forEach((m, i) => {
    const p = m.attributes.position.array;
    let mn = [1e9, 1e9, 1e9], mx = [-1e9, -1e9, -1e9];
    for (let k = 0; k < p.length; k += 3) for (let a = 0; a < 3; a++) { mn[a] = Math.min(mn[a], p[k + a]); mx[a] = Math.max(mx[a], p[k + a]); }
    console.log(i, JSON.stringify(m.name), 'tris', m.index.array.length / 3, 'min', mn.map((v) => v.toFixed(1)).join(','), 'max', mx.map((v) => v.toFixed(1)).join(','), 'color', m.color ? m.color.map((v) => v.toFixed(2)).join(',') : '-');
  });
  if (outDir) {
    fs.mkdirSync(outDir, { recursive: true });
    const parts = res.meshes.map((m, i) => ({
      i, name: m.name, color: m.color || null,
      pos: Array.from(m.attributes.position.array).map((v) => Math.round(v * 100) / 100),
      idx: Array.from(m.index.array),
    }));
    fs.writeFileSync(path.join(outDir, 'robot_meshes.json'), JSON.stringify({ parts, tree: res.root }));
    console.log('wrote', path.join(outDir, 'robot_meshes.json'));
  }
});
