// count_vr.js: for tools/vr_shots.py, after hooks.js ("jsfile:tools/moving_sea/hooks.js,jsfile:tools/moving_sea/count_vr.js"): whether the session shows, how many pictures it draws in two seconds, and whether its sea moves
(async () => {
  const { renderer, effects } = window.__trialScene, gl = renderer.getContext(), draw = renderer.render, before = window.__trialScene.scene;
  let pictures = 0, clocks = new Set(), sea = null;
  before.traverse(o => { if (o.geometry?.attributes?.seaTide) sea = o; });
  renderer.render = function (...given) { if (given[0] === before) pictures++; return draw.apply(this, given); };
  const update = effects.update;
  effects.update = (...given) => { clocks.add(given[0]); return update(...given); };
  const began = performance.now();
  await new Promise(done => setTimeout(done, 2000));
  renderer.render = draw;
  effects.update = update;
  const seconds = (performance.now() - began) / 1000;
  return JSON.stringify({ presenting: renderer.xr.isPresenting, 'pictures a second': Math.round(pictures / seconds), 'steps of the clock a second': Math.round(clocks.size / seconds), 'the sea has a mesh of its own': !!sea, 'and moves': effects.isSeaMoving(renderer.xr.getCamera()), size: [gl.drawingBufferWidth, gl.drawingBufferHeight] });
})()
