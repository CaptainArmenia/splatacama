// hooks.js: what the check_*.py scripts need of the viewer, on any build of the page, the live site's too (Playwright: add_init_script). It reaches the viewer's own objects through React's internals, so the app needs no test code.
// __trialScene: the viewer's objects (renderer, scene, camera, controls, spark, meshAntialias, effects). There, like __trialView, once the scene is drawn.
// __trialView(from, to, fov): puts the camera there, in metres east, north and up from the site's centre; takes its limits away.
// __seaTime: set it, and the sea shows that second of its clock, and the birds with it. Undefined: they go on by themselves.
(() => {
  const find = () => {
    const box = document.querySelector('[data-gsplat-container]')?.parentElement;
    const key = box && Object.keys(box).find(k => k.startsWith('__reactFiber$'));
    if (!key) return null;
    const got = {};
    for (let f = box[key]; f; f = f.return) {
      if (f.memoizedProps?.site?.metersPerUnit) got.site ??= f.memoizedProps.site;
      for (let h = f.memoizedState; h && typeof h === 'object' && 'memoizedState' in h; h = h.next) {
        const held = h.memoizedState && typeof h.memoizedState === 'object' && 'current' in h.memoizedState ? h.memoizedState.current : null;
        if (!held || typeof held !== 'object') continue;
        if (held.camera && held.controls) Object.assign(got, held);
        if (held.setSamples) got.meshAntialias = held;
        if (held.setNight && held.splat) got.effects = held;
      }
    }
    if (!got.camera || !got.effects || !got.meshAntialias || !got.site) return null;
    got.scene = got.camera.parent.parent;
    got.scene.traverse(o => { if (o.sortedCenter && o.renderer) got.spark = o; if (o.name === 'photo-land') got.land = o; });
    if (!got.spark?.activeSplats || !got.land) return null;
    got.renderer = got.spark.renderer;
    return got;
  };
  let found = null;
  const viewer = () => {
    if (found) return found;
    found = find();
    if (found) {
      const { effects } = found, update = effects.update;
      effects.update = (seconds, delta, camera) => update.call(effects, window.__seaTime ?? seconds, delta, camera);
    }
    return found;
  };
  const show = (from, to, fov) => {
    const { camera, controls, site } = viewer(), turn = (site.heading * Math.PI) / 180, m = site.metersPerUnit, { cos, sin } = Math;
    const place = ([east, north, up]) => [(east * cos(turn) + north * sin(turn)) / m, -up / m, (north * cos(turn) - east * sin(turn)) / m];
    if (!controls.__free) {
      // (what keeps the camera in its limits listens to the controls)
      controls.__free = true;
      controls._listeners.change = [];
    }
    controls.maxDistance = Infinity;
    controls.minDistance = 0;
    controls.enableDamping = false;
    camera.position.set(...place(from));
    controls.target.set(...place(to));
    controls.update();
    if (fov) camera.fov = fov;
    camera.updateProjectionMatrix();
  };
  Object.defineProperty(window, '__trialScene', { get: viewer });
  Object.defineProperty(window, '__trialView', { get: () => viewer() && show });
})();
