import { describe, expect, it } from 'vitest';
import landmarks from './landmarks.json';
import windTurbines from './windTurbines.json';
import type { Site, SceneTurbines } from '@/types/site';
import { visibleSites } from './sites';

// Checks the site list, the one data file the map and the scene pages are built from
const sites: Site[] = landmarks;

// A path inside the R2 bucket, e.g. "pirca13.splat". Full URLs work in the app (see assetUrl), but committed
// sites must point at the bucket; a localhost or other URL here is a local test entry that slipped in.
const isBucketPath = (path: string) => !/^[a-z]+:\/\//i.test(path) && !path.startsWith('/');

// A moving sea's file names points and triangles of the land's mesh it was made for. On another version of that land its
// waves would tear and the land have holes: make it again (pipeline/tools/moving_sea/README.md), or leave movingSea out
const SEA_MADE_FOR: Record<string, string> = {
  'pozo-agua-dulce_sea_v1.bin': 'pozo-agua-dulce_land_v5_land.bin',
  'pirca2-09_sea_v1.bin': 'pirca2-09_land_v3_land.bin',
  // (its far land alone is another than in version 3: the sea's points are the same)
  'pirca2-11_sea_v1.bin': 'pirca2-11_land_v4_land.bin',
  'pirca2-03_sea_v1.bin': 'pirca2-03_land_v4_land.bin',
  'pirca2-05_sea_v1.bin': 'pirca2-05_land_v5_land.bin',
  'pirca2-06_sea_v1.bin': 'pirca2-06_land_v8_land.bin',
  'pirca2-04_sea_v1.bin': 'pirca2-04_land_v6_land.bin',
  'caleta-ardiles-4_sea_v2.bin': 'caleta-ardiles-4_land_v8_land.bin',
};

// The land's mesh that lies low behind a far coast. Another version of that land would stand up through it (make it again with
// pipeline/tools/far_coast), and this one has no horizon without it
const COAST_MADE_FOR: Record<string, string> = {
  'pirca2-11_coast_v1.bin': 'pirca2-11_land_v4_land.bin',
};

describe('landmarks.json', () => {
  it('keeps the localOnly sites off the deployed site, and every site elsewhere', () => {
    const deployed = visibleSites(sites, true);
    expect(deployed.length).toBeGreaterThan(0);
    expect(deployed.some(site => site.localOnly)).toBe(false);
    expect(deployed.length).toBe(sites.filter(site => !site.localOnly).length);
    expect(visibleSites(sites, false)).toEqual(sites);
  });

  it('has sites', () => {
    expect(sites.length).toBeGreaterThan(0);
  });

  it('has unique ids that are safe in a URL', () => {
    const ids = sites.map(site => site.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const id of ids) expect(id).toMatch(/^[a-z0-9_-]+$/);
  });

  it.each(sites.map(site => [site.id, site] as const))('%s has a name, a description and a place in Chile', (_, site) => {
    expect(site.name.trim()).not.toBe('');
    expect(site.description.trim()).not.toBe('');
    // Chile's mainland bounds, roughly
    expect(site.lat).toBeGreaterThan(-56);
    expect(site.lat).toBeLessThan(-17);
    expect(site.lng).toBeGreaterThan(-76);
    expect(site.lng).toBeLessThan(-66);
  });

  it('has one reconstruction in each scene: no two share a file', () => {
    const files = sites.map(site => site.gsplatUrl);
    expect(new Set(files).size).toBe(files.length);
  });

  it.each(sites.map(site => [site.id, site] as const))('%s points at files in the R2 bucket', (_, site) => {
    expect(isBucketPath(site.gsplatUrl), site.gsplatUrl).toBe(true);
    expect(site.gsplatUrl).toMatch(/\.psplat$/);
    if (site.gsplatLightUrl !== undefined) {
      expect(isBucketPath(site.gsplatLightUrl), site.gsplatLightUrl).toBe(true);
      expect(site.gsplatLightUrl).toMatch(/(?<!_tree)\.psplat$/);
      expect(site.gsplatHeadsetUrl).toBe(site.gsplatLightUrl.replace('.psplat', '_tree.psplat'));
      expect(site.gsplatLightUrl).not.toBe(site.gsplatUrl);
    }
    if (site.photoPosesUrl !== undefined) {
      expect(isBucketPath(site.photoPosesUrl), site.photoPosesUrl).toBe(true);
      expect(site.photoPosesUrl).toMatch(/\.json$/);
    }
    for (const image of [site.previewUrl, site.thumbnailUrl]) {
      if (image === undefined) continue;
      expect(isBucketPath(image), image).toBe(true);
      expect(image).toMatch(/\.(jpe?g|png|webp)$/i);
    }
  });

  it.each(sites.map(site => [site.id, site] as const))('%s has its size, north and camera limits', (_, site) => {
    // The pipeline scales each site's main structure to 8 viewer units; pircas are a few metres to a few dozen across
    expect(site.metersPerUnit).toBeGreaterThan(0.2);
    expect(site.metersPerUnit).toBeLessThan(10);
    expect(Math.abs(site.heading)).toBeLessThanOrEqual(360);
    if (site.view?.maxDistance !== undefined) expect(site.view.maxDistance).toBeGreaterThan(1);
    if (site.view?.radius !== undefined) expect(site.view.radius).toBeGreaterThan(4);
  });

  it.each(sites.filter(site => site.sun).map(site => [site.id, site] as const))(
    '%s has its sun in the sky', (_, site) => {
      const sun = site.sun!;
      expect(sun.bearing).toBeGreaterThanOrEqual(0);
      expect(sun.bearing).toBeLessThan(360);
      expect(sun.elevation).toBeGreaterThan(0);
      expect(sun.elevation).toBeLessThanOrEqual(90);
      if (sun.shadows !== undefined) {
        expect(sun.shadows).toBeGreaterThanOrEqual(0);
        expect(sun.shadows).toBeLessThanOrEqual(1);
      }
    });

  it.each(sites.filter(site => site.environment).map(site => [site.id, site] as const))(
    '%s has its surroundings: terrain and sky in the R2 bucket, or a sky of its own colours', (_, site) => {
      const environment = site.environment!;
      if (environment.terrainUrl !== undefined) {
        expect(isBucketPath(environment.terrainUrl), environment.terrainUrl).toBe(true);
        expect(environment.terrainUrl).toMatch(/\.glb$/);
        expect(environment.skyUrl).toBeDefined();
      } else {
        // From straight down to straight up, in order, each with its colour
        const sky = environment.skyGradient!;
        expect(sky[0][0]).toBe(-90);
        expect(sky[sky.length - 1][0]).toBe(90);
        sky.forEach((stop, i) => {
          expect(stop).toHaveLength(4);
          if (i) expect(stop[0]).toBeGreaterThan(sky[i - 1][0]);
          for (const value of stop.slice(1)) {
            expect(value).toBeGreaterThanOrEqual(0);
            expect(value).toBeLessThanOrEqual(255);
          }
        });
        // Either its edge fades into the haze, or the land made from its photos goes on to the horizon
        if (environment.land) {
          const { mesh, texture, smallTexture, movingSea, beach, rocks, openSea, coast } = environment.land;
          for (const file of [mesh, texture, ...(smallTexture ? [smallTexture] : [])]) expect(isBucketPath(file), file).toBe(true);
          if (movingSea !== undefined) {
            expect(isBucketPath(movingSea), movingSea).toBe(true);
            expect(movingSea).toMatch(/_sea_v\d+\.bin$/);
            expect(mesh, `the land ${movingSea} was made for`).toBe(SEA_MADE_FOR[movingSea]);
          }
          const low = Object.values(COAST_MADE_FOR).includes(mesh);
          expect(coast !== undefined, 'a land whose horizon lies low has a far coast, and no other').toBe(low);
          if (coast) {
            for (const file of [coast.url, coast.smallUrl, coast.mesh]) expect(isBucketPath(file), file).toBe(true);
            expect(coast.url).toMatch(/_coast_v\d+\.webp$/);
            expect(coast.smallUrl).toBe(coast.url.replace('.webp', '_small.webp'));
            expect(mesh, `the land ${coast.mesh} was made for`).toBe(COAST_MADE_FOR[coast.mesh]);
          }
          // (a shore is of one kind)
          expect([beach, rocks, openSea].filter(kind => kind !== undefined).length).toBeLessThan(2);
          if (openSea !== undefined) expect(movingSea).toBeDefined();
          for (const [kind, picture] of Object.entries({ beach, rocks })) {
            if (picture === undefined) continue;
            expect(movingSea).toBeDefined();
            expect(isBucketPath(picture), picture).toBe(true);
            expect(picture).toMatch(new RegExp(`_${kind}_v\\d+\\.webp$`));
          }
          expect(environment.rim).toBeUndefined();
        } else {
          const rim = environment.rim!;
          expect(isBucketPath(rim.map), rim.map).toBe(true);
          expect(rim.map).toMatch(/\.png$/);
          expect(rim.half).toBeGreaterThan(0);
          expect(rim.haze).toHaveLength(3);
        }
        // The plants stand on the terrain
        expect(environment.scrubUrl).toBeUndefined();
      }
      if (environment.sea) {
        expect(environment.terrainUrl).toBeUndefined();
        expect(isBucketPath(environment.sea.maps), environment.sea.maps).toBe(true);
        expect(environment.sea.maps).toMatch(/^[\w-]+$/);
        expect(environment.sea.fade.width).toBeGreaterThan(0);
        expect(environment.sea.fade.half).toBeGreaterThan(0);
        expect(Math.abs(environment.sea.level)).toBeLessThan(100);
      }
      if (environment.skyUrl !== undefined) {
        expect(isBucketPath(environment.skyUrl), environment.skyUrl).toBe(true);
        expect(environment.skyUrl).toMatch(/\.(jpe?g|png|webp)$/i);
      }
      if (environment.scrubUrl !== undefined) {
        expect(isBucketPath(environment.scrubUrl), environment.scrubUrl).toBe(true);
        expect(environment.scrubUrl).toMatch(/\.json$/);
      }
      if (environment.background !== undefined) expect(environment.background).toMatch(/^#[0-9a-f]{6}$/i);
    });

  it.each(sites.filter(site => site.pano).map(site => [site.id, site] as const))(
    '%s has its 360 photo in the R2 bucket, taken at the site', (_, site) => {
      const pano = site.pano!;
      for (const image of [pano.url, pano.smallUrl]) {
        if (image === undefined) continue;
        expect(isBucketPath(image), image).toBe(true);
        expect(image).toMatch(/\.(jpe?g|webp)$/i);
      }
      // Within reach of the site (viewer units; the structure spans about 8) and above the ground (y points down)
      expect(pano.position).toHaveLength(3);
      expect(Math.hypot(pano.position[0], pano.position[2])).toBeLessThan(40);
      expect(pano.position[1]).toBeLessThan(0);
      // A rotation: a unit quaternion
      expect(pano.quaternion).toHaveLength(4);
      expect(Math.hypot(...pano.quaternion)).toBeCloseTo(1, 4);
      if (pano.depth) {
        expect(isBucketPath(pano.depth.url), pano.depth.url).toBe(true);
        expect(pano.depth.url).toMatch(/\.png$/i);
        expect(pano.depth.near).toBeGreaterThan(0);
        expect(pano.depth.far).toBeGreaterThan(pano.depth.near);
        // Metres the camera may move: less than the viewpoint's height above the ground
        expect(pano.depth.reach).toBeGreaterThan(0.2);
        expect(pano.depth.reach).toBeLessThanOrEqual(4);
        expect(pano.depth.reach).toBeLessThan(-pano.position[1] * site.metersPerUnit);
      }
    });

  it.each(sites.filter(site => site.npcs).map(site => [site.id, site] as const))(
    '%s has its people in the R2 bucket', (_, site) => {
      for (const npc of site.npcs!) {
        expect(isBucketPath(npc.model), npc.model).toBe(true);
        expect(npc.model).toMatch(/\.glb$/);
        expect(npc.walkSpeed).toBeGreaterThan(0.1);
        expect(npc.walkSpeed).toBeLessThan(2);
      }
    });
});

describe('windTurbines.json', () => {
  const bySite = windTurbines as Record<string, SceneTurbines>;

  it('only names sites that exist', () => {
    const ids = new Set(sites.map(site => site.id));
    for (const id of Object.keys(bySite)) expect(ids.has(id), id).toBe(true);
  });

  it.each(Object.entries(bySite))('%s has turbines near the site, with sizes', (id, config) => {
    const site = sites.find(s => s.id === id)!;
    expect(config.sky).toHaveLength(3);
    for (const color of config.sky) expect(color).toMatch(/^#[0-9a-f]{6}$/);
    expect(config.turbines.length).toBeGreaterThan(0);
    for (const turbine of config.turbines) {
      const [lat, lng, hub, rotor, distance, baseElevation] = turbine;
      expect(turbine).toHaveLength(6);
      // Within about 30 km
      expect(Math.abs(lat - site.lat)).toBeLessThan(0.3);
      expect(Math.abs(lng - site.lng)).toBeLessThan(0.3);
      expect(hub).toBeGreaterThan(40);
      expect(rotor).toBeGreaterThan(40);
      // Past the site and inside the camera's far plane (1000 units without terrain), a few degrees from level at most
      expect(distance).toBeGreaterThan(20);
      expect(distance).toBeLessThan(site.environment?.far ?? 1000);
      expect(Math.abs(baseElevation)).toBeLessThan(10);
    }
  });
});
