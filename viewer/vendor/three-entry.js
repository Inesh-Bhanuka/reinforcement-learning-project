// Entry point for the vendored three.js bundle (three.module.min.js).
// Re-exports all of three.js plus the few addons the viewer uses, as ONE file with
// no imports, so the viewer works without a CDN and can be inlined into standalone.html.
//
// Rebuild (needs Node.js; versions pinned):
//   npm install three@0.187.0 esbuild@0.28.2
//   npx esbuild three-entry.js --bundle --format=esm --minify --legal-comments=inline \
//       --outfile=three.module.min.js
export * from 'three';
export { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
export { Line2 } from 'three/examples/jsm/lines/Line2.js';
export { LineGeometry } from 'three/examples/jsm/lines/LineGeometry.js';
export { LineMaterial } from 'three/examples/jsm/lines/LineMaterial.js';
