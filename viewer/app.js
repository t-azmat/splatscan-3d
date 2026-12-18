import {readPly, Renderer} from "./renderer.js";

const $ = id => document.getElementById(id);
const add = (a, b) => a.map((n, i) => n + b[i]);
const sub = (a, b) => a.map((n, i) => n - b[i]);
const mul = (a, x) => a.map(n => n * x);
const dot = (a, b) => a.reduce((sum, n, i) => sum + n * b[i], 0);
const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const length = a => Math.hypot(...a);
const normalize = a => mul(a, 1 / (length(a) || 1));
const clamp = (value, lo, hi) => Math.min(hi, Math.max(lo, value));
const format = (value, places, suffix = "") =>
  value == null ? "Unavailable" : value.toFixed(places) + suffix;
const integer = value => value.toLocaleString();

async function resource(name, method = "json") {
  const response = await fetch("scan/" + name);
  if (!response.ok) throw new Error(`The viewer could not load ${name}.`);
  return response[method]();
}

const tabs = Array.from(document.querySelectorAll("[role=tab]"));
function selectTab(tab) {
  for (const button of tabs) {
    const active = tab === button;
    button.setAttribute("aria-selected", active);
    button.tabIndex = active ? 0 : -1;
    $(button.getAttribute("aria-controls")).hidden = !active;
  }
}
selectTab(tabs[0]);
tabs.forEach((tab, index) => {
  tab.addEventListener("click", () => selectTab(tab));
  tab.addEventListener("keydown", event => {
    const next = {ArrowLeft: (index + 2) % 3, ArrowRight: (index + 1) % 3, Home: 0, End: 2}[event.key];
    if (next === undefined) return;
    event.preventDefault();
    selectTab(tabs[next]);
    tabs[next].focus();
  });
});

function stats(target, fields) {
  for (const [label, value] of fields) {
    const row = document.createElement("div");
    const term = document.createElement("dt"), definition = document.createElement("dd");
    term.textContent = label;
    definition.textContent = value;
    row.append(term, definition);
    $(target).append(row);
  }
}

function comparison(report) {
  $("views-info").textContent =
    `${report.test_images} of ${report.sfm.heldout_total} reserved views scored at ${report.width} × ${report.height} px.`;
  const select = $("view-select");
  function update() {
    const view = report.views.find(item => item.image === select.value);
    if (!view) return;
    $("comparison").replaceChildren();
    for (const [field, label] of [["reference", "Reference"], ["render", "Model render"], ["error", "Absolute RGB error"]]) {
      const frame = document.createElement("figure"), img = document.createElement("img");
      const caption = document.createElement("figcaption");
      img.src = "scan/" + view[field];
      img.alt = `${label} for ${view.image}`;
      caption.textContent = label;
      frame.append(img, caption);
      $("comparison").append(frame);
    }
    const scores = [
      "PSNR " + format(view.psnr, 2, " dB"), "SSIM " + format(view.ssim, 3),
      "LPIPS " + format(view.lpips, 3),
    ];
    $("view-score").replaceChildren(...scores.map(score => {
      const span = document.createElement("span"); span.textContent = score; return span;
    }));
    $("view-note").textContent = view.note;
  }
  function updateList() {
    const items = $("failure-filter").checked ? report.failures : report.views.map(item => item.image);
    select.replaceChildren(...items.map(name => new Option(name, name)));
    update();
  }
  select.addEventListener("change", update);
  $("failure-filter").addEventListener("change", updateList);
  updateList();
}

function measurementTable(measurements) {
  if (!measurements) {
    $("measure-info").textContent = "Scale and caliper annotations are required to calculate dimensions.";
    $("show-dimensions").disabled = true;
    return;
  }
  const {dimensions, mean_absolute_error_mm: absolute, mean_relative_error_pct: relative} = measurements;
  $("measure-info").textContent = `Mean absolute error ${format(absolute, 2, " mm")} · Mean relative error ${format(relative, 2, "%")}`;
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const label of ["Dimension", "Estimate (mm)", "Ground truth (mm)", "Absolute error (mm)", "Relative error"]) {
    const th = document.createElement("th"); th.scope = "col"; th.textContent = label; head.append(th);
  }
  const body = table.createTBody();
  for (const [axis, result] of Object.entries(dimensions)) {
    const row = body.insertRow();
    for (const value of [axis[0].toUpperCase() + axis.slice(1), format(result.estimated_mm, 2),
      format(result.ground_truth_mm, 2), format(result.absolute_error_mm, 2), format(result.relative_error_pct, 2, "%")]) {
      row.insertCell().textContent = value;
    }
  }
  $("measurements").append(table);
}

function cameraFromFrame(frame) {
  const r = frame.view.map(row => row.slice(0, 3));
  const position = [0, 1, 2].map(j => -frame.view.reduce((sum, row) => sum + row[j] * row[3], 0));
  return {position, right: r[0], up: mul(r[1], -1), forward: r[2], test: frame.split === "test"};
}

function bounds(cloud, measures) {
  const positions = [[], [], []];
  // Sample a large cloud without spreading it into a function call or sorting every point.
  const step = Math.max(1, Math.floor(cloud.count / 5000));
  for (let i = 0; i < cloud.count; i += step) {
    for (let axis = 0; axis < 3; axis++) positions[axis].push(cloud.data[i * 14 + axis]);
  }
  for (const values of positions) values.sort((a, b) => a - b);
  const endpoints = measures && Object.values(measures.dimensions).flatMap(value => value.endpoints);
  const center = endpoints ? mul(endpoints.reduce(add), 1 / endpoints.length)
    : positions.map(values => values[Math.floor(values.length / 2)]);
  const radius = endpoints ? Math.max(...endpoints.map(point => length(sub(point, center)))) :
    Math.hypot(...positions.map(values => (values[Math.floor(.94 * values.length)] -
                   values[Math.floor(.06 * values.length)]) / 2));
  return {center, radius: Math.max(.001, radius)};
}

function drawOverlay(ctx, camera, poses, measurement, radius, showCameras, showDimensions, pixelRatio) {
  const {eye, forward, right, up, height, width, focal} = camera;
  ctx.clearRect(0, 0, width, height);
  ctx.lineWidth = pixelRatio * 1.15;
  function project(point) {
    const v = sub(point, eye);
    const depth = dot(v, forward);
    if (depth <= .001) return null;
    return [width/2 + focal * dot(v, right) / depth, height/2 - focal * dot(v, up) / depth];
  }
  function line(a, b) {
    if (!a || !b) return;
    ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
  }
  if (showCameras) {
    for (const pose of poses) {
      const depth = radius * .2;
      const base = add(pose.position, mul(pose.forward, depth));
      const corners = [[-1,-1], [1,-1], [1,1], [-1,1]].map(([x,y]) =>
        project(add(add(base, mul(pose.right, depth * x * .58)), mul(pose.up, depth * y * .42))));
      const p = project(pose.position);
      ctx.strokeStyle = pose.test ? "#f9c884c8" : "#b9dea0a8";
      for (let i = 0; i < 4; i++) {
        line(p, corners[i]);
        line(corners[i], corners[(i+1)%4]);
      }
    }
  }
  if (showDimensions && measurement) {
    ctx.font = `600 ${13 * pixelRatio}px Segoe UI, sans-serif`;
    ctx.strokeStyle = "#d8f0b1";
    for (const [axis, result] of Object.entries(measurement.dimensions)) {
      const [a,b] = result.endpoints.map(project);
      if (!a || !b) continue;
      line(a,b);
      const label = `${axis[0].toUpperCase()} ${result.estimated_mm.toFixed(1)} mm`;
      const x = (a[0]+b[0])/2, y = (a[1]+b[1])/2;
      const advance = ctx.measureText(label).width;
      ctx.fillStyle = "#101812";
      ctx.fillRect(x-advance/2-4*pixelRatio, y-9*pixelRatio, advance+8*pixelRatio, 18*pixelRatio);
      ctx.textBaseline = "middle";
      ctx.fillStyle = "#d8f0b1"; ctx.fillText(label, x-advance/2, y);
    }
  }
}

function orbit(scene, measurements, splats, cloud, object = null, surface = null) {
  const canvas = $("scan-canvas"), overlay = $("scan-overlay");
  const renderer = new Renderer(canvas), ctx = overlay.getContext("2d");
  const poses = scene.frames.filter(frame => frame.view).map(cameraFromFrame);
  const {center, radius} = scene.focus || bounds(object || cloud || splats, measurements);
  const video = scene.frames[0].source?.startsWith("frame_");
  const startPose = poses[video ? Math.floor(poses.length / 2) : 0];
  const averageUp = poses.map(pose => pose.up).reduce(add);
  const worldUp = video ? startPose.up : normalize(length(averageUp) > .001 ? averageUp : poses[0].up);
  const initial = sub(startPose.position, center);
  const horizontalInitial = sub(initial, mul(worldUp, dot(initial, worldUp)));
  const radial = normalize(length(horizontalInitial) > .001 ? horizontalInitial : poses[0].right);
  const tangent = normalize(cross(worldUp, radial));
  let yaw, pitch, distance, spin = false, mode = "splat", dirty = true, lastTime = 0;
  if (object) {
    mode = "object";
    $("object-mode").hidden = $("object-link").hidden = false;
    $("object-mode").setAttribute("aria-pressed", true);
    $("splat-mode").setAttribute("aria-pressed", false);
    $("splat-mode").textContent = "Full scene";
    $("point-mode").textContent = "Points";
  }
  if (surface) {
    renderer.setMesh(surface.buffer, surface.image);
    mode = "mesh";
    $("mesh-mode").hidden = false;
    $("mesh-mode").setAttribute("aria-pressed", true);
    $("object-mode").setAttribute("aria-pressed", false);
    $("splat-mode").setAttribute("aria-pressed", false);
    $("splat-mode").textContent = "Scene";
    $("point-mode").textContent = "Points";
  }
  let pixelRatio = 1;
  const cameras = $("show-cameras"), dimensions = $("show-dimensions");
  function reset() {
    yaw = .45; pitch = .35; distance = radius * 3.35;
    if (video) {
      yaw = 0;
      pitch = Math.asin(clamp(dot(normalize(initial), worldUp), -.99, .99));
      distance = mode === "object" || mode === "mesh" ? radius * 3.25 : length(initial);
    }
    if (cameras.checked) zoomForCameras();
    dirty = true;
  }
  function zoomForCameras() {
    distance = Math.max(distance, 2.25 * Math.max(...poses.map(p => length(sub(p.position, center)))));
    dirty = true;
  }
  function draw() {
    const h = canvas.clientHeight, w = canvas.clientWidth;
    if (!w || !h) return;
    pixelRatio = Math.min(window.devicePixelRatio || 1, 1.75);
    const width = Math.round(w * pixelRatio), height = Math.round(h * pixelRatio);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = overlay.width = width;
      canvas.height = overlay.height = height;
    }
    const horizontal = add(mul(radial, Math.cos(yaw)), mul(tangent, Math.sin(yaw)));
    const backward = add(mul(horizontal, Math.cos(pitch)), mul(worldUp, Math.sin(pitch)));
    const forward = mul(backward, -1);
    const right = normalize(cross(forward, worldUp)), up = cross(right, forward);
    const camera = {eye: add(center, mul(backward, distance)), forward, right, up, width, height,
      focal: Math.min(height, width) * 1.15};
    if (mode === "mesh") renderer.drawMesh(camera);
    else renderer.draw(mode === "object" ? object : mode === "splat" ? splats : cloud, camera, mode === "point");
    drawOverlay(ctx, camera, poses, measurements, radius, cameras.checked, dimensions.checked, pixelRatio);
    dirty = false;
  }
  function tick(time) {
    if (!$("viewer").hidden) {
      if (spin && lastTime) { yaw += .00035 * Math.min(time - lastTime, 40); dirty = true; }
      if (dirty) draw();
    }
    lastTime = time;
    requestAnimationFrame(tick);
  }
  function zoom(factor) {
    distance = clamp(distance * factor, radius * .5, radius * 65);
    dirty = true;
  }
  reset();
  requestAnimationFrame(tick);
  new ResizeObserver(() => { dirty = true; }).observe(canvas);
  const pointers = new Map();
  canvas.addEventListener("pointerdown", event => {
    if (event.button !== 0) return;
    canvas.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, [event.clientX, event.clientY]);
  });
  canvas.addEventListener("pointermove", event => {
    if (!pointers.has(event.pointerId)) return;
    const old = pointers.get(event.pointerId), next = [event.clientX, event.clientY];
    if (pointers.size === 1) {
      yaw -= (next[0] - old[0]) * .007;
      pitch = clamp(pitch + (next[1] - old[1]) * .007, -1.48, 1.48);
    } else if (pointers.size === 2) {
      const other = Array.from(pointers.entries()).find(([id]) => id !== event.pointerId)[1];
      zoom(length(sub(old, other)) / Math.max(1, length(sub(next, other))));
    }
    pointers.set(event.pointerId, next);
    dirty = true;
  });
  for (const event of ["pointerup", "pointercancel", "lostpointercapture"]) {
    canvas.addEventListener(event, e => pointers.delete(e.pointerId));
  }
  canvas.addEventListener("wheel", event => {
    event.preventDefault(); zoom(Math.exp(clamp(event.deltaY * .0016, -.4, .4)));
  }, {passive: false});
  canvas.addEventListener("keydown", event => {
    const movement = {ArrowLeft: [-.12,0], ArrowRight: [.12,0], ArrowUp: [0,.12], ArrowDown: [0,-.12]}[event.key];
    if (movement) {
      yaw += movement[0]; pitch = clamp(pitch + movement[1], -1.48, 1.48);
    } else if (event.key === "+" || event.key === "=") zoom(.85);
    else if (event.key === "-" || event.key === "_") zoom(1.18);
    else return;
    event.preventDefault(); dirty = true;
  });
  $("reset").addEventListener("click", reset);
  $("spin").addEventListener("click", () => {
    spin = !spin;
    $("spin").setAttribute("aria-pressed", spin);
  });
  cameras.addEventListener("change", () => { if (cameras.checked) zoomForCameras(); else reset(); });
  dimensions.addEventListener("change", () => { dirty = true; });
  const modes = object ? ["object", "splat", "point"] : cloud ? ["splat", "point"] : [];
  if (surface) modes.push("mesh");
  for (const name of modes) {
    $(name + "-mode").addEventListener("click", () => {
      mode = name; dirty = true;
      $("object-mode").setAttribute("aria-pressed", name === "object");
      $("mesh-mode").setAttribute("aria-pressed", name === "mesh");
      if (object || surface) reset();
      $("splat-mode").setAttribute("aria-pressed", name === "splat");
      $("point-mode").setAttribute("aria-pressed", name === "point");
    });
  }
}

async function showEvaluatedScan(scene) {
  const [report, splat, sparse] = await Promise.all([
    resource("report.json"), resource("model.ply", "arrayBuffer"), resource("sparse.ply", "arrayBuffer"),
  ]);
  $("capture-summary").textContent = `${scene.sfm.images} input views · ${report.training_images} used for training · ${report.test_images} evaluated`;
  const sfm = report.sfm, mean = report.means;
  stats("sfm-stats", [
    ["Registered views", `${sfm.registered} / ${sfm.images}`],
    ["Reprojection error", format(sfm.mean_reprojection_px, 2, " px")],
    ["Sparse points", integer(sfm.points)],
  ]);
  stats("synthesis-stats", [
    ["Gaussians", integer(report.splats)],
    ["Mean PSNR", format(mean.psnr, 2, " dB")],
    ["Mean SSIM", format(mean.ssim, 3)],
    ["Mean LPIPS", format(mean.lpips, 3)],
  ]);
  comparison(report);
  measurementTable(report.measurements);
  const object = report.object_splats ? readPly(await resource("object.ply", "arrayBuffer"), true) : null;
  if (object) $("views-info").textContent += " Scores use the full scene before cropping.";
  let surface = null;
  if (report.mesh) {
    const m = report.mesh;
    const image = new Image();
    image.src = "scan/texture.png";
    const buffer = await resource("surface.bin", "arrayBuffer");
    await image.decode();
    if (buffer.byteLength !== m.triangles * 96) throw new Error("Incomplete surface data.");
    surface = {image, buffer};
    $("surface-panel").hidden = false;
    stats("surface-stats", [
      ["Triangles", integer(m.triangles)],
      ["Texture coverage", format(m.texture_coverage_pct, 1, "%")],
      ["Silhouette IoU", format(m.silhouette_iou, 3)],
      ["Object PSNR · splats", format(m.splat_object_psnr, 2, " dB")],
      ["Object PSNR · mesh", format(m.mesh_psnr, 2, " dB")],
    ]);
    $("coverage-note").textContent = (m.shape === "box" ? "Fitted rectangular box. " : "") +
      (m.camera_span_deg < 65 ? "Limited camera motion. " : "") +
      "Hidden surfaces are estimated and use a flat fill.";
  }
  orbit(scene, report.measurements, readPly(splat, true), readPly(sparse, false), object, surface);
}

async function showFewViewScan(scene) {
  const trained = scene.mode === "few-view";
  const train = scene.training;
  $("capture-summary").textContent = `${scene.frames.length} input photos · ${trained ? "Trained from scratch" : "Imported reconstruction"}`;
  $("capture-section-title").textContent = "Capture";
  $("model-section-title").textContent = "Gaussian splatting";
  $("method-label").textContent = "Sparse-view 3D Gaussian splatting";
  $("report-link").textContent = "Scene data ↗";
  $("report-link").setAttribute("aria-label", "Download scene metadata");
  $("report-link").href = "scan/scene.json";
  for (const id of ["result-tabs", "dimension-overlay"]) $(id).hidden = true;
  $("viewer").removeAttribute("role");
  $("viewer").removeAttribute("aria-labelledby");
  stats("sfm-stats", [
    ["Input photos", integer(scene.frames.length)],
    ["Camera poses", integer(scene.frames.filter(frame => frame.view).length)],
    ["Object masks", scene.masked ? "Applied" : "None"],
  ]);
  if (trained) {
    $("point-mode").textContent = "Initial points";
    $("sparse-link").textContent = "Download initial points ↗";
    stats("synthesis-stats", [
      ["Pose estimation", scene.pose_method === "colmap" ? "COLMAP" : "ArUco board"],
      ["Initial points", integer(scene.initial_points)],
      ["Trained Gaussians", integer(train.splats)],
      ["Iterations", integer(train.iterations)],
    ]);
  } else {
    for (const id of ["point-mode", "sparse-link"]) $(id).hidden = true;
    stats("synthesis-stats", [
      ["Method", "AnySplat"],
      ["Exported Gaussians", integer(scene.splats)],
    ]);
  }
  const [model, points] = await Promise.all([
    resource("model.ply", "arrayBuffer"),
    trained ? resource("sparse.ply", "arrayBuffer") : null,
  ]);
  orbit(scene, null, readPly(model, true), points ? readPly(points, false) : null);
}

async function load() {
  const scene = await resource("scene.json");
  $("subject").textContent = scene.label;
  if (scene.mode === "few-view" || scene.method === "anysplat") await showFewViewScan(scene);
  else await showEvaluatedScan(scene);
  $("viewer-status").hidden = true;
}

load().catch(error => {
  $("viewer-status").textContent = error.message;
  if ($("subject").textContent === "Loading scan…") $("subject").textContent = "Scan unavailable";
  console.error(error);
});
