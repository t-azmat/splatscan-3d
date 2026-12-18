const STRIDE = 14;
const SH_DC = 0.28209479177387814;
const decoder = new TextDecoder();
const float = (view, offset) => view.getFloat32(offset, true);

export function readPly(buffer, gaussian) {
  const bytes = new Uint8Array(buffer);
  const headerWindow = decoder.decode(bytes.subarray(0, 8192));
  const headerEnd = /end_header\r?\n/.exec(headerWindow);
  if (!headerEnd) throw new Error("Invalid PLY header.");
  const header = headerWindow.slice(0, headerEnd.index);
  const start = new TextEncoder().encode(headerWindow.slice(0, headerEnd.index + headerEnd[0].length)).length;
  const count = Number(/^element vertex (\d+)$/m.exec(header.replaceAll("\r", ""))?.[1]);
  if (!header.includes("format binary_little_endian 1.0") || !Number.isFinite(count) || count < 1) {
    throw new Error("The viewer expects a binary PLY exported by SplatScan.");
  }
  const property = {};
  let rowSize = 0;
  const vertexSection = header.split(/element vertex \d+\r?\n/)[1].split(/\r?\nelement /)[0];
  for (const [, type, name] of vertexSection.matchAll(/^property (\w+) (\w+)\r?$/gm)) {
    if (!["float", "uchar"].includes(type)) throw new Error("Unsupported PLY vertex type.");
    property[name] = rowSize;
    rowSize += type === "float" ? 4 : 1;
  }
  const fields = gaussian
    ? ["x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
      "f_dc_0", "f_dc_1", "f_dc_2", "opacity"]
    : ["x", "y", "z", "red", "green", "blue"];
  if (fields.some(name => !(name in property)) || start + count * rowSize > buffer.byteLength) {
    throw new Error("PLY vertex data is incomplete.");
  }
  const view = new DataView(buffer);
  const data = new Float32Array(count * STRIDE);
  for (let index = 0; index < count; index++) {
    const source = start + index * rowSize;
    const target = index * STRIDE;
    fields.forEach((name, j) => {
      const offset = source + property[name];
      if (!gaussian && j >= 3) {
        data[target + j + 7] = view.getUint8(offset) / 255;
        return;
      }
      const value = float(view, offset);
      if (j >= 3 && j <= 5) data[target + j] = Math.exp(value);
      else if (j >= 10 && j <= 12) data[target + j] = Math.max(0, Math.min(1, .5 + SH_DC * value));
      else if (j === 13) data[target + j] = 1 / (1 + Math.exp(-value));
      else data[target + j] = value;
    });
    if (!gaussian) { data[target + 6] = 1; data[target + 13] = .87; }
  }
  return {data, count};
}

const VERTEX = `#version 300 es
precision highp float;
layout(location=0) in vec3 position;
layout(location=1) in vec3 scales;
layout(location=2) in vec4 quaternion;
layout(location=3) in vec4 rgba;
uniform vec3 eye;
uniform vec3 right;
uniform vec3 up;
uniform vec3 forward;
uniform vec2 resolution;
uniform float focal;
uniform bool cloud;
out vec2 ellipse;
out vec4 color;
void main() {
  vec3 relative = position - eye;
  vec3 p = vec3(dot(relative, right), dot(relative, up), dot(relative, forward));
  ellipse = 2.0 * vec2(float(gl_VertexID % 2), float(gl_VertexID / 2)) - 1.0;
  color = rgba;
  if (p.z < 0.001) { gl_Position = vec4(2., 2., 0., 1.); return; }
  vec2 offset;
  if (cloud) {
    offset = ellipse * 2.5 * resolution.y / 600.;
  } else {
    vec4 q = normalize(quaternion);
    float w = q.x, x = q.y, y = q.z, z = q.w;
    mat3 basis = mat3(
      vec3(1.-2.*(y*y+z*z), 2.*(x*y+z*w), 2.*(x*z-y*w)) * scales.x,
      vec3(2.*(x*y-z*w), 1.-2.*(x*x+z*z), 2.*(y*z+x*w)) * scales.y,
      vec3(2.*(x*z+y*w), 2.*(y*z-x*w), 1.-2.*(x*x+y*y)) * scales.z);
    float inverseDepth = 1. / p.z;
    vec3 gx = focal * inverseDepth * (right - p.x * inverseDepth * forward);
    vec3 gy = focal * inverseDepth * (up - p.y * inverseDepth * forward);
    vec3 dx = gx * basis, dy = gy * basis;
    float a = dot(dx,dx) + .3, b = dot(dx,dy), c = dot(dy,dy) + .3;
    float xx = sqrt(a), xy = b / xx, yy = sqrt(max(.01, c - xy*xy));
    offset = 3. * vec2(xx * ellipse.x, xy * ellipse.x + yy * ellipse.y);
  }
  gl_Position = vec4(2. * (focal * p.xy / p.z + offset) / resolution, 0., 1.);
}`;

const FRAGMENT = `#version 300 es
precision highp float;
in vec2 ellipse;
in vec4 color;
uniform bool cloud;
out vec4 pixel;
void main() {
  float d2 = dot(ellipse, ellipse);
  if (d2 > 1.) discard;
  float alpha = cloud ? color.a * (1. - smoothstep(.55, 1., d2)) :
                        min(.99, color.a * exp(-4.5 * d2));
  pixel = vec4(color.rgb * alpha, alpha);
}`;

function createProgram(gl, vertex = VERTEX, fragment = FRAGMENT) {
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  return program;
}

export class Renderer {
  constructor(canvas) {
    const gl = canvas.getContext("webgl2", {alpha: false, antialias: false});
    if (!gl) throw new Error("WebGL 2 is unavailable. Enable browser graphics acceleration to view this model.");
    this.gl = gl;
    this.program = createProgram(gl);
    this.uniform = Object.fromEntries(
      ["eye", "right", "up", "forward", "resolution", "focal", "cloud"]
        .map(name => [name, gl.getUniformLocation(this.program, name)])
    );
    this.splatVAO = gl.createVertexArray();
    this.splatBuffer = gl.createBuffer();
    gl.bindVertexArray(this.splatVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.splatBuffer);
    let offset = 0;
    [3, 3, 4, 4].forEach((size, i) => {
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, size, gl.FLOAT, false, STRIDE * 4, offset * 4);
      gl.vertexAttribDivisor(i, 1);
      offset += size;
    });
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.program);
    this.bins = new Uint32Array(2048);
  }

  setMesh(buffer, image) {
    const gl = this.gl;
    this.meshProgram = createProgram(gl, `#version 300 es
      precision highp float;
      layout(location=0) in vec3 position;
      layout(location=1) in vec3 normal;
      layout(location=2) in vec2 texCoord;
      uniform vec3 eye, right, up, forward;
      uniform vec2 resolution;
      uniform float focal;
      out vec2 uv;
      out vec3 worldNormal;
      void main() {
        vec3 d = position - eye;
        float z = dot(d, forward);
        vec2 xy = vec2(dot(d,right), dot(d,up));
        gl_Position = vec4(2. * focal * xy / resolution, z - .002, z);
        uv = texCoord;
        worldNormal = normal;
      }`, `#version 300 es
      precision highp float;
      uniform sampler2D surface;
      uniform vec3 right, up, forward;
      in vec2 uv;
      in vec3 worldNormal;
      out vec4 pixel;
      void main() {
        vec3 light = normalize(up * .75 - right * .45 - forward);
        float lambert = max(dot(normalize(worldNormal), light), 0.);
        pixel = vec4(texture(surface, uv).rgb * (.74 + .33 * lambert), 1.);
      }`);
    this.meshVAO = gl.createVertexArray();
    gl.bindVertexArray(this.meshVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, buffer, gl.STATIC_DRAW);
    this.meshCount = buffer.byteLength / 32;
    for (const [i, size, offset] of [[0,3,0],[1,3,12],[2,2,24]]) {
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, size, gl.FLOAT, false, 32, offset);
    }
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.generateMipmap(gl.TEXTURE_2D);
  }

  drawMesh(camera) {
    const gl = this.gl, program = this.meshProgram;
    gl.useProgram(program);
    gl.bindVertexArray(this.meshVAO);
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.viewport(0, 0, camera.width, camera.height);
    gl.clearColor(9/255, 13/255, 19/255, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    for (const key of ["eye","right","up","forward"]) {
      gl.uniform3fv(gl.getUniformLocation(program,key),camera[key]);
    }
    gl.uniform2f(gl.getUniformLocation(program,"resolution"),camera.width,camera.height);
    gl.uniform1f(gl.getUniformLocation(program,"focal"),camera.focal);
    gl.drawArrays(gl.TRIANGLES, 0, this.meshCount);
  }

  sort({data, count}, forward) {
    if (this.sorted?.length !== data.length) {
      this.sorted = new Float32Array(data.length);
      this.depths = new Float32Array(count);
    }
    const depths = this.depths;
    const [dx, dy, dz] = forward;
    let minimum = Infinity, maximum = -Infinity;
    for (let i = 0, p = 0; i < count; i++, p += STRIDE) {
      const depth = data[p] * dx + data[p + 1] * dy + data[p + 2] * dz;
      depths[i] = depth;
      minimum = Math.min(minimum, depths[i]);
      maximum = Math.max(maximum, depths[i]);
    }
    const bins = this.bins;
    bins.fill(0);
    const factor = (bins.length - 1) / Math.max(1e-8, maximum - minimum);
    const bucket = depth => Math.min(bins.length - 1, Math.max(0, Math.floor((maximum - depth) * factor)));
    for (const depth of depths) bins[bucket(depth)]++;
    let sum = 0;
    for (let i = 0; i < bins.length; i++) {
      const length = bins[i];
      bins[i] = sum;
      sum += length;
    }
    for (let i = 0; i < count; i++) {
      const p = i * STRIDE, destination = bins[bucket(depths[i])]++ * STRIDE;
      for (let j = 0; j < STRIDE; j++) this.sorted[destination + j] = data[p + j];
    }
    return this.sorted;
  }

  draw(model, camera, cloud) {
    const {gl, uniform} = this;
    gl.useProgram(this.program);
    gl.bindVertexArray(this.splatVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.splatBuffer);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    const {eye, right, up, forward, focal, width, height} = camera;
    gl.viewport(0, 0, width, height);
    gl.clearColor(9/255, 13/255, 19/255, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform3fv(uniform.eye, eye);
    gl.uniform3fv(uniform.right, right);
    gl.uniform3fv(uniform.up, up);
    gl.uniform3fv(uniform.forward, forward);
    gl.uniform2f(uniform.resolution, width, height);
    gl.uniform1f(uniform.focal, focal);
    gl.uniform1i(uniform.cloud, cloud);
    gl.bufferData(gl.ARRAY_BUFFER, this.sort(model, forward), gl.DYNAMIC_DRAW);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, model.count);
  }
}
