#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "outputs/phase3_camera_pixel_ray_story/frame_1688626046_047552884/scene_data.json"
DEFAULT_OUT_ROOT = PROJECT_ROOT / "outputs/phase4_image_box_to_3d_selector"


def is_infra_camera(cam: dict) -> bool:
    name = cam.get("name", "").lower()
    group = cam.get("group", "").lower()
    return "vehicle" not in name and "vehicle" not in group


def prepare_scene(scene: dict, input_scene_path: Path, out_dir: Path) -> dict:
    input_dir = input_scene_path.parent
    image_dir = out_dir / "camera_images"
    image_dir.mkdir(parents=True, exist_ok=True)

    infra_cameras = []
    infra_names = set()

    for cam in scene["cameras"]:
        if not is_infra_camera(cam):
            continue

        src_candidates = []

        if cam.get("local_image_src"):
            src_candidates.append(input_dir / cam["local_image_src"])

        if cam.get("image_path"):
            src_candidates.append(Path(cam["image_path"]))

        src = None
        for c in src_candidates:
            if c.exists():
                src = c
                break

        if src is None:
            raise FileNotFoundError(f"Could not find image for camera {cam.get('name')}: {src_candidates}")

        dst = image_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)

        cam = dict(cam)
        cam["local_image_src"] = f"camera_images/{dst.name}"
        infra_cameras.append(cam)
        infra_names.add(cam["name"])

    scene["cameras"] = infra_cameras

    # Keep only infra-camera projection entries for UI use.
    for obj in scene["objects"]:
        obj["projections"] = [
            p for p in obj.get("projections", [])
            if p.get("camera") in infra_names
        ]

    return scene


def html_template(scene: dict) -> str:
    scene_json = json.dumps(scene)

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>TUMTraf-V2X Calibration Lab - Image Box to 3D Selector</title>
  <style>
    html, body {{
      margin: 0;
      padding: 0;
      overflow: hidden;
      background: #000;
      color: #e8e8e8;
      font-family: Arial, sans-serif;
    }}
    #viewer {{
      position: absolute;
      left: 0;
      top: 0;
      width: 58vw;
      height: 100vh;
      background: #000;
    }}
    #panel {{
      position: absolute;
      right: 0;
      top: 0;
      width: 42vw;
      height: 100vh;
      overflow: auto;
      box-sizing: border-box;
      padding: 14px;
      background: #101216;
      border-left: 1px solid #2c2f36;
      color: #e8e8e8;
    }}
    h1 {{ font-size: 18px; margin: 0 0 8px 0; }}
    h2 {{ font-size: 15px; margin: 18px 0 8px 0; }}
    button {{
      background: #1d2633;
      border: 1px solid #3a4758;
      color: #e8e8e8;
      border-radius: 6px;
      padding: 6px 8px;
      margin: 4px 4px 4px 0;
      cursor: pointer;
    }}
    button:hover {{ background: #2b384a; }}
    select {{
      width: 100%;
      padding: 7px;
      background: #1d2633;
      color: #e8e8e8;
      border: 1px solid #3a4758;
      border-radius: 6px;
      margin: 5px 0 8px 0;
    }}
    .small {{
      font-size: 12px;
      color: #b9bec8;
      line-height: 1.35;
      word-break: break-word;
    }}
    .object-card {{
      border: 1px solid #30343c;
      border-radius: 8px;
      padding: 9px;
      margin: 8px 0;
      background: #171a20;
      cursor: pointer;
    }}
    .object-card:hover {{ border-color: #7aa2ff; }}
    .badge {{
      display: inline-block;
      padding: 2px 6px;
      border-radius: 4px;
      font-size: 11px;
      margin-bottom: 5px;
      color: #000;
      font-weight: bold;
    }}
    code {{
      color: #cfe6ff;
      white-space: pre-wrap;
    }}
    pre {{
      background: #0b0d10;
      border: 1px solid #2d333d;
      padding: 8px;
      border-radius: 6px;
      overflow-x: auto;
      color: #cfe6ff;
      font-size: 11px;
      line-height: 1.25;
    }}
    #hint {{
      position: absolute;
      left: 14px;
      top: 12px;
      z-index: 10;
      background: rgba(0,0,0,0.58);
      border: 1px solid rgba(255,255,255,0.16);
      padding: 10px 12px;
      border-radius: 8px;
      font-size: 13px;
      color: #e8e8e8;
    }}
    #image-wrap {{
      position: relative;
      width: 100%;
      background: #000;
      border: 1px solid #30343c;
      border-radius: 8px;
      overflow: hidden;
      cursor: crosshair;
    }}
    #camera-img {{
      width: 100%;
      display: block;
    }}
    #overlay {{
      position: absolute;
      left: 0;
      top: 0;
      pointer-events: none;
    }}
    .status-good {{ color: #80ff9f; font-weight: bold; }}
    .status-warn {{ color: #ffd166; font-weight: bold; }}
  </style>
</head>
<body>
  <div id="viewer"></div>
  <div id="hint">
    Phase 4: click projected object box in image<br/>
    → highlights object in 3D and draws rays.
  </div>

  <div id="panel">
    <h1>TUMTraf-V2X Calibration Lab</h1>
    <div class="small">
      <b>Phase 4:</b> image box → 3D object/rays<br/>
      <b>Frame:</b><br/><code id="frame-id"></code>
    </div>

    <h2>Toggles</h2>
    <button id="toggle-image-boxes">Toggle image boxes</button>
    <button id="toggle-3d-boxes">Toggle 3D boxes</button>
    <button id="toggle-bg">Toggle background</button>
    <button id="toggle-frustums">Toggle frustums</button>

    <h2>Camera Image</h2>
    <div class="small">
      Select an infrastructure camera, then click a projected object box in the image.
      Vehicle camera is intentionally hidden in this variant.
    </div>
    <select id="camera-select"></select>

    <div id="image-wrap">
      <img id="camera-img" alt="camera view" />
      <canvas id="overlay"></canvas>
    </div>

    <div class="small" id="click-summary" style="margin-top:8px;">
      Click inside a projected image box.
    </div>

    <h2>Selected Object</h2>
    <div class="small" id="selected-info">No object selected yet.</div>

    <h2>Ray / Projection Story</h2>
    <div class="small" id="projection-summary"></div>

    <h2>Objects</h2>
    <div id="object-list"></div>
  </div>

  <script type="importmap">
    {{
      "imports": {{
        "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
        "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"
      }}
    }}
  </script>

  <script type="module">
    import * as THREE from 'three';
    import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';

    const SCENE_DATA = {scene_json};

    let selectedObjectId = null;
    let selectedCameraName = null;
    let showImageBoxes = true;
    let show3DBoxes = false;
    let lastImageClick = null;

    document.getElementById("frame-id").textContent = SCENE_DATA.target_frame;

    const camerasByName = new Map();
    SCENE_DATA.cameras.forEach(cam => camerasByName.set(cam.name, cam));

    const container = document.getElementById('viewer');
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x000000);

    const width = container.clientWidth;
    const height = container.clientHeight;

    const viewCamera = new THREE.PerspectiveCamera(60, width / height, 0.05, 2000);
    const center = new THREE.Vector3(...SCENE_DATA.bounds.center);
    const extent = SCENE_DATA.bounds.extent || 100;

    viewCamera.position.set(center.x + extent * 0.45, center.y + extent * 0.28, center.z + extent * 0.45);
    viewCamera.lookAt(center);

    const renderer = new THREE.WebGLRenderer({{ antialias: true }});
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(viewCamera, renderer.domElement);
    controls.target.copy(center);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;

    const raycaster = new THREE.Raycaster();
    const mouse = new THREE.Vector2();

    const clickable3D = [];
    const objectGroups = new Map();
    const activeRayGroup = new THREE.Group();
    scene.add(activeRayGroup);

    const grid = new THREE.GridHelper(180, 36, 0x333333, 0x181818);
    scene.add(grid);

    const origin = new THREE.Vector3(0, 0, 0);
    scene.add(new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), origin, 8, 0xff4444, 1.0, 0.5));
    scene.add(new THREE.ArrowHelper(new THREE.Vector3(0, 0, -1), origin, 8, 0x44ff44, 1.0, 0.5));
    scene.add(new THREE.ArrowHelper(new THREE.Vector3(0, 1, 0), origin, 8, 0x4488ff, 1.0, 0.5));

    function hexToThreeColor(hex) {{ return new THREE.Color(hex); }}

    function hexToRgba(hex, alpha) {{
      let h = hex.replace("#", "");
      if (h.length === 3) h = h.split("").map(x => x + x).join("");
      const r = parseInt(h.slice(0, 2), 16);
      const g = parseInt(h.slice(2, 4), 16);
      const b = parseInt(h.slice(4, 6), 16);
      return `rgba(${{r}},${{g}},${{b}},${{alpha}})`;
    }}

    function makePoints(points, colorHex, size, opacity) {{
      const positions = new Float32Array(points.length * 3);
      for (let i = 0; i < points.length; i++) {{
        positions[3 * i + 0] = points[i][0];
        positions[3 * i + 1] = points[i][1];
        positions[3 * i + 2] = points[i][2];
      }}
      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      const mat = new THREE.PointsMaterial({{
        size,
        color: hexToThreeColor(colorHex),
        transparent: true,
        opacity,
        sizeAttenuation: true,
        depthWrite: false
      }});
      return new THREE.Points(geom, mat);
    }}

    const backgroundPoints = makePoints(
      SCENE_DATA.point_cloud.background_points_web,
      "#7aa2c2",
      0.08,
      0.20
    );
    scene.add(backgroundPoints);

    function addLineToGroup(group, a, b, colorHex, opacity = 1.0) {{
      const geom = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(a[0], a[1], a[2]),
        new THREE.Vector3(b[0], b[1], b[2])
      ]);
      const mat = new THREE.LineBasicMaterial({{
        color: hexToThreeColor(colorHex),
        transparent: true,
        opacity
      }});
      const line = new THREE.Line(geom, mat);
      group.add(line);
      return line;
    }}

    const frustumGroup = new THREE.Group();
    scene.add(frustumGroup);

    const cameraColors = ["#ffcc00", "#00e5ff", "#ff66cc", "#66ff66"];

    SCENE_DATA.cameras.forEach((cam, idx) => {{
      const color = cameraColors[idx % cameraColors.length];

      const sphereGeom = new THREE.SphereGeometry(0.35, 16, 16);
      const sphereMat = new THREE.MeshBasicMaterial({{ color: hexToThreeColor(color) }});
      const sphere = new THREE.Mesh(sphereGeom, sphereMat);
      sphere.position.set(cam.center_web[0], cam.center_web[1], cam.center_web[2]);
      frustumGroup.add(sphere);

      cam.lines_web.forEach(seg => {{
        addLineToGroup(frustumGroup, seg[0], seg[1], color, 0.9);
      }});
    }});

    function makeBoxMesh(obj) {{
      const vertices = [];
      obj.box_corners_web.forEach(p => vertices.push(p[0], p[1], p[2]));

      const indices = [
        0,1,3, 0,3,2,
        4,6,7, 4,7,5,
        0,4,5, 0,5,1,
        2,3,7, 2,7,6,
        0,2,6, 0,6,4,
        1,5,7, 1,7,3
      ];

      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3));
      geom.setIndex(indices);
      geom.computeVertexNormals();

      const mat = new THREE.MeshBasicMaterial({{
        color: hexToThreeColor(obj.color),
        transparent: true,
        opacity: 0.07,
        side: THREE.DoubleSide,
        depthWrite: false
      }});

      const mesh = new THREE.Mesh(geom, mat);
      mesh.userData.objectId = obj.object_id;
      clickable3D.push(mesh);
      scene.add(mesh);
      mesh.visible = show3DBoxes;
      return mesh;
    }}

    SCENE_DATA.objects.forEach(obj => {{
      const group = {{
        object: obj,
        pointCloud: null,
        lines: [],
        centerSphere: null,
        mesh: null
      }};

      const pts = makePoints(obj.points_web, obj.color, 0.16, 0.72);
      scene.add(pts);
      group.pointCloud = pts;

      obj.box_edges_web.forEach(edge => {{
        const lineGroup = new THREE.Group();
        scene.add(lineGroup);
        const line = addLineToGroup(lineGroup, edge[0], edge[1], obj.color, 0.75);
        line.visible = show3DBoxes;
        group.lines.push(line);
      }});

      const sphereGeom = new THREE.SphereGeometry(0.42, 16, 16);
      const sphereMat = new THREE.MeshBasicMaterial({{ color: hexToThreeColor(obj.color) }});
      const sphere = new THREE.Mesh(sphereGeom, sphereMat);
      sphere.position.set(obj.center_web[0], obj.center_web[1], obj.center_web[2]);
      sphere.userData.objectId = obj.object_id;
      clickable3D.push(sphere);
      scene.add(sphere);
      group.centerSphere = sphere;

      group.mesh = makeBoxMesh(obj);

      objectGroups.set(obj.object_id, group);
    }});

    const camSelect = document.getElementById("camera-select");
    SCENE_DATA.cameras.forEach(cam => {{
      const opt = document.createElement("option");
      opt.value = cam.name;
      opt.textContent = cam.name;
      camSelect.appendChild(opt);
    }});
    selectedCameraName = SCENE_DATA.cameras[0]?.name || null;
    camSelect.value = selectedCameraName;

    const objectList = document.getElementById("object-list");
    SCENE_DATA.objects.forEach((obj, idx) => {{
      const div = document.createElement("div");
      div.className = "object-card";
      div.dataset.objectId = obj.object_id;
      div.innerHTML = `
        <span class="badge" style="background:${{obj.color}}">${{obj.class_name}}</span><br/>
        <b>${{idx + 1}}. ${{obj.object_id}}</b><br/>
        <div class="small">
          Center: <code>[${{obj.center_lidar.map(v => v.toFixed(2)).join(", ")}}]</code><br/>
          Points: ${{obj.raw_points_inside}} raw / ${{obj.shown_points}} shown
        </div>
      `;
      div.addEventListener("click", () => selectObject(obj.object_id, selectedCameraName, "object list"));
      objectList.appendChild(div);
    }});

    function getProjection(obj, cameraName) {{
      return obj.projections.find(p => p.camera === cameraName);
    }}

    function vectorHtml(v) {{
      if (!v) return "n/a";
      return "[" + v.map(x => x === null ? "null" : Number(x).toFixed(4)).join(", ") + "]";
    }}

    function pointInBbox(u, v, bbox) {{
      if (!bbox) return false;
      return u >= bbox[0] && u <= bbox[2] && v >= bbox[1] && v <= bbox[3];
    }}

    function bboxArea(bbox) {{
      if (!bbox) return Number.POSITIVE_INFINITY;
      return Math.max(1, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]));
    }}

    function dist2(a, b, c, d) {{
      const dx = a - c;
      const dy = b - d;
      return dx * dx + dy * dy;
    }}

    function findObjectFromImageClick(cameraName, u, v) {{
      let best = null;

      SCENE_DATA.objects.forEach(obj => {{
        const proj = getProjection(obj, cameraName);
        if (!proj) return;

        const story = proj.center_story || {{}};
        const centerPx = story.pixel_from_lidar2image || {{}};

        let score = Number.POSITIVE_INFINITY;
        let reason = "";

        if (pointInBbox(u, v, proj.box_bbox_2d)) {{
          score = bboxArea(proj.box_bbox_2d) * 1e-6;
          reason = "inside projected 3D box";
        }}

        if (pointInBbox(u, v, proj.cluster_bbox_2d)) {{
          const s = 1.0 + bboxArea(proj.cluster_bbox_2d) * 1e-6;
          if (s < score) {{
            score = s;
            reason = "inside projected LiDAR cluster";
          }}
        }}

        if (centerPx.u !== null && centerPx.u !== undefined && centerPx.v !== null && centerPx.v !== undefined) {{
          const d = Math.sqrt(dist2(u, v, centerPx.u, centerPx.v));
          if (d < 80) {{
            const s = 2.0 + d / 80.0;
            if (s < score) {{
              score = s;
              reason = `near object center (${{d.toFixed(1)}} px)`;
            }}
          }}
        }}

        if (Number.isFinite(score)) {{
          if (!best || score < best.score) {{
            best = {{ object: obj, projection: proj, score, reason }};
          }}
        }}
      }});

      return best;
    }}

    function drawActiveRaysForObject(obj, selectedProjection) {{
      activeRayGroup.clear();

      function addRay(seg, colorHex, opacity) {{
        addLineToGroup(activeRayGroup, seg[0], seg[1], colorHex, opacity);
      }}

      let count = 0;

      obj.projections.forEach(projection => {{
        const rayStory = projection.reverse_ray_story;
        if (!rayStory || !rayStory.valid) return;

        const isSelected = projection.camera === selectedProjection.camera;
        const isVisible =
          projection.center_story?.in_image ||
          projection.center_in_image ||
          (projection.sample_pixels_count || 0) > 0 ||
          (projection.object_points_in_image || 0) > 0;

        if (!isSelected && !isVisible) return;

        count += 1;

        if (isSelected) {{
          addRay(rayStory.ray_line_web, "#ffffff", 0.28);
          addRay(rayStory.depth_segment_web, "#ff0000", 1.0);
        }} else {{
          addRay(rayStory.ray_line_web, "#8ecaff", 0.16);
          addRay(rayStory.depth_segment_web, "#00d4ff", 0.55);
        }}

        const p = rayStory.depth_segment_web[1];
        const sphereGeom = new THREE.SphereGeometry(isSelected ? 0.55 : 0.35, 16, 16);
        const sphereMat = new THREE.MeshBasicMaterial({{
          color: hexToThreeColor(isSelected ? "#ff0000" : "#00d4ff")
        }});
        const sphere = new THREE.Mesh(sphereGeom, sphereMat);
        sphere.position.set(p[0], p[1], p[2]);
        activeRayGroup.add(sphere);
      }});

      return count;
    }}


    function update3DBoxVisibility() {{
      objectGroups.forEach((group, id) => {{
        const selected = id === selectedObjectId;

        // Keep global 3D boxes hidden if toggle is off,
        // but always show the selected object's 3D box as the BEV/3D highlight.
        const shouldShowBox = show3DBoxes || selected;

        group.lines.forEach(line => {{
          line.visible = shouldShowBox;
          line.material.opacity = selected ? 1.0 : 0.22;
        }});

        group.mesh.visible = shouldShowBox;
        group.mesh.material.opacity = selected ? 0.18 : 0.03;
      }});
    }}

    function drawImageOverlay() {{
      const cam = camerasByName.get(selectedCameraName);
      if (!cam) return;

      const img = document.getElementById("camera-img");
      const canvas = document.getElementById("overlay");
      const ctx = canvas.getContext("2d");

      const rect = img.getBoundingClientRect();
      canvas.width = Math.max(1, Math.round(rect.width));
      canvas.height = Math.max(1, Math.round(rect.height));
      canvas.style.width = rect.width + "px";
      canvas.style.height = rect.height + "px";

      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const sx = canvas.width / cam.image_width;
      const sy = canvas.height / cam.image_height;

      if (showImageBoxes) {{
        SCENE_DATA.objects.forEach(obj => {{
          const proj = getProjection(obj, selectedCameraName);
          if (!proj || !proj.box_bbox_2d) return;

          const [x1, y1, x2, y2] = proj.box_bbox_2d;
          const isSelected = obj.object_id === selectedObjectId;

          ctx.strokeStyle = isSelected ? "rgba(255,0,0,1.0)" : hexToRgba(obj.color, 0.95);
          ctx.fillStyle = isSelected ? "rgba(255,0,0,0.10)" : hexToRgba(obj.color, 0.08);
          ctx.lineWidth = isSelected ? 3.0 : 1.5;

          ctx.fillRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
          ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);

          ctx.fillStyle = isSelected ? "rgba(255,255,255,1.0)" : hexToRgba(obj.color, 1.0);
          ctx.font = isSelected ? "bold 13px Arial" : "11px Arial";
          ctx.fillText(`${{obj.object_id}} ${{obj.class_name}}`, x1 * sx + 4, y1 * sy - 4);
        }});
      }}

      if (lastImageClick && lastImageClick.camera === selectedCameraName) {{
        const cx = lastImageClick.u * sx;
        const cy = lastImageClick.v * sy;
        ctx.strokeStyle = "rgba(255,255,0,1.0)";
        ctx.lineWidth = 2.0;
        ctx.beginPath();
        ctx.arc(cx, cy, 9, 0, Math.PI * 2);
        ctx.stroke();
        ctx.fillStyle = "rgba(255,255,0,0.95)";
        ctx.font = "13px Arial";
        ctx.fillText("clicked pixel", cx + 11, cy + 4);
      }}
    }}

    function refreshCameraImage() {{
      const cam = camerasByName.get(selectedCameraName);
      if (!cam) return;

      const img = document.getElementById("camera-img");
      img.onload = drawImageOverlay;
      img.src = cam.local_image_src;

      if (img.complete) {{
        requestAnimationFrame(drawImageOverlay);
      }}
    }}

    function updateSelectedPanel(obj, proj, reason) {{
      if (!obj || !proj) return;

      const validRayCount = drawActiveRaysForObject(obj, proj);
      const story = proj.center_story || {{}};
      const px = story.pixel_from_lidar2image || {{}};

      document.getElementById("selected-info").innerHTML = `
        <span class="badge" style="background:${{obj.color}}">${{obj.class_name}}</span><br/>
        <b>${{obj.object_id}}</b><br/><br/>
        selected by: <code>${{reason}}</code><br/><br/>
        center LiDAR: <code>${{vectorHtml(obj.center_lidar)}}</code><br/>
        size L/W/H: <code>${{vectorHtml(obj.size_lwh)}}</code><br/>
        points inside: <b>${{obj.raw_points_inside}}</b>
      `;

      document.getElementById("projection-summary").innerHTML = `
        camera: <b>${{selectedCameraName}}</b><br/>
        selected camera ray: <span style="color:#ff5555;font-weight:bold;">red</span><br/>
        other visible camera rays: <span style="color:#55d6ff;font-weight:bold;">cyan</span><br/>
        visible camera rays drawn: <b>${{validRayCount}}</b><br/>
        projected 3D box bbox: <code>${{proj.box_bbox_2d ? proj.box_bbox_2d.join(", ") : "n/a"}}</code><br/>
        projected cluster bbox: <code>${{proj.cluster_bbox_2d ? proj.cluster_bbox_2d.join(", ") : "n/a"}}</code><br/>
        center pixel: <code>u=${{px.u}}, v=${{px.v}}</code><br/>
      `;

      drawImageOverlay();
    }}

    function selectObject(objectId, cameraName = selectedCameraName, reason = "3D click") {{
      selectedObjectId = objectId;
      selectedCameraName = cameraName || selectedCameraName;
      camSelect.value = selectedCameraName;

      objectGroups.forEach((group, id) => {{
        const selected = id === objectId;
        group.pointCloud.material.opacity = selected ? 1.0 : 0.16;
        group.pointCloud.material.size = selected ? 0.30 : 0.11;
        group.centerSphere.scale.setScalar(selected ? 1.9 : 1.0);
        group.lines.forEach(line => {{
          line.material.opacity = selected ? 1.0 : 0.22;
        }});
        group.mesh.material.opacity = selected ? 0.18 : 0.03;
      }});

      update3DBoxVisibility();

      const group = objectGroups.get(objectId);
      if (!group) return;

      const obj = group.object;
      let proj = getProjection(obj, selectedCameraName);

      if (!proj) {{
        proj = obj.projections[0];
        selectedCameraName = proj.camera;
        camSelect.value = selectedCameraName;
      }}

      controls.target.set(obj.center_web[0], obj.center_web[1], obj.center_web[2]);
      refreshCameraImage();
      updateSelectedPanel(obj, proj, reason);
    }}

    function handleImageClick(event) {{
      const cam = camerasByName.get(selectedCameraName);
      if (!cam) return;

      const img = document.getElementById("camera-img");
      const rect = img.getBoundingClientRect();

      if (
        event.clientX < rect.left || event.clientX > rect.right ||
        event.clientY < rect.top || event.clientY > rect.bottom
      ) return;

      const u = ((event.clientX - rect.left) / rect.width) * cam.image_width;
      const v = ((event.clientY - rect.top) / rect.height) * cam.image_height;

      lastImageClick = {{ camera: selectedCameraName, u, v }};

      const hit = findObjectFromImageClick(selectedCameraName, u, v);

      if (hit) {{
        selectObject(hit.object.object_id, selectedCameraName, `image click: ${{hit.reason}}`);
        document.getElementById("click-summary").innerHTML = `
          clicked pixel: <code>u=${{u.toFixed(1)}}, v=${{v.toFixed(1)}}</code><br/>
          matched: <b>${{hit.object.object_id}}</b> / <b>${{hit.object.class_name}}</b><br/>
          reason: <code>${{hit.reason}}</code>
        `;
      }} else {{
        drawImageOverlay();
        document.getElementById("click-summary").innerHTML = `
          clicked pixel: <code>u=${{u.toFixed(1)}}, v=${{v.toFixed(1)}}</code><br/>
          no projected box/object matched.
        `;
      }}
    }}

    renderer.domElement.addEventListener('click', (event) => {{
      const rect = renderer.domElement.getBoundingClientRect();
      mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

      raycaster.setFromCamera(mouse, viewCamera);
      const hits = raycaster.intersectObjects(clickable3D, false);
      if (hits.length > 0) {{
        const objectId = hits[0].object.userData.objectId;
        if (objectId) selectObject(objectId, selectedCameraName, "3D scene click");
      }}
    }});

    document.getElementById("image-wrap").addEventListener("click", handleImageClick);

    camSelect.addEventListener("change", () => {{
      selectedCameraName = camSelect.value;
      refreshCameraImage();
      if (selectedObjectId) {{
        selectObject(selectedObjectId, selectedCameraName, "camera dropdown change");
      }} else {{
        drawImageOverlay();
      }}
    }});

    document.getElementById("toggle-image-boxes").addEventListener("click", () => {{
      showImageBoxes = !showImageBoxes;
      drawImageOverlay();
    }});

    document.getElementById("toggle-3d-boxes").addEventListener("click", () => {{
      show3DBoxes = !show3DBoxes;
      update3DBoxVisibility();
    }});

    document.getElementById("toggle-bg").addEventListener("click", () => {{
      backgroundPoints.visible = !backgroundPoints.visible;
    }});

    document.getElementById("toggle-frustums").addEventListener("click", () => {{
      frustumGroup.visible = !frustumGroup.visible;
    }});

    scene.add(new THREE.AmbientLight(0xffffff, 0.8));

    window.addEventListener('resize', () => {{
      const w = container.clientWidth;
      const h = container.clientHeight;
      viewCamera.aspect = w / h;
      viewCamera.updateProjectionMatrix();
      renderer.setSize(w, h);
      drawImageOverlay();
    }});

    function animate() {{
      requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, viewCamera);
    }}

    update3DBoxVisibility();
    refreshCameraImage();
    animate();
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-scene", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    args = parser.parse_args()

    scene = json.loads(args.input_scene.read_text())
    scene = prepare_scene(scene, args.input_scene, args.out_root / f"frame_{scene['target_frame'].split('_s110')[0]}")

    short_frame = scene["target_frame"].split("_s110")[0]
    out_dir = args.out_root / f"frame_{short_frame}"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_scene = out_dir / "scene_data.json"
    out_html = out_dir / "index.html"

    out_scene.write_text(json.dumps(scene, indent=2))
    out_html.write_text(html_template(scene))

    print("===== Phase 4 image-box-to-3D selector built =====")
    print("Input scene:", args.input_scene)
    print("Output dir:", out_dir)
    print("HTML:", out_html)
    print("Scene JSON:", out_scene)
    print("Infra cameras used:", len(scene["cameras"]))
    for cam in scene["cameras"]:
        print(" -", cam["name"])
    print("Objects:", len(scene["objects"]))


if __name__ == "__main__":
    main()
