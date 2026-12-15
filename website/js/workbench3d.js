(function () {
  "use strict";

  const DATA = window.CREATOR_BENCHMARK_DATA;
  if (!DATA) return;

  const PRESETS = {
    fracture: {
      caseId: "plantstand01-504-rep00-fine-common-vs-base",
      mode: "split",
      focusGap: true,
      narrative:
        "<strong>Story 1 · Fracture Repair (Plant Stand, 504 Default):</strong> Depth Anything 3 breaks the slender front leg into <strong>2 fragments (15.8 mm gap)</strong>. Creator bridges the local fracture into <strong>1 continuous 3D centerline</strong> using calibrated high-res RGB edges.",
    },
    abstain: {
      caseId: "coatstand01-504-rep00-fine-native-vs-ransac",
      mode: "both",
      focusGap: false,
      narrative:
        "<strong>Story 2 · Safety Gate — Explicit Abstention (Coat Stand):</strong> Radially symmetric arms create multi-view identity ambiguity. Rather than guessing or hallucinating a false rod, Creator <strong>explicitly abstains (0 fake segments)</strong> and preserves the base model.",
    },
    honest_ransac: {
      caseId: "plantstand01-504-rep00-fine-native-vs-ransac",
      mode: "split",
      focusGap: true,
      narrative:
        "<strong>Story 3 · Honest Baseline Comparison (Native vs. RANSAC):</strong> Transparently reported finding — Creator's conservative native output recovers 2 segments (20.4 mm gap), whereas classical <strong>RANSAC</strong> on the same pool fits 1 continuous line.",
    },
    regression_756: {
      caseId: "coatstand01-756-rep00-fine-common-vs-base",
      mode: "split",
      focusGap: false,
      narrative:
        "<strong>Story 4 · Honest Negative Result (756 Sensitivity Check):</strong> Increasing foundation-model input to 756 fragments the Coat Stand stem into <strong>3 broken pieces</strong> (12 batch recall losses vs. strong controls), explaining why 504 remains locked.",
    },
  };

  // DOM elements
  const canvas = document.getElementById("workbenchCanvas");
  const ctx = canvas.getContext("2d");
  const selectEl = document.getElementById("caseSelect");
  const narrativeEl = document.getElementById("wbNarrativeText");
  const gateBadgeEl = document.getElementById("wbGateBadge");
  const abstainOverlayEl = document.getElementById("abstentionOverlay");
  const zoomGapBtn = document.getElementById("btnZoomGap");

  // RGB Inspector DOM
  const rgbCanvas = document.getElementById("rgbCanvas");
  const rgbCtx = rgbCanvas.getContext("2d");
  const rgbCaptionEl = document.getElementById("rgbCaption");
  const showMarksCheckbox = document.getElementById("toggleMarks");
  const viewThumbsEl = document.getElementById("viewThumbs");

  // Telemetry DOM
  const teleCandEl = document.getElementById("teleCand");
  const teleCtrlEl = document.getElementById("teleCtrl");
  const teleLenEl = document.getElementById("teleLen");
  const teleGapEl = document.getElementById("teleGap");
  const shaBoxEl = document.getElementById("shaBox");
  const legendCtrlLabel = document.getElementById("legendCtrlLabel");

  // Viewer State
  const state = {
    currentId: PRESETS.fracture.caseId,
    mode: "split", // 'split' | 'both' | 'candidate' | 'control'
    viewIndex: 0,
    showMarks: true,
    rgbHover: null, // {x, y} in 640x480 space
    imageCache: {},
    activeImage: null,
    // Camera (target + spherical orbit)
    cam: {
      tx: 0,
      ty: -0.43,
      tz: -0.28,
      yaw: 0.36,
      pitch: 0.2,
      dist: 2.65,
    },
    goalCam: {
      tx: 0,
      ty: -0.43,
      tz: -0.28,
      yaw: 0.36,
      pitch: 0.2,
      dist: 2.65,
    },
    drag: null,
    detectedGaps: [],
    bounds: null,
  };

  // Populate 32-case dropdown
  DATA.entry_order.forEach((id) => {
    const c = DATA.cases[id];
    const opt = document.createElement("option");
    opt.value = id;
    opt.textContent = c.label;
    selectEl.appendChild(opt);
  });

  function vecSub(a, b) {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  }
  function vecAdd(a, b) {
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  }
  function vecScale(a, s) {
    return [a[0] * s, a[1] * s, a[2] * s];
  }
  function vecDot(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }
  function vecCross(a, b) {
    return [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ];
  }
  function vecLen(a) {
    return Math.hypot(a[0], a[1], a[2]);
  }
  function vecNorm(a) {
    const l = vecLen(a) || 1;
    return [a[0] / l, a[1] / l, a[2] / l];
  }

  function totalArcLength(segments) {
    let sum = 0;
    for (const seg of segments) {
      sum += vecLen(vecSub(seg[1], seg[0]));
    }
    return sum;
  }

  function findFractureGaps(segments, role) {
    if (!segments || segments.length < 2) return [];
    // Sort segments along Z (primary vertical/slanted rod axis)
    const ordered = segments
      .map((s) => (s[0][2] <= s[1][2] ? [s[0], s[1]] : [s[1], s[0]]))
      .sort((a, b) => a[0][2] - b[0][2]);
    const gaps = [];
    for (let i = 0; i < ordered.length - 1; i++) {
      const p0 = ordered[i][1];
      const p1 = ordered[i + 1][0];
      const d = vecLen(vecSub(p1, p0));
      if (d > 0.0005 && d < 0.45) {
        gaps.push({
          role,
          p0,
          p1,
          mid: vecScale(vecAdd(p0, p1), 0.5),
          mm: d * 1000,
        });
      }
    }
    return gaps;
  }

  function computeSceneBounds(caseObj) {
    const pts = [];
    for (const seg of caseObj.candidate.segments) pts.push(seg[0], seg[1]);
    for (const seg of caseObj.control.segments) pts.push(seg[0], seg[1]);
    if (!pts.length) {
      return {
        center: [0, 0, -0.15],
        span: 2.2,
        floorZ: -1.3,
      };
    }
    let minX = Infinity,
      minY = Infinity,
      minZ = Infinity;
    let maxX = -Infinity,
      maxY = -Infinity,
      maxZ = -Infinity;
    for (const p of pts) {
      minX = Math.min(minX, p[0]);
      maxX = Math.max(maxX, p[0]);
      minY = Math.min(minY, p[1]);
      maxY = Math.max(maxY, p[1]);
      minZ = Math.min(minZ, p[2]);
      maxZ = Math.max(maxZ, p[2]);
    }
    const center = [(minX + maxX) / 2, (minY + maxY) / 2, (minZ + maxZ) / 2];
    const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 0.5);
    return { center, span, floorZ: minZ };
  }

  function flyFullExtent(instant) {
    if (!state.bounds) return;
    const c = state.bounds.center;
    state.goalCam.tx = c[0];
    state.goalCam.ty = c[1];
    state.goalCam.tz = c[2];
    state.goalCam.yaw = 0.48;
    state.goalCam.pitch = 0.18;
    state.goalCam.dist = state.bounds.span * 1.28;
    if (instant) Object.assign(state.cam, state.goalCam);
  }

  function flyToGap(instant) {
    if (!state.detectedGaps.length) {
      flyFullExtent(instant);
      return;
    }
    const g = state.detectedGaps[0];
    state.goalCam.tx = g.mid[0];
    state.goalCam.ty = g.mid[1];
    state.goalCam.tz = g.mid[2];
    state.goalCam.yaw = 0.44;
    state.goalCam.pitch = 0.22;
    state.goalCam.dist = Math.max(0.24, (g.mm / 1000) * 14.5);
    if (instant) Object.assign(state.cam, state.goalCam);
  }

  function loadCase(caseId, options = {}) {
    const c = DATA.cases[caseId];
    if (!c) return;
    const prevObject = DATA.cases[state.currentId]?.case_id;
    state.currentId = caseId;
    selectEl.value = caseId;

    if (options.mode) {
      setMode(options.mode, false);
    }

    state.bounds = computeSceneBounds(c);
    state.detectedGaps = [
      ...findFractureGaps(c.control.segments, "control"),
      ...findFractureGaps(c.candidate.segments, "candidate"),
    ];

    zoomGapBtn.style.display = state.detectedGaps.length ? "inline-flex" : "none";
    if (state.detectedGaps.length) {
      zoomGapBtn.textContent = `Zoom to ${state.detectedGaps[0].mm.toFixed(1)} mm Gap`;
    }

    if (options.narrative) {
      narrativeEl.innerHTML = options.narrative;
    } else {
      const objTitle = c.case_id === "plantstand01" ? "Plant Stand" : "Coat Stand";
      narrativeEl.innerHTML = `<strong>${objTitle} (${c.process_res}px · ${c.representation} · vs ${c.comparison.toUpperCase()}):</strong> Candidate state: <code>${c.candidate.state}</code> (${c.candidate.segments.length} seg) vs. Control (${c.control.segments.length} seg).`;
    }

    // Gate badge
    if (!c.scope_applies) {
      gateBadgeEl.className = "wb-badge fail";
      gateBadgeEl.textContent = "756 SENSITIVITY · BATCH GATE FAILED";
    } else if (c.candidate.state === "unresolved") {
      gateBadgeEl.className = "wb-badge warn";
      gateBadgeEl.textContent = "504 DEFAULT · EXPLICIT ABSTENTION";
    } else {
      gateBadgeEl.className = "wb-badge pass";
      gateBadgeEl.textContent = "504 DEFAULT · PASSED FIXED BATCH";
    }

    // Abstention HUD overlay
    const isAbstained = c.candidate.segments.length === 0;
    abstainOverlayEl.classList.toggle("visible", isAbstained && state.mode !== "control");

    // Legend label
    legendCtrlLabel.textContent = `Control (${c.comparison.toUpperCase()})`;

    // Telemetry updates
    const candLen = totalArcLength(c.candidate.segments);
    const ctrlLen = totalArcLength(c.control.segments);
    teleCandEl.textContent = isAbstained
      ? "0 seg (Abstained)"
      : `${c.candidate.segments.length} seg (${c.candidate.state})`;
    teleCandEl.className = "tele-val " + (isAbstained ? "amber" : "teal");

    teleCtrlEl.textContent =
      c.control.segments.length === 0
        ? `0 seg (${c.control.state})`
        : `${c.control.segments.length} seg (${ctrlLen.toFixed(3)} m)`;

    teleLenEl.textContent = isAbstained
      ? "Preserves Base"
      : `${candLen.toFixed(3)} m (${(candLen * 1000).toFixed(0)} mm)`;

    if (state.detectedGaps.length) {
      const g = state.detectedGaps[0];
      const who = g.role === "control" ? c.comparison.toUpperCase() : "Candidate";
      teleGapEl.textContent = `${g.mm.toFixed(1)} mm (${who})`;
    } else {
      teleGapEl.textContent = isAbstained ? "N/A (Abstained)" : "0.0 mm (Continuous)";
    }

    shaBoxEl.innerHTML =
      `<div>file_sha256:     <span>${c.file_sha256.slice(0, 24)}…</span></div>` +
      `<div>cand_geom_sha:   <span>${c.candidate.geometry_sha256.slice(0, 24)}…</span></div>` +
      `<div>method_freeze:   <span>${DATA.method_freeze_sha256.slice(0, 24)}…</span></div>`;

    if (prevObject !== c.case_id) {
      state.viewIndex = 0;
      state.rgbHover = null;
    }
    buildViewButtons(c.case_id);
    loadRgbView(c.case_id, state.viewIndex);

    if (options.focusGap && state.detectedGaps.length) {
      flyToGap(Boolean(options.instant));
    } else {
      flyFullExtent(Boolean(options.instant));
    }
  }

  function setMode(mode, triggerRender = true) {
    state.mode = mode;
    document.querySelectorAll(".mode-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === mode);
    });
    const c = DATA.cases[state.currentId];
    if (c) {
      abstainOverlayEl.classList.toggle(
        "visible",
        c.candidate.segments.length === 0 && mode !== "control"
      );
    }
    if (triggerRender) requestRender();
  }

  // RGB Multi-View Inspector
  function buildViewButtons(caseId) {
    viewThumbsEl.innerHTML = "";
    const marks = DATA.marks[caseId] || [];
    const markedViews = new Set(marks.map((m) => m.view_id));
    for (let i = 0; i < 5; i++) {
      const vid = `view_0${i}`;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className =
        "view-thumb-btn" +
        (i === state.viewIndex ? " active" : "") +
        (markedViews.has(vid) ? " has-mark" : "");
      btn.textContent = `V0${i}`;
      btn.title = markedViews.has(vid)
        ? `Calibrated View 0${i} (includes 3 foreground target clicks)`
        : `Calibrated View 0${i}`;
      btn.addEventListener("click", () => {
        state.viewIndex = i;
        buildViewButtons(caseId);
        loadRgbView(caseId, i);
      });
      viewThumbsEl.appendChild(btn);
    }
  }

  function loadRgbView(caseId, index) {
    const key = `${caseId}/view_0${index}.png`;
    const url = `assets/views/${key}`;
    if (state.imageCache[key]) {
      state.activeImage = state.imageCache[key];
      drawRgbCanvas();
      return;
    }
    const img = new Image();
    img.onload = () => {
      state.imageCache[key] = img;
      if (DATA.cases[state.currentId].case_id === caseId && state.viewIndex === index) {
        state.activeImage = img;
        drawRgbCanvas();
      }
    };
    img.src = url;
  }

  function drawRgbCanvas() {
    const img = state.activeImage;
    if (!img) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = rgbCanvas.getBoundingClientRect();
    if (!rect.width) return;
    const w = Math.round(rect.width * dpr);
    const h = Math.round(rect.height * dpr);
    if (rgbCanvas.width !== w || rgbCanvas.height !== h) {
      rgbCanvas.width = w;
      rgbCanvas.height = h;
    }
    rgbCtx.save();
    rgbCtx.clearRect(0, 0, w, h);
    rgbCtx.drawImage(img, 0, 0, w, h);

    const sx = w / 640;
    const sy = h / 480;
    const caseId = DATA.cases[state.currentId].case_id;
    const vid = `view_0${state.viewIndex}`;
    const viewMarks = (DATA.marks[caseId] || []).filter((m) => m.view_id === vid);

    if (state.showMarks && viewMarks.length) {
      for (const m of viewMarks) {
        const mx = m.xy[0] * sx;
        const my = m.xy[1] * sy;
        rgbCtx.beginPath();
        rgbCtx.arc(mx, my, 9 * dpr, 0, Math.PI * 2);
        rgbCtx.strokeStyle = "#22d3ee";
        rgbCtx.lineWidth = 2 * dpr;
        rgbCtx.stroke();

        rgbCtx.beginPath();
        rgbCtx.arc(mx, my, 2.5 * dpr, 0, Math.PI * 2);
        rgbCtx.fillStyle = "#22d3ee";
        rgbCtx.fill();
      }
    }

    // 7x Pixel Magnifying Loupe (hover point or default target point)
    let focusPt = state.rgbHover;
    if (!focusPt) {
      if (viewMarks.length) {
        focusPt = { x: viewMarks[1].xy[0], y: viewMarks[1].xy[1] };
      } else {
        focusPt = caseId === "plantstand01" ? { x: 350, y: 240 } : { x: 320, y: 260 };
      }
    }

    const loupeSize = Math.round(86 * dpr);
    const lx = w - loupeSize - Math.round(10 * dpr);
    const ly = h - loupeSize - Math.round(10 * dpr);
    const patchRadius = 7; // 14x14 source pixels => ~6.1x zoom
    const srcX = Math.max(0, Math.min(640 - patchRadius * 2, Math.round(focusPt.x - patchRadius)));
    const srcY = Math.max(0, Math.min(480 - patchRadius * 2, Math.round(focusPt.y - patchRadius)));

    rgbCtx.fillStyle = "#020617";
    rgbCtx.fillRect(lx - 2 * dpr, ly - 18 * dpr, loupeSize + 4 * dpr, loupeSize + 20 * dpr);
    rgbCtx.imageSmoothingEnabled = false;
    rgbCtx.drawImage(
      img,
      srcX,
      srcY,
      patchRadius * 2,
      patchRadius * 2,
      lx,
      ly,
      loupeSize,
      loupeSize
    );
    rgbCtx.imageSmoothingEnabled = true;
    rgbCtx.strokeStyle = "#fbbf24";
    rgbCtx.lineWidth = 1.6 * dpr;
    rgbCtx.strokeRect(lx, ly, loupeSize, loupeSize);

    // Crosshair inside loupe
    rgbCtx.strokeStyle = "rgba(34, 211, 238, 0.55)";
    rgbCtx.lineWidth = 1 * dpr;
    rgbCtx.beginPath();
    rgbCtx.moveTo(lx + loupeSize / 2, ly);
    rgbCtx.lineTo(lx + loupeSize / 2, ly + loupeSize);
    rgbCtx.moveTo(lx, ly + loupeSize / 2);
    rgbCtx.lineTo(lx + loupeSize, ly + loupeSize / 2);
    rgbCtx.stroke();

    rgbCtx.fillStyle = "#fde68a";
    rgbCtx.font = `bold ${Math.round(9.5 * dpr)}px "JetBrains Mono", monospace`;
    rgbCtx.fillText(`6x PIXEL ZOOM`, lx + 4 * dpr, ly - 5 * dpr);

    rgbCtx.restore();

    const markNote = viewMarks.length ? `${viewMarks.length} target clicks` : "unmarked view";
    rgbCaptionEl.textContent = `${caseId} / ${vid} (640×480 · ${markNote})`;
  }

  rgbCanvas.addEventListener("mousemove", (e) => {
    const rect = rgbCanvas.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * 640;
    const y = ((e.clientY - rect.top) / rect.height) * 480;
    state.rgbHover = { x, y };
    drawRgbCanvas();
  });
  rgbCanvas.addEventListener("mouseleave", () => {
    state.rgbHover = null;
    drawRgbCanvas();
  });
  showMarksCheckbox.addEventListener("change", () => {
    state.showMarks = showMarksCheckbox.checked;
    drawRgbCanvas();
  });

  // =========================================================
  // 3D VIEWPORT PROJECTION & RENDERING
  // =========================================================
  function buildCameraBasis() {
    const { tx, ty, tz, yaw, pitch, dist } = state.cam;
    const cp = Math.cos(pitch);
    const sp = Math.sin(pitch);
    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    const eye = [tx + dist * cp * cy, ty + dist * cp * sy, tz + dist * sp];
    const forward = vecNorm([tx - eye[0], ty - eye[1], tz - eye[2]]);
    const worldUp = [0, 0, 1];
    let right = vecCross(forward, worldUp);
    if (vecLen(right) < 1e-5) right = [0, 1, 0];
    right = vecNorm(right);
    const up = vecNorm(vecCross(right, forward));
    return { eye, forward, right, up };
  }

  function projectPoint(pt, basis, w, h) {
    const v = vecSub(pt, basis.eye);
    const vx = vecDot(v, basis.right);
    const vy = vecDot(v, basis.up);
    const vz = vecDot(v, basis.forward);
    if (vz <= 0.03) return null;
    const focal = Math.min(w, h) * 1.18;
    return {
      x: w * 0.5 + (vx / vz) * focal,
      y: h * 0.5 - (vy / vz) * focal,
      depth: vz,
      scale: focal / vz,
    };
  }

  function clipAndProjectSegment(a, b, basis, w, h) {
    const va = vecSub(a, basis.eye);
    const vb = vecSub(b, basis.eye);
    let za = vecDot(va, basis.forward);
    let zb = vecDot(vb, basis.forward);
    const near = 0.04;
    if (za < near && zb < near) return null;
    let pa = a;
    let pb = b;
    if (za < near) {
      const t = (near - za) / (zb - za);
      pa = vecAdd(a, vecScale(vecSub(b, a), t));
    } else if (zb < near) {
      const t = (near - zb) / (za - zb);
      pb = vecAdd(b, vecScale(vecSub(a, b), t));
    }
    const s0 = projectPoint(pa, basis, w, h);
    const s1 = projectPoint(pb, basis, w, h);
    if (!s0 || !s1) return null;
    return { s0, s1, depth: (s0.depth + s1.depth) * 0.5 };
  }

  function render3D() {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(rect.width * dpr);
    const h = Math.round(rect.height * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    ctx.save();
    ctx.clearRect(0, 0, w, h);

    const basis = buildCameraBasis();
    const c = DATA.cases[state.currentId];
    const floorZ = state.bounds ? state.bounds.floorZ : -1.3;
    const center = state.bounds ? state.bounds.center : [0, 0, 0];

    // 1. Metric XY Floor Grid at z = floorZ
    const gridHalf = 1.0;
    const step = 0.25;
    const gx0 = Math.round(center[0] / step) * step;
    const gy0 = Math.round(center[1] / step) * step;
    ctx.lineWidth = 1 * dpr;
    for (let dx = -gridHalf; dx <= gridHalf + 1e-6; dx += step) {
      const x = gx0 + dx;
      const seg = clipAndProjectSegment(
        [x, gy0 - gridHalf, floorZ],
        [x, gy0 + gridHalf, floorZ],
        basis,
        w,
        h
      );
      if (seg) {
        ctx.strokeStyle = Math.abs(dx) < 1e-4 ? "rgba(148,163,184,0.32)" : "rgba(71,85,105,0.22)";
        ctx.beginPath();
        ctx.moveTo(seg.s0.x, seg.s0.y);
        ctx.lineTo(seg.s1.x, seg.s1.y);
        ctx.stroke();
      }
    }
    for (let dy = -gridHalf; dy <= gridHalf + 1e-6; dy += step) {
      const y = gy0 + dy;
      const seg = clipAndProjectSegment(
        [gx0 - gridHalf, y, floorZ],
        [gx0 + gridHalf, y, floorZ],
        basis,
        w,
        h
      );
      if (seg) {
        ctx.strokeStyle = Math.abs(dy) < 1e-4 ? "rgba(148,163,184,0.32)" : "rgba(71,85,105,0.22)";
        ctx.beginPath();
        ctx.moveTo(seg.s0.x, seg.s0.y);
        ctx.lineTo(seg.s1.x, seg.s1.y);
        ctx.stroke();
      }
    }

    // 2. Determine split offset in meters (adaptive to zoom level so zoomed-in gap stays side-by-side!)
    const splitActive =
      state.mode === "split" &&
      c.candidate.segments.length > 0 &&
      c.control.segments.length > 0;
    const offsetM = splitActive
      ? Math.min(0.085, Math.max(0.014, state.cam.dist * 0.055))
      : 0;

    const drawables = [];

    function pushRodRole(segments, offsetY, mainColor, hiColor, glowColor, labelText) {
      for (const rawSeg of segments) {
        const a = [rawSeg[0][0], rawSeg[0][1] + offsetY, rawSeg[0][2]];
        const b = [rawSeg[1][0], rawSeg[1][1] + offsetY, rawSeg[1][2]];
        const proj = clipAndProjectSegment(a, b, basis, w, h);
        if (!proj) continue;
        drawables.push({
          kind: "rod",
          depth: proj.depth,
          proj,
          mainColor,
          hiColor,
          glowColor,
          a,
          b,
        });
      }
      if (splitActive && segments.length) {
        // Put floating 3D track label near top visible point
        let topPt = segments[0][0];
        for (const s of segments) {
          if (s[0][2] > topPt[2]) topPt = s[0];
          if (s[1][2] > topPt[2]) topPt = s[1];
        }
        const shifted = [topPt[0], topPt[1] + offsetY, topPt[2] + 0.035];
        const sp = projectPoint(shifted, basis, w, h);
        if (sp) {
          drawables.push({
            kind: "label",
            depth: sp.depth - 0.01,
            x: sp.x,
            y: sp.y,
            text: labelText,
            color: hiColor,
          });
        }
      }
    }

    const ctrlPalette =
      c.comparison === "ransac"
        ? { main: "#d97706", hi: "#fbbf24", glow: "rgba(245, 158, 11, 0.25)" }
        : { main: "#64748b", hi: "#cbd5e1", glow: "rgba(148, 163, 184, 0.22)" };

    // Legend swatch update
    const ctrlSwatch = document.getElementById("legendCtrlSwatch");
    if (ctrlSwatch) ctrlSwatch.style.background = ctrlPalette.hi;

    if (state.mode !== "candidate") {
      pushRodRole(
        c.control.segments,
        -offsetM,
        ctrlPalette.main,
        ctrlPalette.hi,
        ctrlPalette.glow,
        c.comparison.toUpperCase()
      );
    }
    if (state.mode !== "control") {
      pushRodRole(
        c.candidate.segments,
        +offsetM,
        "#0d9488",
        "#2dd4bf",
        "rgba(20, 184, 166, 0.30)",
        "CREATOR"
      );
    }

    // 3. Push Fracture Gap Callouts in 3D space
    for (const g of state.detectedGaps) {
      if (g.role === "control" && state.mode === "candidate") continue;
      if (g.role === "candidate" && state.mode === "control") continue;
      const offY = g.role === "control" ? -offsetM : +offsetM;
      const p0 = [g.p0[0], g.p0[1] + offY, g.p0[2]];
      const p1 = [g.p1[0], g.p1[1] + offY, g.p1[2]];
      const mid = [g.mid[0], g.mid[1] + offY, g.mid[2]];
      const seg = clipAndProjectSegment(p0, p1, basis, w, h);
      const mp = projectPoint(mid, basis, w, h);
      if (seg && mp) {
        drawables.push({
          kind: "gap",
          depth: seg.depth - 0.02,
          seg,
          mp,
          mm: g.mm,
          role: g.role,
        });
      }
    }

    // Painter's algorithm sort (far to near)
    drawables.sort((a, b) => b.depth - a.depth);

    for (const item of drawables) {
      if (item.kind === "rod") {
        const { s0, s1 } = item.proj;
        const baseWidth = Math.max(4.5, Math.min(13, 7.5 / Math.sqrt(item.depth))) * dpr;

        // Soft outer glow
        ctx.strokeStyle = item.glowColor;
        ctx.lineWidth = baseWidth * 2.1;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(s0.x, s0.y);
        ctx.lineTo(s1.x, s1.y);
        ctx.stroke();

        // Main cylinder body
        ctx.strokeStyle = item.mainColor;
        ctx.lineWidth = baseWidth;
        ctx.beginPath();
        ctx.moveTo(s0.x, s0.y);
        ctx.lineTo(s1.x, s1.y);
        ctx.stroke();

        // Specular centerline core
        ctx.strokeStyle = item.hiColor;
        ctx.lineWidth = baseWidth * 0.38;
        ctx.beginPath();
        ctx.moveTo(s0.x, s0.y);
        ctx.lineTo(s1.x, s1.y);
        ctx.stroke();

        // Endpoint caps
        for (const ep of [s0, s1]) {
          ctx.beginPath();
          ctx.arc(ep.x, ep.y, baseWidth * 0.56, 0, Math.PI * 2);
          ctx.fillStyle = item.hiColor;
          ctx.fill();
          ctx.lineWidth = 1.2 * dpr;
          ctx.strokeStyle = "#0b1120";
          ctx.stroke();
        }
      } else if (item.kind === "gap") {
        const { s0, s1 } = item.seg;
        // Dashed red fracture bridge
        ctx.save();
        ctx.strokeStyle = "#fb7185";
        ctx.lineWidth = 2.2 * dpr;
        ctx.setLineDash([5 * dpr, 4 * dpr]);
        ctx.beginPath();
        ctx.moveTo(s0.x, s0.y);
        ctx.lineTo(s1.x, s1.y);
        ctx.stroke();
        ctx.setLineDash([]);

        // Glowing red fracture endpoints
        for (const ep of [s0, s1]) {
          ctx.beginPath();
          ctx.arc(ep.x, ep.y, 5.2 * dpr, 0, Math.PI * 2);
          ctx.fillStyle = "#f43f5e";
          ctx.fill();
          ctx.lineWidth = 1.5 * dpr;
          ctx.strokeStyle = "#ffe4e6";
          ctx.stroke();
        }

        // Callout pill
        const label = `Fracture: ${item.mm.toFixed(1)} mm`;
        ctx.font = `bold ${Math.round(10.5 * dpr)}px "JetBrains Mono", monospace`;
        const tw = ctx.measureText(label).width;
        const px = item.mp.x + 14 * dpr;
        const py = item.mp.y - 10 * dpr;
        const pw = tw + 14 * dpr;
        const ph = 22 * dpr;

        ctx.strokeStyle = "#fb7185";
        ctx.lineWidth = 1.3 * dpr;
        ctx.beginPath();
        ctx.moveTo(item.mp.x, item.mp.y);
        ctx.lineTo(px, py + ph * 0.5);
        ctx.stroke();

        ctx.fillStyle = "rgba(136, 19, 55, 0.92)";
        ctx.strokeStyle = "#fda4af";
        ctx.beginPath();
        ctx.roundRect(px, py, pw, ph, 5 * dpr);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = "#ffe4e6";
        ctx.fillText(label, px + 7 * dpr, py + 15 * dpr);
        ctx.restore();
      } else if (item.kind === "label") {
        ctx.font = `bold ${Math.round(10 * dpr)}px "JetBrains Mono", monospace`;
        const tw = ctx.measureText(item.text).width;
        ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
        ctx.beginPath();
        ctx.roundRect(item.x - tw / 2 - 6 * dpr, item.y - 18 * dpr, tw + 12 * dpr, 18 * dpr, 4 * dpr);
        ctx.fill();
        ctx.fillStyle = item.color;
        ctx.fillText(item.text, item.x - tw / 2, item.y - 5 * dpr);
      }
    }

    // 4. Blender-style Top-Right 3D XYZ Orientation Gizmo
    drawAxisGizmo(basis, w, h, dpr);

    // 5. Top-left split offset subtle indicator
    if (splitActive) {
      ctx.font = `${Math.round(10.5 * dpr)}px "JetBrains Mono", monospace`;
      ctx.fillStyle = "rgba(148, 163, 184, 0.85)";
      ctx.fillText(
        `Split Compare: ±${(offsetM * 1000).toFixed(0)} mm lateral offset (click "Overlay" for true 0 mm)`,
        14 * dpr,
        22 * dpr
      );
    }

    ctx.restore();
  }

  function drawAxisGizmo(basis, w, h, dpr) {
    const cx = w - 46 * dpr;
    const cy = 46 * dpr;
    const len = 24 * dpr;
    const axes = [
      { v: [1, 0, 0], col: "#f43f5e", name: "X" },
      { v: [0, 1, 0], col: "#22c55e", name: "Y" },
      { v: [0, 0, 1], col: "#38bdf8", name: "Z" },
    ].map((a) => ({
      ...a,
      sx: vecDot(a.v, basis.right),
      sy: vecDot(a.v, basis.up),
      sz: vecDot(a.v, basis.forward),
    }));
    axes.sort((a, b) => a.sz - b.sz);

    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, 32 * dpr, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(15, 23, 42, 0.65)";
    ctx.fill();

    for (const ax of axes) {
      const ex = cx + ax.sx * len;
      const ey = cy - ax.sy * len;
      ctx.strokeStyle = ax.col;
      ctx.lineWidth = 2 * dpr;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(ex, ey);
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(ex, ey, 6.5 * dpr, 0, Math.PI * 2);
      ctx.fillStyle = ax.col;
      ctx.fill();

      ctx.fillStyle = "#020617";
      ctx.font = `bold ${Math.round(8.5 * dpr)}px "Inter", sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(ax.name, ex, ey + 0.5 * dpr);
    }
    ctx.restore();
  }

  // Smooth Damped Animation Loop
  let animFrame = null;
  function stepAnimation() {
    let moving = false;
    const k = 0.22;
    for (const key of ["tx", "ty", "tz", "yaw", "pitch", "dist"]) {
      const diff = state.goalCam[key] - state.cam[key];
      if (Math.abs(diff) > 1e-4) {
        state.cam[key] += diff * k;
        moving = true;
      } else {
        state.cam[key] = state.goalCam[key];
      }
    }
    render3D();
    if (moving) {
      animFrame = requestAnimationFrame(stepAnimation);
    } else {
      animFrame = null;
    }
  }

  function requestRender() {
    if (!animFrame) {
      animFrame = requestAnimationFrame(stepAnimation);
    }
  }

  // Pointer Orbit / Pan / Zoom Interactions
  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    state.drag = {
      id: e.pointerId,
      x: e.clientX,
      y: e.clientY,
      pan: e.button === 2 || e.shiftKey,
    };
  });

  canvas.addEventListener("pointermove", (e) => {
    if (!state.drag || state.drag.id !== e.pointerId) return;
    const dx = e.clientX - state.drag.x;
    const dy = e.clientY - state.drag.y;
    state.drag.x = e.clientX;
    state.drag.y = e.clientY;

    if (state.drag.pan) {
      const basis = buildCameraBasis();
      const scale = state.goalCam.dist * 0.0018;
      state.goalCam.tx -= (basis.right[0] * dx - basis.up[0] * dy) * scale;
      state.goalCam.ty -= (basis.right[1] * dx - basis.up[1] * dy) * scale;
      state.goalCam.tz -= (basis.right[2] * dx - basis.up[2] * dy) * scale;
    } else {
      state.goalCam.yaw -= dx * 0.0075;
      state.goalCam.pitch = Math.max(-1.42, Math.min(1.42, state.goalCam.pitch + dy * 0.0075));
    }
    Object.assign(state.cam, state.goalCam);
    requestRender();
  });

  function endDrag(e) {
    if (state.drag && state.drag.id === e.pointerId) state.drag = null;
  }
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const factor = Math.exp(e.deltaY * 0.0011);
      state.goalCam.dist = Math.max(0.14, Math.min(6.5, state.goalCam.dist * factor));
      requestRender();
    },
    { passive: false }
  );

  // Wire UI Controls
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const p = PRESETS[btn.dataset.preset];
      if (p) {
        loadCase(p.caseId, {
          mode: p.mode,
          focusGap: p.focusGap,
          narrative: p.narrative,
        });
        requestRender();
      }
    });
  });

  selectEl.addEventListener("change", () => {
    document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
    loadCase(selectEl.value, { focusGap: false });
    requestRender();
  });

  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });

  document.getElementById("btnFullView").addEventListener("click", () => {
    flyFullExtent(false);
    requestRender();
  });

  zoomGapBtn.addEventListener("click", () => {
    flyToGap(false);
    requestRender();
  });

  window.addEventListener("resize", () => {
    drawRgbCanvas();
    requestRender();
  });

  // Boot initial preset
  loadCase(PRESETS.fracture.caseId, {
    mode: PRESETS.fracture.mode,
    focusGap: true,
    narrative: PRESETS.fracture.narrative,
    instant: true,
  });
  requestRender();
})();
