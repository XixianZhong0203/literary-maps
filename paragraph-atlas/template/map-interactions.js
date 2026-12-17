/* Paragraph Atlas interactions.
 * Uses only the document and embedded JSON from #atlas-data. */
(function () {
'use strict';

var $ = function (id) { return document.getElementById(id); };
var canvas = $('map');
if (!canvas) { return; }
var ctx = canvas.getContext('2d');

var DATA = {};
try { DATA = JSON.parse($('atlas-data').textContent); } catch (e) { DATA = {}; }
var paras = DATA.paragraphs || [];
var coords = DATA.coords || [];
var neighbors = DATA.neighbors || {};
var books = DATA.books || [];
var N = Math.min(paras.length, coords.length);

var BOOK_COLORS = {
  'alice': '#3d4a8f',
  'looking-glass': '#a8502e',
  'orwell': '#3e5c48'
};
var FALLBACK_COLOR = '#6b5b4a';
var FOCUS_COLOR = '#8a6d1f';
function bookColor(b) { return BOOK_COLORS[b] || FALLBACK_COLOR; }

/* Center the map and scale all axes equally to preserve distances. */
var mapped = coords.filter(Boolean);
function pointKey(i) {
  /* Prefer the cue-profile id, which is exact; fall back to the coordinates so
     older data files that lack the field still group correctly. */
  var profile = paras[i] && paras[i].point;
  if (profile !== null && profile !== undefined) { return 'p' + profile; }
  return coords[i] ? 'c' + coords[i].join(',') : null;
}
var passagesByPoint = new Map();
coords.forEach(function (point, i) {
  if (!point) { return; }
  var key = pointKey(i);
  if (!passagesByPoint.has(key)) { passagesByPoint.set(key, []); }
  passagesByPoint.get(key).push(i);
});
var center = [0, 1, 2].map(function (axis) {
  return mapped.reduce(function (sum, point) {
    return sum + point[axis];
  }, 0) / (mapped.length || 1);
});
var positions = coords.map(function (point) {
  return point && point.map(function (coordinate, axis) { return coordinate - center[axis]; });
});
var pointScales = coords.map(function (point, i) {
  if (!point) { return 1; }
  var count = (passagesByPoint.get(pointKey(i)) || []).length;
  return Math.min(2.2, 1 + 0.4 * Math.log2(count || 1));
});
var radius = positions.reduce(function (max, point) {
  return point ? Math.max(max, Math.hypot(point[0], point[1], point[2])) : max;
}, 0) || 1;
positions = positions.map(function (point) {
  return point && point.map(function (coordinate) { return coordinate / radius; });
});
var initialView = { yaw: -0.55, pitch: 0.32, zoom: 1 };
var view = Object.assign({}, initialView);
var projected = [];
var visiblePoints = [];

var state = {
  bookOn: {},        /* Enabled books */
  focus: -1,         /* Index of the focused passage */
  results: [],       /* Indices of search results */
  resultPos: -1,
  listMode: false    /* Search or recommendation list mode */
};
books.forEach(function (b) { state.bookOn[b.id] = true; });

function visible(i) {
  return !!state.bookOn[paras[i].book];
}

/* High-DPI rendering and resizing */
var dpr = 1, W = 0, H = 0;
function resize() {
  dpr = window.devicePixelRatio || 1;
  W = Math.max(1, canvas.clientWidth);
  H = Math.max(1, canvas.clientHeight);
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  draw();
}

function draw() {
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  var cosYaw = Math.cos(view.yaw), sinYaw = Math.sin(view.yaw);
  var cosPitch = Math.cos(view.pitch), sinPitch = Math.sin(view.pitch);
  var plotScale = Math.min(W, H) * 0.45 * view.zoom;
  var pointRadius = N > 1500 ? 2.2 : 3;
  visiblePoints = [];
  positions.forEach(function (point, i) {
    if (!point || !visible(i)) { return; }
    var x = cosYaw * point[0] + sinYaw * point[2];
    var yawZ = -sinYaw * point[0] + cosYaw * point[2];
    var y = cosPitch * point[1] - sinPitch * yawZ;
    var depth = sinPitch * point[1] + cosPitch * yawZ;
    var perspective = 3.5 / (3.5 - depth);
    var screen = {
      x: W / 2 + x * plotScale * perspective,
      y: H / 2 - y * plotScale * perspective,
      depth: depth,
      radius: pointRadius * (pointScales[i] || 1) * perspective,
      index: i
    };
    projected[i] = screen;
    visiblePoints.push(screen);
  });
  visiblePoints.sort(function (a, b) { return a.depth - b.depth; });
  visiblePoints.forEach(function (point) {
    ctx.globalAlpha = 0.72 + point.depth * 0.23;
    ctx.beginPath();
    ctx.arc(point.x, point.y, point.radius, 0, Math.PI * 2);
    ctx.fillStyle = bookColor(paras[point.index].book);
    ctx.fill();
  });
  ctx.globalAlpha = 1;
  if (state.focus >= 0 && state.focus < N && positions[state.focus] && visible(state.focus)) {
    var focus = projected[state.focus];
    ctx.beginPath();
    ctx.arc(focus.x, focus.y, focus.radius + 4, 0, Math.PI * 2);
    ctx.strokeStyle = FOCUS_COLOR;
    ctx.lineWidth = 2;
    ctx.stroke();
  }
}

window.addEventListener('resize', resize);
if (window.ResizeObserver) {
  new ResizeObserver(resize).observe(canvas.parentNode || canvas);
}

/* ---------- Focus and reading panel ---------- */
var focusLabel = $('focus-label');
var readerEmpty = $('reader-empty');
var readerBody = $('reader-body');
var readerSource = $('reader-source');
var readerText = $('reader-text');
var btnSimilar = $('btn-similar');
var btnBack = $('btn-back');
var similarList = $('similar-list');

function sourceText(p) {
  var chapter = p.chapter || p.part;
  if (/^\d+$/.test(chapter)) { chapter = 'Chapter ' + chapter; }
  return [p.title, chapter, 'Paragraph ' + p.paragraph].filter(Boolean).join(' · ');
}

function updateFocusLabel() {
  if (!focusLabel) { return; }
  if (state.focus >= 0 && state.focus < N) {
    var p = paras[state.focus];
    focusLabel.textContent = sourceText(p);
    focusLabel.hidden = false;
  } else {
    focusLabel.hidden = true;
  }
}

function openReader(i) {
  state.focus = i;
  var p = paras[i];
  readerEmpty.hidden = true;
  readerBody.hidden = false;
  readerSource.textContent = sourceText(p);
  readerText.textContent = p.text;
  showKeywords(p.signals, p.cue_links);
  showPointPassages(i);
  if (btnBack) { btnBack.hidden = false; }
  if (similarList) {
    similarList.textContent = '';
    similarList.hidden = true;
  }
  state.listMode = false;
  updateFocusLabel();
  draw();
  if (window.matchMedia('(max-width: 860px)').matches) {
    readerBody.scrollIntoView({ block: 'start' });
  }
}

function closeReader() {
  readerBody.hidden = true;
  readerEmpty.hidden = false;
  if (btnBack) { btnBack.hidden = true; }
  if (similarList) { similarList.textContent = ''; }
  state.listMode = false;
  updateFocusLabel();
  draw();
}

/* Prefer foreground points and allow a wider hit area around each dot. */
function hitTest(px, py) {
  var best = -1, bestDistance = Infinity;
  for (var i = visiblePoints.length - 1; i >= 0; i--) {
    var point = visiblePoints[i];
    var distance = Math.hypot(point.x - px, point.y - py);
    if (distance <= point.radius) { return point.index; }
    if (distance < point.radius + 6 && distance < bestDistance) {
      best = point.index;
      bestDistance = distance;
    }
  }
  return best;
}

function selectAt(clientX, clientY) {
  var rect = canvas.getBoundingClientRect();
  var hit = hitTest(clientX - rect.left - canvas.clientLeft,
                   clientY - rect.top - canvas.clientTop);
  if (hit >= 0) {
    canvas.focus({ preventScroll: true });
    openReader(hit);
  }
}

function rotate(dx, dy) {
  view.yaw = (view.yaw + dx) % (Math.PI * 2);
  view.pitch = (view.pitch + dy) % (Math.PI * 2);
}

function zoomBy(multiplier) {
  view.zoom = Math.min(4, Math.max(0.55, view.zoom * multiplier));
}

var drawFrame = 0;
function scheduleDraw() {
  if (drawFrame) { return; }
  drawFrame = requestAnimationFrame(function () {
    drawFrame = 0;
    draw();
  });
}

var pointers = new Map();
var gestureMoved = false;
function pinchDistance() {
  var pair = Array.from(pointers.values());
  return Math.hypot(pair[0].x - pair[1].x, pair[0].y - pair[1].y);
}

canvas.addEventListener('pointerdown', function (ev) {
  if (ev.button !== 0 || pointers.size >= 2) { return; }
  gestureMoved = pointers.size > 0;
  pointers.set(ev.pointerId, {
    x: ev.clientX, y: ev.clientY, startX: ev.clientX, startY: ev.clientY
  });
  canvas.setPointerCapture(ev.pointerId);
});

canvas.addEventListener('pointermove', function (ev) {
  var point = pointers.get(ev.pointerId);
  if (!point) { return; }
  var pinching = pointers.size === 2;
  var previousDistance = pinching ? pinchDistance() : 0;
  var dx = ev.clientX - point.x;
  var dy = ev.clientY - point.y;
  if (!gestureMoved) {
    if (Math.hypot(ev.clientX - point.startX, ev.clientY - point.startY) < 5) { return; }
    gestureMoved = true;
    canvas.classList.add('dragging');
  }
  point.x = ev.clientX;
  point.y = ev.clientY;
  if (pinching) {
    if (previousDistance > 0) { zoomBy(pinchDistance() / previousDistance); }
  } else {
    rotate(dx * 0.009, dy * 0.009);
  }
  scheduleDraw();
});

function removePointer(ev) {
  pointers.delete(ev.pointerId);
  if (!pointers.size) { canvas.classList.remove('dragging'); }
}
canvas.addEventListener('pointerup', function (ev) {
  if (!pointers.has(ev.pointerId)) { return; }
  var tap = !gestureMoved;
  removePointer(ev);
  if (tap) { selectAt(ev.clientX, ev.clientY); }
});
canvas.addEventListener('pointercancel', removePointer);
canvas.addEventListener('lostpointercapture', removePointer);

canvas.addEventListener('wheel', function (ev) {
  ev.preventDefault();
  var units = ev.deltaMode === 1 ? 16 : ev.deltaMode === 2 ? H : 1;
  zoomBy(Math.exp(-ev.deltaY * units * 0.0014));
  scheduleDraw();
}, { passive: false });

$('zoom-in').addEventListener('click', function () { zoomBy(1.25); draw(); });
$('zoom-out').addEventListener('click', function () { zoomBy(0.8); draw(); });
$('reset-view').addEventListener('click', function () {
  view = Object.assign({}, initialView);
  draw();
});

/* Move focus to the nearest point in the arrow-key direction. */
function moveFocus(dx, dy) {
  var cur = state.focus;
  if (cur < 0 || cur >= N || !positions[cur] || !visible(cur)) {
    var first = -1;
    for (var j = 0; j < N; j++) { if (positions[j] && visible(j)) { first = j; break; } }
    if (first >= 0) { state.focus = first; updateFocusLabel(); draw(); }
    return;
  }
  var origin = projected[cur];
  var best = -1, bestScore = Infinity;
  for (var i = 0; i < N; i++) {
    if (i === cur || !positions[i] || !visible(i)) { continue; }
    var point = projected[i];
    if (point.x < 0 || point.x > W || point.y < 0 || point.y > H) { continue; }
    var vx = point.x - origin.x, vy = point.y - origin.y;
    var d = Math.sqrt(vx * vx + vy * vy);
    if (d < 1) { continue; }
    /* Score a point by its alignment with the direction. */
    var dot = (vx * dx + (-vy) * dy) / d; /* Screen y increases downward. */
    if (dot <= 0.2) { continue; }
    var score = d / (dot * dot);
    if (score < bestScore) { bestScore = score; best = i; }
  }
  if (best >= 0) {
    state.focus = best;
    updateFocusLabel();
    draw();
  }
}

canvas.addEventListener('keydown', function (ev) {
  var k = ev.key;
  var direction = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[k];
  if (direction) {
    ev.preventDefault();
    if (ev.shiftKey) {
      rotate(direction[0] * 0.12, -direction[1] * 0.12);
      draw();
    } else {
      moveFocus(direction[0], direction[1]);
    }
  } else if (k === 'Enter') {
    ev.preventDefault();
    if (state.focus >= 0) { openReader(state.focus); }
  } else if (k === 'Escape') {
    closeReader();
  }
});

if (btnBack) {
  btnBack.addEventListener('click', function () {
    closeReader();
    canvas.focus();
  });
}

/* ---------- Legend and book filters ---------- */
var idIndex = {};
for (var m = 0; m < N; m++) { idIndex[paras[m].id] = m; }

var filterBtns = {};
var passageSignals = $('passage-signals');
var facetNames = {
  characters: 'Characters', actions: 'Actions', emotions: 'Emotions', motifs: 'Contexts'
};
function addKeywordRow(list, label, keywords) {
  if (!keywords || !keywords.length) { return; }
  var row = document.createElement('div');
  var title = document.createElement('dt');
  var values = document.createElement('dd');
  title.textContent = label;
  values.textContent = keywords.join(', ');
  row.append(title, values);
  list.appendChild(row);
}
function showKeywords(facets, cueLinks) {
  var container = passageSignals;
  container.textContent = '';
  var list = document.createElement('dl');
  list.className = 'keyword-list';
  Object.keys(facetNames).forEach(function (kind) {
    addKeywordRow(list, facetNames[kind], facets && facets[kind]);
  });
  addKeywordRow(list, 'Mentioned together', cueLinks);
  container.hidden = !list.childElementCount;
  if (!container.hidden) { container.appendChild(list); }
}
function syncFilters() {
  books.forEach(function (b) {
    var btn = filterBtns[b.id];
    if (btn) { btn.setAttribute('aria-pressed', String(!!state.bookOn[b.id])); }
  });
}
function ensureVisible(i) {
  if (!state.bookOn[paras[i].book]) {
    state.bookOn[paras[i].book] = true;
    syncFilters();
  }
}
function snippet(t) {
  t = (t || '').replace(/\s+/g, ' ').trim();
  return t.length > 48 ? t.slice(0, 48) + '…' : t;
}
function buildToolbar() {
  var filters = $('filters');
  books.forEach(function (b) {
    if (filters) {
      var btn = document.createElement('button');
      btn.type = 'button';
      var dot = document.createElement('span');
      dot.className = 'dot';
      dot.style.background = bookColor(b.id);
      dot.setAttribute('aria-hidden', 'true');
      btn.append(dot, b.title);
      btn.setAttribute('aria-pressed', 'true');
      btn.addEventListener('click', function () {
        state.bookOn[b.id] = !state.bookOn[b.id];
        syncFilters();
        if (state.focus >= 0) {
          if (!visible(state.focus)) { clearSelection(); }
          else if (!readerBody.hidden) { showPointPassages(state.focus); }
        }
        runSearch();
        draw();
      });
      filters.appendChild(btn);
      filterBtns[b.id] = btn;
    }
  });
}

function clearSelection() {
  state.focus = -1;
  closeReader();
}
var pointPassages = $('point-passages');
var pointCount = $('point-count');
var pointList = $('point-list');
var lastPointKey = null;
function showPointPassages(i) {
  var key = pointKey(i);
  var passages = (passagesByPoint.get(key) || []).filter(visible);
  pointPassages.hidden = passages.length < 2;
  if (key !== lastPointKey) { pointPassages.open = false; }
  lastPointKey = key;
  pointList.textContent = '';
  if (pointPassages.hidden) { return; }
  pointCount.textContent = passages.length + ' passages at this point';
  passages.forEach(function (index) {
    var row = document.createElement('li');
    var link = makeResultLink(index);
    if (index === i) { link.setAttribute('aria-current', 'true'); }
    row.appendChild(link);
    pointList.appendChild(row);
  });
}

/* ---------- Search ---------- */
var searchInput = $('search');
var resultsUl = $('results');
function jumpTo(i) {
  ensureVisible(i);
  canvas.focus({ preventScroll: true });
  openReader(i);
}
function makeResultLink(i) {
  var a = document.createElement('a');
  a.href = '#map';
  a.textContent = sourceText(paras[i]) + ' · ' + snippet(paras[i].text);
  a.addEventListener('click', function (ev) {
    ev.preventDefault();
    jumpTo(i);
  });
  return a;
}
function runSearch() {
  resultsUl.textContent = '';
  state.results = [];
  var q = searchInput.value.trim().toLowerCase();
  if (!q) { resultsUl.hidden = true; return; }
  var textMatches = [];
  var tagMatches = [];
  for (var i = 0; i < N; i++) {
    if (!visible(i)) { continue; }
    var paragraph = paras[i];
    if (paragraph.text.toLowerCase().indexOf(q) !== -1) {
      if (textMatches.length < 50) { textMatches.push(i); }
    } else if (Object.values(paragraph.signals || {}).flat().some(function (keyword) {
      return keyword.toLowerCase().indexOf(q) !== -1;
    })) {
      if (tagMatches.length < 50) { tagMatches.push(i); }
    }
  }
  state.results = textMatches.concat(tagMatches).slice(0, 50);
  state.results.forEach(function (i) {
    var li = document.createElement('li');
    li.appendChild(makeResultLink(i));
    resultsUl.appendChild(li);
  });
  if (!state.results.length) {
    var empty = document.createElement('li');
    empty.textContent = 'No passages match the current filters.';
    resultsUl.appendChild(empty);
  }
  resultsUl.hidden = false;
}
if (searchInput) {
  searchInput.addEventListener('input', runSearch);
  searchInput.addEventListener('keydown', function (ev) {
    if (ev.key === 'ArrowDown' && state.results.length) {
      ev.preventDefault();
      resultsUl.firstElementChild.firstElementChild.focus();
    }
  });
}
if (resultsUl) {
  /* Use the arrow keys to browse results and Enter to open one. */
  resultsUl.addEventListener('keydown', function (ev) {
    var links = resultsUl.querySelectorAll('a');
    var idx = -1;
    for (var i = 0; i < links.length; i++) {
      if (links[i] === document.activeElement) { idx = i; break; }
    }
    if (ev.key === 'ArrowDown' && idx >= 0 && idx < links.length - 1) {
      ev.preventDefault(); links[idx + 1].focus();
    } else if (ev.key === 'ArrowUp') {
      ev.preventDefault();
      if (idx <= 0) { searchInput.focus(); } else { links[idx - 1].focus(); }
    }
  });
}

/* ---------- Similar passages across books ---------- */
if (btnSimilar) {
  btnSimilar.addEventListener('click', function () {
    var i = state.focus;
    if (i < 0 || i >= N) { return; }
    var list = neighbors[paras[i].id] || [];
    similarList.textContent = '';
    list.forEach(function (nb) {
      var j = idIndex[nb.id];
      if (j == null) { return; }
      var li = document.createElement('li');
      li.appendChild(makeResultLink(j));
      similarList.appendChild(li);
    });
    similarList.hidden = false;
  });
}
if (similarList) {
  similarList.addEventListener('keydown', function (ev) {
    var links = similarList.querySelectorAll('a');
    var idx = -1;
    for (var i = 0; i < links.length; i++) {
      if (links[i] === document.activeElement) { idx = i; break; }
    }
    if (ev.key === 'ArrowDown' && idx >= 0 && idx < links.length - 1) {
      ev.preventDefault(); links[idx + 1].focus();
    } else if (ev.key === 'ArrowUp' && idx > 0) {
      ev.preventDefault(); links[idx - 1].focus();
    }
  });
}

/* ---------- Initialization ---------- */
var methodNote = $('method-note');
if (methodNote) {
  var projection = DATA.projection || {};
  var features = DATA.features || {};
  var reducerNames = { umap: 'UMAP', tsne: 't-SNE', pca: 'PCA' };
  var reducerName = reducerNames[projection.reducer] || '3D';
  var blend = features.blend || 0;
  var featuresLabel = blend > 0
    ? 'cues + ' + Math.round(blend * 100) + '% text'
    : 'cues only';
  methodNote.textContent = mapped.length + ' passages mapped by characters, actions, '
    + 'emotions, and contexts (' + featuresLabel + ', ' + reducerName + ' layout).';
  if (projection.knn_retention != null) {
    methodNote.textContent += ' Neighbour retention '
      + Math.round(projection.knn_retention * 100) + '%.';
  }
  if (mapped.length < N) {
    methodNote.textContent += ' Search to read the remaining ' + (N - mapped.length) + ' passages.';
  }
}
buildToolbar();
resize();
updateFocusLabel();
})();
