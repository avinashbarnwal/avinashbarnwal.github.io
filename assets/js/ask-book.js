/* Ask Book (/books/): sends the question to the Ask Book backend and draws the answer as a tree.
   The backend holds the Claude API key. Never put a key in this file: the repository is public. */
(function () {
  "use strict";

  var API = "https://ask-book.book-ai.workers.dev/";
  var TIMEOUT_MS = 120000;

  function $(id) { return document.getElementById(id); }
  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text) n.textContent = text; /* model output is only ever set as text, never HTML */
    return n;
  }

  function fail(message) {
    var e = new Error(message);
    e.shown = true;
    return e;
  }

  function ask(question) {
    var ctl = new AbortController();
    var timer = setTimeout(function () { ctl.abort(); }, TIMEOUT_MS);
    return fetch(API, {
      method: "POST",
      signal: ctl.signal,
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question: question })
    }).then(function (res) {
      return res.json().then(function (body) {
        if (!res.ok) throw fail(body.error || "Something went wrong. Try again.");
        return body;
      });
    }).catch(function (e) {
      if (e.shown) throw e;
      if (e.name === "AbortError") throw fail("That took too long to answer. Try again.");
      throw fail("Couldn't reach Ask Book. Check your connection and try again.");
    }).finally(function () { clearTimeout(timer); });
  }

  /* Turns the flat list into branches. A missing parent or a loop starts a new branch, so nobody is lost. */
  function branches(list) {
    var byId = {}, roots = [];
    list.forEach(function (c) { if (!byId["$" + c.id]) byId["$" + c.id] = { c: c, up: null, kids: [] }; });
    var nodes = Object.keys(byId).map(function (k) { return byId[k]; });
    nodes.forEach(function (n) {
      var p = n.c.parent_id === null ? null : byId["$" + n.c.parent_id];
      for (var a = p; a; a = a.up) if (a === n) { p = null; break; }
      if (p) { n.up = p; p.kids.push(n); } else roots.push(n);
    });
    return { roots: roots, byId: byId };
  }

  var SVG = "http://www.w3.org/2000/svg";
  var FAMILY = 6; /* branch colours defined in _books.scss */
  var NODE_MIN = 172, GAP = 44, EDGES = 100; /* widths in _books.scss */
  var view = null; /* the map on screen */

  function initials(name) {
    var words = name.replace(/\(.*?\)/g, "").split(/[\s.-]+/).filter(function (w) {
      return w && !/^(mr|mrs|ms|miss|dr|sir|lady|lord|the|de|of|and)$/i.test(w);
    });
    if (!words.length) words = [name];
    var last = words.length > 1 ? words[words.length - 1] : "";
    return (Array.from(words[0])[0] + (last ? Array.from(last)[0] : "")).toUpperCase();
  }

  function size(n) { return n.kids.reduce(function (sum, k) { return sum + size(k); }, 1); }

  /* A colour per branch. A family that fills most of the tree is split, so its larger lines differ too. */
  function colour(roots, total) {
    var next = 0;
    (function paint(list, inherited) {
      list.forEach(function (n) {
        n.family = inherited === null || size(n) >= 4 ? next++ % FAMILY : inherited;
        var split = size(n) > total / 2;
        if (split) paint(n.kids, n.family);
        else (function same(k) { k.kids.forEach(function (c) { c.family = n.family; same(c); }); })(n);
      });
    })(roots, null);
  }

  function drawNode(n, depth) {
    var family = n.family;
    n.depth = depth;
    var li = el("li");
    var b = el("button", "ab-node");
    b.type = "button";
    b.style.setProperty("--d", depth);
    b.setAttribute("aria-pressed", "false");
    var face = el("span", "ab-face", initials(n.c.name));
    face.setAttribute("aria-hidden", "true");
    b.appendChild(face);
    var text = el("span", "ab-node__text");
    text.appendChild(el("strong", "", n.c.name));
    if (n.up && n.c.relation) text.appendChild(el("span", "ab-node__rel", n.c.relation));
    if (n.c.role) text.appendChild(el("span", "ab-node__role", n.c.role));
    b.appendChild(text);
    b.addEventListener("click", function () { select(n); });
    n.box = b;
    n.face = face;
    li.className = "ab-f" + family;
    li.appendChild(b);
    if (n.kids.length) {
      var ul = el("ul");
      n.kids.forEach(function (k) { ul.appendChild(drawNode(k, depth + 1)); });
      li.appendChild(ul);
    }
    return li;
  }

  function path(d, cls) {
    var p = document.createElementNS(SVG, "path");
    p.setAttribute("d", d);
    p.setAttribute("class", cls);
    return p;
  }

  /* The browser lays out the nested lists; the branches are then drawn between the measured boxes. */
  function layout() {
    if (!view) return;
    var map = view.map, svg = view.svg;
    /* Deep trees may use the page margins; if that is still too narrow, the tree runs downwards. */
    var need = EDGES + view.depth * (NODE_MIN + GAP);
    var column = view.room.parentNode.clientWidth;
    var most = document.documentElement.clientWidth - 48;
    var wide = need > column && need <= most;
    view.stack = need > column && !wide;
    var width = Math.min(most, need + view.depth * 16);
    view.room.style.width = wide ? width + "px" : "";
    view.room.style.marginLeft = wide ? (column - width) / 2 + "px" : "";
    map.classList.toggle("is-stack", view.stack);
    var o = map.getBoundingClientRect();
    svg.setAttribute("width", o.width);
    svg.setAttribute("height", o.height);
    svg.textContent = "";
    function at(node) {
      var r = node.getBoundingClientRect();
      return { l: r.left - o.left, r: r.right - o.left, t: r.top - o.top, b: r.bottom - o.top, x: (r.left + r.right) / 2 - o.left, y: (r.top + r.bottom) / 2 - o.top };
    }
    var spine = at(view.spine);
    view.nodes.forEach(function (n) {
      var d;
      if (view.stack) {
        var c = at(n.face), a = n.up ? at(n.up.box) : spine, x = a.l + 14;
        d = "M" + x + " " + (a.b - (n.up ? 10 : 0)) + "V" + (c.y - 8) + "Q" + x + " " + c.y + " " + (x + 8) + " " + c.y + "H" + c.l;
      } else {
        var k = at(n.box), p = n.up ? at(n.up.box) : { r: spine.r, y: k.y };
        var mid = (k.l - p.r) * 0.55;
        d = "M" + p.r + " " + p.y + "C" + (p.r + mid) + " " + p.y + " " + (k.l - mid) + " " + k.y + " " + k.l + " " + k.y;
      }
      n.line = path(d, "ab-branch ab-f" + n.family + " ab-w" + Math.min(n.depth, 3));
      n.line.setAttribute("pathLength", "1");
      n.line.style.setProperty("--d", n.depth);
      svg.appendChild(n.line);
    });
    view.at = at;
    mark();
  }

  /* Shows the chosen character: their line back to the book, and dashed curves to their other ties. */
  function mark() {
    var s = view.selected;
    view.svg.querySelectorAll(".ab-tie").forEach(function (t) { t.remove(); });
    view.nodes.forEach(function (n) {
      n.box.setAttribute("aria-pressed", n === s ? "true" : "false");
      n.box.classList.remove("is-tied");
      n.line.classList.remove("is-on");
    });
    for (var a = s; a; a = a.up) a.line.classList.add("is-on");
    view.links.forEach(function (l) {
      if (l.a !== s && l.b !== s) return;
      var other = l.a === s ? l.b : l.a;
      other.box.classList.add("is-tied");
      if (view.stack || other === s) return;
      var p = view.at(s.box), q = view.at(other.box);
      var out = Math.min(Math.max(p.r, q.r) + 46, view.map.clientWidth - 6);
      view.svg.appendChild(path("M" + p.r + " " + p.y + "C" + out + " " + p.y + " " + out + " " + q.y + " " + q.r + " " + q.y, "ab-tie"));
    });
  }

  function select(n) {
    view.selected = n;
    mark();
    var card = view.card;
    card.textContent = "";
    card.className = "ab-card ab-f" + n.family;
    var face = el("span", "ab-face", initials(n.c.name));
    face.setAttribute("aria-hidden", "true");
    card.appendChild(face);
    var text = el("div");
    var name = el("p", "ab-card__name");
    name.appendChild(el("strong", "", n.c.name));
    if (n.up && n.c.relation) name.appendChild(el("span", "", n.c.relation + " \u00b7 " + n.up.c.name));
    text.appendChild(name);
    if (n.c.role) text.appendChild(el("p", "", n.c.role));
    var ties = view.links.filter(function (l) { return l.a === n || l.b === n; });
    if (ties.length) {
      var ul = el("ul");
      ties.forEach(function (l) {
        var li = el("li");
        li.appendChild(el("strong", "", (l.a === n ? l.b : l.a).c.name + ":"));
        li.appendChild(document.createTextNode(" " + l.label));
        ul.appendChild(li);
      });
      text.appendChild(ul);
    }
    card.appendChild(text);
  }

  function draw(data) {
    var out = $("ab-out");
    out.textContent = "";
    view = null;
    if (data.title) {
      var h = el("h3", "ab-title", data.title);
      if (data.author) h.appendChild(el("span", "", data.author));
      out.appendChild(h);
    }
    if (data.summary) out.appendChild(el("p", "ab-summary", data.summary));
    if (data.status !== "ok" || !data.characters.length) return 0;

    var t = branches(data.characters);
    var nodes = Object.keys(t.byId).map(function (k) { return t.byId[k]; });
    t.roots.sort(function (a, b) { return size(b) - size(a); });

    colour(t.roots, nodes.length);

    var room = el("div", "ab-room");
    var map = el("div", "ab-map");
    var svg = document.createElementNS(SVG, "svg");
    svg.setAttribute("aria-hidden", "true");
    map.appendChild(svg);
    var spine = el("div", "ab-spine");
    spine.setAttribute("aria-hidden", "true");
    spine.appendChild(el("span", "", data.title || "The book"));
    map.appendChild(spine);
    var tree = el("ul", "ab-tree");
    t.roots.forEach(function (r) { tree.appendChild(drawNode(r, 0)); });
    map.appendChild(tree);
    room.appendChild(map);
    var card = el("div", "ab-card");
    card.setAttribute("aria-live", "polite");
    room.appendChild(card);
    out.appendChild(room);

    var links = data.links.map(function (l) {
      return { a: t.byId["$" + l.from_id], b: t.byId["$" + l.to_id], label: l.label };
    }).filter(function (l) { return l.a && l.b; });
    view = { room: room, map: map, svg: svg, spine: spine, card: card, nodes: nodes, links: links,
      depth: Math.max.apply(null, nodes.map(function (n) { return n.depth; })) + 1, selected: t.roots[0] };
    map.style.setProperty("--cols", view.depth);
    layout();
    select(t.roots[0]);

    if (links.length) {
      var more = el("div", "ab-ties");
      more.appendChild(el("h4", "", "Other ties"));
      var ul = el("ul");
      links.forEach(function (l) {
        var li = el("li");
        li.appendChild(el("strong", "", l.a.c.name + " and " + l.b.c.name + ":"));
        li.appendChild(document.createTextNode(" " + l.label));
        ul.appendChild(li);
      });
      more.appendChild(ul);
      room.appendChild(more);
    }
    out.appendChild(el("p", "ab-note", "Written by Claude from memory, so check details against the book."));
    return nodes.length;
  }

  var redraw = 0;
  window.addEventListener("resize", function () {
    cancelAnimationFrame(redraw);
    redraw = requestAnimationFrame(function () {
      if (view) { view.map.classList.add("is-still"); layout(); }
    });
  });

  var form = $("ab-form"), status = $("ab-status"), go = $("ab-go"), busy = false;

  function say(text, isError) {
    status.textContent = text;
    status.classList.toggle("is-error", !!isError);
  }
  function run() {
    var q = $("ab-q").value.trim();
    if (!q || busy) return;
    busy = true;
    go.disabled = true;
    $("ab-out").textContent = "";
    say("Mapping the characters. This can take up to a minute.");
    ask(q).then(function (data) {
      var n = draw(data);
      say(n ? n + (n === 1 ? " character" : " characters") : "No tree for this one.");
    }).catch(function (e) {
      say(e.shown ? e.message : "Something went wrong drawing the tree. Try again.", true);
    }).then(function () { busy = false; go.disabled = false; });
  }

  form.addEventListener("submit", function (e) { e.preventDefault(); run(); });
  form.querySelectorAll("[data-ask]").forEach(function (b) {
    b.addEventListener("click", function () {
      if (busy) return;
      $("ab-q").value = b.getAttribute("data-ask");
      run();
    });
  });
})();
