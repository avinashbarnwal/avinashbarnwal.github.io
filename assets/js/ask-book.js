/* Ask Book (/books/): sends the question to the Ask Book backend and draws the answer as a tree.
   The backend holds the Claude API key. Never put a key in this file: the repository is public. */
(function () {
  "use strict";

  var API = "https://ask-book.SUBDOMAIN.workers.dev/";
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

  function drawNode(n) {
    var li = el("li");
    var box = el("div", "ab-node");
    var head = el("p", "ab-node__name");
    head.appendChild(el("strong", "", n.c.name));
    if (n.up && n.c.relation) head.appendChild(el("span", "", n.c.relation));
    box.appendChild(head);
    if (n.c.role) box.appendChild(el("p", "ab-node__role", n.c.role));
    li.appendChild(box);
    if (n.kids.length) {
      var ul = el("ul");
      n.kids.forEach(function (k) { ul.appendChild(drawNode(k)); });
      li.appendChild(ul);
    }
    return li;
  }

  function draw(data) {
    var out = $("ab-out");
    out.textContent = "";
    if (data.title) {
      var h = el("h3", "ab-title", data.title);
      if (data.author) h.appendChild(el("span", "", data.author));
      out.appendChild(h);
    }
    if (data.summary) out.appendChild(el("p", "ab-summary", data.summary));
    if (data.status !== "ok" || !data.characters.length) return 0;

    var t = branches(data.characters);
    var wrap = el("div", "ab-trees");
    t.roots.sort(function (a, b) { return b.kids.length - a.kids.length; });
    t.roots.forEach(function (r) {
      var ul = el("ul", "ab-tree");
      ul.appendChild(drawNode(r));
      wrap.appendChild(ul);
    });
    out.appendChild(wrap);

    var links = data.links.filter(function (l) { return t.byId["$" + l.from_id] && t.byId["$" + l.to_id]; });
    if (links.length) {
      out.appendChild(el("h4", "ab-links-h", "Other ties"));
      var dl = el("ul", "ab-links");
      links.forEach(function (l) {
        var li = el("li");
        li.appendChild(el("strong", "", t.byId["$" + l.from_id].c.name + " and " + t.byId["$" + l.to_id].c.name + ":"));
        li.appendChild(document.createTextNode(" " + l.label));
        dl.appendChild(li);
      });
      out.appendChild(dl);
    }
    out.appendChild(el("p", "ab-note", "Written by Claude from memory, so check details against the book."));
    return Object.keys(t.byId).length;
  }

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
