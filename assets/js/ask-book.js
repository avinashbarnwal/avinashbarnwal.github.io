/* Ask Book (/books/): asks Claude for a book's characters and draws them as a tree.
   The visitor's own API key lives in localStorage and is sent only to api.anthropic.com.
   Never put a key in this file: the repository is public. */
(function () {
  "use strict";

  var STORE = "ask-book-key";
  var TIMEOUT_MS = 180000;

  var SYSTEM = [
    "You map the characters of books for readers. The user names a book or asks about its characters.",
    "Return the characters as a tree. Each character has one parent_id, or null for the head of a branch.",
    "Choose the parent by the closest family tie first (parent, spouse, sibling), then by household, group or allegiance.",
    "relation says how the character relates to that parent, such as 'daughter' or 'business partner'. For the head of a branch, relation is an empty string.",
    "role is one plain sentence of at most 15 words about who the character is.",
    "Put important ties the tree cannot show, such as romances and rivalries across branches, in links. Skip ties the tree already shows. label names the tie for both people, such as 'grandmother and grandson' or 'old rivals'.",
    "Include the characters that matter, at most 30. If the user asks about some of them, include only those.",
    "Do not reveal deaths, twists or endings.",
    "For nonfiction, use the real people who feature in the book, with status ok.",
    "Use status unknown_book when you do not recognise the book or are not confident who is in it. Never invent characters.",
    "Use status no_characters when the book has no people to map, and not_a_book when the request is not about a book.",
    "For any status except ok, leave characters and links empty and explain in summary.",
    "summary is one or two sentences that answer the user. Use an empty string for an unknown title or author."
  ].join("\n");

  var str = { type: "string" };
  function obj(props) {
    return { type: "object", properties: props, required: Object.keys(props), additionalProperties: false };
  }
  var SCHEMA = obj({
    status: { type: "string", enum: ["ok", "unknown_book", "no_characters", "not_a_book"] },
    title: str,
    author: str,
    summary: str,
    characters: { type: "array", items: obj({
      id: str, name: str, parent_id: { anyOf: [str, { type: "null" }] }, relation: str, role: str
    }) },
    links: { type: "array", items: obj({ from_id: str, to_id: str, label: str }) }
  });

  function $(id) { return document.getElementById(id); }
  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text) n.textContent = text; /* model output is only ever set as text, never HTML */
    return n;
  }

  /* Private browsing can block localStorage; the key then lasts until the page closes. */
  var memoryKey = "";
  function getKey() { try { return localStorage.getItem(STORE) || memoryKey; } catch (e) { return memoryKey; } }
  function setKey(k) {
    memoryKey = k;
    try { if (k) localStorage.setItem(STORE, k); else localStorage.removeItem(STORE); } catch (e) { /* kept in memory */ }
  }

  function fail(message, badKey) {
    var e = new Error(message);
    e.shown = true;
    e.badKey = !!badKey;
    return e;
  }

  function httpError(status) {
    if (status === 401) return fail("Claude didn't accept that API key. Check it and save it again.", true);
    if (status === 402) return fail("This Claude account has a billing problem. Check its credit in the Claude Console.");
    if (status === 403) return fail("This API key isn't allowed to use the model. Check its permissions in the Claude Console.");
    if (status === 429) return fail("This key has reached its rate or spending limit. Wait a minute and try again.");
    if (status >= 500) return fail("Claude is busy right now. Try again in a minute.");
    return fail("Claude couldn't process the request (error " + status + "). Check the account's credit and data retention settings in the Claude Console.");
  }

  function ask(question, key) {
    var ctl = new AbortController();
    var timer = setTimeout(function () { ctl.abort(); }, TIMEOUT_MS);
    return fetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      signal: ctl.signal,
      headers: {
        "content-type": "application/json",
        "x-api-key": key,
        "anthropic-version": "2026-10-21",
        "anthropic-beta": "server-side-fallback-2026-07-01",
        "anthropic-dangerous-direct-browser-access": "true"
      },
      body: JSON.stringify({
        model: "claude-opus-5-6",
        max_tokens: 16000,
        fallbacks: "default",
        output_config: { effort: "medium", format: { type: "json_schema", schema: SCHEMA } },
        system: SYSTEM,
        messages: [{ role: "user", content: question }]
      })
    }).then(function (res) {
      if (!res.ok) throw httpError(res.status);
      return res.json();
    }).then(function (msg) {
      if (msg.stop_reason === "refusal") throw fail("Claude declined to answer that one. Try another book.");
      if (msg.stop_reason === "max_tokens") throw fail("That cast is too large for one tree. Ask about one family or group in the book.");
      if (msg.stop_reason !== "end_turn") throw fail("The answer came back incomplete. Try again.");
      var texts = (msg.content || []).filter(function (b) { return b.type === "text"; });
      try { return JSON.parse(texts[texts.length - 1].text); }
      catch (e) { throw fail("The answer came back incomplete. Try again."); }
    }).catch(function (e) {
      if (e.shown) throw e;
      if (e.name === "AbortError") throw fail("Claude took too long to answer. Try again.");
      throw fail("Couldn't reach Claude. Check your connection, or any blocker that stops api.anthropic.com.");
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

  var form = $("ab-form"), keyForm = $("ab-key"), status = $("ab-status"), go = $("ab-go"), busy = false;

  function say(text, isError) {
    status.textContent = text;
    status.classList.toggle("is-error", !!isError);
  }
  function showKey(open) {
    keyForm.hidden = !open;
    $("ab-forget").hidden = open || !getKey();
  }

  function run() {
    var q = $("ab-q").value.trim();
    if (!q || busy) return;
    if (!getKey()) {
      showKey(true);
      say("Add your API key to draw this tree.");
      $("ab-key-in").focus();
      return;
    }
    busy = true;
    go.disabled = true;
    $("ab-out").textContent = "";
    say("Mapping the characters. This can take up to a minute.");
    ask(q, getKey()).then(function (data) {
      var n = draw(data);
      say(n ? n + (n === 1 ? " character" : " characters") : "No tree for this one.");
    }).catch(function (e) {
      say(e.shown ? e.message : "Something went wrong drawing the tree. Try again.", true);
      if (e.badKey) { setKey(""); showKey(true); $("ab-key-in").focus(); }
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
  keyForm.addEventListener("submit", function (e) {
    e.preventDefault();
    var k = $("ab-key-in").value.trim();
    if (!/^sk-ant-\S+$/.test(k)) { say("That doesn't look like a Claude API key. It should start with sk-ant-.", true); return; }
    setKey(k);
    $("ab-key-in").value = "";
    showKey(false);
    say("Key saved in this browser.");
    run();
  });
  $("ab-forget").querySelector("button").addEventListener("click", function () {
    setKey("");
    showKey(false);
    say("Key removed from this browser.");
  });
  showKey(false);
})();
