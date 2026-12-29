/* AI Music Coach on the Music page. Pitch is measured here, in the browser; audio is never uploaded.
   Only the per-swara scores and the typed question go to the backend, which holds the API key. */
(function () {
  "use strict";
  var API = "https://ask-book.book-ai.workers.dev/coach";
  var BEAT = { slow: 2, medium: 1.3, fast: 0.8 };
  var CLOSE = 30;      /* cents either side that count as in tune */
  var LEAD = 2.4;      /* seconds of Sa before singing starts */
  var STORE = "music-coach";

  /* Just-intonation ratios from Sa. Lower case is komal, M is tivra Ma. */
  var RATIO = { S: 1, r: 16 / 15, R: 9 / 8, g: 6 / 5, G: 5 / 4, m: 4 / 3, M: 45 / 32, P: 3 / 2, d: 8 / 5, D: 5 / 3, n: 9 / 5, N: 15 / 8 };
  var NAME = { S: "Sa", r: "komal Re", R: "Re", g: "komal Ga", G: "Ga", m: "Ma", M: "tivra Ma", P: "Pa", d: "komal Dha", D: "Dha", n: "komal Ni", N: "Ni" };
  var WORD = { sa: "S", re: "R", ga: "G", ma: "m", pa: "P", dha: "D", ni: "N" };
  var PHRASE = {
    hold: "S S S",
    sargam: "S R G m P D N S' S' N D P m G R S",
    jumps: "S G S P S D S S' S",
    alankar: "S R G R G m G m P m P D P D N D N S'",
    bhupali: "S R G P D S' S' D P G R S",
    yaman: ",N R G M D N S' S' N D P M G R S",
    desh: "S R m P N S' S' n D P m G R S",
    bhairav: "S r G m P d N S' S' N d P m G r S"
  };

  function $(id) { return document.getElementById(id); }
  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text) n.textContent = text; /* model output is only ever set as text, never HTML */
    return n;
  }
  function median(a) { return quantile(a, 0.5); }
  function quantile(a, q) {
    var s = a.slice().sort(function (x, y) { return x - y; });
    return s[Math.min(s.length - 1, Math.floor(q * s.length))];
  }
  function cents(ratio) { return 1200 * Math.log(ratio) / Math.LN2; }

  /* "Sa", "r", "Sa'", ",Ni" ... Returns null for anything it does not know. */
  function parse(text) {
    var out = [];
    var bits = text.trim().split(/[\s|-]+/).filter(Boolean);
    for (var i = 0; i < bits.length; i++) {
      var m = /^(,?)([A-Za-z]+)(['’]?)$/.exec(bits[i]);
      if (!m || (m[1] && m[3])) return null;
      var key = m[2].length === 1 ? ({ s: "S", p: "P" }[m[2]] || m[2]) : WORD[m[2].toLowerCase()];
      if (!RATIO.hasOwnProperty(key)) return null;
      var oct = m[1] ? -1 : m[3] ? 1 : 0;
      out.push({
        label: (oct < 0 ? "," : "") + key + (oct > 0 ? "'" : ""),
        name: (oct < 0 ? "low " : oct > 0 ? "high " : "") + NAME[key],
        cents: cents(RATIO[key]) + 1200 * oct
      });
    }
    return out.length && out.length <= 24 ? out : null;
  }

  /* Pitch by McLeod's normalised difference. Picks the first strong peak, so it does not jump an octave down. */
  function pitch(buf, rate) {
    var W = 1024, i, t, power = 0;
    for (i = 0; i < W; i++) power += buf[i] * buf[i];
    if (Math.sqrt(power / W) < 0.004) return 0;
    var lo = Math.floor(rate / 1000), hi = Math.min(buf.length - W - 1, Math.ceil(rate / 65));
    var nsdf = new Float32Array(hi + 1), best = 0;
    for (t = 1; t <= hi; t++) {
      var ac = 0, e = 0;
      for (i = 0; i < W; i++) { var a = buf[i], b = buf[i + t]; ac += a * b; e += a * a + b * b; }
      nsdf[t] = e ? 2 * ac / e : 0;
    }
    var peaks = [];
    t = 1;
    while (t < hi && nsdf[t] > 0) t++;   /* leave the peak at zero lag */
    for (; t < hi; t++) {
      if (t >= lo && nsdf[t] > 0 && nsdf[t] >= nsdf[t - 1] && nsdf[t] > nsdf[t + 1]) { peaks.push(t); best = Math.max(best, nsdf[t]); }
    }
    if (best < 0.85) return 0;
    for (i = 0; i < peaks.length; i++) {
      t = peaks[i];
      if (nsdf[t] < best * 0.92) continue;
      var l = nsdf[t - 1], c = nsdf[t], r = nsdf[t + 1], d = l - 2 * c + r;
      return rate / (t + (d ? 0.5 * (l - r) / d : 0));
    }
    return 0;
  }

  /* Settings and earlier scores, kept in this browser only */
  var memory = { sa: 49, tempo: "slow", scores: {} };
  try {
    var kept = JSON.parse(localStorage.getItem(STORE));
    if (kept && kept.scores) memory = kept;
  } catch (e) { /* private mode: start fresh */ }
  function remember() { try { localStorage.setItem(STORE, JSON.stringify(memory)); } catch (e) { /* not kept */ } }

  var ex = $("mc-ex"), sa = $("mc-sa"), tempo = $("mc-tempo"), own = $("mc-own"), headphones = $("mc-drone");
  var status = $("mc-status"), canvas = $("mc-canvas"), result = $("mc-result"), advice = $("mc-advice");
  var singBtn = $("mc-sing"), listenBtn = $("mc-listen"), findBtn = $("mc-find"), askBtn = $("mc-ask");
  var ctx = null, run = null, last = null, clip = null, asking = false;
  var notes = parse(PHRASE.hold), trace = [], active = -1;

  var KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  for (var k = 44; k <= 62; k++) {
    var o = el("option", "", KEYS[k % 12] + (Math.floor(k / 12) - 1));
    o.value = k;
    sa.appendChild(o);
  }
  sa.value = memory.sa;
  if (sa.selectedIndex < 0) sa.value = 49;
  tempo.value = memory.tempo;
  if (tempo.selectedIndex < 0) tempo.value = "slow";

  function saHz() { return 440 * Math.pow(2, (Number(sa.value) - 69) / 12); }
  function beat() { return BEAT[tempo.value] * (ex.value === "hold" ? 2 : 1); }
  function say(text, isError) {
    if (status.textContent !== text) status.textContent = text;
    status.classList.toggle("is-error", !!isError);
  }

  /* ---- chart ---- */
  function draw() {
    var w = canvas.clientWidth, h = canvas.clientHeight, dpr = window.devicePixelRatio || 1;
    if (!w) return;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    }
    var g = canvas.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    if (!notes) return;
    var levels = notes.map(function (n) { return n.cents; });
    var lo = Math.min.apply(null, levels) - 200, hi = Math.max.apply(null, levels) + 200;
    var step = w / notes.length;
    var Y = function (c) { return h - (Math.max(lo, Math.min(hi, c)) - lo) / (hi - lo) * h; };
    var bh = Math.max(16, Math.abs(Y(0) - Y(2 * CLOSE)));
    g.textAlign = "center"; g.textBaseline = "middle";
    g.font = "500 14px " + getComputedStyle(canvas).fontFamily;
    notes.forEach(function (n, i) {
      var y = Y(n.cents);
      g.fillStyle = i === active ? "#ffaf01" : "#3a3a45";
      g.fillRect(i * step + 1, y - bh / 2, step - 2, bh);
      g.fillStyle = "#fafaf4";
      g.fillText(n.label, i * step + step / 2, y - bh / 2 - 12);
    });
    g.strokeStyle = "#ff8e61"; g.lineWidth = 2.5; g.lineJoin = "round";
    g.beginPath();
    var prev = null;
    trace.forEach(function (p) {
      var x = p.x * step, y = Y(p.c);
      if (prev && p.x - prev.x < 0.15 && Math.abs(p.c - prev.c) < 250) g.lineTo(x, y); else g.moveTo(x, y);
      prev = p;
    });
    g.stroke();
  }

  function setNotes() {
    $("mc-own-row").hidden = ex.value !== "own";
    notes = parse(ex.value === "own" ? own.value : PHRASE[ex.value]);
    trace = []; active = -1;
    say(notes ? "" : "Type 1 to 24 swaras, such as Sa Re Ga Ma Pa.", !notes);
    draw();
  }

  /* ---- sound ---- */
  function audio() {
    if (!ctx) ctx = new (window.AudioContext || window.webkitAudioContext)();
    return ctx.resume().then(function () { return ctx; });
  }
  function tone(bus, hz, at, secs, level) {
    var g = ctx.createGain();
    g.gain.setValueAtTime(0, at);
    g.gain.linearRampToValueAtTime(level, at + 0.04);
    g.gain.setValueAtTime(level, at + Math.max(0.05, secs - 0.08));
    g.gain.linearRampToValueAtTime(0, at + secs);
    g.connect(bus);
    [1, 0.4, 0.2, 0.08].forEach(function (a, i) {
      var osc = ctx.createOscillator(), v = ctx.createGain();
      osc.frequency.value = hz * (i + 1);
      v.gain.value = a;
      osc.connect(v); v.connect(g);
      osc.start(at); osc.stop(at + secs + 0.05);
    });
  }
  /* A soft tanpura: Pa, high Sa, high Sa, Sa, each string left to ring */
  function drone(bus, at, secs) {
    var hz = saHz(), strings = [hz * 0.75, hz, hz, hz / 2];
    for (var i = 0, t = 0; t < secs; i++, t += 0.6) {
      var g = ctx.createGain(), ring = Math.min(3, secs - t);
      g.gain.setValueAtTime(0, at + t);
      g.gain.linearRampToValueAtTime(0.09, at + t + 0.03);
      g.gain.exponentialRampToValueAtTime(0.0008, at + t + ring);
      g.connect(bus);
      for (var n = 1; n <= 7; n++) {
        var osc = ctx.createOscillator(), v = ctx.createGain();
        osc.frequency.value = strings[i % 4] * n;
        v.gain.value = 1 / Math.sqrt(n) / 2;
        osc.connect(v); v.connect(g);
        osc.start(at + t); osc.stop(at + t + ring);
      }
    }
  }

  function microphone() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return Promise.reject(new Error("none"));
    /* Call processing bends and cuts long sung notes, so turn it off */
    return navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
  }
  function micProblem(e) {
    if (e && e.name === "NotAllowedError") return "The microphone is blocked. Allow it for this site in your browser, then try again.";
    if (e && e.name === "NotFoundError") return "No microphone found. Connect one and try again.";
    return "Couldn't start the microphone. Check that no other app is using it, then try again.";
  }

  /* ---- one run: listening, singing or finding Sa ---- */
  function lock(on, button) {
    [ex, sa, tempo, own, headphones, singBtn, listenBtn, findBtn].forEach(function (c) { c.disabled = on && c !== button; });
    askBtn.disabled = on || asking;
    singBtn.textContent = on && button === singBtn ? "Stop" : "Sing";
    listenBtn.textContent = on && button === listenBtn ? "Stop" : "Listen first";
    findBtn.textContent = on && button === findBtn ? "Stop" : "Find my Sa";
  }
  function begin(button) {
    var r = run = { bus: null, stream: null, recorder: null, frame: 0, over: false };
    lock(true, button);
    return r;
  }
  function end(r) {
    if (r.over) return;
    r.over = true;
    cancelAnimationFrame(r.frame);
    if (r.bus) { r.bus.gain.cancelScheduledValues(0); r.bus.gain.value = 0; r.bus.disconnect(); }
    if (r.recorder && r.recorder.state !== "inactive") r.recorder.stop();
    if (r.stream) r.stream.getTracks().forEach(function (t) { t.stop(); });
    if (run === r) { run = null; lock(false); }
    active = -1;
    draw();
  }
  function bus(r) {
    r.bus = ctx.createGain();
    r.bus.gain.value = 0.55;
    r.bus.connect(ctx.destination);
  }
  function listenIn(r) {
    var node = ctx.createAnalyser();
    node.fftSize = 2048;
    r.source = ctx.createMediaStreamSource(r.stream); /* kept on r so it is not collected mid-take */
    r.source.connect(node);
    var buf = new Float32Array(2048);
    return function () { node.getFloatTimeDomainData(buf); return pitch(buf, ctx.sampleRate); };
  }

  function listen() {
    var r = begin(listenBtn);
    trace = [];
    audio().then(function () {
      if (r.over) return;
      bus(r);
      var b = beat(), start = ctx.currentTime + 0.8, stop = start + b * notes.length;
      drone(r.bus, ctx.currentTime + 0.05, stop - ctx.currentTime);
      notes.forEach(function (n, i) { tone(r.bus, saHz() * Math.pow(2, n.cents / 1200), start + i * b, b * 0.96, 0.22); });
      (function tick() {
        var i = Math.floor((ctx.currentTime - start) / b);
        if (i >= notes.length) { say("Your turn. Press Sing."); end(r); return; }
        active = i;
        say(i < 0 ? "Listen." : "Listen: " + notes[i].name);
        draw();
        r.frame = requestAnimationFrame(tick);
      })();
    }).catch(function () { say("Couldn't play sound. Try again.", true); end(r); });
  }

  function sing() {
    var r = begin(singBtn), kind = ex.value, speed = tempo.value;
    trace = []; result.hidden = true; advice.textContent = ""; last = null;
    draw();
    say("Allow the microphone if your browser asks.");
    audio().then(microphone).then(function (stream) {
      r.stream = stream;
      if (r.over) { stream.getTracks().forEach(function (t) { t.stop(); }); return; }
      bus(r);
      var read = listenIn(r), b = beat(), start = ctx.currentTime + LEAD, total = b * notes.length;
      var heard = notes.map(function () { return []; }), frames = notes.map(function () { return 0; });
      /* Without headphones the speaker would be picked up as singing, so the sound stops before the first swara */
      drone(r.bus, ctx.currentTime + 0.05, headphones.checked ? LEAD + total : LEAD - 0.4);
      tone(r.bus, saHz(), ctx.currentTime + 0.05, LEAD - 0.6, 0.16);
      record(r, start);
      (function tick() {
        var now = (ctx.currentTime - start) / b, i = Math.floor(now);
        if (now >= notes.length) { end(r); score(r, kind, speed, heard, frames); return; }
        if (i < 0) say("Here is your Sa. Sing " + notes[0].name + " in " + Math.ceil(-now * b) + ".");
        else {
          active = i;
          say("Sing " + notes[i].name);
          var hz = read(), part = now - i, off = 0;
          if (hz) {
            /* Any octave counts: compare with the nearest one */
            off = cents(hz / saHz()) - notes[i].cents;
            off -= 1200 * Math.round(off / 1200);
            trace.push({ x: now, c: notes[i].cents + off });
          }
          /* Skip the glide into each swara and the last moment before the next */
          if (part > 0.3 && part < 0.95) { frames[i]++; if (hz) heard[i].push(off); }
        }
        draw();
        r.frame = requestAnimationFrame(tick);
      })();
    }).catch(function (e) { if (!r.over) { say(micProblem(e), true); end(r); } });
  }

  function record(r, start) {
    if (clip) { URL.revokeObjectURL(clip); clip = null; }
    if (!window.MediaRecorder) return;
    try {
      var parts = [], rec = new MediaRecorder(r.stream);
      rec.ondataavailable = function (e) { if (e.data.size) parts.push(e.data); };
      rec.onstop = function () {
        if (!last || last.run !== r || !parts.length) return;
        clip = URL.createObjectURL(new Blob(parts, { type: rec.mimeType }));
        var a = el("audio");
        a.controls = true; a.src = clip;
        var box = result.querySelector(".mc-replay");
        box.appendChild(el("p", "", "Hear your take. It isn't saved or uploaded."));
        box.appendChild(a);
      };
      setTimeout(function () { if (!r.over) rec.start(); }, Math.max(0, (start - ctx.currentTime) * 1000));
      r.recorder = rec;
    } catch (e) { /* recording is an extra; scoring works without it */ }
  }

  function score(r, kind, speed, heard, frames) {
    var rows = notes.map(function (n, i) {
      var h = heard[i];
      if (h.length < 4 || h.length < frames[i] * 0.3) return { swara: n.name, heard: false };
      return {
        swara: n.name, heard: true,
        cents: Math.round(median(h)),
        wobble: Math.round((quantile(h, 0.9) - quantile(h, 0.1)) / 2),
        in_tune: Math.round(100 * h.filter(function (c) { return Math.abs(c) <= CLOSE; }).length / h.length)
      };
    });
    var sung = rows.filter(function (r) { return r.heard; });
    if (!sung.length) { say("I couldn't hear any singing. Move closer to the microphone and try again.", true); return; }
    var total = Math.round(rows.reduce(function (s, r) { return s + (r.in_tune || 0); }, 0) / rows.length);
    /* Own phrases change, so their scores are not comparable */
    var before = kind === "own" ? [] : memory.scores[kind + ":" + speed] || [];
    last = { run: r, take: { exercise: kind, tempo: speed, score: total, notes: rows, before: before.slice(-5) } };
    if (kind !== "own") { memory.scores[kind + ":" + speed] = before.concat(total).slice(-20); remember(); }
    show(rows, total, before);
  }

  function verdict(r) {
    if (!r.heard) return "not heard";
    if (Math.abs(r.cents) > CLOSE) return Math.abs(r.cents) + " cents " + (r.cents < 0 ? "flat" : "sharp");
    return r.in_tune < 60 ? "unsteady" : "in tune";
  }
  function show(rows, total, before) {
    result.textContent = "";
    var head = el("div", "mc-score");
    head.appendChild(el("strong", "", total + "%"));
    head.appendChild(el("span", "", "in tune"));
    if (before.length) head.appendChild(el("span", "mc-best", "Last time " + before[before.length - 1] + "%. Best before this " + Math.max.apply(null, before) + "%."));
    result.appendChild(head);
    var list = el("ol", "mc-notes");
    rows.forEach(function (r) {
      var v = verdict(r), li = el("li", v === "in tune" ? "is-good" : "");
      li.appendChild(el("strong", "", r.swara));
      li.appendChild(el("span", "", v));
      list.appendChild(li);
    });
    result.appendChild(list);
    result.appendChild(el("p", "mc-key", "100 cents is one semitone. Within " + CLOSE + " cents counts as in tune."));
    result.appendChild(el("div", "mc-replay"));
    var b = el("button", "agent-btn agent-btn--primary", "Get coaching on this take");
    b.type = "button"; b.id = "mc-coach";
    b.addEventListener("click", function () { coach(""); });
    result.appendChild(b);
    result.hidden = false;
    say("Done.");
  }

  /* Works out the most natural Sa from a relaxed hum */
  function find() {
    var r = begin(findBtn);
    say("Allow the microphone if your browser asks.");
    audio().then(microphone).then(function (stream) {
      r.stream = stream;
      if (r.over) { stream.getTracks().forEach(function (t) { t.stop(); }); return; }
      var read = listenIn(r), got = [], until = ctx.currentTime + 6;
      (function tick() {
        var hz = read();
        if (hz) got.push(69 + 12 * Math.log(hz / 440) / Math.LN2);
        if (got.length >= 120 || ctx.currentTime > until) {
          end(r);
          if (got.length < 40) { say("I couldn't hear a steady note. Move closer to the microphone and try again.", true); return; }
          var m = Math.round(median(got));
          while (m < 44) m += 12;
          while (m > 62) m -= 12;
          sa.value = m; memory.sa = m; remember();
          say("Your Sa is set to " + sa.options[sa.selectedIndex].text + ". Move it up or down if high Sa or low Ni feels like a strain.");
          return;
        }
        say("Hum one relaxed, comfortable note and hold it.");
        r.frame = requestAnimationFrame(tick);
      })();
    }).catch(function (e) { if (!r.over) { say(micProblem(e), true); end(r); } });
  }

  /* ---- the AI coach ---- */
  function fail(message) { var e = new Error(message); e.shown = true; return e; }
  function coach(question) {
    if (asking) return;
    asking = true;
    askBtn.disabled = true;
    var btn = $("mc-coach");
    if (btn) btn.disabled = true;
    advice.textContent = "";
    advice.appendChild(el("p", "mc-wait", "The coach is thinking. This can take up to half a minute."));
    var body = {};
    if (question) body.question = question;
    if (last) body.take = last.take;
    var ctl = new AbortController(), timer = setTimeout(function () { ctl.abort(); }, 100000);
    fetch(API, { method: "POST", signal: ctl.signal, headers: { "content-type": "application/json" }, body: JSON.stringify(body) })
      .then(function (res) {
        return res.json().then(function (d) {
          if (!res.ok) throw fail(d.error || "Something went wrong. Try again.");
          return d;
        });
      })
      .then(function (d) { advise(d, question); })
      .catch(function (e) {
        advice.textContent = "";
        advice.appendChild(el("p", "ab-status is-error", e.shown ? e.message : e.name === "AbortError" ? "That took too long. Try again." : "Couldn't reach the coach. Check your connection and try again."));
      })
      .then(function () {
        clearTimeout(timer);
        asking = false;
        askBtn.disabled = !!run;
        if (btn) btn.disabled = false;
      });
  }
  function advise(d, question) {
    advice.textContent = "";
    advice.appendChild(el("h3", "", question || "Your coaching"));
    advice.appendChild(el("p", "", d.summary));
    if (d.strength) {
      var good = el("p");
      good.appendChild(el("strong", "", "Going well: "));
      good.appendChild(document.createTextNode(d.strength));
      advice.appendChild(good);
    }
    if (d.tips.length) {
      var ol = el("ol");
      d.tips.forEach(function (t) {
        var li = el("li");
        li.appendChild(el("strong", "", t.focus));
        li.appendChild(el("p", "", t.drill));
        ol.appendChild(li);
      });
      advice.appendChild(ol);
    }
    if (d.next_exercise && PHRASE[d.next_exercise]) {
      if (d.next_reason) advice.appendChild(el("p", "", d.next_reason));
      var label = ex.querySelector('option[value="' + d.next_exercise + '"]').textContent;
      var b = el("button", "agent-btn", "Practise next: " + label + ", " + d.next_tempo);
      b.type = "button";
      b.addEventListener("click", function () {
        if (run) return;
        ex.value = d.next_exercise; tempo.value = d.next_tempo;
        memory.tempo = tempo.value; remember();
        setNotes();
        $("coach").scrollIntoView();
        listenBtn.focus({ preventScroll: true });
      });
      advice.appendChild(b);
    }
  }

  /* ---- wiring ---- */
  function toggle(button, start) {
    button.addEventListener("click", function () {
      if (run) { end(run); say("Stopped."); return; }
      if (button !== findBtn && !notes) { setNotes(); own.focus(); return; }
      start();
    });
  }
  toggle(singBtn, sing);
  toggle(listenBtn, listen);
  toggle(findBtn, find);
  $("mc-setup").addEventListener("submit", function (e) { e.preventDefault(); });
  ex.addEventListener("change", setNotes);
  own.addEventListener("input", setNotes);
  sa.addEventListener("change", function () { memory.sa = Number(sa.value); remember(); });
  tempo.addEventListener("change", function () { memory.tempo = tempo.value; remember(); });
  $("mc-form").addEventListener("submit", function (e) {
    e.preventDefault();
    var q = $("mc-q").value.trim();
    if (q && !run) coach(q);
  });
  /* A hidden tab stops drawing, which would leave the microphone open */
  document.addEventListener("visibilitychange", function () {
    if (document.hidden && run) { end(run); say("Stopped, because you left the page."); }
  });
  window.addEventListener("pagehide", function () { if (run) end(run); });
  window.addEventListener("resize", draw);
  lock(false);
  setNotes();
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(draw);
})();
