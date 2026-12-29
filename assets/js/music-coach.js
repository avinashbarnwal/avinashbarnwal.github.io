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
  function pitch(buf, rate, W) {
    var i, t, power = 0;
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
  var memory = { sa: 49, tempo: "slow", scores: {}, songs: {} };
  try {
    var kept = JSON.parse(localStorage.getItem(STORE));
    if (kept && kept.scores) memory = kept;
    if (!memory.songs) memory.songs = {};
  } catch (e) { /* private mode: start fresh */ }
  function remember() { try { localStorage.setItem(STORE, JSON.stringify(memory)); } catch (e) { /* not kept */ } }

  var ex = $("mc-ex"), sa = $("mc-sa"), tempo = $("mc-tempo"), own = $("mc-own"), headphones = $("mc-drone");
  var status = $("mc-status"), canvas = $("mc-canvas"), result = $("mc-result"), advice = $("mc-advice");
  var singBtn = $("mc-sing"), listenBtn = $("mc-listen"), findBtn = $("mc-find"), askBtn = $("mc-ask");
  var recBtn = $("sg-rec"), pickBtn = $("sg-pick"), guideIn = $("sg-guide");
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
    [ex, sa, tempo, own, headphones, singBtn, listenBtn, findBtn, recBtn, pickBtn, guideIn].forEach(function (c) { c.disabled = on && c !== button; });
    askBtn.disabled = on || asking;
    singBtn.textContent = on && button === singBtn ? "Stop" : "Sing";
    listenBtn.textContent = on && button === listenBtn ? "Stop" : "Listen first";
    recBtn.textContent = on && button === recBtn ? "Stop and check my singing" : "Record my song";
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
    return function () { node.getFloatTimeDomainData(buf); return pitch(buf, ctx.sampleRate, 1024); };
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
    b.addEventListener("click", function () { coach("", advice, b); });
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
  function coach(question, box, btn) {
    if (asking) return;
    asking = true;
    askBtn.disabled = true;
    if (btn) btn.disabled = true;
    box.textContent = "";
    box.appendChild(el("p", "mc-wait", "The coach is thinking. This can take up to half a minute."));
    var body = {};
    if (question) body.question = question;
    if (last && last.take) body.take = last.take;
    if (last && last.song) body.song = last.song;
    var ctl = new AbortController(), timer = setTimeout(function () { ctl.abort(); }, 100000);
    fetch(API, { method: "POST", signal: ctl.signal, headers: { "content-type": "application/json" }, body: JSON.stringify(body) })
      .then(function (res) {
        return res.json().then(function (d) {
          if (!res.ok) throw fail(d.error || "Something went wrong. Try again.");
          return d;
        });
      })
      .then(function (d) { advise(d, question, box); })
      .catch(function (e) {
        box.textContent = "";
        box.appendChild(el("p", "ab-status is-error", e.shown ? e.message : e.name === "AbortError" ? "That took too long. Try again." : "Couldn't reach the coach. Check your connection and try again."));
      })
      .then(function () {
        clearTimeout(timer);
        asking = false;
        askBtn.disabled = !!run;
        if (btn) btn.disabled = false;
      });
  }
  function advise(d, question, box) {
    box.textContent = "";
    box.appendChild(el("h4", "", question || "Your coaching"));
    box.appendChild(el("p", "", d.summary));
    if (d.strength) {
      var good = el("p");
      good.appendChild(el("strong", "", "Going well: "));
      good.appendChild(document.createTextNode(d.strength));
      box.appendChild(good);
    }
    if (d.tips.length) {
      var ol = el("ol");
      d.tips.forEach(function (t) {
        var li = el("li");
        li.appendChild(el("strong", "", t.focus));
        li.appendChild(el("p", "", t.drill));
        ol.appendChild(li);
      });
      box.appendChild(ol);
    }
    if (d.next_exercise && PHRASE[d.next_exercise]) {
      if (d.next_reason) box.appendChild(el("p", "", d.next_reason));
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
      box.appendChild(b);
    }
  }

  /* ---- singing a song ---- */
  var MAX = 240;       /* seconds */
  var RATE = 32000;    /* recordings are decoded at this rate, and halved for pitch */
  var HOP = 0.025;     /* seconds between pitch readings */
  var songBox = $("sg-result"), songAdvice = $("sg-advice"), songStatus = $("sg-status");

  function tell(text, isError) {
    if (songStatus.textContent !== text) songStatus.textContent = text;
    songStatus.classList.toggle("is-error", !!isError);
  }
  function clock(s) { s = Math.floor(s); return Math.floor(s / 60) + ":" + ("0" + s % 60).slice(-2); }

  function decode(blob, what) {
    if (blob.size > 60e6) return Promise.reject(fail(what + " is too big. Use one of up to 4 minutes."));
    return blob.arrayBuffer().then(function (data) {
      var off = new (window.OfflineAudioContext || window.webkitOfflineAudioContext)(1, 1, RATE);
      return new Promise(function (ok, no) {
        var p = off.decodeAudioData(data, ok, no); /* callbacks for older Safari; newer browsers also return a promise */
        if (p && p.catch) p.catch(no);
      });
    }).catch(function () { throw fail(what + " couldn't be read. Try an MP3, M4A or WAV file."); }).then(function (a) {
      if (a.duration > MAX + 5) throw fail(what + " is longer than 4 minutes. Trim it to one part of the song.");
      var mono = a.getChannelData(0).slice();
      for (var c = 1; c < a.numberOfChannels; c++) { var d = a.getChannelData(c); for (var i = 0; i < mono.length; i++) mono[i] += d[i]; }
      if (a.numberOfChannels > 1) for (i = 0; i < mono.length; i++) mono[i] /= a.numberOfChannels;
      return mono;
    });
  }

  /* Pitch in cents every HOP seconds, NaN where there is no clear note. Works in slices so the page stays responsive. */
  function track(pcm, label) {
    var half = new Float32Array(pcm.length >> 1), peak = 0, i;
    for (i = 0; i < half.length; i++) { half[i] = (pcm[2 * i] + pcm[2 * i + 1]) / 2; peak = Math.max(peak, Math.abs(half[i])); }
    if (peak > 0.001) for (i = 0; i < half.length; i++) half[i] *= 0.5 / peak; /* quiet recordings count too */
    var rate = RATE / 2, step = Math.round(HOP * rate), span = 800;
    var n = Math.max(0, Math.floor((half.length - span) / step)), out = new Float32Array(n), at = 0;
    return new Promise(function (ok) {
      (function slice() {
        var until = performance.now() + 30;
        while (at < n && performance.now() < until) {
          var hz = pitch(half.subarray(at * step, at * step + span), rate, 512);
          out[at++] = hz ? cents(hz / 440) : NaN;
        }
        if (at < n) { tell(label + " " + Math.round(100 * at / n) + "%"); setTimeout(slice, 0); return; }
        /* A lone reading far from both neighbours is a tracking slip */
        for (var j = 1; j < n - 1; j++) if (Math.abs(out[j] - out[j - 1]) > 300 && Math.abs(out[j] - out[j + 1]) > 300) out[j] = NaN;
        ok(out);
      })();
    });
  }

  /* Held notes: at least a quarter of a second near one pitch. Notes are split on a smoothed line,
     so a wide wobble stays one note, and then measured on the real one. */
  function heldNotes(t) {
    var found = [], i, j, min = Math.round(0.25 / HOP), smooth = new Float32Array(t.length).fill(NaN);
    for (i = 0; i < t.length; i++) {
      if (isNaN(t[i])) continue;
      var win = [t[i]];
      for (j = 1; j <= 8 && !isNaN(t[i - j]) && !isNaN(t[i + j]) && i - j >= 0 && i + j < t.length; j++) win.push(t[i - j], t[i + j]);
      smooth[i] = median(win);
    }
    i = 0;
    while (i < t.length) {
      if (isNaN(t[i])) { i++; continue; }
      var got = [t[i]], mid = smooth[i], line = [mid];
      j = i + 1;
      /* A quick step is the same note sung again, so it starts a new one */
      while (j < t.length && Math.abs(smooth[j] - mid) < 65 && !(j - i > 3 && Math.abs(smooth[j] - smooth[j - 3]) > 45)) { got.push(t[j]); line.push(smooth[j]); mid = median(line.slice(-12)); j++; }
      if (got.length < min) { i++; continue; }
      var trim = Math.max(1, Math.min(4, Math.floor(got.length / 8))), core = got.slice(trim, -trim), calm = line.slice(trim, -trim);
      var edge = Math.max(2, Math.floor(calm.length / 4)), slope = median(calm.slice(-edge)) - median(calm.slice(0, edge));
      var flat = core.map(function (c, k) { return c - slope * k / core.length; });
      found.push({ from: i, to: j, at: i * HOP, secs: got.length * HOP, c: median(core), slope: slope, wobble: (quantile(flat, 0.9) - quantile(flat, 0.1)) / 2 });
      i = j;
    }
    return found;
  }

  /* The singer's own tuning near a moment: where held notes fall between semitones, as a circular mean */
  function tuning(held, at, reach) {
    var x = 0, y = 0;
    held.forEach(function (n) {
      if (Math.abs(n.at - at) > reach) return;
      var a = n.c / 100 * 2 * Math.PI, w = Math.min(n.secs, 1.5);
      x += w * Math.cos(a); y += w * Math.sin(a);
    });
    return Math.atan2(y, x) / (2 * Math.PI) * 100;
  }
  function near(c) { return c - 100 * Math.round(c / 100); }

  /* Lines the take up with the guide (dynamic time warping), finding the change of key on the way.
     Returns, for each take reading, how far it is from the guide in cents. */
  function follow(take, guide) {
    function voiced(t) {
      var o = [];
      for (var i = 0; i + 1 < t.length; i += 2) if (!isNaN(t[i])) o.push({ i: i, c: t[i] });
      return o;
    }
    var a = voiced(take), b = voiced(guide), n = a.length, m = b.length;
    var shift = median(a.map(function (p) { return p.c; })) - median(b.map(function (p) { return p.c; }));
    function align(shift) {
      var dir = new Uint8Array(n * m), prev = new Float32Array(m), row = new Float32Array(m), i, j;
      for (i = 0; i < n; i++) {
        for (j = 0; j < m; j++) {
          var cost = Math.min(300, Math.abs(a[i].c - b[j].c - shift));
          var d = i && j ? prev[j - 1] : i || j ? Infinity : 0, u = i ? prev[j] + 8 : Infinity, l = j ? row[j - 1] + 8 : Infinity;
          if (d <= u && d <= l) { row[j] = d + cost; dir[i * m + j] = 0; }
          else if (u <= l) { row[j] = u + cost; dir[i * m + j] = 1; }
          else { row[j] = l + cost; dir[i * m + j] = 2; }
        }
        var swap = prev; prev = row; row = swap;
      }
      var path = []; i = n - 1; j = m - 1;
      while (i >= 0 && j >= 0) {
        path.push([i, j]);
        var k = dir[i * m + j];
        if (k !== 2) i--;
        if (k !== 1) j--;
      }
      return { path: path, cost: prev[m - 1] / path.length };
    }
    var best = null;
    /* The middle pitches can differ by a few semitones if notes were held longer, so try nearby keys too */
    [0, -200, 200].forEach(function (nudge) {
      var s = shift + nudge, r;
      for (var pass = 0; pass < 3; pass++) {
        r = align(s);
        var next = median(r.path.map(function (p) { return a[p[0]].c - b[p[1]].c; }));
        if (Math.abs(next - s) < 3) break;
        s = next;
      }
      if (!best || r.cost < best.cost) best = { path: r.path, cost: r.cost, shift: s };
    });
    var off = new Float32Array(take.length).fill(NaN), line = new Float32Array(take.length).fill(NaN), seen = {};
    best.path.forEach(function (p) { (seen[a[p[0]].i] = seen[a[p[0]].i] || []).push(b[p[1]].c + best.shift); });
    Object.keys(seen).forEach(function (i) {
      line[i] = median(seen[i]);
      off[i] = take[i] - line[i];
    });
    return { off: off, line: line };
  }

  var WHY = {
    flat: "flat", sharp: "sharp", between: "between two notes", unsteady: "unsteady",
    sagging: "sinks while you hold it", rising: "rises while you hold it", off_melody: "not the note in the guide"
  };

  function judge(t, guide) {
    var held = heldNotes(t), heldSecs = held.reduce(function (s, n) { return s + n.secs; }, 0);
    if (held.length < 5 || heldSecs < 3) throw fail("I couldn't hear enough clear singing. Sing a longer part, closer to the microphone and without backing music.");
    var g = guide ? follow(t, guide) : null, missed = 0, matched = 0, compared = 0, moments = [];
    held.forEach(function (n) {
      var off = near(n.c - tuning(held, n.at, 12));
      missed += Math.abs(off) * n.secs;
      if (g) {
        var d = [];
        for (var i = n.from; i < n.to; i++) if (!isNaN(g.off[i])) d.push(g.off[i]);
        if (d.length) {
          off = median(d);
          compared += n.secs;
          if (Math.abs(off) <= 60) matched += n.secs;
        }
      }
      var size = Math.abs(off), kind = null, by = off;
      if (g && size > 70) kind = "off_melody";
      else if (!g && size > 42) kind = "between";
      else if (size > 25) kind = off < 0 ? "flat" : "sharp";
      var weight = kind ? Math.min(size, 150) : 0;
      if (n.secs >= 0.5 && n.wobble > 35 && kind !== "off_melody") { kind = "unsteady"; by = n.wobble; weight = n.wobble; }
      if (n.secs >= 0.6 && Math.abs(n.slope) > 30 && Math.abs(n.slope) > n.wobble && kind !== "off_melody") { kind = n.slope < 0 ? "sagging" : "rising"; by = n.slope; weight = Math.abs(by); }
      n.kind = kind;
      if (kind) moments.push({ at: n.at, secs: n.secs, kind: kind, cents: Math.round(by), weight: weight * Math.min(n.secs, 1.5) });
    });
    moments.sort(function (a, b) { return b.weight - a.weight; });
    /* Spread them out: one per two seconds */
    var top = [];
    moments.forEach(function (m) { if (top.length < 6 && top.every(function (o) { return Math.abs(o.at - m.at) > 2; })) top.push(m); });
    top.sort(function (a, b) { return a.at - b.at; });

    /* Drift: follow the tuning in small steps, so it can pass a whole semitone */
    var first = held[0].at, end = held[held.length - 1].at, drift = 0;
    if (end - first > 20) {
      var was = tuning(held, first + 5, 5);
      for (var at = first + 8; at <= end - 5; at += 3) {
        if (held.filter(function (n) { return Math.abs(n.at - at) <= 5; }).length < 4) continue;
        var now = tuning(held, at, 5);
        drift += near(now - was); was = now;
      }
    }
    var runs = [], from = -1, seen = -1, gap = 0.4 / HOP;
    for (var i = 0; i <= t.length; i++) {
      var on = i < t.length && !isNaN(t[i]);
      if (on) { if (from < 0) from = i; seen = i; }
      else if (from >= 0 && (i - seen > gap || i === t.length)) { if ((seen - from) * HOP > 0.4) runs.push((seen - from) * HOP); from = -1; }
    }
    return {
      held: held, moments: top, line: g && g.line,
      miss: Math.round(missed / heldSecs), wobble: Math.round(median(held.map(function (n) { return n.wobble; }))),
      drift: Math.round(drift), phrases: Math.max(1, runs.length), usual: runs.length ? median(runs) : 0, longest: runs.length ? Math.max.apply(null, runs) : 0,
      match: g ? Math.round(100 * matched / (compared || 1)) : undefined
    };
  }

  function wav(pcm) {
    var v = new DataView(new ArrayBuffer(44 + pcm.length * 2));
    function text(at, s) { for (var i = 0; i < s.length; i++) v.setUint8(at + i, s.charCodeAt(i)); }
    text(0, "RIFF"); v.setUint32(4, 36 + pcm.length * 2, true); text(8, "WAVEfmt "); v.setUint32(16, 16, true);
    v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, RATE, true); v.setUint32(28, RATE * 2, true);
    v.setUint16(32, 2, true); v.setUint16(34, 16, true); text(36, "data"); v.setUint32(40, pcm.length * 2, true);
    for (var i = 0; i < pcm.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, pcm[i])) * 32767, true);
    return new Blob([v], { type: "audio/wav" });
  }

  var songView = null, songClip = null;
  function drawSong() {
    if (!songView) return;
    var c = songView.canvas, t = songView.t, r = songView.r, w = c.clientWidth, h = c.clientHeight, dpr = window.devicePixelRatio || 1;
    if (!w) return;
    c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
    var g = c.getContext("2d");
    g.scale(dpr, dpr);
    var all = r.held.map(function (n) { return n.c; }), lo = Math.min.apply(null, all) - 200, hi = Math.max.apply(null, all) + 300;
    var X = function (i) { return i / t.length * w; }, Y = function (v) { return h - (v - lo) / (hi - lo) * h; };
    function line(a, colour, width, step) {
      g.strokeStyle = colour; g.lineWidth = width; g.lineJoin = "round"; g.beginPath();
      var p = -1;
      for (var i = 0; i < a.length; i += step) {
        if (isNaN(a[i])) { p = -1; continue; }
        if (p >= 0 && Math.abs(a[i] - a[p]) < 700) g.lineTo(X(i), Y(a[i])); else g.moveTo(X(i), Y(a[i]));
        p = i;
      }
      g.stroke();
    }
    if (r.line) line(r.line, "#6d6d78", 6, 2);
    line(t, "#ff8e61", 2, 1);
    g.font = "600 13px " + getComputedStyle(c).fontFamily; g.textAlign = "center"; g.textBaseline = "middle";
    r.moments.forEach(function (m, k) {
      var n = r.held.filter(function (o) { return o.at === m.at; })[0], x = Math.max(12, Math.min(w - 12, X((n.from + n.to) / 2))), y = Math.max(12, Y(n.c) - 22);
      g.fillStyle = "#ffaf01"; g.beginPath(); g.arc(x, y, 10, 0, 7); g.fill();
      g.fillStyle = "#101014"; g.fillText(k + 1, x, y + 0.5);
    });
  }

  function fact(dl, big, small) {
    var d = el("div"); d.appendChild(el("dt", "", big)); d.appendChild(el("dd", "", small)); dl.appendChild(d);
  }
  function showSong(pcm, t, r, blob, name, guideSecs) {
    var key = name.toLowerCase() + (r.match === undefined ? "" : "|guide"), before = name ? memory.songs[key] : undefined;
    var main = r.match === undefined ? r.miss : r.match;
    last = { song: {
      name: name, seconds: Math.max(1, Math.round(pcm.length / RATE)), miss: r.miss, wobble: r.wobble, drift: r.drift, held: r.held.length,
      phrases: r.phrases, usual: Math.round(r.usual), longest: Math.round(r.longest),
      moments: r.moments.map(function (m) { return { at: Math.floor(m.at), kind: m.kind, cents: m.cents }; })
    } };
    if (r.match !== undefined) { last.song.match = r.match; last.song.pace = Math.max(10, Math.min(1000, Math.round(100 * pcm.length / RATE / guideSecs))); }
    if (before !== undefined) last.song.before = before;
    if (name) { memory.songs[key] = main; remember(); }

    songBox.textContent = "";
    var dl = el("dl", "mc-facts");
    if (r.match !== undefined) fact(dl, r.match + "%", "of held notes follow the guide");
    fact(dl, r.miss + " cents", "average miss: " + (r.miss < 10 ? "very good" : r.miss <= 16 ? "fair" : "loose"));
    fact(dl, r.wobble + " cents", "wobble on held notes: " + (r.wobble <= 15 ? "steady" : r.wobble <= 30 ? "a little shaky" : "shaky"));
    fact(dl, Math.abs(r.drift) < 20 ? "Stable" : Math.abs(r.drift) + " cents " + (r.drift < 0 ? "lower" : "higher"), "tuning by the end");
    fact(dl, Math.round(r.longest) + " s", "longest phrase");
    songBox.appendChild(dl);
    if (before !== undefined) songBox.appendChild(el("p", "mc-key", "Last time: " + (r.match === undefined ? before + " cents average miss." : before + "% followed the guide.")));

    if (r.match < 60) songBox.appendChild(el("p", "", "That's a low match. Check that both recordings cover the same part of the same song."));
    var frame = el("div", "mc-chart"), canvas = el("canvas", "mc-canvas");
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", "Your pitch through the song, with the numbered moments below marked");
    frame.appendChild(canvas); songBox.appendChild(frame);
    if (r.line) songBox.appendChild(el("p", "mc-key", "Orange is you. The grey band is the guide, moved to your key."));

    if (songClip) URL.revokeObjectURL(songClip);
    songClip = URL.createObjectURL(blob || wav(pcm));
    var player = el("audio"); player.controls = true; player.src = songClip;
    if (r.moments.length) {
      songBox.appendChild(el("h4", "", "Moments to fix"));
      var ol = el("ol", "mc-moments");
      r.moments.forEach(function (m) {
        var li = el("li"), b = el("button", "agent-btn", "Play " + clock(m.at)), size = Math.abs(m.cents);
        b.type = "button";
        b.addEventListener("click", function () { 
          player.currentTime = Math.max(0, m.at - 1);
          var p = player.play();
          if (p && p.catch) p.catch(function () { /* replaced by a new take */ });
        });
        li.appendChild(b);
        li.appendChild(el("span", "", m.kind === "flat" || m.kind === "sharp" ? size + " cents " + m.kind : WHY[m.kind].charAt(0).toUpperCase() + WHY[m.kind].slice(1)));
        ol.appendChild(li);
      });
      songBox.appendChild(ol);
    } else songBox.appendChild(el("p", "", "No single moment stood out."));
    var replay = el("div", "mc-replay"); replay.appendChild(player); songBox.appendChild(replay);
    songBox.appendChild(el("p", "mc-key", r.match === undefined
      ? "Without a guide, this checks tuning and steadiness, not whether the melody is right. Meend and gamak can be marked by mistake."
      : "Each moment is a difference from the guide. Your own variations and gamak are marked too."));
    var go = el("button", "agent-btn agent-btn--primary", "Get coaching on this song");
    go.type = "button"; go.id = "sg-coach";
    go.addEventListener("click", function () { last = mine; coach("", songAdvice, go); });
    var mine = last;
    songBox.appendChild(go);
    songBox.hidden = false;
    songView = { canvas: canvas, t: t, r: r };
    drawSong();
    tell("Done.");
  }

  function check(blob, recorded) {
    var r = run || begin(null), guide = guideIn.files[0], name = $("sg-name").value.trim().replace(/\s+/g, " "), pcm, mine, guideSecs = 0;
    r.song = true;
    lock(true, null);
    songBox.hidden = true; songAdvice.textContent = ""; songView = null;
    tell("Reading your singing.");
    decode(blob, "That recording").then(function (p) { pcm = p; return track(p, "Checking your pitch."); }).then(function (t) {
      mine = t;
      if (!guide) return null;
      tell("Reading the guide.");
      return decode(guide, "The version to compare with").then(function (p) {
        guideSecs = p.length / RATE;
        return track(p, "Checking the guide.");
      }).then(function (g) {
        var clear = g.filter(function (c) { return !isNaN(c); }).length * HOP;
        if (clear < 3 || clear < 0.3 * guideSecs) throw fail("The version to compare with doesn't have a clear solo voice. Use one without instruments, or remove it and try again.");
        tell("Comparing the two.");
        return new Promise(function (ok) { setTimeout(function () { ok(g); }, 50); });
      });
    }).then(function (g) {
      showSong(pcm, mine, judge(mine, g), recorded ? null : blob, name, guideSecs);
    }).catch(function (e) {
      tell(e.shown ? e.message : "Something went wrong checking that recording. Try again.", true);
    }).then(function () { end(r); });
  }

  function recordSong() {
    if (!window.MediaRecorder) { tell("This browser can't record. Use a recording instead.", true); return; }
    var r = begin(recBtn), parts = [];
    r.song = true;
    tell("Allow the microphone if your browser asks.");
    audio().then(microphone).then(function (stream) {
      r.stream = stream;
      var rec = new MediaRecorder(stream), read = listenIn(r), t0 = ctx.currentTime, heard = t0;
      rec.ondataavailable = function (e) { if (e.data.size) parts.push(e.data); };
      rec.onstop = function () {
        clearInterval(r.timer);
        stream.getTracks().forEach(function (t) { t.stop(); });
        check(new Blob(parts, { type: rec.mimeType }), true);
      };
      r.finish = function () { if (rec.state !== "inactive") rec.stop(); };
      rec.start(1000);
      r.timer = setInterval(function () {
        var now = ctx.currentTime;
        if (read()) heard = now;
        if (now - t0 >= MAX) { r.finish(); return; }
        tell("Recording " + clock(now - t0) + (now - heard > 4 ? ". I can't hear you. Move closer to the microphone." : ". Sing."));
      }, 200);
    }).catch(function (e) { tell(micProblem(e), true); end(r); });
  }

  recBtn.addEventListener("click", function () {
    if (run) { if (run.finish) run.finish(); return; }
    recordSong();
  });
  pickBtn.addEventListener("click", function () { $("sg-file").click(); });
  $("sg-file").addEventListener("change", function () {
    var f = this.files[0];
    if (f && !run) check(f, false);
    this.value = ""; /* so the same file can be chosen again */
  });
  window.addEventListener("resize", drawSong);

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
    if (q && !run) coach(q, $("mc-answer"), null);
  });
  /* A hidden tab stops drawing, which would leave the microphone open */
  document.addEventListener("visibilitychange", function () {
    if (document.hidden && run && !run.song) { end(run); say("Stopped, because you left the page."); }
  });
  window.addEventListener("pagehide", function () { if (run) end(run); });
  window.addEventListener("resize", draw);
  lock(false);
  setNotes();
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(draw);
})();
