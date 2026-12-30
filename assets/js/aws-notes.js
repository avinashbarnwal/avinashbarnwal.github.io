/* Search and direct links for the AWS DevOps notes on /technology/ */
(function () {
  var box = document.querySelector('.dv-find'), q = document.getElementById('dv-q');
  if (!box || !q) return;
  var count = box.querySelector('.dv-count'), nav = document.querySelector('.dv-nav');
  var norm = function (s) { return s.toLowerCase().replace(/\s+/g, ' '); };
  var items = [].map.call(document.querySelectorAll('.dv-item'), function (el) { return { el: el, text: norm(el.textContent) }; });
  var modules = document.querySelectorAll('.dv-module');
  function search() {
    var words = norm(q.value).trim().split(' ').filter(Boolean), n = 0;
    items.forEach(function (i) {
      var hit = words.every(function (w) { return i.text.indexOf(w) > -1; });
      i.el.hidden = !hit;
      if (hit) n++;
    });
    modules.forEach(function (m) { m.hidden = !m.querySelector('.dv-item:not([hidden])'); });
    nav.hidden = words.length > 0;
    count.textContent = !words.length ? '' : n ? n + (n === 1 ? ' lesson found' : ' lessons found') : 'No lessons found. Try a shorter or different word.';
  }
  function openLinked() {
    var el = location.hash.length > 1 && document.getElementById(location.hash.slice(1));
    if (el && el.classList.contains('dv-item')) { el.open = true; el.scrollIntoView(); }
  }
  q.addEventListener('input', search);
  window.addEventListener('hashchange', openLinked);
  box.hidden = false;
  if (q.value) search();
  openLinked();
})();
