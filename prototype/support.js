/*
 * ECHO prototype — local renderer.
 *
 * The *.dc.html pages were authored as Design Components for a design canvas.
 * This small shim lets them open straight from disk (file://) with no build step.
 * It supports the subset the pages use:
 *   {{ path }} holes in text and attributes, <sc-for>, <sc-if>,
 *   onClick / onChange / onSubmit handlers, <helmet>, and a
 *   `class Component extends DCLogic` with state / setState / renderVals().
 */
(function () {
  // Capture the rest of the document as raw text, so the browser's HTML parser
  // cannot move <sc-for> rows out of <tbody> before we see them.
  document.write('<plaintext id="__dc_src" style="display:none">');

  var HOLE = /\{\{\s*([^}]+?)\s*\}\}/g;
  var WHOLE = /^\s*\{\{\s*([^}]+?)\s*\}\}\s*$/;
  var EVENTS = { onclick: 'click', onchange: 'change', onsubmit: 'submit', oninput: 'input' };

  function lookup(path, scope) {
    path = path.trim();
    if (path === 'true') return true;
    if (path === 'false') return false;
    if (path === 'null') return null;
    if (/^-?\d+(\.\d+)?$/.test(path)) return Number(path);
    if (/^(['"]).*\1$/.test(path)) return path.slice(1, -1);
    var parts = path.split('.'), v = scope;
    for (var i = 0; i < parts.length; i++) {
      if (v == null) return undefined;
      v = v[parts[i]];
    }
    return v;
  }

  function interpolate(str, scope) {
    return str.replace(HOLE, function (_, p) {
      var v = lookup(p, scope);
      return v == null ? '' : String(v);
    });
  }

  function renderChildren(parent, scope, out) {
    var kids = parent.content ? parent.content.childNodes : parent.childNodes;
    for (var i = 0; i < kids.length; i++) renderNode(kids[i], scope, out);
  }

  function renderNode(node, scope, out) {
    if (node.nodeType === 3) { out.push(document.createTextNode(interpolate(node.nodeValue, scope))); return; }
    if (node.nodeType !== 1) return;

    if (node.localName === 'template' && node.hasAttribute('data-sc-for')) {
      var list = lookup((node.getAttribute('list').match(WHOLE) || [, ''])[1], scope) || [];
      var as = node.getAttribute('as') || 'item';
      for (var i = 0; i < list.length; i++) {
        var s = Object.create(scope);
        s[as] = list[i];
        s.$index = i;
        renderChildren(node, s, out);
      }
      return;
    }
    if (node.localName === 'template' && node.hasAttribute('data-sc-if')) {
      var m = (node.getAttribute('value') || '').match(WHOLE);
      if (m && lookup(m[1], scope)) renderChildren(node, scope, out);
      return;
    }

    var el = node.namespaceURI && node.namespaceURI !== 'http://www.w3.org/1999/xhtml'
      ? document.createElementNS(node.namespaceURI, node.localName)
      : document.createElement(node.localName);

    for (var a = 0; a < node.attributes.length; a++) {
      var name = node.attributes[a].name, raw = node.attributes[a].value;
      if (name.indexOf('hint-') === 0) continue;
      var whole = raw.match(WHOLE);
      if (EVENTS[name]) {
        var fn = whole ? lookup(whole[1], scope) : null;
        if (typeof fn === 'function') el.addEventListener(EVENTS[name], fn);
        continue;
      }
      if (whole) {
        var v = lookup(whole[1], scope);
        if (name === 'checked') { el.checked = !!v; if (v) el.setAttribute('checked', ''); continue; }
        if (typeof v === 'boolean') {
          if (name.indexOf('aria-') === 0) el.setAttribute(name, String(v));
          else if (v) el.setAttribute(name, '');
          continue;
        }
        if (v == null) continue;
        el.setAttribute(name, String(v));
      } else {
        el.setAttribute(name, interpolate(raw, scope));
      }
    }
    var kids = [];
    renderChildren(node, scope, kids);
    for (var k = 0; k < kids.length; k++) el.appendChild(kids[k]);
    out.push(el);
  }

  function boot() {
    var holder = document.getElementById('__dc_src');
    var src = holder.textContent
      .replace(/<sc-(for|if)\b/g, '<template data-sc-$1')
      .replace(/<\/sc-(for|if)>/g, '</template>');
    var doc = new DOMParser().parseFromString('<!doctype html><html><body>' + src + '</body></html>', 'text/html');

    var root = doc.querySelector('x-dc');
    var helmet = root && root.querySelector('helmet');
    if (helmet) {
      Array.prototype.slice.call(helmet.children).forEach(function (n) {
        document.head.appendChild(document.importNode(n, true));
      });
      helmet.remove();
    }

    var script = doc.querySelector('script[type="text/x-dc"]');
    var props = {};

    function DCLogic(p) { this.props = p || {}; this.state = {}; }
    DCLogic.prototype.setState = function (patch) {
      var next = typeof patch === 'function' ? patch(this.state, this.props) : patch;
      this.state = Object.assign({}, this.state, next);
      render();
    };
    DCLogic.prototype.forceUpdate = function () { render(); };

    var Component = script
      ? new Function('DCLogic', script.textContent + '\n;return Component;')(DCLogic)
      : function () { DCLogic.call(this, props); this.renderVals = function () { return {}; }; };
    var comp = new Component(props);

    var mount = document.createElement('div');
    mount.id = '__dc_root';
    holder.remove();
    document.body.appendChild(mount);

    function render() {
      var vals = comp.renderVals ? comp.renderVals() : {};
      var out = [];
      renderChildren(root, vals, out);
      mount.replaceChildren.apply(mount, out);
    }
    render();
    if (comp.componentDidMount) comp.componentDidMount();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
