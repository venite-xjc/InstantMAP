'use strict';
// Tokens stay in the URL fragment until this script runs. Never put them in a
// request path, log, localStorage, or an outgoing referrer.
window.Wire = class Wire {
  constructor(role, events) {
    this.role = role;
    this.key = 'instantmap.' + role;
    this.events = events;
    this.ready = false;
    this.retry = 0;
    this.stopped = true;
    const hash = new URLSearchParams(location.hash.slice(1));
    const localKey = role === 'view' && document.querySelector('meta[name="local-key"]');
    this.token = localKey?.content || hash.get('token');
    if (localKey) localKey.remove();
    try {
      if (this.token) sessionStorage.setItem(this.key, this.token);
      else this.token = sessionStorage.getItem(this.key);
    } catch {}
    if (hash.has('token')) history.replaceState(null, '', location.pathname + location.search);
  }
  open() {
    this.close();
    if (!this.token) {
      this.events.state('missing');
      return;
    }
    this.stopped = false;
    this.events.state('connecting');
    const socket = this.ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws/' + this.role);
    socket.binaryType = 'blob';
    this.timer = setTimeout(() => socket.close(), 15000);
    socket.onopen = () => {
      if (this.ws === socket) socket.send(JSON.stringify({type:'auth', token:this.token, sessionReuse:this.role==='phone', pathDelta:this.role==='view', fps:this.events.fps?.() || 5}));
    };
    socket.onmessage = e => {
      if (this.ws !== socket) return;
      if (typeof e.data !== 'string') {
        if (this.ready) this.events.image?.(e.data);
        return;
      }
      let obj;
      try { obj = JSON.parse(e.data); } catch { return; }
      if (!obj || typeof obj !== 'object') return;
      if (obj.type === 'ready') {
        clearTimeout(this.timer);
        if (obj.resume && this.role==='phone') {
          this.token=obj.resume;
          try { sessionStorage.setItem(this.key,this.token) } catch {}
        }
        this.ready = true;
        this.retry = 0;
        this.events.state('ready', obj);
      } else if (!this.ready && obj.type === 'error') {
        this.close();
        this.events.state('denied', obj);
      } else if (this.ready) this.events.message?.(obj);
    };
    socket.onclose = e => {
      if (this.ws !== socket) return;
      clearTimeout(this.timer);
      this.ready = false;
      if (e.code === 1008 || e.code === 4001 || e.code === 4401 || e.code === 4403) {
        this.stopped = true;
        this.events.state('denied');
      } else if (!this.stopped) {
        this.timer = setTimeout(() => this.open(), Math.min(10000, 800 * (2 ** this.retry++)));
        this.events.state('offline',e);
      }
    };
  }
  send(obj) {
    if (!this.ready || this.ws?.readyState !== WebSocket.OPEN) return false;
    this.ws.send(obj instanceof Blob ? obj : JSON.stringify(obj));
    return true;
  }
  close() {
    this.stopped = true;
    clearTimeout(this.timer);
    this.ready = false;
    const old = this.ws;
    this.ws = null;
    old?.close();
  }
};
