/* Roberto's voice in the browser, shared by the voice box (/) and the game
   page (/operator, /play): which voice, speaking his new lines, the mute
   window, the echo filter and the mic (local whisper.cpp first, POST /voice,
   else the browser's Web Speech API). It never opens a camera: the laptop
   camera is the runner's (mac/person.py).
   In Node (tests) it exports the pure parts; in the page it is RobertoVoice. */
(function (root) {
  "use strict";

  // ---------- voice choice ----------
  // The smoothest local English voice: Premium / Enhanced first, then the
  // natural macOS voices; the novelty voices (Zarvox, Bells, ...) never. A
  // voice that is not local (Chrome's "Google" voices send the text to a
  // server) only when there is no local English voice at all.
  // Kai's pick (2026-11-23): Nathan, the Enhanced one if installed. ?voice=Name overrides.
  const PREFERRED = (typeof location !== "undefined" && new URLSearchParams(location.search).get("voice")) || "Nathan";
  const NATURAL = ["Daniel", "Oliver", "Samantha", "Karen", "Moira", "Serena", "Arthur", "Martha", "Ava", "Allison", "Tom", "Susan"];
  const NOVELTY = /\b(Albert|Bad News|Bahh|Bells|Boing|Bubbles|Cellos|Good News|Jester|Organ|Superstar|Trinoids|Whisper|Wobble|Zarvox|Fred|Junior|Ralph|Kathy|Grandma|Grandpa|Rocko|Shelley|Eddy|Flo|Reed|Sandy)\b/i;
  function voiceScore(v) {
    if (!/^en([-_]|$)/i.test(v.lang || "")) return -1;
    let sc = 1;
    if (/premium/i.test(v.name)) sc += 40;
    if (/enhanced/i.test(v.name)) sc += 30;
    if (/natural|neural/i.test(v.name)) sc += 25;
    if (v.name.toLowerCase().startsWith(PREFERRED.toLowerCase())) sc += 80;
    const i = NATURAL.findIndex((n) => v.name.includes(n));
    if (i >= 0) sc += 20 - i;
    if (NOVELTY.test(v.name)) sc -= 60;
    if (v.localService) sc += 100;  // local beats any remote voice
    return sc;
  }
  function pickVoice(voices) {
    let best = null, bs = 0;
    for (const v of voices) { const sc = voiceScore(v); if (sc > bs) { bs = sc; best = v; } }
    return best;
  }

  // ---------- mic vs Roberto's own voice ----------
  // The mic ignores everything while Roberto speaks and for MUTE_AFTER_MS after
  // the last line ends: his voice dying away in the room, not long enough to
  // lose the person's answer. What still gets through is compared with his
  // last 2 lines (isEcho), strictly, so a real reply is never dropped.
  // STALE_MS: a line the speech engine no longer plays counts as ended (Chrome
  // can lose an end event), so the mic can never stay muted.
  const MUTE_AFTER_MS = 600, ECHO_JACCARD = 0.65, ECHO_CONTAIN = 0.70, ECHO_MIN_HITS = 4;
  const STALE_MS = 1000;
  const FETCH_TIMEOUT_MS = 20000, LOCAL_FAILS_MAX = 3;  // POST /voice
  // "my name is Kai", "I'm an expert": the person speaking about themselves.
  // Not when the name is Roberto's (his own "I'm Roberto" coming back).
  const SELF_ID = /\b(my name|i'?m|i am|call me)\b(?!\s+roberto\b)/i;
  function words(t) { return t.toLowerCase().replace(/'/g, "").replace(/[^a-z ]/g, " ").split(/\s+/).filter(Boolean); }
  // Sound-alike spelling, so speech-to-text variants still match.
  const LETTER = { x: "ex", o: "oh" };  // the marks as speech-to-text spells them
  function phon(w) { return (LETTER[w] || w).replace(/th/g, "f").replace(/ph/g, "f").replace(/ck/g, "k").replace(/(.)\1+/g, "$1"); }
  function near(a, b) {
    a = phon(a); b = phon(b);
    if (a === b) return true;
    if (Math.min(a.length, b.length) < 2 || Math.abs(a.length - b.length) > 1) return false;
    let i = 0; while (i < a.length && a[i] === b[i]) i++;          // one edit at most
    let j = 0; while (j < a.length - i && j < b.length - i && a[a.length - 1 - j] === b[b.length - 1 - j]) j++;
    return Math.max(a.length, b.length) - i - j <= 1;
  }
  // Filler words carry no evidence: an answer reuses "I'm", "and", "your".
  const FILLER = new Set("i im me my you your a an the and or is are am to at it of on in for so do be".split(" "));
  function content(ws) { const c = [...new Set(ws)].filter((x) => !FILLER.has(x)); return c.length ? c : [...new Set(ws)]; }
  function echoOf(w, line) {
    w = content(w);
    const lw = content(words(line));
    if (!w.length || !lw.length) return false;
    const hit = w.filter((x) => lw.some((y) => near(x, y))).length;
    const used = lw.filter((y) => w.some((x) => near(x, y))).length;
    const jaccard = hit / (w.length + lw.length - used);
    return jaccard >= ECHO_JACCARD || (hit >= ECHO_MIN_HITS && hit / w.length >= ECHO_CONTAIN);
  }
  // A transcript that mostly repeats one of `lines` (Roberto's recent ones).
  function isEchoOf(text, lines) {
    const w = [...new Set(words(text))];
    if (!w.length) return true;
    if (SELF_ID.test(text)) return false;  // a reply about themselves is never an echo
    return lines.some((line) => echoOf(w, line));
  }

  // Written laughter is read aloud (macOS says "Hehe" as "hee-hee"): a line's
  // leading laughter is dropped before it is spoken, as roberto_runner.speakable.
  const LAUGH_START = /^(?:\s*(?:(?:he|ha|hi)(?:[\s-]*(?:he|ha|hi))+h?|heh|tee-?hee|lol|lmao|rofl)\b[\s,.!?:;~…-]*)+/i;
  function speakable(text) {
    const t = String(text || "").replace(LAUGH_START, "");
    return t.charAt(0).toUpperCase() + t.slice(1);
  }

  // 16 kHz mono WAV for POST /voice.
  function wav16k(chunks, rate) {
    const n = chunks.reduce((a, c) => a + c.length, 0), all = new Float32Array(n);
    let o = 0; for (const c of chunks) { all.set(c, o); o += c.length; }
    const step = rate / 16000, m = Math.floor(n / step), pcm = new Int16Array(m);
    for (let i = 0; i < m; i++) { const v = all[Math.floor(i * step)]; pcm[i] = Math.max(-1, Math.min(1, v)) * 0x7fff; }
    const buf = new ArrayBuffer(44 + pcm.length * 2), d = new DataView(buf);
    const str = (p, s) => { for (let i = 0; i < s.length; i++) d.setUint8(p + i, s.charCodeAt(i)); };
    str(0, "RIFF"); d.setUint32(4, 36 + pcm.length * 2, true); str(8, "WAVE"); str(12, "fmt ");
    d.setUint32(16, 16, true); d.setUint16(20, 1, true); d.setUint16(22, 1, true);
    d.setUint32(24, 16000, true); d.setUint32(28, 32000, true); d.setUint16(32, 2, true); d.setUint16(34, 16, true);
    str(36, "data"); d.setUint32(40, pcm.length * 2, true);
    new Int16Array(buf, 44).set(pcm);
    return new Blob([buf], { type: "audio/wav" });
  }

  // ---------- one page's voice and ears ----------
  // hooks: send(cmd) -> bool, toast(text), mic(cls: "" off, "on", "hot"),
  // heard(label, text), dialogue() -> the state's dialogue, onTalking(on),
  // onVoice(voice), onLevel(rms, threshold): the local mic's loudness (0 while
  // muted) and the level speech must pass; now(), later(fn, ms) and cancel(id) for tests.
  function createVoice(hooks) {
    const h = Object.assign({
      send: () => false, toast: () => {}, mic: () => {}, heard: () => {}, dialogue: () => [],
      onTalking: () => {}, onVoice: () => {}, onLevel: () => {},
      now: () => Date.now(), later: (fn, ms) => setTimeout(fn, ms), cancel: (id) => clearTimeout(id),
    }, hooks);
    const synth = "speechSynthesis" in root ? root.speechSynthesis : null;
    const now = () => h.now();

    let ttsVoice = null;
    function refreshVoice() {
      if (!synth) return;
      ttsVoice = pickVoice(synth.getVoices());
      h.onVoice(ttsVoice);
    }
    if (synth) { refreshVoice(); synth.onvoiceschanged = refreshVoice; }

    let ttsPending = 0, ttsEndAt = -Infinity, ttsSince = 0, staleSince = 0;  // -Infinity: no line yet
    const spokenLines = [];  // Roberto's last 2 lines as spoken
    const live = new Set();  // lines being spoken: Chrome drops the end event of one it garbage-collects
    function ttsStarted(text) {
      if (ttsPending++ === 0) { ttsSince = now(); pauseRec(); }  // counted first: a restart sees him talking
      spokenLines.push(text); while (spokenLines.length > 2) spokenLines.shift();
    }
    function ttsEnded() {
      ttsPending = Math.max(0, ttsPending - 1);
      if (ttsPending === 0) { ttsEndAt = now(); rearmSoon(); }
    }
    let macSpeaking = false;  // say or Kokoro on the Mac: the runner's state.speaking
    // Roberto talks: his browser voice (our own count of lines, not
    // synth.speaking, which can lag behind the sound) or the Mac's say.
    function talking() {
      if (ttsPending > 0 && synth && !synth.speaking && !synth.pending) {
        if (!staleSince) staleSince = now();
        else if (now() - staleSince > STALE_MS) { staleSince = 0; live.clear(); ttsPending = 1; ttsEnded(); }
      } else staleSince = 0;
      return ttsPending > 0 || macSpeaking;
    }

    // Roberto's lines newer than the last state seen. The first state only
    // sets the mark (no backlog on page load). say or Kokoro: the Mac speaks
    // (state.tts "mac" or "kokoro"); the page only follows state.speaking (macSpeech).
    let lastSpokenT = null;
    function speakFresh(s, enabled) {
      const dialogue = s.dialogue || [];
      const maxT = dialogue.reduce((m, d) => Math.max(m, d.t), 0);
      if (lastSpokenT === null) { lastSpokenT = maxT; return; }
      const fresh = dialogue.filter((d) => d.who === "roberto" && d.t > lastSpokenT);
      lastSpokenT = Math.max(lastSpokenT, maxT);
      if (!(enabled && (!s.tts || s.tts === "browser") && synth)) return;  // say or Kokoro speak on the Mac
      for (const d of fresh) {
        const text = speakable(d.text);
        if (!text.trim()) continue;  // only laughter: nothing to say
        const u = new SpeechSynthesisUtterance(text);
        if (ttsVoice) u.voice = ttsVoice;
        // rate and pitch stay at 1.0: any other value makes macOS shift the
        // Enhanced voices through its robotic DSP.
        ttsStarted(text);
        live.add(u);
        let ended = false;
        u.onstart = () => h.onTalking(true);
        u.onend = u.onerror = () => {
          if (ended || !live.has(u)) return;  // once; not after a cancel
          ended = true; live.delete(u); ttsEnded(); h.onTalking(talking());
        };
        synth.speak(u);
      }
    }
    function cancelSpeech() {
      if (synth) synth.cancel();
      live.clear();
      ttsPending = 0; ttsEndAt = now(); rearmSoon();
      h.onTalking(talking());
    }
    // The Mac's say or Kokoro starts or stops: the same mute window as the browser's voice.
    function macSpeech(s) {
      const on = !!s.speaking;
      if (on === macSpeaking) return;
      macSpeaking = on;
      if (on) {
        ttsSince = now(); pauseRec();
        const rob = (s.dialogue || []).filter((d) => d.who === "roberto");
        if (rob.length) { spokenLines.push(rob[rob.length - 1].text); while (spokenLines.length > 2) spokenLines.shift(); }
      } else { ttsEndAt = now(); rearmSoon(); }
      h.onTalking(talking());
    }
    // Muted now, or at time t (an utterance that began while he spoke or cooled down).
    function micMuted(t) {
      const n = now(); t = t === undefined ? n : t;
      if (talking() && t >= ttsSince) return true;
      return t < ttsEndAt + MUTE_AFTER_MS && t >= ttsSince;
    }
    function recentRobertoLines() {
      // The last 2 lines he spoke, plus the last 2 on screen (speech may be off).
      const sec = now() / 1000;
      const shown = h.dialogue().filter((d) => d.who === "roberto" && sec - d.t < 12).slice(-2).map((d) => d.text);
      return [...spokenLines, ...shown];
    }
    function isEcho(text) { return isEchoOf(text, recentRobertoLines()); }

    const SR = root.SpeechRecognition || root.webkitSpeechRecognition;
    let rec = null, micOn = false;
    let capturing = false, hearing = false, transcribing = 0;
    // For the screens: "off"; "speaking" (Roberto); "muted" (his voice dying
    // away, or the recognizer restarting); "listening" (speak now); "hearing"
    // (the person speaks); "thinking" (their words are being transcribed).
    function phase() {
      if (talking()) return "speaking";
      if (!micOn) return "off";
      if (micMuted() || !capturing) return "muted";
      if (hearing) return "hearing";
      return transcribing > 0 ? "thinking" : "listening";
    }

    // Local speech first: whisper.cpp on this Mac (POST /voice; without its
    // server, mlx-whisper or faster-whisper in process), nothing leaves the
    // machine. An utterance is cut by loudness (start above the noise floor,
    // end after 500 ms quiet, at most 8 s; 600 ms added a beat to every turn), sent as 16 kHz mono WAV. When the
    // server says it has no local speech, the browser's Web Speech API is used.
    // Three local failures in a row (503, 20 s without an answer, no
    // connection): the browser's Web Speech API takes over.
    let local = null;  // {ctx, src, node, stream}
    let localFails = 0;
    function localFailed() {
      if (++localFails < LOCAL_FAILS_MAX || !local) return;
      localFails = 0;
      stopLocalMic();
      h.toast("Local speech failed " + LOCAL_FAILS_MAX + " times: using the browser's speech recognition");
      startMic();
    }
    async function postUtterance(chunks, rate) {
      h.mic("hot"); h.heard("transcribing...", "");
      transcribing++;
      const ctl = typeof root.AbortController === "function" ? new root.AbortController() : null;
      const timer = ctl ? h.later(() => ctl.abort(), FETCH_TIMEOUT_MS) : null;
      try {
        const r = await fetch("/voice", { method: "POST", headers: { "Content-Type": "audio/wav" }, body: wav16k(chunks, rate),
          signal: ctl ? ctl.signal : undefined });
        const d = await r.json();
        h.mic("on");
        if (!r.ok) { h.toast(d.error || "local speech failed"); if (r.status === 503) localFailed(); return; }
        localFails = 0;
        if (d.stale) { h.heard("(too late, ignored)", ""); return; }  // the server took over 8 s
        if (!d.accepted) { h.heard("(" + d.why + ")", d.text || ""); return; }
        if (isEcho(d.text)) { h.heard("(my own voice, ignored)", d.text); return; }
        h.heard("heard:", d.text);
        h.send({ cmd: "voice", text: d.text.slice(0, 200), stt_ms: d.stt_ms });
      } catch (e) { h.mic("on"); h.toast("local speech failed"); localFailed(); } finally {
        transcribing--;
        if (timer !== null) h.cancel(timer);
      }
    }
    const ENGINE_NAME = { "mlx-whisper": "mlx-whisper", "faster-whisper": "faster-whisper" };
    async function startLocalMic(engine) {
      // No automatic gain control: it turned the mic down while Roberto's voice
      // filled the room and took seconds to turn it up again, so the person
      // was not heard right after his lines.
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: false },
      });
      const ctx = new (root.AudioContext || root.webkitAudioContext)();
      if (ctx.state === "suspended") wakeOnGesture(ctx);
      const src = ctx.createMediaStreamSource(stream), node = ctx.createScriptProcessor(4096, 1, 1);
      let floor = 0.003, speaking = false, quiet = 0, chunks = [], pre = [];
      const block = 4096 / ctx.sampleRate;
      node.onaudioprocess = (ev) => {
        if (micMuted()) {
          // Roberto is talking or just stopped: drop the audio, even mid-utterance.
          if (speaking) { speaking = false; chunks = []; h.mic("on"); }
          hearing = false;
          pre = [];
          h.onLevel(0, 0);
          return;
        }
        const x = new Float32Array(ev.inputBuffer.getChannelData(0));
        let s = 0; for (const v of x) s += v * v; const rms = Math.sqrt(s / x.length);
        if (!speaking) {
          floor = 0.95 * floor + 0.05 * Math.min(rms, 0.02);
          const threshold = Math.max(0.008, floor * 3);
          h.onLevel(rms, threshold);
          pre.push(x); if (pre.length > 3) pre.shift();
          if (rms > threshold) { speaking = true; hearing = true; quiet = 0; chunks = pre.slice(); pre = []; h.mic("hot"); }
          return;
        }
        h.onLevel(rms, Math.max(0.006, floor * 2));
        chunks.push(x);
        quiet = rms < Math.max(0.006, floor * 2) ? quiet + block : 0;
        const len = chunks.length * block;
        if (quiet >= 0.5 || len >= 8) {
          speaking = false; hearing = false;
          if (len - quiet >= 0.25) postUtterance(chunks, ctx.sampleRate);
          else h.mic("on");
          chunks = [];
        }
      };
      src.connect(node); node.connect(ctx.destination);
      local = { ctx, src, node, stream };
      capturing = true;
      micOn = true; h.mic("on"); h.toast("Mic: local speech (" + (ENGINE_NAME[engine] || "whisper.cpp") + " on this Mac)");
    }
    // Chrome holds an AudioContext made before any click or key press; it
    // wakes on the first one (or launch Chrome with
    // --autoplay-policy=no-user-gesture-required to skip even that).
    function wakeOnGesture(ctx) {
      ctx.resume().catch(() => {});
      if (!root.addEventListener) return;
      const evs = ["pointerdown", "keydown"], wake = () => { ctx.resume().catch(() => {}); };
      const hint = h.later(() => { if (ctx.state === "suspended") h.toast("Click or press a key once: the browser holds the mic until then"); }, 800);
      ctx.onstatechange = () => {
        if (ctx.state === "suspended") return;
        h.cancel(hint);
        for (const e of evs) root.removeEventListener(e, wake, true);
      };
      for (const e of evs) root.addEventListener(e, wake, true);
    }
    function stopLocalMic() {
      if (!local) return;
      try { local.node.disconnect(); local.src.disconnect(); local.stream.getTracks().forEach((t) => t.stop()); local.ctx.close(); } catch (e) { /* closing */ }
      local = null;
    }
    async function startMicAny() {
      try {
        const r = await fetch("/voice");
        const d = r.ok ? await r.json() : {};
        if (d.local) { await startLocalMic(d.engine); return; }
      } catch (e) { /* no local speech: fall back */ }
      startMic();
    }

    // The browser's recognizer hears Roberto too, and a result that began on
    // his voice swallowed the person's first words until it closed (seconds):
    // it is stopped while he talks and started again when the mute window ends.
    let recRunning = false, began = {};  // result index -> when it was first heard
    function pauseRec() {
      if (rec && recRunning) { try { rec.abort(); } catch (e) { /* ending anyway */ } }
    }
    function resumeRec() {
      if (!rec || !micOn || recRunning || micMuted()) return;
      began = {};
      try { rec.start(); recRunning = true; } catch (e) { /* still ending: onend starts it */ }
    }
    function rearmSoon() { h.later(resumeRec, MUTE_AFTER_MS + 10); }

    function startMic() {
      if (!SR) { h.toast("This browser has no speech recognition (use Chrome or Safari)"); h.mic(""); return; }
      rec = new SR();
      rec.continuous = true; rec.interimResults = true; rec.lang = "en-US";
      rec.onaudiostart = () => { capturing = true; };
      rec.onresult = (ev) => {
        for (let i = ev.resultIndex; i < ev.results.length; i++) {
          const r = ev.results[i], text = r[0].transcript.trim();
          if (!text) continue;
          if (began[i] === undefined) began[i] = now();
          if (micMuted() || micMuted(began[i])) {
            if (r.isFinal) { h.heard("(while I talk, ignored)", text); delete began[i]; }
            continue;
          }
          if (!r.isFinal) { hearing = true; h.heard("hearing...", text); h.mic("hot"); continue; }
          hearing = false;
          delete began[i];
          h.mic("on");
          if (isEcho(text)) { h.heard("(my own voice, ignored)", text); continue; }
          h.heard("heard:", text);
          h.send({ cmd: "voice", text: text.slice(0, 200) });
        }
      };
      rec.onerror = (ev) => {
        if (ev.error === "not-allowed" || ev.error === "service-not-allowed") { h.toast("Microphone permission denied"); stopMic(); }
      };
      rec.onend = () => { recRunning = false; capturing = false; hearing = false; resumeRec(); };
      micOn = true;
      h.mic("on");
      if (micMuted()) { rearmSoon(); return; }  // Roberto is talking: it starts after his line
      try { rec.start(); recRunning = true; } catch (e) { h.toast("Could not start the microphone"); stopMic(); }
    }
    function stopMic() {
      micOn = false; h.mic("");
      if (rec) { try { rec.stop(); } catch (e) { /* already stopped */ } rec = null; }
      recRunning = false; capturing = false; hearing = false;
      stopLocalMic();
    }

    const api = {
      speakFresh, cancelSpeech, macSpeech, talking, micMuted, isEcho, refreshVoice, phase,
      startMic: startMicAny, stopMic, voice: () => ttsVoice, listening: () => micOn,
    };
    root.__echo = { isEcho, echoOf, words, micMuted };  // for the console
    root.__voice = { pickVoice, voiceScore, get: () => ttsVoice, phase };
    return api;
  }

  const exported = {
    voiceScore, pickVoice, words, phon, near, echoOf, isEchoOf, wav16k, createVoice, speakable,
    MUTE_AFTER_MS, STALE_MS, ECHO_JACCARD, ECHO_CONTAIN, ECHO_MIN_HITS,
  };
  if (typeof module === "object" && module.exports) module.exports = exported;
  else root.RobertoVoice = exported;
})(typeof window !== "undefined" ? window : globalThis);
