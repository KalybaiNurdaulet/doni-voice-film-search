// Голосовой диктофон: слушает команды, пишет речь и рисует частоты.
// Команды распознаёт браузер, а сам запрос после команды расшифровывает Whisper на сервере.

const WAKE = /(^| )пр[иеы]в[еэ]т [дт][оа]н+[иыяеу]/;  // «привет Дони», браузер может услышать «Донни» или «Тони»
const STOP = /(^| )на ?э?том ?вс[ея]/;  // «на этом всё»
const SAMPLE_RATE = 16000;
const PRE_ROLL_SECONDS = 1.5;  // команда распознаётся с задержкой, начало фразы берём из буфера
const TAIL_MS = 500;
const MAX_RECORD_MS = 120000;  // страховка, если «На этом всё» не расслышали
const SERVER_TIMEOUT_MS = 180000;
const CAPTION_MS = 1500;  // как часто отправлять запись на сервер для живых надписей (их распознаёт NeMo)

const STATUS = {
  boot: "Включаю микрофон…",
  tap: "Нажмите на диктофон, чтобы включить микрофон",
  idle: "Скажите «Привет, Дони»",
  rec: "Слушаю. Когда закончите, скажите «На этом всё»",
  busy: "Ищу фильмы…",
  denied: "Разрешите доступ к микрофону в настройках браузера",
  off: "Голосовые команды работают в Chrome, Edge или Safari",
  network: "Нет связи со службой команд. Нажмите на диктофон, чтобы начать и закончить",
};
const LABEL = { idle: "Начать запись", rec: "Закончить запись и найти фильмы", busy: "Идёт поиск" };

const WORKLET = `registerProcessor("pcm-tap", class extends AudioWorkletProcessor {
  process(inputs) {
    const channel = inputs[0][0];
    if (channel) this.port.postMessage(channel.slice(0));
    return true;
  }
});`;

const normalize = (text) => text.toLowerCase().replace(/ё/g, "е").replace(/[^a-zа-яәіңғүұқөһ]+/g, " ").trim();

function wavBase64(chunks) {
  const samples = chunks.reduce((sum, c) => sum + c.length, 0);
  const view = new DataView(new ArrayBuffer(44 + samples * 2));
  const text = (at, s) => [...s].forEach((ch, i) => view.setUint8(at + i, ch.charCodeAt(0)));
  text(0, "RIFF"); view.setUint32(4, 36 + samples * 2, true); text(8, "WAVEfmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, SAMPLE_RATE, true); view.setUint32(28, SAMPLE_RATE * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  text(36, "data"); view.setUint32(40, samples * 2, true);
  let at = 44;
  for (const chunk of chunks) for (const x of chunk) {
    view.setInt16(at, Math.max(-1, Math.min(1, x)) * 32767, true);
    at += 2;
  }
  const bytes = new Uint8Array(view.buffer);
  let binary = "";
  for (let i = 0; i < bytes.length; i += 32768) binary += String.fromCharCode.apply(null, bytes.subarray(i, i + 32768));
  return btoa(binary);
}

function createApp(root) {
  const stage = root.querySelector(".stage");
  const orb = root.querySelector(".orb");
  const canvas = root.querySelector("canvas");
  const status = root.querySelector(".status");
  const caption = root.querySelector(".caption");
  const paint = canvas.getContext("2d");
  const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;

  const app = { send: null, update: null, destroy: null };
  let state = "boot", destroyed = false, frame = 0;
  let audio = null, stream = null, analyser = null, recognition = null;
  let ring = [], ringSize = 0, recorded = null, sentId = 0;
  let recordTimer = 0, serverTimer = 0, level = 0, bars = [], listenRetry = 0;
  let captionTimer = 0, recId = 0, captionSeq = 0;

  function setState(next, message) {
    state = next;
    stage.dataset.state = next;
    status.textContent = message || STATUS[next];
    orb.setAttribute("aria-label", LABEL[next] || status.textContent);
    if (next !== "rec") {
      caption.textContent = "";
      clearInterval(captionTimer);
    }
    if (next === "busy") orb.style.transform = "";
  }

  async function startMic() {
    if (!Recognition) return setState("off");
    setState("boot");
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      audio = new AudioContext({ sampleRate: SAMPLE_RATE });
      await audio.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET], { type: "text/javascript" })));
      const source = audio.createMediaStreamSource(stream);
      analyser = audio.createAnalyser();
      analyser.fftSize = 512;
      analyser.smoothingTimeConstant = 0.72;
      source.connect(analyser);
      const tap = new AudioWorkletNode(audio, "pcm-tap");
      tap.port.onmessage = (e) => onSamples(e.data);
      source.connect(tap);
      tap.connect(audio.destination);  // без этого часть браузеров не запускает обработку; сигнала на выходе нет
      if (destroyed) return release();
      await Promise.race([audio.resume(), new Promise((done) => setTimeout(done, 500))]);
      if (audio.state !== "running") return setState("tap");
      goIdle();
    } catch (error) {
      console.error(error);
      release();
      setState(error.name === "NotAllowedError" ? "denied" : "tap");
    }
  }

  function goIdle() {
    setState("idle");
    listen();
  }

  function onSamples(chunk) {
    if (recorded) recorded.push(chunk);
    ring.push(chunk);
    ringSize += chunk.length;
    while (ringSize - ring[0].length > PRE_ROLL_SECONDS * SAMPLE_RATE) ringSize -= ring.shift().length;
  }

  function listen() {
    if (recognition || destroyed || state === "denied") return;
    const r = new Recognition();
    recognition = r;
    r.lang = "ru-RU";
    r.continuous = true;
    r.interimResults = true;
    r.maxAlternatives = 3;
    r.onresult = onSpeech;
    r.onerror = (e) => {
      if (e.error === "not-allowed" || e.error === "service-not-allowed") setState("denied");
      if (e.error === "network") {
        listenRetry = 3000;
        if (state === "idle") status.textContent = STATUS.network;
      }
    };
    r.onend = () => {
      recognition = null;
      setTimeout(listen, listenRetry || 250);  // Chrome сам закрывает сессию примерно раз в минуту
      listenRetry = 0;
    };
    try { r.start(); } catch (error) { console.error(error); }
  }

  function onSpeech(event) {
    if (state === "idle" && status.textContent === STATUS.network) status.textContent = STATUS.idle;
    for (let i = event.resultIndex; i < event.results.length; i++) {
      for (const alt of event.results[i]) {
        const said = normalize(alt.transcript);
        if (state === "idle" && WAKE.test(said)) startRecording();
        else if (state === "rec" && STOP.test(said)) return finishRecording();
      }
    }
  }

  function startRecording() {
    recorded = ring.slice();
    recId = Date.now();
    captionSeq = 0;
    caption.textContent = "";
    setState("rec");
    captionTimer = setInterval(sendCaption, CAPTION_MS);
    recordTimer = setTimeout(finishRecording, MAX_RECORD_MS);
  }

  function sendCaption() {
    if (state !== "rec" || !recorded) return;
    app.send("partial", { rec: recId, seq: ++captionSeq, wav: wavBase64(recorded) });
  }

  function finishRecording() {
    if (state !== "rec") return;
    clearTimeout(recordTimer);
    setState("busy");
    if (recognition) recognition.abort();  // сброс: уже услышанные слова не сработают как новая команда
    setTimeout(() => {
      const wav = wavBase64(recorded);
      recorded = null;
      sentId = Date.now();
      app.send("audio", { id: sentId, wav });
      serverTimer = setTimeout(() => state === "busy" && goIdle(), SERVER_TIMEOUT_MS);
    }, TAIL_MS);
  }

  function release() {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    if (audio) audio.close();
    stream = audio = analyser = null;
  }

  orb.addEventListener("click", () => {
    if (state === "tap") return audio && audio.state !== "closed" ? audio.resume().then(goIdle) : startMic();
    if (state === "idle") startRecording();
    else if (state === "rec") finishRecording();
  });

  const size = new ResizeObserver(() => {
    const ratio = window.devicePixelRatio || 1;
    canvas.width = canvas.clientWidth * ratio;
    canvas.height = canvas.clientHeight * ratio;
  });
  size.observe(canvas);

  const freq = new Uint8Array(256);
  const wave = new Float32Array(512);

  function draw(now) {
    frame = requestAnimationFrame(draw);
    const ratio = window.devicePixelRatio || 1;
    const W = canvas.width, H = canvas.height, t = now / 1000;
    const barW = 5 * ratio, step = 11 * ratio;
    const half = Math.ceil(W / 2 / step);
    const reach = H * 0.46;

    let target = 0;
    if (analyser) {
      analyser.getByteFrequencyData(freq);
      analyser.getFloatTimeDomainData(wave);
      const rms = Math.sqrt(wave.reduce((sum, x) => sum + x * x, 0) / wave.length);
      target = Math.pow(Math.min(1, Math.max(0, (rms - 0.01) / 0.14)), 0.6);
    }
    if (state === "busy") target = 0;
    level += (target - level) * (target > level ? 0.42 : 0.1);
    stage.style.setProperty("--l", level.toFixed(3));
    if (state !== "busy") orb.style.transform = `scale(${(1 + level * (state === "rec" ? 0.48 : 0.3)).toFixed(3)})`;

    paint.clearRect(0, 0, W, H);
    const cx = W / 2, cy = H / 2;
    const glow = state === "rec" ? 1 : 0.62;
    for (let i = 0; i < half; i++) {
      // Низкие частоты в центре, высокие по краям, голос занимает нижнюю часть спектра
      const bin = Math.floor(2 + Math.pow(i / half, 1.5) * 150);
      const raw = Math.max(0, freq[bin] / 255 - 0.16) / 0.84;
      let v = state === "busy" ? 0.22 + 0.16 * Math.sin(t * 4 - i * 0.32) : Math.pow(raw, 1.35);
      if (!analyser) v = 0;
      bars[i] = (bars[i] || 0) + (v - (bars[i] || 0)) * (v > (bars[i] || 0) ? 0.5 : 0.16);
      const idle = (2.5 + 1.5 * Math.sin(t * 1.4 + i * 0.28)) * ratio;
      const h = Math.max(idle, bars[i] * reach);
      paint.fillStyle = `rgba(255, 233, 158, ${Math.min(1, (0.3 + bars[i] * 0.9) * glow)})`;
      for (const x of [cx + (i + 0.5) * step, cx - (i + 0.5) * step]) {
        paint.beginPath();
        paint.roundRect(x - barW / 2, cy - h, barW, h * 2, barW / 2);
        paint.fill();
      }
    }
  }
  frame = requestAnimationFrame(draw);

  app.update = (data) => {
    stage.classList.toggle("compact", !!data.compact);
    if (state === "rec" && data.captionRec === recId && data.caption) caption.textContent = data.caption;
    if (state === "busy" && sentId && data.handled === sentId) {
      clearTimeout(serverTimer);
      goIdle();
    }
  };
  app.destroy = () => {
    destroyed = true;
    cancelAnimationFrame(frame);
    clearTimeout(recordTimer);
    clearTimeout(serverTimer);
    size.disconnect();
    if (recognition) recognition.abort();
    release();
  };

  startMic();
  return app;
}

export default function ({ parentElement, data, setTriggerValue }) {
  if (!parentElement.__maga) parentElement.__maga = createApp(parentElement);
  const app = parentElement.__maga;
  app.send = setTriggerValue;
  app.update(data || {});
  return () => {
    if (parentElement.isConnected) return;  // Streamlit перерисовал компонент, микрофон не трогаем
    app.destroy();
    delete parentElement.__maga;
  };
}
