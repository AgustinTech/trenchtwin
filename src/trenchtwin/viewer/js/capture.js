import { modalSheet } from './sheet.js';

const MAX_DURATION_MS = 60_000;
const MAX_VIDEO_BYTES = 64 * 1024 * 1024;
const FORMATS = ['video/mp4', 'video/webm'];

/** Record and review a video locally. Capture never calls the point-cloud API. */
export function createCapture(dialog, { featuredScan, onPreview }) {
  const viewport = dialog.querySelector('.capture-viewport');
  const video = dialog.querySelector('video');
  const status = dialog.querySelector('#capture-status');
  const primary = dialog.querySelector('#capture-primary');
  const save = dialog.querySelector('#capture-save');
  const again = dialog.querySelector('#capture-again');
  const preview = dialog.querySelector('#capture-preview');
  const file = dialog.querySelector('#capture-file');
  const clock = dialog.querySelector('.capture-clock');
  const elapsed = dialog.querySelector('#capture-elapsed');
  const canUseLive = window.isSecureContext && !!navigator.mediaDevices?.getUserMedia
    && typeof MediaRecorder === 'function';
  const sheet = modalSheet(dialog, { onClose: clear });

  let phase = 'idle';
  let stream = null;
  let recorder = null;
  let objectUrl = null;
  let generation = 0;
  let clockTimer = 0;
  let recordTimer = 0;
  let usePicker = !canUseLive;
  let stopMessage = '';

  function render(next, message) {
    phase = next;
    dialog.dataset.phase = phase;
    viewport.hidden = !['ready', 'recording', 'finishing', 'review'].includes(phase);
    clock.hidden = phase !== 'recording';
    primary.hidden = phase === 'review';
    primary.disabled = phase === 'requesting' || phase === 'finishing';
    primary.textContent = ({ requesting: 'Opening camera…', ready: 'Start recording',
      recording: 'Stop recording', finishing: 'Preparing video…' })[phase]
      || (usePicker ? 'Camera or video file' : 'Open camera');
    save.hidden = again.hidden = phase !== 'review';
    again.textContent = usePicker ? 'Choose another video' : 'Record again';
    preview.hidden = phase !== 'idle' || !featuredScan();
    status.textContent = message;
  }

  function clearTimers() {
    clearInterval(clockTimer);
    clearTimeout(recordTimer);
  }

  function releaseCamera() {
    const current = stream;
    stream = null;
    video.srcObject = null;
    current?.getTracks().forEach((track) => track.stop());
  }

  function clear() {
    generation++;
    clearTimers();
    const current = recorder;
    recorder = null;
    if (current && current.state !== 'inactive') current.stop();
    releaseCamera();
    video.removeAttribute('src');
    video.controls = false;
    video.load();
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
    save.removeAttribute('href');
    file.value = '';
    stopMessage = '';
  }

  function unavailable(message) {
    clear();
    usePicker = true;
    render('idle', message);
  }

  function review(blob, name, message = '') {
    objectUrl = URL.createObjectURL(blob);
    video.src = objectUrl;
    video.controls = true;
    save.href = objectUrl;
    save.download = name;
    render('review', message || 'Video ready. Save it before closing.');
    save.focus({ preventScroll: true });
  }

  async function openSource() {
    if (usePicker) { file.click(); return; }
    const request = ++generation;
    render('requesting', 'Allow camera access to continue.');
    try {
      const camera = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      if (request !== generation || !dialog.open || dialog.classList.contains('closing')) {
        camera.getTracks().forEach((track) => track.stop());
        return;
      }
      stream = camera;
      camera.getVideoTracks().forEach((track) => track.addEventListener('ended', () => {
        if (stream !== camera) return;
        if (phase === 'recording') stopRecording('Camera disconnected. Save the recorded portion.');
        else if (phase === 'ready') unavailable('Camera disconnected. You can choose a video instead.');
      }, { once: true }));
      video.srcObject = camera;
      render('ready', 'Keep the trench in frame and move slowly. Up to 1 minute.');
      await video.play();
    } catch (error) {
      if (request !== generation || !dialog.open || dialog.classList.contains('closing')) return;
      unavailable(error?.name === 'NotAllowedError'
        ? 'Camera access was declined. Use the device camera or choose a video.'
        : 'The live camera is unavailable. Use the device camera or choose a video.');
    }
  }

  function stopRecording(message = '') {
    if (phase !== 'recording' || !recorder) return;
    stopMessage = message;
    clearTimers();
    render('finishing', 'Preparing the video for review.');
    if (recorder.state !== 'inactive') recorder.stop();
  }

  function startRecording() {
    try {
      const mimeType = FORMATS.find((type) => MediaRecorder.isTypeSupported?.(type));
      const options = { videoBitsPerSecond: 3_000_000 };
      if (mimeType) options.mimeType = mimeType;
      const current = new MediaRecorder(stream, options);
      recorder = current;
      const chunks = [];
      let bytes = 0;
      current.addEventListener('dataavailable', ({ data }) => {
        if (recorder !== current || !data.size) return;
        bytes += data.size;
        if (bytes > MAX_VIDEO_BYTES) {
          chunks.length = 0;
          stopRecording();
        } else chunks.push(data);
      });
      current.addEventListener('stop', () => {
        if (recorder !== current) return;
        recorder = null;
        clearTimers();
        releaseCamera();
        if (bytes > MAX_VIDEO_BYTES || !chunks.length) {
          unavailable(bytes > MAX_VIDEO_BYTES ? 'The recording exceeded 64 MiB.' : 'No video was recorded.');
          return;
        }
        const type = current.mimeType || chunks[0].type || mimeType || 'video/webm';
        const stamp = new Date().toISOString().slice(0, 19).replaceAll(':', '-');
        review(new Blob(chunks, { type }), `trenchtwin-${stamp}.${type.startsWith('video/mp4') ? 'mp4' : 'webm'}`, stopMessage);
      }, { once: true });
      current.addEventListener('error', () => {
        if (recorder === current) unavailable('Recording stopped. You can choose a video instead.');
      }, { once: true });
      current.start(1000);
      const started = performance.now();
      elapsed.textContent = '0:00';
      render('recording', 'Recording. Move slowly and keep the trench in frame.');
      clockTimer = setInterval(() => {
        const seconds = Math.min(60, Math.floor((performance.now() - started) / 1000));
        elapsed.textContent = seconds === 60 ? '1:00' : `0:${String(seconds).padStart(2, '0')}`;
      }, 250);
      recordTimer = setTimeout(() => stopRecording('One-minute limit reached. Save the video before closing.'), MAX_DURATION_MS);
    } catch {
      unavailable('This browser couldn’t start recording. You can choose a video instead.');
    }
  }

  primary.addEventListener('click', () => {
    if (phase === 'recording') stopRecording();
    else if (phase === 'ready') startRecording();
    else if (phase === 'idle') openSource();
  });
  again.addEventListener('click', () => {
    clear();
    render('idle', '');
    primary.focus({ preventScroll: true });
    openSource();
  });
  file.addEventListener('change', () => {
    const clip = file.files?.[0];
    file.value = '';
    if (!clip || !dialog.open || phase !== 'idle') return;
    const isVideo = clip.type.startsWith('video/') || (!clip.type && /\.(mov|mp4|m4v|webm)$/i.test(clip.name));
    if (!isVideo || !clip.size || clip.size > MAX_VIDEO_BYTES) {
      render('idle', 'Choose a video file up to 64 MiB.');
      return;
    }
    review(clip, clip.name);
  });
  video.addEventListener('error', () => {
    if (phase === 'review' && objectUrl) status.textContent = 'Preview unavailable. You can still save the video.';
  });
  preview.addEventListener('click', async () => {
    const id = featuredScan();
    if (!id) return;
    await sheet.close();
    onPreview(id);
  });
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden || !dialog.open) return;
    if (phase === 'recording') stopRecording('Recording paused when you left this page. Save the recorded portion.');
    else if (phase === 'ready' || phase === 'requesting') {
      clear();
      render('idle', 'Camera paused. Open it again to continue.');
    }
  });
  window.addEventListener('pagehide', () => {
    if (!dialog.open) return;
    clear();
    dialog.close();
  });

  return {
    open(from) {
      if (sheet.open) return;
      usePicker = !canUseLive;
      render('idle', window.isSecureContext
        ? usePicker ? 'Use the device camera or choose a video.' : 'Camera only. The video stays on this device.'
        : 'Live guides need HTTPS. Use the device camera or choose a video here.');
      sheet.show(from);
    },
  };
}
